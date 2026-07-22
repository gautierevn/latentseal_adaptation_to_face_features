"""
experiments/landmark_identity_decoupling.py
============================================
A landmark match does not entail the same identity — and a landmark
mismatch does not entail a different one. This experiment measures BOTH
decision statistics on the same image pairs:

    AED      LIDMark's verifier statistic: mean landmark displacement in px
             at 256x256, vs the published 3.24 px tamper threshold
    cos-id   ArcFace identity similarity between the original face and the
             face in the image under test

over two conditions:

    swap     genuine inswapper face swap (identity REPLACED, pose/expression
             preserved by design)
    benign   realistic geometric edits (rotate 5deg, center-crop 0.9,
             Instagram 4:5) — identity untouched, coordinate frame moved

If landmarks encoded identity, the two statistics would order these
conditions the same way. They order them in OPPOSITE ways: swaps keep AED
under threshold while cos-id collapses below the impostor range; benign
edits blow AED past threshold while cos-id stays at genuine-match level.
The identity threshold tau is calibrated on the gallery itself: the 99.9th
percentile of impostor cosines (different-identity original pairs), i.e.
FAR 0.1%.

A Procrustes-aligned AED (optimal similarity transform between template and
re-detected landmarks before the distance) is reported alongside, to
preempt the "just realign before verifying" fix: alignment absorbs the
benign frame motion AND the swap's displacement alike — the verifier goes
from false-alarming on benign geometry to detecting nothing at all,
because the swap's landmark residue was never geometric in the first
place. (Neither released method aligns; their verifiers compare
frame-normalized coordinates directly.)

Prereq: swaps with matching filenames, e.g.
    python experiments/generate_swaps.py --image-dir data/celeba/img_align_celeba \\
        --out-dir data/swaps_celeba --max-images 1000 --seed 0
Run:
    python experiments/landmark_identity_decoupling.py \\
        --image-dir data/celeba/img_align_celeba --swap-dir data/swaps_celeba

    # multiple generators against the SAME originals in one call -- the
    # original-image + benign-op pass runs once and is reused across all
    # swap dirs (tag auto-derived: deepfakes_simswap -> simswap). Works
    # directly against the server_attack.py output dirs, no generate_swaps.py
    # needed, since those are already swaps of results/watermarked_images:
    python experiments/landmark_identity_decoupling.py --dataset wm --max-images 2000 \\
        --swap-dir results/deepfakes_inswapper server_bundle/results/deepfakes_simswap \\
        server_bundle/results/deepfakes_infoswap server_bundle/results/deepfakes_stargan \\
        server_bundle/results/deepfakes_uniface
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from experiments.landmark_verifier_geometric import (   # noqa: E402
    DATASET_DIRS, LIDMARK_AED_THRESHOLD_PX, aed_px, collect_paths,
    _center_crop, _aspect_crop, _rotate)

ANALYSIS_DIR = Path("./results/analysis")

BENIGN_OPS = {
    "rotate_5deg":    lambda im: _rotate(im, 5.0),
    "crop_center_90": lambda im: _center_crop(im, 0.90),
    "crop_ig_4to5":   lambda im: _aspect_crop(im, 4, 5),
}


def aed_procrustes(template: np.ndarray, redetected: np.ndarray) -> float:
    """AED after the optimal similarity transform (Umeyama: scale, rotation,
    translation) mapping the re-detected set onto the template — the
    best-case 'realigning verifier'."""
    mu_t, mu_r = template.mean(0), redetected.mean(0)
    tc, rc = template - mu_t, redetected - mu_r
    cov = tc.T @ rc / len(template)
    U, D, Vt = np.linalg.svd(cov)
    sgn = np.sign(np.linalg.det(U @ Vt))
    S = np.diag([1.0, sgn])
    R = U @ S @ Vt
    scale = np.trace(np.diag(D) @ S) / max(rc.var(0).sum(), 1e-12)
    aligned = scale * rc @ R.T + mu_t
    return float(np.mean(np.linalg.norm(template - aligned, axis=1)))


class FaceReader:
    """106-pt landmarks + ArcFace embedding of the largest face (one pass)."""

    def __init__(self) -> None:
        from feature_extractors import get_face_analysis
        self.app = get_face_analysis((160, 160))   # full model set: recognition needed

    def read(self, img: Image.Image):
        import cv2
        bgr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        faces = self.app.get(bgr)
        if not faces:
            return None, None
        f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        lmk = getattr(f, "landmark_2d_106", None)
        emb = getattr(f, "normed_embedding", None)
        if lmk is None or emb is None:
            return None, None
        return np.asarray(lmk, dtype=np.float32), np.asarray(emb, dtype=np.float32)


def tag_for(swap_dir: Path, n_dirs: int, tag: str | None) -> str:
    if n_dirs == 1 and tag:
        return tag
    name = swap_dir.name
    return name[len("deepfakes_"):] if name.startswith("deepfakes_") else name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    ap.add_argument("--dataset", choices=[*DATASET_DIRS, "dir"], default="dir")
    ap.add_argument("--image-dir", type=Path,
                    default=Path("./data/celeba/img_align_celeba"))
    ap.add_argument("--swap-dir", type=Path, nargs="+", default=[Path("./data/swaps_celeba")],
                    help="One or more swap dirs (matching filenames). The "
                         "original-image read + benign-op pass is "
                         "attack-independent and runs ONCE regardless of how "
                         "many dirs are given here — only the swap-side read "
                         "is repeated per dir. Tag auto-derived per dir "
                         "(deepfakes_X -> X) unless exactly one dir is given "
                         "together with --tag.")
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--max-images", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0,
                    help="must match the generate_swaps.py run")
    ap.add_argument("--tag", type=str, default=None)
    args = ap.parse_args()

    image_dir = (args.image_dir if args.dataset == "dir"
                 else DATASET_DIRS[args.dataset])
    if not image_dir.is_dir():
        sys.exit(f"[decoup] {image_dir} not found.")
    for d in args.swap_dir:
        if not d.is_dir():
            sys.exit(f"[decoup] {d} not found.")

    S = args.img_size
    rd = FaceReader()
    # oversample: some candidates will fail original/benign-op detection, and
    # per-swap-dir matching further subsets this shared gallery below
    paths = collect_paths(image_dir, int(args.max_images * 1.25) + 4, args.seed)

    print(f"[decoup] reading originals + {len(BENIGN_OPS)} benign ops over "
          f"<= {args.max_images} images (attack-independent, runs once) ...")
    gallery: list[dict] = []   # [{name, lmk0, emb0, benign: {op: (lmk,emb)}}]
    pbar = tqdm(paths, desc="[decoup] gallery", unit="img")
    for p in pbar:
        if len(gallery) >= args.max_images:
            break
        img = Image.open(p).convert("RGB").resize((S, S), Image.LANCZOS)
        lmk0, emb0 = rd.read(img)
        if lmk0 is None:
            continue
        benign = {}
        ok = True
        for op, fn in BENIGN_OPS.items():
            frame = fn(img).resize((S, S), Image.LANCZOS)   # verifier fixed input
            lmk2, emb2 = rd.read(frame)
            if lmk2 is None:
                ok = False
                break
            benign[op] = (lmk2, emb2)
        if not ok:
            continue
        gallery.append({"name": p.name, "lmk0": lmk0, "emb0": emb0, "benign": benign})
        pbar.set_postfix(done=len(gallery))

    if len(gallery) < 20:
        sys.exit(f"[decoup] only {len(gallery)} usable originals.")

    # identity threshold tau: FAR 0.1% on impostor pairs from the shared gallery
    # (attack-independent -> computed once, reused across every swap dir)
    E = np.stack([g["emb0"] for g in gallery])
    sims = E @ E.T
    iu = np.triu_indices(len(E), k=1)
    impostor = sims[iu]
    tau = float(np.percentile(impostor, 99.9))
    print(f"[decoup] impostor cosine: mean {impostor.mean():.3f}, "
          f"tau@FAR0.1% = {tau:.3f}  ({len(impostor)} pairs, {len(gallery)} originals)")

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    for swap_dir in args.swap_dir:
        tag = tag_for(swap_dir, len(args.swap_dir), args.tag)
        recs = {"swap": {"aed": [], "aed_procrustes": [], "cos": []}}
        for op in BENIGN_OPS:
            recs[op] = {"aed": [], "aed_procrustes": [], "cos": []}
        n_done = 0
        for g in tqdm(gallery, desc=f"[decoup] swaps ({swap_dir.name})", unit="img"):
            sp = swap_dir / g["name"]
            if not sp.exists():
                continue
            swap = Image.open(sp).convert("RGB").resize((S, S), Image.LANCZOS)
            lmk1, emb1 = rd.read(swap)
            if lmk1 is None:
                continue
            lmk0, emb0 = g["lmk0"], g["emb0"]
            pending = {"swap": (lmk1, emb1), **g["benign"]}
            for cond, (lmk, emb) in pending.items():
                recs[cond]["aed"].append(aed_px(lmk0, lmk))
                recs[cond]["aed_procrustes"].append(aed_procrustes(lmk0, lmk))
                recs[cond]["cos"].append(float(np.dot(emb0, emb)))
            n_done += 1
        if n_done < 20:
            print(f"[decoup] {swap_dir}: only {n_done} usable pairs — skipping "
                  f"(check filenames match the gallery).")
            continue

        summary = {"n": n_done, "tau_far_0p1pct": tau,
                   "impostor_cos_mean": float(impostor.mean())}
        print(f"\n[decoup] {tag}: n={n_done}; AED threshold {LIDMARK_AED_THRESHOLD_PX} px; "
              f"identity threshold tau={tau:.3f}")
        print(f"    {'condition':<15} {'AED':>6} {'flagged':>8} {'AEDproc':>8} "
              f"{'flag-p':>7} {'cos-id':>7} {'id changed':>10}   verdict")
        for cond, r in recs.items():
            aed = np.array(r["aed"]); cos = np.array(r["cos"])
            aedp = np.array(r["aed_procrustes"])
            flagged = float(np.mean(aed > LIDMARK_AED_THRESHOLD_PX))
            flagged_p = float(np.mean(aedp > LIDMARK_AED_THRESHOLD_PX))
            changed = float(np.mean(cos < tau))
            # the decoupling cell counts
            pass_and_changed = float(np.mean((aed <= LIDMARK_AED_THRESHOLD_PX) & (cos < tau)))
            flag_and_same = float(np.mean((aed > LIDMARK_AED_THRESHOLD_PX) & (cos >= tau)))
            summary[cond] = {
                "aed_px_mean": float(aed.mean()), "flag_rate": flagged,
                "aed_procrustes_px_mean": float(aedp.mean()),
                "flag_rate_procrustes": flagged_p,
                "cos_id_mean": float(cos.mean()), "id_changed_rate": changed,
                "passes_verifier_and_id_changed": pass_and_changed,
                "flagged_and_id_same": flag_and_same,
            }
            verdict = (f"{pass_and_changed:.1%} pass verifier w/ changed id"
                       if cond == "swap"
                       else f"{flag_and_same:.1%} flagged w/ same id")
            print(f"    {cond:<15} {aed.mean():6.2f} {flagged:8.1%} "
                  f"{aedp.mean():8.2f} {flagged_p:7.1%} "
                  f"{cos.mean():7.3f} {changed:10.1%}   {verdict}")

        out = {
            "config": {"image_dir": str(image_dir), "swap_dir": str(swap_dir),
                       "img_size": S, "seed": args.seed, "n": n_done,
                       "lidmark_aed_threshold_px": LIDMARK_AED_THRESHOLD_PX},
            "summary": summary,
            "raw": {c: {k: [round(x, 4) for x in v] for k, v in r.items()}
                    for c, r in recs.items()},
        }
        out_path = ANALYSIS_DIR / f"landmark_identity_decoupling_{tag}.json"
        out_path.write_text(json.dumps(out, indent=2))
        print(f"[decoup] Written {out_path}")


if __name__ == "__main__":
    main()
