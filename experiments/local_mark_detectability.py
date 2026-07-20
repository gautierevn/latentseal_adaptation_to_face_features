"""
experiments/local_mark_detectability.py
========================================
Does watermarking only a square face region reveal itself? LampMark/LIDMark
embed into a fixed-size face crop that deployment must paste back into the
full photograph. The pasted square then carries watermark residual statistics
the rest of the image does not have, so a BLIND attacker (no original, no
weights) can localize the protected region — and a mark you can localize is
a mark you can crop out, regenerate, or splice over. A whole-image embedding
has no inside/outside contrast to find.

Protocol (per image):
  1. detect the face, derive the square crop frame (margin 1.5, as exp3)
  2. embed the SAME payload two ways:
       local  : crop -> resize to 256 -> LatentSeal embed -> resize back
                -> paste  (the LampMark/LIDMark deployment pipeline)
       global : LatentSeal embed over the full image
     Each mode is then calibrated to two exact imperceptibility settings by
     rescaling the embed residual: PSNR = 44 dB and 42 dB (the level
     LampMark reports, ~44.8-45.5 dB, and one notch stronger). PSNR is
     measured where each paradigm reports it: on the pasted face square for
     the local mode (their papers report crop PSNR), whole-image for the
     global mode. Rescaling is exact because the statistic below never
     decodes the payload — only the residual's amplitude and location matter.
  3. blind localization statistic: residual = x - gaussian_blur(x); blockwise
     residual energy; score = AUC of "block center inside the face square"
     ranked by energy.
       AUC(unmarked)   : content bias baseline (faces are textured anyway)
       AUC(local@psnr) : baseline + the pasted mark's excess energy
       AUC(global@psnr): should stay at the unmarked baseline
     The gap AUC(local) - AUC(unmarked) is the self-revealing signal.
  4. the same AUCs after a JPEG q85 re-encode of the marked image — the
     realistic delivery channel; shows whether compression hides the mark
     from the attacker.

LatentSeal is a conservative proxy: it is trained whole-image for
imperceptibility. A crop-trained embedder (LampMark: PSNR ~45 dB at 256px)
pasted into a >256 px context is upsampled, band-limited, and easier still.

Run:
    python experiments/local_mark_detectability.py --image-dir data/coco_singles
    python experiments/local_mark_detectability.py --dataset lfw --max-images 100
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
from PIL import Image, ImageFilter
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from experiments.landmark_verifier_geometric import DATASET_DIRS, collect_paths  # noqa: E402

ANALYSIS_DIR = Path("./results/analysis")
CROP_MARGIN = 1.5
EMBED_RES = 256          # the crop resolution LampMark/LIDMark operate at
BLOCK = 16               # localization block size, px


def face_square(bbox: np.ndarray, size: tuple[int, int]) -> tuple[int, int, int]:
    """Integer (x0, y0, side) of the margin-1.5 square crop, clamped."""
    x1, y1, x2, y2 = bbox
    w, h = size
    side = int(round(min(CROP_MARGIN * max(x2 - x1, y2 - y1), min(w, h))))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x0 = int(round(min(max(cx - side / 2, 0), w - side)))
    y0 = int(round(min(max(cy - side / 2, 0), h - side)))
    return x0, y0, side


def residual_energy_auc(img: Image.Image, square: tuple[int, int, int]) -> float | None:
    """Blind statistic: AUC of blocks ranked by high-pass residual energy,
    positives = block center inside the face square."""
    from sklearn.metrics import roc_auc_score
    arr = np.asarray(img.convert("L"), dtype=np.float32)
    blur = np.asarray(img.convert("L").filter(ImageFilter.GaussianBlur(radius=1)),
                      dtype=np.float32)
    res = arr - blur
    h, w = res.shape
    x0, y0, side = square
    energies, labels = [], []
    for by in range(0, h - BLOCK + 1, BLOCK):
        for bx in range(0, w - BLOCK + 1, BLOCK):
            e = float(np.mean(res[by:by + BLOCK, bx:bx + BLOCK] ** 2))
            cx, cy = bx + BLOCK / 2, by + BLOCK / 2
            energies.append(e)
            labels.append(int(x0 <= cx < x0 + side and y0 <= cy < y0 + side))
    if len(set(labels)) < 2:      # square covers (or misses) every block
        return None
    return float(roc_auc_score(labels, energies))


def psnr_region(a: Image.Image, b: Image.Image,
                square: tuple[int, int, int] | None) -> float:
    pa = np.asarray(a, dtype=np.float32)
    pb = np.asarray(b, dtype=np.float32)
    if square is not None:
        x0, y0, side = square
        pa = pa[y0:y0 + side, x0:x0 + side]
        pb = pb[y0:y0 + side, x0:x0 + side]
    mse = float(np.mean((pa - pb) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def scale_to_psnr(orig: Image.Image, marked: Image.Image, target_db: float,
                  square: tuple[int, int, int] | None) -> tuple[Image.Image, float]:
    """Rescale the watermark residual so the DELIVERED uint8 image hits
    target_db over `square` (whole image if None). uint8 quantization both
    eats sub-0.5 residual components and adds rounding noise, so the scale
    is solved by bisection against the quantized error, not analytically."""
    a = np.asarray(orig, dtype=np.float32)
    w = np.asarray(marked, dtype=np.float32) - a
    if square is not None:
        x0, y0, side = square
        sl = (slice(y0, y0 + side), slice(x0, x0 + side))
    else:
        sl = (slice(None), slice(None))
    mse0 = float(np.mean(w[sl] ** 2))
    if mse0 == 0:
        return marked, float("inf")
    target_mse = 255.0 ** 2 / (10 ** (target_db / 10))

    def quantized_mse(alpha: float) -> float:
        q = np.clip(np.rint(a[sl] + alpha * w[sl]), 0, 255)
        return float(np.mean((q - a[sl]) ** 2))

    lo, hi = 0.0, 4.0 * float(np.sqrt(target_mse / mse0))
    while quantized_mse(hi) < target_mse and hi < 1e4:   # ensure bracketing
        hi *= 2
    for _ in range(40):
        mid = (lo + hi) / 2
        if quantized_mse(mid) < target_mse:
            lo = mid
        else:
            hi = mid
    alpha = (lo + hi) / 2
    out = Image.fromarray(np.clip(np.rint(a + alpha * w), 0, 255).astype(np.uint8))
    return out, psnr_region(orig, out, square)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    ap.add_argument("--dataset", choices=[*DATASET_DIRS, "dir"], default="dir")
    ap.add_argument("--image-dir", type=Path, default=Path("./data/coco_singles"))
    ap.add_argument("--max-images", type=int, default=100)
    ap.add_argument("--power", type=float, default=0.25,
                    help="base overwrite_power for the raw embed; the residual "
                         "is then rescaled exactly to each --psnr-db target "
                         "(0.25 = pipeline.py embed default)")
    ap.add_argument("--psnr-db", type=float, nargs="+", default=[44.0, 42.0],
                    help="imperceptibility settings: exact PSNR of the mark, "
                         "measured on the face square (local) / whole image "
                         "(global)")
    ap.add_argument("--secret-key", type=int, default=42)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default=None)
    args = ap.parse_args()

    image_dir = (args.image_dir if args.dataset == "dir"
                 else DATASET_DIRS[args.dataset])
    if not image_dir.is_dir():
        sys.exit(f"[locmark] {image_dir} not found.")

    import torch
    import latseal as ls
    from feature_extractors import get_face_analysis
    import cv2

    wm = ls.get_default_watermarker()
    det = get_face_analysis(det_size=(640, 640))
    rng = np.random.default_rng(args.seed)

    import io as _io

    def _jpeg85(im: Image.Image) -> Image.Image:
        buf = _io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    paths = collect_paths(image_dir, args.max_images * 2, args.seed)
    marked_keys = [f"{mode}{int(t)}" for t in args.psnr_db
                   for mode in ("local", "global")]
    variants = ["unmarked", *marked_keys]
    variants += [f"{k}_jpeg85" for k in variants]
    aucs = {k: [] for k in variants}
    achieved_psnr = {k: [] for k in marked_keys}
    n_done, t0 = 0, time.time()

    pbar = tqdm(paths, desc="[locmark]", unit="img")
    for p in pbar:
        if n_done >= args.max_images:
            break
        img = Image.open(p).convert("RGB")
        faces = det.get(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        if len(faces) != 1:
            continue
        square = face_square(np.asarray(faces[0].bbox, dtype=np.float64), img.size)
        if square[2] < 2 * BLOCK:
            continue

        z = rng.normal(size=256)
        z = torch.from_numpy(z / np.linalg.norm(z)).float()

        # local: the LampMark/LIDMark deployment pipeline
        x0, y0, side = square
        crop = img.crop((x0, y0, x0 + side, y0 + side)) \
                  .resize((EMBED_RES, EMBED_RES), Image.LANCZOS)
        try:
            crop_wm = wm.embed(crop, z, secret_key=args.secret_key,
                               overwrite_power=args.power)
            img_local_raw = img.copy()
            img_local_raw.paste(crop_wm.resize((side, side), Image.LANCZOS),
                                (x0, y0))
            img_global_raw = wm.embed(img, z, secret_key=args.secret_key,
                                      overwrite_power=args.power)
        except Exception as e:
            pbar.write(f"  [warn] embed failed for {p.name}: {e}")
            continue

        # calibrate each mode to the exact PSNR settings (local: measured on
        # the pasted square, as the papers report crop PSNR; global: whole
        # image)
        base = {"unmarked": img}
        psnrs = {}
        for t in args.psnr_db:
            base[f"local{int(t)}"], psnrs[f"local{int(t)}"] = \
                scale_to_psnr(img, img_local_raw, t, square)
            base[f"global{int(t)}"], psnrs[f"global{int(t)}"] = \
                scale_to_psnr(img, img_global_raw, t, None)

        imgs = dict(base)
        imgs.update({f"{k}_jpeg85": _jpeg85(v) for k, v in base.items()})
        scores = {k: residual_energy_auc(v, square) for k, v in imgs.items()}
        if any(s is None for s in scores.values()):
            continue
        for k, s in scores.items():
            aucs[k].append(s)
        for k, v in psnrs.items():
            achieved_psnr[k].append(v)
        n_done += 1
        pbar.set_postfix(done=n_done)

    if n_done < 5:
        sys.exit(f"[locmark] only {n_done} usable images.")

    summary = {}
    print(f"\n[locmark] Blind block-energy localization AUC of the face square "
          f"(n={n_done}, block {BLOCK}px, PSNR settings {args.psnr_db} dB):")
    for k in variants:
        a = np.array(aucs[k])
        summary[f"auc_{k}"] = {"mean": float(a.mean()), "p50": float(np.median(a))}
        print(f"    {k:<18} AUC {a.mean():.3f} (median {np.median(a):.3f})")
    for t in args.psnr_db:
        for suffix, label in (("", "PNG"), ("_jpeg85", "after JPEG q85")):
            gap = float(np.mean(np.array(aucs[f"local{int(t)}{suffix}"])
                                - np.array(aucs[f"unmarked{suffix}"])))
            summary[f"self_revealing_gap_{int(t)}db{suffix}"] = gap
            print(f"[locmark] Self-revealing gap (local@{int(t)}dB - unmarked), "
                  f"{label}: {gap:+.3f}")
    for k in marked_keys:
        a = np.array(achieved_psnr[k])
        summary[f"achieved_psnr_{k}_db"] = float(a.mean())
        print(f"[locmark] achieved PSNR {k}: {a.mean():.2f} dB "
              f"(solved against uint8 quantization)")

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "config": {"image_dir": str(image_dir), "n_images": n_done,
                   "power": args.power, "psnr_db": args.psnr_db,
                   "block_px": BLOCK, "embed_res": EMBED_RES,
                   "crop_margin": CROP_MARGIN, "seed": args.seed},
        "summary": summary,
        "raw_auc": {k: [round(x, 4) for x in v] for k, v in aucs.items()},
        "raw_achieved_psnr": {k: [round(x, 2) for x in v]
                              for k, v in achieved_psnr.items()},
    }
    out_path = ANALYSIS_DIR / f"local_mark_detectability_{args.tag or 'run'}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[locmark] Written {out_path}")


if __name__ == "__main__":
    main()
