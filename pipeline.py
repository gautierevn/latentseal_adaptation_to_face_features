"""
pipeline.py
===========
Four independently-runnable stages over a face-image dataset, tied together
by a stable on-disk contract under `results/`. This is the "real images, real
models" operational pipeline (for the synthetic metric-critique study, see
main.py / evaluate.py / baseline.py instead).

  1. embed     dataset image -> face feature vector (feature_extractors.py)
               -> projected to S^255 (projections.py) -> LatentSeal watermark
               -> results/watermarked_images/*.png
               The projected vector is the ONLY thing later stages compare
               against, and it is persisted verbatim in
               results/wm_metadata.json — "the vector used at embed time"
               is never ambiguous, no matter what happens to the image later.

  2. attack    results/watermarked_images/*.png -> results/deepfakes_<attack>/*.png
               (inswapper GAN swap | FLUX diffusion inpaint | crude proxy paste)
               Produces images only. No extraction, no scoring — so you can
               add/rerun an attack without touching anything upstream.

  3. extract   any image directory -> LatentSeal detect() -> results/vectors/<dir>.json
               Pure watermark extraction. Identical code path for
               results/watermarked_images or any results/deepfakes_* directory.

  4. compare   two extracted-vector sets -> cosine similarity + full metric
               suite (metrics.evaluate_all) -> results/scores/<label>.json
               Two protocols:
                 stored  = cos(z_stored, z_extracted)     [needs wm_metadata.json]
                 visible = cos(z_extracted, z_of_face_currently_in_the_image)
                           [self-consistency; needs feature_extractors.py +
                            the SAME projection fitted at embed time]

Each stage reads only the previous stage's on-disk output, so you can re-run
any single stage (try a new attack, swap projections, re-extract after a
LatentSeal version bump) without repeating the others.

Run
---
    python pipeline.py embed   --dataset lfw --n-ids 50 --imgs-per-id 3 \\
                                --extractor arcface --projection pca
    python pipeline.py attack  --attack inswapper
    python pipeline.py extract --image-dir results/watermarked_images
    python pipeline.py extract --image-dir results/deepfakes_inswapper
    python pipeline.py compare --genuine results/vectors/watermarked_images.json \\
                                --impostor results/vectors/deepfakes_inswapper.json \\
                                --protocol stored
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

# metrics.py prints Unicode (Δ, ≤, ⚠️) that crashes on Windows' default cp1252
# console encoding. Force UTF-8 stdout/stderr regardless of platform locale.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

RESULTS_DIR   = Path("./results")
WM_DIR        = RESULTS_DIR / "watermarked_images"
GALLERY_DIR   = RESULTS_DIR / "gallery_images"
VECTORS_DIR   = RESULTS_DIR / "vectors"
SCORES_DIR    = RESULTS_DIR / "scores"
META_PATH     = RESULTS_DIR / "wm_metadata.json"
GAL_META_PATH = RESULTS_DIR / "gallery_meta.json"
GAL_PROJ_PATH = RESULTS_DIR / "gallery_proj.npy"
GAL_IDS_PATH  = RESULTS_DIR / "gallery_ids.npy"
PROJ_PATH     = RESULTS_DIR / "projection.pkl"
CONFIG_PATH   = RESULTS_DIR / "run_config.json"
D_OUT = 256                                        # LatentSeal's message dimensionality
DATA_DRIVEN_PROJECTIONS = {"pca", "dmsp", "dmsp_soft"}   # need > D_OUT samples to fit full rank

for d in (RESULTS_DIR, VECTORS_DIR, SCORES_DIR):
    os.makedirs(d, exist_ok=True)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


# ===========================================================================
# Stage 1 — EMBED:  dataset -> features -> projection -> LatentSeal watermark
# ===========================================================================

def _load_lfw(min_imgs: int) -> "list[tuple[int, Image.Image]]":
    """Returns [(identity_id, PIL.Image), ...] for identities with >= min_imgs images."""
    from sklearn.datasets import fetch_lfw_people
    print("[embed] Downloading/loading LFW via sklearn (one-time ~200 MB)...")
    lfw = fetch_lfw_people(min_faces_per_person=min_imgs, color=True, resize=1.0,
                            data_home=str(Path("./data")))
    imgs = (lfw.images * 255).clip(0, 255).astype(np.uint8)
    return [(int(lfw.target[i]), Image.fromarray(imgs[i])) for i in range(len(imgs))]


def _load_image_dir(path: Path) -> "list[tuple[str, Image.Image]]":
    """Flat directory of images; each file is treated as its own identity."""
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    files = sorted(p for p in path.iterdir() if p.suffix.lower() in exts)
    return [(p.stem, Image.open(p).convert("RGB"))
            for p in tqdm(files, desc="[embed] loading images", unit="img")]


def cmd_embed(args) -> None:
    from feature_extractors import get_feature_extractor
    from projections import get_projection
    import latseal as ls

    # A new embed run invalidates every downstream artifact (attacked images,
    # extracted vectors, scores all reference filenames from the PREVIOUS
    # wm_metadata.json). Wipe results/ so stale files never silently linger
    # and get picked up by a later `extract`/`attack` glob.
    if not args.keep_results and RESULTS_DIR.exists():
        import shutil
        shutil.rmtree(RESULTS_DIR)
    for d in (RESULTS_DIR, VECTORS_DIR, SCORES_DIR):
        os.makedirs(d, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)

    # --- load dataset, grouped by identity ---------------------------------
    if args.dataset == "lfw":
        items = _load_lfw(min_imgs=args.imgs_per_id + 1)
    else:
        items = _load_image_dir(Path(args.image_dir))

    by_id: Dict = defaultdict(list)
    for identity, img in items:
        by_id[identity].append(img)
    ids = list(by_id.keys())
    if args.dataset == "lfw":
        random.shuffle(ids)
        if args.n_ids and args.n_ids < len(ids):
            ids = ids[: args.n_ids]

    print(f"[embed] Using {len(ids)} identities.")

    extractor = get_feature_extractor(args.extractor)

    # --- gallery (1 image/identity) + test images ---------------------------
    gallery: Dict = {}
    test_pairs: List[dict] = []
    skipped = 0
    for identity in tqdm(ids, desc="[embed] extracting faces", unit="id"):
        imgs = by_id[identity]
        random.shuffle(imgs)
        res_g = extractor.extract(imgs[0])
        if res_g is None:
            skipped += 1
            continue
        emb_g, bbox_g = res_g
        gallery[identity] = {"emb": emb_g, "img": imgs[0], "bbox": bbox_g}
        if args.self_pairs:
            # One-image-per-identity corpora (flat CelebA, COCO singles): the
            # gallery image doubles as the watermarked test image. Genuine =
            # untouched watermarked image, impostor = its attacked version, so
            # detection metrics stay well-defined without a second photo.
            test_pairs.append({"id": identity, "emb": emb_g, "img": imgs[0], "bbox": bbox_g})
        else:
            for img_t in imgs[1 : 1 + args.imgs_per_id]:
                res_t = extractor.extract(img_t)
                if res_t is None:
                    continue
                emb_t, bbox_t = res_t
                test_pairs.append({"id": identity, "emb": emb_t, "img": img_t, "bbox": bbox_t})

    print(f"[embed] Gallery: {len(gallery)} identities. Test images: {len(test_pairs)}. "
          f"Skipped (no face): {skipped}.")
    if not gallery:
        sys.exit("[embed] No faces detected at all — check dataset / extractor.")

    # --- fit projection -------------------------------------------------------
    # PCA/DMSP-style projections mean-center before SVD (see PCAProject.fit in
    # projections.py), which removes one degree of freedom: an N-sample fit set
    # has rank <= N-1, so N == D_OUT still yields only D_OUT-1 non-degenerate
    # directions. N > D_OUT (i.e. >= D_OUT+1) is required for a full-rank basis;
    # with too few, z_stored silently comes out lower-dimensional than D_OUT
    # instead of erroring. Pad the FIT set (not the embed/gallery set) with
    # extra, otherwise-unused identities.
    fit_embs = [v["emb"] for v in gallery.values()]
    if args.projection in DATA_DRIVEN_PROJECTIONS and len(fit_embs) <= D_OUT:
        unused_ids = [i for i in by_id.keys() if i not in gallery]
        random.shuffle(unused_ids)
        n_needed = (D_OUT + 1) - len(fit_embs)
        for identity in unused_ids[: n_needed * 2]:   # small buffer for detection failures
            if len(fit_embs) > D_OUT:
                break
            res = extractor.extract(by_id[identity][0])
            if res is not None:
                fit_embs.append(res[0])
        if len(fit_embs) <= D_OUT:
            # projections.py completes the missing basis directions with seeded
            # random orthonormal vectors, so z_stored is still a valid 256-D
            # unit vector — but only len(fit_embs)-1 components are data-driven,
            # so projection quality (re-ID especially) degrades.
            print(f"[embed] WARNING: only {len(fit_embs)} face embeddings to fit a "
                  f"{args.projection} projection (need > {D_OUT} for full rank after "
                  f"mean-centering); the remaining components are random-completed. "
                  f"Results stay valid but degrade — prefer a larger face-verified "
                  f"image set (experiments/exp1_check_data.py --subset-n).")
        else:
            print(f"[embed] Augmented projection-fit set to {len(fit_embs)} samples "
                  f"({len(fit_embs) - len(gallery)} extra identities beyond the embed set).")
    proj = get_projection(args.projection, d_in=extractor.dim, d_out=D_OUT)
    proj.fit(torch.from_numpy(np.stack(fit_embs)))
    with open(PROJ_PATH, "wb") as f:
        pickle.dump(proj, f)

    # --- watermark + persist canonical vector store --------------------------
    wm = ls.get_default_watermarker()
    os.makedirs(WM_DIR, exist_ok=True)
    os.makedirs(GALLERY_DIR, exist_ok=True)

    gallery_ids = list(gallery.keys())
    gallery_proj = np.stack([
        proj(torch.from_numpy(gallery[gid]["emb"])).numpy() for gid in gallery_ids
    ])
    gallery_meta = []
    for gid, gv in gallery.items():
        fname = f"gallery_{gid}.png"
        gv["img"].save(GALLERY_DIR / fname)
        gallery_meta.append({"identity": str(gid), "filename": fname, "bbox": list(gv["bbox"])})

    all_ids = gallery_ids
    wm_metadata = []
    pbar = tqdm(list(enumerate(test_pairs)), desc="[embed] watermarking", unit="img")
    for i, pair in pbar:
        z = proj(torch.from_numpy(pair["emb"])).numpy()   # (256,) unit-norm — THE canonical vector
        try:
            img_wm = wm.embed(pair["img"], torch.from_numpy(z).float(),
                               secret_key=args.secret_key, overwrite_power=args.power)
        except Exception as e:
            pbar.write(f"  [warn] embed failed for image {i}: {e}")
            continue

        fname = f"wm_{pair['id']}_{i:04d}.png"
        img_wm.save(WM_DIR / fname)
        donor_candidates = [gid for gid in all_ids if gid != pair["id"]]
        donor_id = random.choice(donor_candidates) if donor_candidates else None

        wm_metadata.append({
            "filename":   fname,
            "identity":   str(pair["id"]),
            "bbox":       list(pair["bbox"]),
            "z_stored":   z.tolist(),
            "secret_key": args.secret_key,
            "donor_id":   str(donor_id) if donor_id is not None else None,
        })

    with open(META_PATH, "w") as f:
        json.dump(wm_metadata, f, indent=2)
    with open(GAL_META_PATH, "w") as f:
        json.dump(gallery_meta, f, indent=2)
    np.save(GAL_PROJ_PATH, gallery_proj)
    np.save(GAL_IDS_PATH, np.array([str(g) for g in gallery_ids], dtype=object))
    with open(CONFIG_PATH, "w") as f:
        json.dump({
            "extractor": args.extractor,
            "projection": args.projection,
            "secret_key": args.secret_key,
            "power": args.power,
            "d_out": D_OUT,
        }, f, indent=2)

    print(f"[embed] Done. {len(wm_metadata)} watermarked images -> {WM_DIR}")
    print(f"[embed] Canonical vectors stored in {META_PATH}")


# ===========================================================================
# Stage 2 — ATTACK:  watermarked images -> attacked images (no scoring)
# ===========================================================================

def cmd_attack(args) -> None:
    with open(META_PATH) as f:
        wm_meta = json.load(f)
    with open(GAL_META_PATH) as f:
        gal_meta = json.load(f)
    donor_map = {
        g["identity"]: Image.open(GALLERY_DIR / g["filename"]).convert("RGB")
        for g in gal_meta if (GALLERY_DIR / g["filename"]).exists()
    }

    out_dir = RESULTS_DIR / f"deepfakes_{args.attack}"
    os.makedirs(out_dir, exist_ok=True)

    if args.attack == "inswapper":
        from attacks import InswapperAttack
        from feature_extractors import get_face_analysis
        face_app = get_face_analysis()
        atk = InswapperAttack()

        def run_one(img_wm, meta):
            donor_id = meta.get("donor_id")
            if donor_id is None or donor_id not in donor_map:
                return None
            return atk.attack(img_wm, donor_map[donor_id], face_app)

    elif args.attack == "flux":
        from attacks import FluxInpaintAttack
        atk = FluxInpaintAttack(use_4bit=True)
        if not atk.is_available():
            sys.exit("[attack] FLUX.1-dev could not be loaded locally. "
                      "Run create_server_bundle.py for a server-side run instead.")

        def run_one(img_wm, meta):
            return atk.attack(img_wm, tuple(meta["bbox"]))

    elif args.attack == "proxy":
        from attacks import ProxyPasteAttack
        from feature_extractors import get_feature_extractor
        with open(CONFIG_PATH) as f:
            config = json.load(f)
        extractor = get_feature_extractor(config["extractor"])
        atk = ProxyPasteAttack()

        def run_one(img_wm, meta):
            donor_id = meta.get("donor_id")
            if donor_id is None or donor_id not in donor_map:
                return None
            return atk.attack(img_wm, donor_map[donor_id], tuple(meta["bbox"]), extractor)

    else:
        sys.exit(f"[attack] unknown attack '{args.attack}'")

    n_ok, n_skip = 0, 0
    pbar = tqdm(wm_meta, desc=f"[attack:{args.attack}]", unit="img")
    for meta in pbar:
        wm_path = WM_DIR / meta["filename"]
        if not wm_path.exists():
            continue
        img_wm = Image.open(wm_path).convert("RGB")
        try:
            fake = run_one(img_wm, meta)
        except Exception as e:
            pbar.write(f"  [warn] attack failed on {meta['filename']}: {e}")
            fake = None
        if fake is None:
            n_skip += 1
            continue
        fake.save(out_dir / meta["filename"])
        n_ok += 1
        pbar.set_postfix(ok=n_ok, skip=n_skip)

    print(f"[attack] '{args.attack}' done. {n_ok} images written to {out_dir}, {n_skip} skipped.")


# ===========================================================================
# Stage 3 — EXTRACT:  image directory -> LatentSeal detect() -> vectors
# ===========================================================================

def cmd_extract(args) -> None:
    import latseal as ls

    img_dir = Path(args.image_dir)
    with open(META_PATH) as f:
        wm_meta = {m["filename"]: m for m in json.load(f)}

    vectors: Dict[str, list] = {}
    n_skip = 0
    files = sorted(p for p in img_dir.glob("*.png")) + sorted(img_dir.glob("*.jpg"))
    pbar = tqdm(files, desc="[extract]", unit="img")
    for path in pbar:
        meta = wm_meta.get(path.name)
        secret_key = meta["secret_key"] if meta else args.secret_key
        try:
            img = Image.open(path).convert("RGB")
            z = ls.detect(img, secret_key=secret_key).detach().cpu().numpy()
            z = z / (np.linalg.norm(z) + 1e-10)
            vectors[path.name] = z.tolist()
        except Exception as e:
            pbar.write(f"  [warn] extract failed on {path.name}: {e}")
            n_skip += 1

    out_name = args.out or f"{img_dir.name}.json"
    out_path = VECTORS_DIR / out_name
    with open(out_path, "w") as f:
        json.dump({"source_dir": str(img_dir), "vectors": vectors}, f, indent=2)

    print(f"[extract] {len(vectors)} vectors extracted ({n_skip} skipped) -> {out_path}")


# ===========================================================================
# Stage 4 — COMPARE:  extracted vectors vs. ground truth -> metrics
# ===========================================================================

def _load_vectors(path: Path) -> Dict[str, np.ndarray]:
    with open(path) as f:
        d = json.load(f)
    return {k: np.array(v, dtype=np.float32) for k, v in d["vectors"].items()}


def _score_stored(vecs: Dict[str, np.ndarray], stored: Dict[str, np.ndarray]) -> List[float]:
    return [_cosine(stored[f], z) for f, z in vecs.items() if f in stored]


def _score_visible(vecs: Dict[str, np.ndarray], image_dir: Path, extractor, proj) -> List[float]:
    scores = []
    for fname, z_ext in tqdm(list(vecs.items()), desc="[compare] visible", unit="img"):
        path = image_dir / fname
        if not path.exists():
            continue
        res = extractor.extract(Image.open(path).convert("RGB"))
        if res is None:
            continue
        emb, _ = res
        z_vis = proj(torch.from_numpy(emb)).numpy()
        scores.append(_cosine(z_ext, z_vis))
    return scores


def cmd_compare(args) -> None:
    from metrics import evaluate_all

    genuine_vecs = _load_vectors(Path(args.genuine))
    impostor_vecs = _load_vectors(Path(args.impostor)) if args.impostor else {}

    if args.protocol == "stored":
        with open(META_PATH) as f:
            stored = {m["filename"]: np.array(m["z_stored"], dtype=np.float32) for m in json.load(f)}
        if stored and genuine_vecs:
            d_stored = next(iter(stored.values())).shape[0]
            d_ext = next(iter(genuine_vecs.values())).shape[0]
            if d_stored != d_ext:
                sys.exit(f"[compare] ERROR: wm_metadata.json holds {d_stored}-D z_stored vectors "
                         f"but extracted vectors are {d_ext}-D. This means results/ contains "
                         f"stale artifacts from an embed run with rank-deficient projections "
                         f"(pre-basis-completion code). Re-run `pipeline.py embed` with the "
                         f"current code — do not resume from attack/extract.")
        g_scores = _score_stored(genuine_vecs, stored)
        i_scores = _score_stored(impostor_vecs, stored) if impostor_vecs else []

    elif args.protocol == "visible":
        from feature_extractors import get_feature_extractor
        with open(CONFIG_PATH) as f:
            config = json.load(f)
        extractor = get_feature_extractor(config["extractor"])
        with open(PROJ_PATH, "rb") as f:
            proj = pickle.load(f)
        g_dir = Path(args.genuine_image_dir) if args.genuine_image_dir else WM_DIR
        i_dir = Path(args.impostor_image_dir) if args.impostor_image_dir else None
        g_scores = _score_visible(genuine_vecs, g_dir, extractor, proj)
        i_scores = _score_visible(impostor_vecs, i_dir, extractor, proj) if i_dir else []

    else:
        sys.exit(f"[compare] unknown protocol '{args.protocol}'")

    if not i_scores:
        print(f"[compare] genuine only: mean={np.mean(g_scores):.4f} std={np.std(g_scores):.4f} "
              f"(n={len(g_scores)}). Pass --impostor for full metrics.")
        return

    label = args.label or args.protocol
    results = evaluate_all(np.array(g_scores), np.array(i_scores), label=label)

    stem = label.replace(" ", "_")
    np.save(SCORES_DIR / f"{stem}_genuine.npy", np.array(g_scores))
    np.save(SCORES_DIR / f"{stem}_impostor.npy", np.array(i_scores))
    with open(SCORES_DIR / f"{stem}.json", "w") as f:
        json.dump({k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in results.items()},
                   f, indent=2)
    print(f"[compare] scores + metrics saved -> {SCORES_DIR}/{stem}.{{json,genuine.npy,impostor.npy}}")


# ===========================================================================
# CLI
# ===========================================================================

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LatentSeal face-watermarking pipeline")
    sub = p.add_subparsers(dest="stage", required=True)

    pe = sub.add_parser("embed", help="Stage 1: embed face features into a dataset")
    pe.add_argument("--dataset", choices=["lfw", "dir"], default="lfw")
    pe.add_argument("--image-dir", default="", help="Required if --dataset dir")
    pe.add_argument("--n-ids", type=int, default=50)
    pe.add_argument("--imgs-per-id", type=int, default=3)
    pe.add_argument("--extractor", default="arcface", help="see feature_extractors.FEATURE_EXTRACTORS")
    pe.add_argument("--projection", default="pca", help="see projections.PROJECTIONS")
    pe.add_argument("--secret-key", type=int, default=2024)
    pe.add_argument("--power", type=float, default=0.25)
    pe.add_argument("--seed", type=int, default=42)
    pe.add_argument("--self-pairs", action="store_true",
                     help="use each identity's gallery image itself as the test image "
                          "(for one-image-per-identity corpora: flat CelebA, COCO singles)")
    pe.add_argument("--keep-results", action="store_true",
                     help="don't wipe results/ first (default: fresh embed clears prior run's artifacts)")
    pe.set_defaults(func=cmd_embed)

    pa = sub.add_parser("attack", help="Stage 2: run one attack over the watermarked dataset")
    pa.add_argument("--attack", choices=["inswapper", "flux", "proxy"], required=True)
    pa.set_defaults(func=cmd_attack)

    px = sub.add_parser("extract", help="Stage 3: extract LatentSeal vectors from an image directory")
    px.add_argument("--image-dir", required=True)
    px.add_argument("--secret-key", type=int, default=2024, help="fallback if a file isn't in wm_metadata.json")
    px.add_argument("--out", default="", help="output filename under results/vectors/ (default: <dirname>.json)")
    px.set_defaults(func=cmd_extract)

    pc = sub.add_parser("compare", help="Stage 4: compare extracted vectors against ground truth")
    pc.add_argument("--genuine", required=True, help="results/vectors/<...>.json for authentic images")
    pc.add_argument("--impostor", default="", help="results/vectors/<...>.json for attacked images")
    pc.add_argument("--protocol", choices=["stored", "visible"], default="stored",
                     help="stored=cos(z_stored,z_extracted) [needs DB]; "
                          "visible=cos(z_extracted, projected face currently in the image) [no DB]")
    pc.add_argument("--genuine-image-dir", default="", help="only for --protocol visible")
    pc.add_argument("--impostor-image-dir", default="", help="only for --protocol visible")
    pc.add_argument("--label", default="")
    pc.set_defaults(func=cmd_compare)

    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
