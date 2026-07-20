"""
experiments/generate_swaps.py
==============================
Generate face-swapped counterparts of a face gallery, for the payload-
usability test in experiments/landmark_verifier_geometric.py (--attack-dir).

For each sampled image, the face is swapped with a donor face taken from
another image of the same directory (deterministic: donor = next sampled
image). Outputs keep the source filename so --attack-dir matching works.

Attacks (from attacks.py):
    inswapper  InsightFace inswapper_128 GAN swap (GPU if available; the
               ~500 MB ONNX downloads from HuggingFace on first use)
    proxy      feathered donor-face paste — dependency-free CPU fallback,
               weaker realism but preserves the property under test
               (different identity's pixels overwrite the face region)

Run:
    python experiments/generate_swaps.py --image-dir <celeba_dir> --out-dir data/swaps_celeba
    python experiments/generate_swaps.py --image-dir <dir> --attack proxy   # no GPU
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)   # insightface/skimage noise

sys.path.insert(0, str(Path(__file__).parent.parent))   # repo root (attacks import)
sys.path.insert(0, str(Path(__file__).parent))          # sibling experiment modules

from landmark_verifier_geometric import collect_paths   # noqa: E402  (same sampling)

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    ap.add_argument("--image-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("./data/swaps"),
                    help="Kept outside results/ (pipeline.py embed wipes results/)")
    ap.add_argument("--attack", choices=["inswapper", "proxy"], default="inswapper")
    ap.add_argument("--img-size", type=int, default=256,
                    help="Swaps are generated at the verifier frame size")
    ap.add_argument("--max-images", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0,
                    help="MUST match the landmark_verifier_geometric.py run so "
                         "the same images are sampled")
    args = ap.parse_args()

    if not args.image_dir.is_dir():
        sys.exit(f"[!] {args.image_dir} not found.")
    paths = collect_paths(args.image_dir, int(args.max_images * 1.25) + 4, args.seed)
    if len(paths) < 2:
        sys.exit("[!] Need at least 2 images (every victim needs a donor).")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("[*] Loading face models (detector device: INSIGHTFACE_DEVICE)...")
    from feature_extractors import get_face_analysis
    face_app = get_face_analysis()

    if args.attack == "inswapper":
        from attacks import InswapperAttack
        atk = InswapperAttack()

        def swap(victim: Image.Image, donor: Image.Image):
            return atk.attack(victim, donor, face_app)
    else:
        from attacks import ProxyPasteAttack
        from feature_extractors import get_feature_extractor
        extractor = get_feature_extractor("arcface")
        atk = ProxyPasteAttack()

        def swap(victim: Image.Image, donor: Image.Image):
            import cv2
            bgr = cv2.cvtColor(np.array(victim), cv2.COLOR_RGB2BGR)
            faces = face_app.get(bgr)
            if not faces:
                return None
            f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            return atk.attack(victim, donor, tuple(int(c) for c in f.bbox), extractor)

    S = args.img_size
    imgs = [Image.open(p).convert("RGB").resize((S, S), Image.LANCZOS)
            for p in tqdm(paths, desc="[*] loading images", unit="img")]
    n_ok, n_fail = 0, 0
    pbar = tqdm(list(enumerate(zip(paths, imgs))), desc=f"[*] {args.attack} swaps", unit="img")
    for i, (path, victim) in pbar:
        if n_ok >= args.max_images:
            break
        out_path = args.out_dir / path.name
        if out_path.exists():
            n_ok += 1
            continue
        donor = imgs[(i + 1) % len(imgs)]                # deterministic donor
        try:
            fake = swap(victim, donor)
        except Exception as e:                            # noqa: BLE001
            pbar.write(f"  [warn] swap failed on {path.name}: {e}")
            fake = None
        if fake is None:
            n_fail += 1
            continue
        fake.save(out_path)
        n_ok += 1
        pbar.set_postfix(ok=n_ok, fail=n_fail)

    print(f"[*] Done: {n_ok} swaps -> {args.out_dir}  ({n_fail} failed)")


if __name__ == "__main__":
    main()
