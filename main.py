"""
main.py  —  LatentSeal × ArcFace  deepfake detection study
===========================================================

Goal
----
Embed SOTA face recognition features (ArcFace, 512-D unit vector on S^{511})
into images using LatentSeal's 256-D hyperspherical watermark slot (S^{255}).
At detection time, extract the watermark and compare it with the stored
projection to (a) detect face swaps / deepfakes and (b) re-identify the victim.

Run modes
---------
  python main.py                    # synthetic evaluation (no models needed)
  python main.py --real             # real images + LatentSeal models
  python main.py --critique         # metric critique only
  python main.py --projection dmsp  # single projection demo

Install
-------
  pip install torch torchvision
  pip install -i https://test.pypi.org/simple/ latseal
  pip install insightface onnxruntime  # for --real mode
  pip install matplotlib               # for plots
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

# ── torch guard ─────────────────────────────────────────────────────────────
try:
    import torch
    _TORCH = True
except ImportError:
    _TORCH = False
    print("[warning] torch not installed — running in numpy-only mode.\n")


# ---------------------------------------------------------------------------
# Quick demo: watermark one synthetic face vector
# ---------------------------------------------------------------------------

def _demo_single_projection(proj_name: str = "dmsp") -> None:
    """
    Demonstrate the full pipeline on one synthetic identity.
    Uses only numpy (no PIL images) to stay runnable without pretrained models.
    """
    from projections import get_projection

    rng = np.random.default_rng(0)
    print(f"\n{'='*60}")
    print(f"  Single-projection demo:  {proj_name.upper()}")
    print(f"{'='*60}")

    # Simulate two images of the same person (ArcFace: similar vectors)
    centre = rng.standard_normal(512).astype(np.float32)
    centre /= np.linalg.norm(centre)

    noise_a = rng.standard_normal(512).astype(np.float32) * 0.08
    noise_b = rng.standard_normal(512).astype(np.float32) * 0.08
    face_a = (centre + noise_a); face_a /= np.linalg.norm(face_a)
    face_b = (centre + noise_b); face_b /= np.linalg.norm(face_b)

    # Simulate an impostor
    impostor = rng.standard_normal(512).astype(np.float32)
    impostor /= np.linalg.norm(impostor)

    # Build gallery for data-driven projections
    gallery = rng.standard_normal((500, 512)).astype(np.float32)
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)

    proj = get_projection(proj_name, d_in=512, d_out=256)
    if _TORCH:
        proj.fit(torch.from_numpy(gallery))
        z_a     = proj(torch.from_numpy(face_a)).numpy()
        z_b     = proj(torch.from_numpy(face_b)).numpy()
        z_imp   = proj(torch.from_numpy(impostor)).numpy()
    else:
        proj.fit(gallery)
        z_a = z_b = z_imp = None
        print("  (torch not available, projection skipped)")
        return

    # Simulate extraction: authentic ≈ small drift, deepfake = random
    def extract_authentic(z, noise_std=0.05):
        n = rng.standard_normal(len(z)).astype(np.float32) * noise_std
        z_out = z + n
        return z_out / np.linalg.norm(z_out)

    def extract_deepfake(dim=256):
        v = rng.standard_normal(dim).astype(np.float32)
        return v / np.linalg.norm(v)

    z_ext_auth = extract_authentic(z_a)
    z_ext_fake = extract_deepfake()

    cos_auth = float(np.dot(z_a, z_ext_auth))
    cos_fake = float(np.dot(z_a, z_ext_fake))
    cos_same = float(np.dot(z_a, z_b))
    cos_imp  = float(np.dot(z_a, z_imp))

    print(f"\n  ArcFace cosines (pre-projection):")
    print(f"    same identity (face_a vs face_b): {float(np.dot(face_a, face_b)):.4f}")
    print(f"    cross identity (face_a vs imp):   {float(np.dot(face_a, impostor)):.4f}")

    print(f"\n  Projected cosines (on S^255):")
    print(f"    z_a vs z_b   (same ID):           {cos_same:.4f}")
    print(f"    z_a vs z_imp (cross ID):           {cos_imp:.4f}")

    print(f"\n  Watermark extraction cosines:")
    print(f"    stored vs extracted (authentic):   {cos_auth:.4f}  (should be high)")
    print(f"    stored vs extracted (deepfake):    {cos_fake:.4f}  (should be ~0)")

    print(f"\n  Detection:")
    threshold = 0.5
    print(f"    threshold = {threshold}")
    auth_label = "AUTHENTIC [PASS]" if cos_auth > threshold else "FAKE [false alarm]"
    fake_label = "DEEPFAKE [detected]" if cos_fake < threshold else "MISSED [fail]"
    print(f"    authentic image  =>  {auth_label}")
    print(f"    deepfaked image  =>  {fake_label}")

    from metrics import angular_rmse
    print(f"\n  Angular error on authentic extraction: {angular_rmse(z_a[None], z_ext_auth[None]):.2f} deg")
    print(f"  (0 deg = perfect, 90 deg = random direction)")


# ---------------------------------------------------------------------------
# Main study runner
# ---------------------------------------------------------------------------

def _run_study(args) -> None:
    from evaluate import run_synthetic_evaluation, plot_cosine_distributions, plot_projection_comparison

    print("\n" + "█" * 60)
    print("  LatentSeal × ArcFace  —  Deepfake Detection Study")
    print("█" * 60)

    results = run_synthetic_evaluation(
        n_ids=200,
        imgs_per_id=30,
        seed=42,
        genuine_noise_std=0.05,   # PSNR~36 dB regime
        verbose=True,
    )

    if args.plot:
        plot_cosine_distributions(results, method="dmsp")
        plot_projection_comparison(results)

    # Highlight the proposed method
    dmsp = results.get("dmsp", {})
    best_tpr = max(
        (v.get("TPR@FPR=0.1%", 0) for v in results.values()),
        default=0,
    )
    dmsp_tpr = dmsp.get("TPR@FPR=0.1%", 0)
    print(f"\n  Best overall TPR@FPR=0.1%:    {best_tpr:.4f}")
    print(f"  DMSP (proposed) TPR@FPR=0.1%: {dmsp_tpr:.4f}")
    if dmsp_tpr == best_tpr:
        print("  → DMSP achieves the best operating-point detection rate.")

    print("\n  To run on real images:")
    print("  python main.py --real --image-dir /path/to/faces --deepfake-dir /path/to/deepfakes")


def _run_real(args) -> None:
    from evaluate import run_real_evaluation
    if not args.image_dir or not args.deepfake_dir:
        print("Error: --image-dir and --deepfake-dir are required for --real mode.")
        sys.exit(1)
    run_real_evaluation(
        image_dir=args.image_dir,
        deepfake_dir=args.deepfake_dir,
        projection_name=args.projection,
        secret_key=args.key,
        target_fpr=0.001,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="LatentSeal face watermarking study")
    p.add_argument("--real",        action="store_true", help="Run on real images (requires insightface + latseal models)")
    p.add_argument("--critique",    action="store_true", help="Print metric critique only")
    p.add_argument("--demo",        action="store_true", help="Run single-projection pipeline demo")
    p.add_argument("--plot",        action="store_true", help="Generate matplotlib plots")
    p.add_argument("--projection",  default="dmsp",      help="Projection method for demo/real mode")
    p.add_argument("--image-dir",   default="",          help="Authentic images dir (--real mode)")
    p.add_argument("--deepfake-dir",default="",          help="Deepfaked images dir (--real mode)")
    p.add_argument("--key",         type=int, default=2024, help="LatentSeal secret key")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.critique:
        from metrics import print_critique
        print_critique()

    elif args.demo:
        _demo_single_projection(args.projection)

    elif args.real:
        _run_real(args)

    else:
        # Default: full synthetic study
        _demo_single_projection("dmsp")
        _run_study(args)
