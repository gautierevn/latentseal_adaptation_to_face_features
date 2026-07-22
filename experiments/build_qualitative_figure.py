"""
experiments/build_qualitative_figure.py
========================================
Qualitative samples figure: |Original|Watermarked|swap per generator| for a
handful of identities, with AED (landmark displacement) and cos-id (ArcFace
identity similarity) annotated under each swap cell, and PSNR under the
Watermarked cell -- the same statistics already reported in Tables
lgw-exp2/lgw-decoup, shown here as actual pixels instead of only aggregate
numbers.

Picks --n-samples identities whose watermarked image has a matching filename
in every generator dir (so every row is complete), deterministic via --seed.
Requires results/watermarked_images filenames to follow the self-pairs
CelebA convention wm_{identity}_{index:04d}.png (identity = the source
CelebA filename stem) so the pre-watermark original can be re-opened.

Prereqs: results/watermarked_images, results/deepfakes_inswapper,
server_bundle/results/deepfakes_{simswap,infoswap,stargan,uniface}, and the
original CelebA source images (same dir the embed run used -- pass
--celeba-dir if it differs from the DATA_DIR/celeba default).

Run:
    python experiments/build_qualitative_figure.py --n-samples 3
    python experiments/build_qualitative_figure.py --n-samples 4 --celeba-dir /path/to/celeba
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from experiments.landmark_verifier_geometric import (                              # noqa: E402
    DATASET_DIRS, WM_DIR, aed_px, LIDMARK_AED_THRESHOLD_PX)
from experiments.landmark_identity_decoupling import FaceReader                    # noqa: E402

# identity threshold fallback: sec:lgw-decoup's calibration (FAR 0.1% = FPR
# 1e-3 over 497,503 impostor pairs), used only if --tau-from isn't given --
# recalibrating on n_samples pairs here would be far too few for a percentile
# estimate, so the real number should come from an actual decoupling run
# (--tau-from) rather than this literal.
TAU_ID_FALLBACK = 0.226
FLAG_COLOR = "#b22222"   # crosses its detection threshold (AED > thresh, or cos >= tau)

GENERATORS = [
    ("inswapper", Path("results/deepfakes_inswapper")),
    ("SimSwap", Path("server_bundle/results/deepfakes_simswap")),
    ("InfoSwap", Path("server_bundle/results/deepfakes_infoswap")),
    ("StarGAN-v2", Path("server_bundle/results/deepfakes_stargan")),
    ("UniFace", Path("server_bundle/results/deepfakes_uniface")),
]


def identity_from_wm_filename(name: str) -> str:
    """wm_000001_0000.png -> 000001 (self-pairs CelebA convention)."""
    parts = name.split("_")
    return parts[1] if len(parts) >= 3 else Path(name).stem


def find_celeba_source(celeba_dir: Path, identity: str) -> Path | None:
    for ext in (".jpg", ".jpeg", ".png"):
        p = celeba_dir / f"{identity}{ext}"
        if p.exists():
            return p
    return None


def psnr(a: Image.Image, b: Image.Image) -> float:
    """PSNR at a's native resolution (b resized to match if needed)."""
    if b.size != a.size:
        b = b.resize(a.size, Image.LANCZOS)
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    mse = np.mean((x - y) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    ap.add_argument("--n-samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--celeba-dir", type=Path, default=DATASET_DIRS["celeba"],
                    help="Source of the pre-watermark originals -- must match "
                         "whatever dir the embed run used (override if it was "
                         "the Grid5000 storage path, not DATA_DIR/celeba).")
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--tau-from", type=Path, default=None,
                    help="Load the cos-id flag threshold from an existing "
                         "landmark_identity_decoupling_*.json's "
                         "summary.tau_far_0p1pct (FPR 1e-3, the real "
                         "calibration from that run's impostor pairs) instead "
                         "of the hardcoded fallback.")
    ap.add_argument("--out", type=str, default="figures/qualitative_samples")
    args = ap.parse_args()

    if args.tau_from is not None:
        if not args.tau_from.is_file():
            sys.exit(f"[!] --tau-from {args.tau_from} not found.")
        tau_id = json.loads(args.tau_from.read_text())["summary"]["tau_far_0p1pct"]
        print(f"[*] cos-id flag threshold: tau={tau_id:.4f} (FPR 1e-3, from {args.tau_from})")
    else:
        tau_id = TAU_ID_FALLBACK
        print(f"[*] cos-id flag threshold: tau={tau_id:.4f} (hardcoded fallback, FPR 1e-3 "
              f"per sec:lgw-decoup -- pass --tau-from for the exact value from a real run)")

    if not WM_DIR.is_dir():
        sys.exit(f"[!] {WM_DIR} not found.")
    for name, d in GENERATORS:
        if not d.is_dir():
            sys.exit(f"[!] {d} not found (generator: {name}).")
    if not args.celeba_dir.is_dir():
        sys.exit(f"[!] {args.celeba_dir} not found -- pass --celeba-dir.")

    wm_files = sorted(p.name for p in WM_DIR.glob("*.png"))
    complete = []
    for fname in wm_files:
        src = find_celeba_source(args.celeba_dir, identity_from_wm_filename(fname))
        if src is not None and all((d / fname).exists() for _, d in GENERATORS):
            complete.append((fname, src))

    if len(complete) < args.n_samples:
        sys.exit(f"[!] Only {len(complete)} watermarked images have a match in "
                 f"every generator dir + a found CelebA source (need "
                 f"{args.n_samples}). Check --celeba-dir.")

    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(complete), size=args.n_samples, replace=False)
    chosen = [complete[i] for i in idx]

    S = args.img_size
    rd = FaceReader()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_cols = 2 + len(GENERATORS)
    fig, axes = plt.subplots(args.n_samples, n_cols, figsize=(7.0, 1.55 * args.n_samples))
    if args.n_samples == 1:
        axes = axes[None, :]

    col_titles = ["Original", "Watermarked"] + [name for name, _ in GENERATORS]

    print(f"[*] Sampled: {[f for f, _ in chosen]}")
    for row, (fname, src_path) in enumerate(chosen):
        orig_native = Image.open(src_path).convert("RGB")
        wm_native = Image.open(WM_DIR / fname).convert("RGB")
        p_db = psnr(orig_native, wm_native)

        orig = orig_native.resize((S, S), Image.LANCZOS)
        wm = wm_native.resize((S, S), Image.LANCZOS)
        # reference is the WATERMARKED image, not the true pre-watermark
        # original -- matches landmark_identity_decoupling.py / lgw-exp2's
        # own --dataset wm convention (image_dir = WM_DIR), so this figure's
        # AED/cos-id are the exact same statistic as Tables lgw-exp2/lgw-decoup
        lmk0, emb0 = rd.read(wm)

        axes[row, 0].imshow(np.asarray(orig))
        axes[row, 1].imshow(np.asarray(wm))
        axes[row, 1].set_xlabel(f"PSNR {p_db:.1f} dB", fontsize=6)

        for col, (gen_name, gen_dir) in enumerate(GENERATORS, start=2):
            swap = Image.open(gen_dir / fname).convert("RGB").resize((S, S), Image.LANCZOS)
            axes[row, col].imshow(np.asarray(swap))
            if lmk0 is not None:
                lmk1, emb1 = rd.read(swap)
                if lmk1 is not None:
                    aed = aed_px(lmk0, lmk1)
                    cos = float(np.dot(emb0, emb1))
                    # Both flags share ONE semantic: red = this statistic itself
                    # raises an alarm ("attack detected"). AED alarms above its
                    # tamper threshold; cos-id alarms BELOW tau (identity
                    # mismatch). cos >= tau is not "verified genuine", it is
                    # the same silence as AED staying under threshold -- the
                    # statistic simply didn't fire, which is the paper's whole
                    # point about the fragile protocol.
                    aed_flag = aed > LIDMARK_AED_THRESHOLD_PX
                    cos_flag = cos < tau_id
                    ax = axes[row, col]
                    ax.text(0.5, -0.09, f"AED {aed:.2f}px", transform=ax.transAxes,
                            ha="center", va="top", fontsize=6,
                            color=FLAG_COLOR if aed_flag else "black")
                    ax.text(0.5, -0.24, f"cos {cos:.2f}", transform=ax.transAxes,
                            ha="center", va="top", fontsize=6,
                            color=FLAG_COLOR if cos_flag else "black")
                    print(f"    row {row} [{gen_name:<10}] AED {aed:.2f}px"
                          f"{' [ALARM]' if aed_flag else ''}  cos {cos:.2f}"
                          f"{' [ALARM]' if cos_flag else ''}")

        for col in range(n_cols):
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
            for spine in axes[row, col].spines.values():
                spine.set_visible(False)

    for col, title in enumerate(col_titles):
        axes[0, col].set_title(title, fontsize=7.5)

    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.3)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"))
    fig.savefig(out_path.with_suffix(".png"), dpi=200)
    print(f"[*] Written {out_path}.pdf and {out_path}.png")


if __name__ == "__main__":
    main()
