"""
experiments/protocol_b_benign.py
=================================
Direction 2 (see docs/research/direction2_protocol_b_benign.md):
does the database-free Protocol B survive the benign manipulations social
platforms apply by default?

For every watermarked image × benign perturbation, computes BOTH protocols:
    A: cos(z_stored,    z_extracted)   — control (immune to visible-face drift)
    B: cos(z_extracted, z_visible)     — hypothesis under test

Thresholds are calibrated per protocol on the CLEAN genuine scores at
--percentile (default 1%), then each perturbation's benign false-alarm rate
(authentic image flagged fake) is reported. Face-detection failures are
counted separately: for Protocol B they are effectively false alarms too.

Prereqs: pipeline.py embed (results/watermarked_images, wm_metadata.json,
projection.pkl, run_config.json must exist).

Run:
    python experiments/protocol_b_benign.py
    python experiments/protocol_b_benign.py --attack-dir results/deepfakes_proxy
    python experiments/protocol_b_benign.py --percentile 0.1
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))   # repo root (projections import for pickle)

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

RESULTS_DIR  = Path("./results")
WM_DIR       = RESULTS_DIR / "watermarked_images"
ANALYSIS_DIR = RESULTS_DIR / "analysis"


# ---------------------------------------------------------------------------
# Benign perturbation suite (PIL-only, no new dependencies)
# ---------------------------------------------------------------------------

def _jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _resize_roundtrip(img: Image.Image, factor: float) -> Image.Image:
    w, h = img.size
    small = img.resize((max(1, int(w * factor)), max(1, int(h * factor))), Image.LANCZOS)
    return small.resize((w, h), Image.LANCZOS)


def _center_crop(img: Image.Image, keep: float) -> Image.Image:
    w, h = img.size
    cw, ch = int(w * keep), int(h * keep)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return img.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.LANCZOS)


PERTURBATIONS = {
    "jpeg_q90":       lambda im: _jpeg(im, 90),
    "jpeg_q70":       lambda im: _jpeg(im, 70),
    "jpeg_q50":       lambda im: _jpeg(im, 50),
    "blur_r1":        lambda im: im.filter(ImageFilter.GaussianBlur(radius=1)),
    "blur_r2":        lambda im: im.filter(ImageFilter.GaussianBlur(radius=2)),
    "resize_075":     lambda im: _resize_roundtrip(im, 0.75),
    "resize_050":     lambda im: _resize_roundtrip(im, 0.50),
    "brightness_1.2": lambda im: ImageEnhance.Brightness(im).enhance(1.2),
    "brightness_0.8": lambda im: ImageEnhance.Brightness(im).enhance(0.8),
    "contrast_1.2":   lambda im: ImageEnhance.Contrast(im).enhance(1.2),
    "contrast_0.8":   lambda im: ImageEnhance.Contrast(im).enhance(0.8),
    "crop_090":       lambda im: _center_crop(im, 0.90),
}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x) + 1e-12)


def score_image(img: Image.Image, meta: dict, extractor, proj) -> tuple[float, float | None]:
    """Returns (score_A, score_B); score_B is None if no face was detected."""
    import latseal as ls
    z_stored = unit(np.array(meta["z_stored"], dtype=np.float32))
    z_ext = unit(ls.detect(img, secret_key=meta["secret_key"]).detach().cpu().numpy())
    score_a = float(np.dot(z_stored, z_ext))

    res = extractor.extract(img)
    if res is None:
        return score_a, None
    z_vis = unit(proj(torch.from_numpy(res[0])).numpy())
    return score_a, float(np.dot(z_ext, z_vis))


def score_set(images: list[tuple[Image.Image, dict]], extractor, proj, tag: str) -> dict:
    a_scores, b_scores, det_fail = [], [], 0
    pbar = tqdm(images, desc=f"  scoring {tag}", unit="img")
    for img, meta in pbar:
        try:
            sa, sb = score_image(img, meta, extractor, proj)
        except Exception as e:
            pbar.write(f"    [warn] {tag}: scoring failed on {meta['filename']}: {e}")
            continue
        a_scores.append(sa)
        if sb is None:
            det_fail += 1
        else:
            b_scores.append(sb)
    return {"A": np.array(a_scores), "B": np.array(b_scores), "det_fail": det_fail,
            "n": len(images)}


RAW_DIR = ANALYSIS_DIR / "protocol_b_raw"


def save_raw(tag: str, s: dict) -> None:
    """Persist the raw per-image score arrays a `tag` condition produced, so
    thresholds/FAR/miss-rate can be recomputed later (experiments/
    protocol_b_rethreshold.py) without re-running the expensive scoring pass.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    np.save(RAW_DIR / f"{tag}_A.npy", s["A"])
    np.save(RAW_DIR / f"{tag}_B.npy", s["B"])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Protocol B benign-perturbation false-alarm benchmark")
    p.add_argument("--percentile", type=float, default=1.0,
                   help="threshold = this percentile of CLEAN genuine scores (default 1.0)")
    p.add_argument("--attack-dir", nargs="*", default=[],
                   help="one or more attacked-image dirs for context miss rates. "
                        "The clean+perturbation calibration (the expensive part) is "
                        "computed ONCE and reused across all of them, and each gets "
                        "its own output file -- pass every attack dir in a single "
                        "invocation rather than calling this once per attack.")
    p.add_argument("--limit", type=int, default=0, help="cap number of images (0 = all)")
    args = p.parse_args()

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    from feature_extractors import get_feature_extractor
    with open(RESULTS_DIR / "run_config.json") as f:
        config = json.load(f)
    extractor = get_feature_extractor(config["extractor"])
    with open(RESULTS_DIR / "projection.pkl", "rb") as f:
        proj = pickle.load(f)
    with open(RESULTS_DIR / "wm_metadata.json") as f:
        wm_meta = json.load(f)
    if args.limit:
        wm_meta = wm_meta[: args.limit]

    base_images = [(Image.open(WM_DIR / m["filename"]).convert("RGB"), m)
                   for m in wm_meta if (WM_DIR / m["filename"]).exists()]
    print(f"Loaded {len(base_images)} watermarked images "
          f"(extractor={config['extractor']}, projection={config['projection']})")

    # ── clean baseline + thresholds ─────────────────────────────────────────
    print("\nScoring CLEAN images (calibration set) ...")
    clean = score_set(base_images, extractor, proj, "clean")
    save_raw("clean", clean)
    tau = {proto: float(np.percentile(clean[proto], args.percentile))
           for proto in ("A", "B")}
    print(f"  clean A: {clean['A'].mean():.4f} ± {clean['A'].std():.4f}   "
          f"τ_A = {tau['A']:.4f}  ({args.percentile}th pct)")
    print(f"  clean B: {clean['B'].mean():.4f} ± {clean['B'].std():.4f}   "
          f"τ_B = {tau['B']:.4f}   det-fail {clean['det_fail']}/{clean['n']}")

    # ── perturbation sweep ──────────────────────────────────────────────────
    report = {"percentile": args.percentile, "thresholds": tau,
              "n_images": len(base_images), "conditions": {}}

    hdr = (f"  {'perturbation':<16} {'A mean':>8} {'A FAR':>7} "
           f"{'B mean':>8} {'B ΔvsClean':>10} {'B FAR':>7} {'det-fail':>9}")
    print(f"\n{'='*72}\n  BENIGN FALSE-ALARM RATES  (flag = score < τ)\n{'='*72}\n{hdr}\n{'-'*72}")

    for name, fn in tqdm(list(PERTURBATIONS.items()), desc="perturbations", unit="cond"):
        perturbed = [(fn(img), meta) for img, meta in base_images]
        s = score_set(perturbed, extractor, proj, name)
        save_raw(f"cond_{name}", s)
        far_a = float(np.mean(s["A"] < tau["A"])) if len(s["A"]) else float("nan")
        far_b = float(np.mean(s["B"] < tau["B"])) if len(s["B"]) else float("nan")
        d_b   = float(s["B"].mean() - clean["B"].mean()) if len(s["B"]) else float("nan")
        report["conditions"][name] = {
            "A_mean": float(s["A"].mean()), "A_std": float(s["A"].std()), "A_far": far_a,
            "B_mean": float(s["B"].mean()) if len(s["B"]) else None,
            "B_drop_vs_clean": d_b, "B_far": far_b,
            "det_fail": s["det_fail"], "n": s["n"],
        }
        print(f"  {name:<16} {s['A'].mean():>8.4f} {far_a:>7.2%} "
              f"{(s['B'].mean() if len(s['B']) else float('nan')):>8.4f} {d_b:>+10.4f} "
              f"{far_b:>7.2%} {s['det_fail']:>6}/{s['n']}")

    # Base (clean + perturbation-sweep) result, independent of any attack --
    # always saved on its own so a no-attack-dir run is still useful, and so
    # each per-attack file below doesn't need to duplicate it to be self-
    # contained (it's inlined into each anyway, but this is the canonical copy).
    base_out = ANALYSIS_DIR / "protocol_b_benign_base.json"
    with open(base_out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved base (clean + perturbations) → {base_out}")

    worst = max(report["conditions"].items(),
                key=lambda kv: (kv[1]["B_far"] if kv[1]["B_far"] == kv[1]["B_far"] else -1))
    print(f"Worst Protocol-B condition: {worst[0]} (FAR {worst[1]['B_far']:.2%}) — "
          f"see docs/research/direction2_protocol_b_benign.md for decision criteria.")

    # ── attacked context: one pass per --attack-dir, calibration reused ───────
    for attack_dir in args.attack_dir:
        atk_dir = Path(attack_dir)
        tag = atk_dir.name.removeprefix("deepfakes_") or atk_dir.name
        atk_images = [(Image.open(atk_dir / m["filename"]).convert("RGB"), m)
                      for m in wm_meta if (atk_dir / m["filename"]).exists()]
        print(f"\nScoring ATTACKED images from {atk_dir} ({len(atk_images)}) ...")
        s = score_set(atk_images, extractor, proj, tag)
        save_raw(f"attacked_{tag}", s)
        miss_a = float(np.mean(s["A"] >= tau["A"])) if len(s["A"]) else float("nan")
        miss_b = float(np.mean(s["B"] >= tau["B"])) if len(s["B"]) else float("nan")
        attacked_report = dict(report)   # shallow copy: shares clean/conditions/thresholds
        attacked_report["attacked"] = {
            "dir": str(atk_dir),
            "A_mean": float(s["A"].mean()), "A_miss_rate": miss_a,
            "B_mean": float(s["B"].mean()) if len(s["B"]) else None, "B_miss_rate": miss_b,
            "det_fail": s["det_fail"], "n": s["n"],
        }
        print(f"  attacked A: mean {s['A'].mean():.4f}  miss rate {miss_a:.2%}")
        if len(s["B"]):
            print(f"  attacked B: mean {s['B'].mean():.4f}  miss rate {miss_b:.2%}")

        out = ANALYSIS_DIR / f"protocol_b_benign_{tag}.json"
        with open(out, "w") as f:
            json.dump(attacked_report, f, indent=2)
        print(f"  Saved → {out}")


if __name__ == "__main__":
    main()
