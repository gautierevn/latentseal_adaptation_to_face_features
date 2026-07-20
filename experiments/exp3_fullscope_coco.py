"""
experiments/exp3_fullscope_coco.py
===================================
Experiment 3 — CelebA/LFW-style aligned crops are an unrealistic operating
point: real assets are full-scope photographs where the face crop must be
*derived* by a face detector, and that derivation is itself unstable.

Pass 1 (filter): scan COCO val2017 with InsightFace, keep images containing
EXACTLY ONE face (>= --min-face px wide, brightness >= --min-brightness),
and symlink them into --singles-out for the exp 4 watermarking run.

Pass 2 (instability): for every kept image, apply realistic degradations
(JPEG re-encodes, down-up resize) and re-run the detector. Measured per
degradation:
  - detector failure / face-count-change rate (verification impossible)
  - bbox center shift, in px and as a fraction of face width
  - THE key statistic: AED @ --img-size between (a) landmarks in the crop
    frame derived from the CLEAN detection — the frame a landmark watermark
    would have been embedded in — and (b) landmarks in the crop frame derived
    from the DEGRADED detection — the frame a verifier would actually
    reconstruct. Compared against LIDMark's 3.24 px threshold: if crop
    re-derivation alone exceeds it, landmark-referenced verification cannot
    even reach its assumed operating point in the wild, with zero
    manipulation and zero geometric editing.

Also reports the face-area fraction distribution (faces are a small part of
real photos — a face-crop watermark protects almost none of the asset).

Run:
    python experiments/exp3_fullscope_coco.py --coco /path/to/val2017
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings("ignore", category=FutureWarning)   # insightface/skimage noise

sys.path.insert(0, str(Path(__file__).parent.parent))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ANALYSIS_DIR = Path("./results/analysis")
LIDMARK_AED_THRESHOLD_PX = 3.24
CROP_MARGIN = 1.5          # square face crop side = margin * max(bbox w, h)


# ---------------------------------------------------------------------------
# Degradations (platform-realistic, all frame-preserving on purpose: any
# instability measured below is pure detector drift, not coordinate math)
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


DEGRADATIONS = {
    "jpeg_q90": lambda im: _jpeg(im, 90),
    "jpeg_q70": lambda im: _jpeg(im, 70),
    "jpeg_q50": lambda im: _jpeg(im, 50),
    "jpeg_q30": lambda im: _jpeg(im, 30),
    "resize_075": lambda im: _resize_roundtrip(im, 0.75),
    "resize_050": lambda im: _resize_roundtrip(im, 0.50),
}


# ---------------------------------------------------------------------------
# Detection on full-scope images
# ---------------------------------------------------------------------------

class FullSceneDetector:
    def __init__(self) -> None:
        from feature_extractors import get_face_analysis
        # 640x640 det size: full scenes, unlike the (160,160) used on crops
        self.app = get_face_analysis(det_size=(640, 640))

    def detect(self, pil_img: Image.Image) -> list:
        import cv2
        bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
        return self.app.get(bgr)


def face_crop_frame(bbox: np.ndarray, img_size: tuple[int, int]) -> tuple[float, float, float]:
    """(x0, y0, side) of the square crop a pipeline would derive from bbox."""
    x1, y1, x2, y2 = bbox
    side = CROP_MARGIN * max(x2 - x1, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = img_size
    x0 = min(max(cx - side / 2, 0), max(w - side, 0))
    y0 = min(max(cy - side / 2, 0), max(h - side, 0))
    return x0, y0, side


def lmk_in_crop(lmk: np.ndarray, frame: tuple[float, float, float], S: int) -> np.ndarray:
    x0, y0, side = frame
    return (lmk - np.array([x0, y0])) * (S / side)


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    ap.add_argument("--coco", type=Path, required=True, help="COCO val2017 image dir")
    ap.add_argument("--max-images", type=int, default=200,
                    help="Single-face images to keep (scan stops when reached)")
    ap.add_argument("--min-face", type=int, default=40, help="Min bbox width, px")
    ap.add_argument("--min-brightness", type=float, default=0.2,
                    help="Skip very dark images (mean L / 255)")
    ap.add_argument("--img-size", type=int, default=256,
                    help="Crop frame the AED is measured in (3.24 px threshold frame)")
    ap.add_argument("--singles-out", type=Path, default=Path("./data/coco_singles"),
                    help="Kept single-face images land here for the exp 4 run")
    args = ap.parse_args()

    if not args.coco.is_dir():
        sys.exit(f"[exp3] {args.coco} not found.")
    det = FullSceneDetector()
    S = args.img_size

    # ---- Pass 1: single-face filter ---------------------------------------
    print(f"[exp3] Pass 1: scanning {args.coco} for single-face images "
          f"(target {args.max_images})...")
    if args.singles_out.is_dir():        # never mix singles from different runs/sources
        shutil.rmtree(args.singles_out)
    args.singles_out.mkdir(parents=True, exist_ok=True)
    kept: list[dict] = []
    scanned = 0
    t0 = time.time()
    pbar = tqdm(sorted(args.coco.iterdir()), desc="[exp3] pass 1 scan", unit="img")
    for p in pbar:
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        if len(kept) >= args.max_images:
            break
        scanned += 1
        img = Image.open(p).convert("RGB")
        if np.array(img.convert("L")).mean() / 255.0 < args.min_brightness:
            continue
        faces = det.detect(img)
        big = [f for f in faces if (f.bbox[2] - f.bbox[0]) >= args.min_face]
        if len(faces) != 1 or len(big) != 1:      # exactly one face, big enough
            continue
        f = big[0]
        lmk = getattr(f, "landmark_2d_106", None)
        if lmk is None:
            continue
        dst = args.singles_out / p.name
        if not dst.exists():
            try:
                os.symlink(p.resolve(), dst)
            except OSError:
                try:                     # no symlink privilege on Windows
                    shutil.copy2(p, dst)
                except OSError as e:     # transient lock (AV scan, indexer)
                    pbar.write(f"    [warn] could not materialize {p.name}: {e} "
                               f"— skipping")
                    continue
        kept.append({"path": p, "img": img, "bbox": np.asarray(f.bbox, dtype=np.float64),
                     "lmk": np.asarray(lmk, dtype=np.float64)})
        pbar.set_postfix(kept=len(kept), scanned=scanned)
    print(f"[exp3] Pass 1 done: kept {len(kept)} single-face images "
          f"out of {scanned} scanned -> {args.singles_out}")
    if len(kept) < 10:
        sys.exit("[exp3] Too few single-face images — lower --min-face or raise --max-images.")

    # face-area fraction: how much of a real photo a face-crop watermark covers
    fracs = [float((k["bbox"][2] - k["bbox"][0]) * (k["bbox"][3] - k["bbox"][1])
                   / (k["img"].width * k["img"].height)) for k in kept]
    print(f"[exp3] Face-area fraction of full image: median {np.median(fracs):.1%}, "
          f"p90 {np.percentile(fracs, 90):.1%} "
          f"(aligned CelebA crops are ~100% by construction)")

    # ---- Pass 2: detector instability under degradation --------------------
    print(f"[exp3] Pass 2: re-detecting under {len(DEGRADATIONS)} degradations...")
    results: dict = {}
    for dname, dfn in tqdm(list(DEGRADATIONS.items()), desc="[exp3] pass 2 degradations", unit="deg"):
        t0 = time.time()
        fail, center_shift_px, center_shift_rel, crop_aed = 0, [], [], []
        for k in tqdm(kept, desc=f"    {dname}", unit="img", leave=False):
            deg = dfn(k["img"])
            faces = det.detect(deg)
            big = [f for f in faces if (f.bbox[2] - f.bbox[0]) >= args.min_face]
            if len(big) != 1:
                fail += 1                    # lost the face, or hallucinated extras
                continue
            f = big[0]
            lmk1 = getattr(f, "landmark_2d_106", None)
            if lmk1 is None:
                fail += 1
                continue
            b0, b1 = k["bbox"], np.asarray(f.bbox, dtype=np.float64)
            c0 = np.array([(b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2])
            c1 = np.array([(b1[0] + b1[2]) / 2, (b1[1] + b1[3]) / 2])
            shift = float(np.linalg.norm(c1 - c0))
            center_shift_px.append(shift)
            center_shift_rel.append(shift / float(b0[2] - b0[0]))
            # embed frame (clean detection) vs verify frame (degraded detection)
            f0 = face_crop_frame(b0, k["img"].size)
            f1 = face_crop_frame(b1, k["img"].size)
            t_pts = lmk_in_crop(k["lmk"], f0, S)
            o_pts = lmk_in_crop(np.asarray(lmk1, dtype=np.float64), f1, S)
            crop_aed.append(float(np.mean(np.linalg.norm(t_pts - o_pts, axis=1))))
        aed_a = np.array(crop_aed) if crop_aed else np.array([np.nan])
        results[dname] = {
            "n_ok": len(crop_aed),
            "fail_rate": fail / len(kept),
            "bbox_center_shift_px_mean": float(np.mean(center_shift_px)) if center_shift_px else None,
            "bbox_center_shift_relface_mean": float(np.mean(center_shift_rel)) if center_shift_rel else None,
            "crop_frame_aed_px_mean": float(np.nanmean(aed_a)),
            "crop_frame_aed_px_p50": float(np.nanpercentile(aed_a, 50)),
            "crop_frame_aed_px_p95": float(np.nanpercentile(aed_a, 95)),
            "crop_frame_exceed_324_rate": float(np.nanmean(aed_a > LIDMARK_AED_THRESHOLD_PX)),
            # raw values, for offline correlation with face size (small faces
            # in full scenes amplify detector jitter through the crop scaling)
            "raw_crop_aed_px": [round(a, 2) for a in crop_aed],
        }
        r = results[dname]
        print(f"    {dname:<11} det-fail {r['fail_rate']:5.1%}  "
              f"bbox-shift {r['bbox_center_shift_px_mean'] or float('nan'):5.1f} px  "
              f"crop AED {r['crop_frame_aed_px_mean']:6.2f} px  "
              f">3.24px {r['crop_frame_exceed_324_rate']:5.1%}  "
              f"({time.time() - t0:.0f}s)")

    exceed = float(np.mean([r["crop_frame_exceed_324_rate"] for r in results.values()]))
    print(f"\n[exp3] Across degradations, crop re-derivation ALONE pushes "
          f"{exceed:.1%} of authentic, unedited images past the landmark "
          f"verifier's tamper threshold — before any manipulation or geometric "
          f"editing is even considered.")

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "config": {"coco": str(args.coco), "n_kept": len(kept), "scanned": scanned,
                   "min_face_px": args.min_face, "img_size": S,
                   "crop_margin": CROP_MARGIN,
                   "lidmark_aed_threshold_px": LIDMARK_AED_THRESHOLD_PX},
        "face_area_fraction": {"median": float(np.median(fracs)),
                               "p90": float(np.percentile(fracs, 90)),
                               "values": [round(f, 4) for f in fracs]},
        "face_width_px": [round(float(k["bbox"][2] - k["bbox"][0]), 1) for k in kept],
        "degradations": results,
        "singles_dir": str(args.singles_out),
    }
    out_path = ANALYSIS_DIR / "exp3_fullscope_coco.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[exp3] Written {out_path}")


if __name__ == "__main__":
    main()
