"""
experiments/detector_robustness.py
===================================
Direct robustness measurement of the landmark DETECTORS themselves,
decoupled from the coordinate-frame issue: every transform here is
frame-preserving, so any displacement between clean-image landmarks and
degraded-image landmarks is pure detector noise. This isolates fragility
source #2 of landmark-referenced watermarks (LampMark, LIDMark): the
verifier inherits every failure mode of the off-the-shelf detector it
compares against, measured against LIDMark's 3.24 px tamper threshold
@ 256x256.

Two detectors:
    insightface : buffalo_l 106-pt (same scheme as LampMark's Face++ 106)
    fan         : FAN 68-pt via the `face_alignment` package — the ACTUAL
                  detector LIDMark builds its template from (skipped with a
                  warning if the package is not installed)

Two protocols:
    A. degradation jitter : platform-realistic, frame-preserving
       degradations on the 256x256 crop; AED(clean landmarks, degraded
       landmarks) in the same frame.
    B. face-size sweep    : the 256 crop is downscaled so the face
       effectively occupies s px (s in 192..32), then upscaled back to
       256 and re-detected. Real faces are small — WIDER FACE ground truth
       (see face_size_stats_wider.py) puts the median face at ~20 px and
       the median LARGEST face per image at ~108 px, below the 128/256 px
       crops both methods are trained on. This protocol measures what the
       verifier statistic does down there.

Run:
    python experiments/detector_robustness.py --dataset lfw --max-images 200
    python experiments/detector_robustness.py --dataset celeba --max-images 1000
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from experiments.landmark_verifier_geometric import (   # noqa: E402
    DATASET_DIRS, LIDMARK_AED_THRESHOLD_PX, aed_px, collect_paths)

ANALYSIS_DIR = Path("./results/analysis")


# ---------------------------------------------------------------------------
# Frame-preserving degradations (Protocol A)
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


def _gnoise(img: Image.Image, sigma: float) -> Image.Image:
    rng = np.random.default_rng(0)
    arr = np.asarray(img, dtype=np.float32) + rng.normal(0.0, sigma, np.asarray(img).shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


DEGRADATIONS = {
    "jpeg_q90":    lambda im: _jpeg(im, 90),
    "jpeg_q70":    lambda im: _jpeg(im, 70),
    "jpeg_q50":    lambda im: _jpeg(im, 50),
    "jpeg_q30":    lambda im: _jpeg(im, 30),
    "blur_r1":     lambda im: im.filter(ImageFilter.GaussianBlur(radius=1)),
    "blur_r2":     lambda im: im.filter(ImageFilter.GaussianBlur(radius=2)),
    "blur_r5":     lambda im: im.filter(ImageFilter.GaussianBlur(radius=5)),
    "gnoise_5":    lambda im: _gnoise(im, 5.0),
    "gnoise_10":   lambda im: _gnoise(im, 10.0),
    "resize_075":  lambda im: _resize_roundtrip(im, 0.75),
    "resize_050":  lambda im: _resize_roundtrip(im, 0.50),
    "bright_07":   lambda im: ImageEnhance.Brightness(im).enhance(0.7),
    "bright_13":   lambda im: ImageEnhance.Brightness(im).enhance(1.3),
}

# Protocol B: effective face sizes, px. 256 = native crop; WIDER FACE median
# largest-face-per-image is ~108 px, all-faces median ~20 px.
# face_192px / face_128px are IDENTICAL transforms to resize_075 / resize_050
# (256 -> s -> 256 round trip), so they are aliased from Protocol A results
# instead of being recomputed.
FACE_SIZES = [96, 64, 48, 32]
FACE_SIZE_ALIASES = {"face_192px": "resize_075", "face_128px": "resize_050"}


# ---------------------------------------------------------------------------
# Detector backends: each returns (K, 2) px landmarks of the largest face
# in a 256x256 image, or None on detection failure.
# ---------------------------------------------------------------------------

class InsightFaceBackend:
    name = "insightface_106pt"

    def __init__(self) -> None:
        # detection + 106-pt landmark heads only: the full FaceAnalysis.get()
        # also runs the 512-D recognition net per face, which this experiment
        # never reads (~2x faster, landmarks identical). Device follows
        # INSIGHTFACE_DEVICE like feature_extractors.get_face_analysis.
        import os
        from insightface.app import FaceAnalysis
        device = os.environ.get("INSIGHTFACE_DEVICE", "cpu").lower()
        if device == "cuda":
            import torch  # noqa: F401  (preloads pip-bundled CUDA libs for ORT)
            providers, ctx_id = ["CUDAExecutionProvider",
                                 "CPUExecutionProvider"], 0
        else:
            providers, ctx_id = ["CPUExecutionProvider"], -1
        self.app = FaceAnalysis(name="buffalo_l", providers=providers,
                                allowed_modules=["detection", "landmark_2d_106"])
        self.app.prepare(ctx_id=ctx_id, det_size=(160, 160))
        if device == "cuda":
            got = self.app.det_model.session.get_providers()
            if "CUDAExecutionProvider" not in got:
                raise RuntimeError(
                    f"INSIGHTFACE_DEVICE=cuda but detection session runs on "
                    f"{got} — onnxruntime silently fell back to CPU.")

    def landmarks(self, img: Image.Image) -> np.ndarray | None:
        import cv2
        bgr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        faces = self.app.get(bgr)
        if not faces:
            return None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0])
                   * (f.bbox[3] - f.bbox[1]))
        lmk = getattr(face, "landmark_2d_106", None)
        return None if lmk is None else np.asarray(lmk, dtype=np.float32)


class FANBackend:
    """face_alignment FAN 68-pt — the detector LIDMark's template comes from."""
    name = "fan_68pt"

    def __init__(self) -> None:
        import os
        # face_alignment 1.5 torch.compile()s its nets; without a working
        # triton (Windows) that raises at inference time, so force eager
        os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
        import torch
        import face_alignment
        lt = getattr(face_alignment.LandmarksType, "TWO_D", None) \
            or face_alignment.LandmarksType._2D
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.fa = face_alignment.FaceAlignment(lt, device=device, flip_input=False)

    def landmarks(self, img: Image.Image) -> np.ndarray | None:
        preds = self.fa.get_landmarks_from_image(np.array(img.convert("RGB")))
        if not preds:
            return None
        # largest face by landmark bounding-box area
        best = max(preds, key=lambda p: float(np.ptp(p[:, 0]) * np.ptp(p[:, 1])))
        return np.asarray(best[:, :2], dtype=np.float32)


def make_backends() -> list:
    backends = [InsightFaceBackend()]
    try:
        backends.append(FANBackend())
    except ImportError:
        print("[detrob] face_alignment not installed — FAN-68 (LIDMark's "
              "detector) skipped. pip install face-alignment")
    return backends


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    ap.add_argument("--dataset", choices=[*DATASET_DIRS, "dir"], default="lfw")
    ap.add_argument("--image-dir", type=Path, default=None)
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--max-images", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", type=str, default=None)
    ap.add_argument("--only", type=str, default=None,
                    help="comma-separated condition names to run (shard across "
                         "parallel shells; merge the per-shard JSONs by key). "
                         "Degradation names or face_<s>px.")
    args = ap.parse_args()

    if args.dataset == "dir":
        if args.image_dir is None:
            sys.exit("[!] --dataset dir requires --image-dir.")
        image_dir = args.image_dir
    else:
        image_dir = DATASET_DIRS[args.dataset]
    if not image_dir.is_dir():
        sys.exit(f"[!] {image_dir} not found — run: python download_datasets.py "
                 f"{args.dataset}")

    S = args.img_size
    backends = make_backends()
    paths = collect_paths(image_dir, int(args.max_images * 1.25) + 4, args.seed)

    # clean 256x256 gallery + per-backend clean templates
    print(f"[detrob] building clean templates over <= {args.max_images} images "
          f"from {image_dir} ...")
    gallery: list[tuple[Image.Image, dict]] = []
    pbar = tqdm(paths, desc="[detrob] building templates", unit="img")
    for p in pbar:
        if len(gallery) >= args.max_images:
            break
        img = Image.open(p).convert("RGB").resize((S, S), Image.LANCZOS)
        templates = {}
        for b in backends:
            lmk = b.landmarks(img)
            if lmk is None:
                break
            templates[b.name] = lmk
        if len(templates) == len(backends):   # keep only faces every backend sees
            gallery.append((img, templates))
        pbar.set_postfix(kept=len(gallery))
    if len(gallery) < 5:
        sys.exit(f"[!] Only {len(gallery)} usable faces — need more images.")
    print(f"[detrob] {len(gallery)} faces with templates from "
          f"{[b.name for b in backends]}")

    results: dict = {b.name: {"degradations": {}, "face_size_sweep": {}}
                     for b in backends}

    def run_condition(cname: str, tfn, bucket: str) -> None:
        t0 = time.time()
        per_backend = {b.name: {"aeds": [], "fail": 0} for b in backends}
        for img, templates in tqdm(gallery, desc=f"    {cname}", unit="img", leave=False):
            deg = tfn(img)
            for b in backends:
                redet = b.landmarks(deg)
                if redet is None or len(redet) != len(templates[b.name]):
                    per_backend[b.name]["fail"] += 1
                    continue
                per_backend[b.name]["aeds"].append(
                    aed_px(templates[b.name], redet))
        line = f"    {cname:<12}"
        for b in backends:
            aeds = np.array(per_backend[b.name]["aeds"] or [np.nan])
            entry = {
                "n_ok": int(np.sum(~np.isnan(aeds))) if per_backend[b.name]["aeds"] else 0,
                "det_fail_rate": per_backend[b.name]["fail"] / len(gallery),
                "aed_px_mean": float(np.nanmean(aeds)),
                "aed_px_p50": float(np.nanpercentile(aeds, 50)),
                "aed_px_p95": float(np.nanpercentile(aeds, 95)),
                "flag_rate": float(np.nanmean(aeds > LIDMARK_AED_THRESHOLD_PX)),
            }
            results[b.name][bucket][cname] = entry
            line += (f"  | {b.name.split('_')[0]}: AED {entry['aed_px_mean']:5.2f} px"
                     f" flag {entry['flag_rate']:6.1%}"
                     f" fail {entry['det_fail_rate']:5.1%}")
        print(line + f"  ({time.time() - t0:.0f}s)")

    conditions: dict = {dn: (dfn, "degradations")
                        for dn, dfn in DEGRADATIONS.items()}
    for s in FACE_SIZES:
        conditions[f"face_{s}px"] = (
            lambda im, s=s: im.resize((s, s), Image.LANCZOS)
                              .resize((S, S), Image.LANCZOS),
            "face_size_sweep")
    if args.only:
        wanted = {t.strip() for t in args.only.split(",")}
        unknown = wanted - set(conditions)
        if unknown:
            sys.exit(f"[!] Unknown conditions {sorted(unknown)}; "
                     f"choose from {list(conditions)}")
        conditions = {k: v for k, v in conditions.items() if k in wanted}

    print(f"[detrob] {len(conditions)} conditions (frame always preserved; "
          f"any AED is pure detector noise; threshold "
          f"{LIDMARK_AED_THRESHOLD_PX} px):")
    for cname, (cfn, bucket) in tqdm(list(conditions.items()), desc="[detrob] conditions", unit="cond"):
        run_condition(cname, cfn, bucket)

    # face_192px / face_128px are the same transform as resize_075/resize_050
    for alias, src in FACE_SIZE_ALIASES.items():
        for b in backends:
            if src in results[b.name]["degradations"]:
                entry = dict(results[b.name]["degradations"][src])
                entry["alias_of"] = src
                results[b.name]["face_size_sweep"][alias] = entry

    for b in backends:
        deg = results[b.name]["degradations"]
        if deg:
            worst = max(deg, key=lambda k: deg[k]["flag_rate"])
            print(f"[detrob] {b.name}: worst degradation {worst} — "
                  f"{deg[worst]['flag_rate']:.1%} of authentic images past the "
                  f"tamper threshold from detector noise alone")

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "config": {"dataset": args.dataset, "image_dir": str(image_dir),
                   "img_size": S, "n_images": len(gallery), "seed": args.seed,
                   "only": args.only,
                   "backends": [b.name for b in backends],
                   "lidmark_aed_threshold_px": LIDMARK_AED_THRESHOLD_PX},
        "results": results,
    }
    out_path = ANALYSIS_DIR / f"detector_robustness_{args.tag or args.dataset}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[detrob] Written {out_path}")


if __name__ == "__main__":
    main()
