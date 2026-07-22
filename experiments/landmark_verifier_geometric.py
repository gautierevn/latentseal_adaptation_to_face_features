"""
experiments/landmark_verifier_geometric.py
===========================================
Direction 3 (see docs/research/direction3_landmark_geometric_failure.md):
how do LampMark/LIDMark-style landmark-referenced verifiers behave under
realistic geometric operations that neither method ever tests?

The failure under test lives on the VERIFIER/REFERENCE side, so no trained
weights from either method are needed. Both are granted a best-case decoder
(perfect payload recovery under every transform); the measured statistic is
purely the displacement between the frozen embedded landmark template and the
landmarks re-detected after a transform:

    LIDMark : AED in px (template vs re-detected, verifier frame),
              flag rate vs the paper's 3.24 px threshold @ 256x256.
    LampMark: frame-normalized landmarks -> gallery-fitted PCA -> sign bits;
              bit-flip fraction per transform (their detection signal IS
              manipulation-induced bit flips, so benign flips at swap-level
              rates destroy AUC wherever the threshold sits).

Landmarks come from InsightFace buffalo_l `landmark_2d_106` (same 106-point
scheme as LampMark's Face++ source; already a repo dependency).

Prereqs: none beyond a directory of face images — the statistic does not
depend on watermark presence at all. Datasets are fetched by
`python download_datasets.py {lfw,celeba,all}` (see repo root).

Run:
    python experiments/landmark_verifier_geometric.py                    # results/watermarked_images
    python experiments/landmark_verifier_geometric.py --dataset lfw --max-images 500
    python experiments/landmark_verifier_geometric.py --dataset celeba --max-images 1000
    python experiments/landmark_verifier_geometric.py --dataset dir --image-dir data/faces
    python experiments/landmark_verifier_geometric.py --attack-dir results/deepfakes_proxy
    python experiments/landmark_verifier_geometric.py --dataset celeba --only crop_ig_4to5,rotate_2deg
    # multiple attack dirs share ONE transform sweep instead of repeating it per dir
    # (tag auto-derived per dir: deepfakes_simswap -> simswap):
    python experiments/landmark_verifier_geometric.py --max-images 2000 --attack-dir \
        server_bundle/results/deepfakes_simswap server_bundle/results/deepfakes_infoswap \
        server_bundle/results/deepfakes_stargan server_bundle/results/deepfakes_uniface
    # reuse an already-computed sweep (from ANY prior run with matching
    # --dataset/--seed/--img-size/--max-images) instead of recomputing it:
    python experiments/landmark_verifier_geometric.py --max-images 2000 \
        --reuse-transforms-from results/analysis/landmark_verifier_geometric_inswapper.json \
        --attack-dir server_bundle/results/deepfakes_simswap server_bundle/results/deepfakes_infoswap \
        server_bundle/results/deepfakes_stargan server_bundle/results/deepfakes_uniface

Scaling notes: landmark detection is CPU (~0.1 s/face); total detections =
n_images x (1 + n_transforms), so 1000 images x 27 transforms ~= 45-90 min.
Images are held in RAM (~200 KB each at 256x256); a few thousand is fine.
Use --only to shard transforms across parallel shells (results JSONs are
per-run; merge by transform name).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)   # insightface/skimage noise

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))   # repo root

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

RESULTS_DIR  = Path("./results")
WM_DIR       = RESULTS_DIR / "watermarked_images"
ANALYSIS_DIR = RESULTS_DIR / "analysis"

# --dataset shorthands -> directories produced by download_datasets.py.
# DATA_DIR env var relocates the base (e.g. BIG_storage on the server),
# matching download_datasets.py --data-dir / $DATA_DIR.
import os as _os
_DATA_DIR = Path(_os.environ.get("DATA_DIR", "./data"))
DATASET_DIRS = {
    "wm":     WM_DIR,
    "lfw":    _DATA_DIR / "lfw_home" / "lfw_funneled",
    "celeba": _DATA_DIR / "celeba" / "img_align_celeba",
}

LIDMARK_AED_THRESHOLD_PX = 3.24   # paper threshold @ 256x256 (resolution-specific)


# ---------------------------------------------------------------------------
# Transform suite. Each takes an SxS PIL image and returns a PIL image of any
# size; the verifier step resizes back to SxS, mimicking both pipelines'
# fixed-size input. Controls are frame-preserving (what the papers test);
# geometric ops change the coordinate frame (what deployment does).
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


def _crop_sliver_right(img: Image.Image, frac: float) -> Image.Image:
    w, h = img.size
    return img.crop((0, 0, int(w * (1 - frac)), h))


def _center_crop(img: Image.Image, keep: float) -> Image.Image:
    w, h = img.size
    cw, ch = int(w * keep), int(h * keep)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return img.crop((x0, y0, x0 + cw, y0 + ch))


def _aspect_crop(img: Image.Image, aspect_w: int, aspect_h: int) -> Image.Image:
    """Center-crop to aspect_w:aspect_h (platform aspect-ratio conversion)."""
    w, h = img.size
    target = aspect_w / aspect_h
    if w / h > target:                       # too wide -> crop width
        cw, ch = int(h * target), h
    else:                                    # too tall -> crop height
        cw, ch = w, int(w / target)
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    return img.crop((x0, y0, x0 + cw, y0 + ch))


def _rotate(img: Image.Image, deg: float) -> Image.Image:
    return img.rotate(deg, resample=Image.BICUBIC, expand=False, fillcolor=(0, 0, 0))


def _pad_top(img: Image.Image, px: int) -> Image.Image:
    """Screenshot UI chrome / story border above the photo."""
    return ImageOps.expand(img, border=(0, px, 0, 0), fill=(245, 245, 245))


def _gnoise(img: Image.Image, sigma: float) -> Image.Image:
    """Additive Gaussian noise on 0-255 values; fixed seed -> deterministic."""
    rng = np.random.default_rng(0)
    arr = np.asarray(img, dtype=np.float32) + rng.normal(0.0, sigma, np.asarray(img).shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _hue_shift(img: Image.Image, factor: float) -> Image.Image:
    """Hue rotation by `factor` turns (torchvision convention, [-0.5, 0.5])."""
    shift = round(factor * 255) % 256
    hsv = np.array(img.convert("HSV"), dtype=np.uint8)
    hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + shift) % 256).astype(np.uint8)
    return Image.fromarray(hsv, "HSV").convert("RGB")


# fixed inward corner displacements (fractions of the torchvision
# RandomPerspective half-range d*w/2, d*h/2) - one deterministic pattern
# instead of per-call randomness: TL, TR, BR, BL
_PERSP_PATTERN = ((0.9, 0.7), (0.6, 0.9), (0.8, 0.5), (0.5, 0.8))


def _perspective(img: Image.Image, d: float) -> Image.Image:
    """Perspective warp at distortion scale d (torchvision-comparable)."""
    w, h = img.size
    src = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]        # input corners
    (a, b), (c, e), (f, g), (i, j) = _PERSP_PATTERN
    dst = [(a * d * w / 2,      b * d * h / 2),
           (w - c * d * w / 2,  e * d * h / 2),
           (w - f * d * w / 2,  h - g * d * h / 2),
           (i * d * w / 2,      h - j * d * h / 2)]        # where corners land
    # PIL PERSPECTIVE maps each OUTPUT pixel to an input position via the
    # 8 coefficients; solve the exact 8x8 system output-quad -> input-quad.
    A, rhs = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); rhs.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); rhs.append(v)
    coeffs = np.linalg.solve(np.array(A, dtype=np.float64),
                             np.array(rhs, dtype=np.float64))
    return img.transform((w, h), Image.PERSPECTIVE, coeffs.tolist(),
                         Image.BICUBIC, fillcolor=(0, 0, 0))


# name -> (fn, is_geometric)
# The suite mirrors the LatentSeal paper's robustness table (PixMo-Cap, Table 2)
# where it applies, so "LatentSeal survives op X" and "the landmark verifier
# false-positives on op X" are measured on the same operations.
TRANSFORMS: dict = {
    # controls: frame-preserving, i.e. the papers' own robustness envelope
    # (LampMark's benign pool includes noise/blur/color/JPEG; LIDMark's is
    # blur/JPEG/resize only)
    "identity":       (lambda im: im,                          False),
    "jpeg_q50":       (lambda im: _jpeg(im, 50),               False),
    "jpeg_q40":       (lambda im: _jpeg(im, 40),               False),
    "blur_r2":        (lambda im: im.filter(ImageFilter.GaussianBlur(radius=2)), False),
    "gblur_5":        (lambda im: im.filter(ImageFilter.GaussianBlur(radius=5)), False),
    "gnoise_10":      (lambda im: _gnoise(im, 10.0),           False),
    "resize_050":     (lambda im: _resize_roundtrip(im, 0.50), False),
    "bright_05":      (lambda im: ImageEnhance.Brightness(im).enhance(0.5), False),
    "bright_15":      (lambda im: ImageEnhance.Brightness(im).enhance(1.5), False),
    "contrast_05":    (lambda im: ImageEnhance.Contrast(im).enhance(0.5),   False),
    "contrast_15":    (lambda im: ImageEnhance.Contrast(im).enhance(1.5),   False),
    "sat_05":         (lambda im: ImageEnhance.Color(im).enhance(0.5),      False),
    "sat_15":         (lambda im: ImageEnhance.Color(im).enhance(1.5),      False),
    "hue_01":         (lambda im: _hue_shift(im, 0.1),          False),
    "hue_m01":        (lambda im: _hue_shift(im, -0.1),         False),
    # geometric: realistic frame-changing ops absent from both distortion pools
    "crop_sliver_5":  (lambda im: _crop_sliver_right(im, 0.05), True),
    "crop_center_90": (lambda im: _center_crop(im, 0.90),       True),
    "crop_ig_4to5":   (lambda im: _aspect_crop(im, 4, 5),       True),
    "crop_16to9":     (lambda im: _aspect_crop(im, 16, 9),      True),
    "rotate_2deg":    (lambda im: _rotate(im, 2.0),             True),
    "rotate_4deg":    (lambda im: _rotate(im, 4.0),             True),
    "rotate_5deg":    (lambda im: _rotate(im, 5.0),             True),
    "rotate_10deg":   (lambda im: _rotate(im, 10.0),            True),
    # exact 90-deg transpose (EXIF-orientation loss), no resampling
    "rotate_90deg":   (lambda im: im.transpose(Image.ROTATE_90), True),
    # hflip: mirrored coordinates AND semantic left/right landmark swap;
    # neither method's pool contains flips, and a pointwise template
    # comparison (what both verifiers do) has no unflip handling
    "hflip":          (lambda im: ImageOps.mirror(im),          True),
    "persp_03":       (lambda im: _perspective(im, 0.3),        True),
    "persp_05":       (lambda im: _perspective(im, 0.5),        True),
    "pad_ui_24px":    (lambda im: _pad_top(im, 24),             True),
}


# ---------------------------------------------------------------------------
# Landmark extraction (InsightFace buffalo_l, 106-pt head; device follows
# INSIGHTFACE_DEVICE — see feature_extractors.get_face_analysis)
# ---------------------------------------------------------------------------

class LandmarkExtractor:
    def __init__(self, det_size=(160, 160)) -> None:
        from feature_extractors import get_face_analysis
        self.app = get_face_analysis(det_size)

    def landmarks(self, pil_img: Image.Image) -> np.ndarray | None:
        """(106, 2) float32 pixel coordinates of the largest face, or None."""
        import cv2
        bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
        faces = self.app.get(bgr)
        if not faces:
            return None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        lmk = getattr(face, "landmark_2d_106", None)
        if lmk is None:
            return None
        return np.asarray(lmk, dtype=np.float32)


# ---------------------------------------------------------------------------
# Verifier statistics
# ---------------------------------------------------------------------------

def aed_px(template: np.ndarray, redetected: np.ndarray) -> float:
    """LIDMark statistic: mean L2 distance in px, both sets in the verifier frame."""
    return float(np.mean(np.linalg.norm(template - redetected, axis=1)))


class LampMarkBits:
    """Gallery-fitted PCA + sign binarization over frame-normalized landmarks,
    mirroring LampMark's training-free construction (their PCA basis and CA
    keystream are unreleased; flip *rates* are the quantity of interest —
    the CA encryption is a fixed bijection on bits, so it preserves them)."""

    def __init__(self, gallery_norm_lmks: np.ndarray, n_bits: int) -> None:
        from sklearn.decomposition import PCA
        flat = gallery_norm_lmks.reshape(len(gallery_norm_lmks), -1)   # (n, 212)
        self.n_bits = min(n_bits, flat.shape[1], len(flat))
        self.pca = PCA(n_components=self.n_bits).fit(flat)

    def bits(self, norm_lmk: np.ndarray) -> np.ndarray:
        coeff = self.pca.transform(norm_lmk.reshape(1, -1))[0]
        return (coeff >= 0)

    def flip_rate(self, ref: np.ndarray, test: np.ndarray) -> float:
        return float(np.mean(self.bits(ref) != self.bits(test)))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def collect_paths(image_dir: Path, max_images: int, seed: int) -> list[Path]:
    """Recursive, identity-diverse sampling.

    Files are grouped by parent directory (= identity for LFW's
    <Person>/*.jpg layout and celeba/by_id; a no-op for flat dirs) and
    interleaved round-robin, so truncating to max_images keeps at most one
    image per identity before any identity contributes a second. Group order
    is shuffled with `seed` for a reproducible unbiased sample.
    """
    import random
    from collections import defaultdict
    by_parent: dict = defaultdict(list)
    for p in sorted(image_dir.rglob("*")):
        if p.suffix.lower() in IMG_EXTS and p.is_file():
            by_parent[p.parent].append(p)
    groups = list(by_parent.values())
    random.Random(seed).shuffle(groups)
    paths: list[Path] = []
    rank = 0
    while len(paths) < max_images and any(rank < len(g) for g in groups):
        for g in groups:
            if rank < len(g):
                paths.append(g[rank])
                if len(paths) >= max_images:
                    break
        rank += 1
    return paths


def load_gallery(image_dir: Path, img_size: int, max_images: int, seed: int,
                 ext: LandmarkExtractor) -> list[tuple[str, Image.Image, np.ndarray]]:
    """Returns [(name, SxS clean image, (106,2) template px in S-frame)].

    Oversamples paths by 25% so faces the detector misses don't shrink the
    gallery below max_images when the directory is large enough.
    """
    paths = collect_paths(image_dir, int(max_images * 1.25) + 4, seed)
    out = []
    pbar = tqdm(paths, desc="[*] building gallery", unit="img")
    for p in pbar:
        if len(out) >= max_images:
            break
        img = Image.open(p).convert("RGB").resize((img_size, img_size), Image.LANCZOS)
        lmk = ext.landmarks(img)
        if lmk is None:
            continue
        out.append((p.name, img, lmk))
        pbar.set_postfix(templates=len(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    ap.add_argument("--dataset", choices=[*DATASET_DIRS, "dir"], default="wm",
                    help="wm=results/watermarked_images, lfw/celeba=dirs made by "
                         "download_datasets.py, dir=--image-dir (watermark "
                         "presence is irrelevant to the statistic)")
    ap.add_argument("--image-dir", type=Path, default=None,
                    help="Face gallery for --dataset dir")
    ap.add_argument("--attack-dir", type=Path, nargs="*", default=[],
                    help="Optional dir(s) of manipulated versions with matching "
                         "filenames -> same statistics for genuine swaps. The "
                         "transform sweep is attack-independent and runs once "
                         "regardless of how many dirs are given here. Tag is "
                         "auto-derived from each dir's name (deepfakes_X -> X) "
                         "unless exactly one dir is given together with --tag.")
    ap.add_argument("--img-size", type=int, default=256,
                    help="Verifier frame; the 3.24 px threshold is specific to 256")
    ap.add_argument("--n-bits", type=int, default=128,
                    help="LampMark payload size (128 @ 256x256 per paper)")
    ap.add_argument("--max-images", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0, help="Sampling seed")
    ap.add_argument("--tag", type=str, default=None,
                    help="Suffix for the output JSON (default: --dataset value)")
    ap.add_argument("--only", type=str, default=None,
                    help="Comma-separated transform names to run (shard across "
                         "shells at scale); controls always run for calibration")
    ap.add_argument("--reuse-transforms-from", type=Path, default=None,
                    help="Skip the expensive transform sweep entirely and reuse "
                         "config/transforms/raw_aed_px from a previous run's "
                         "output JSON (e.g. any earlier landmark_verifier_geometric_"
                         "*.json computed with the same --dataset/--seed/"
                         "--max-images/--img-size — the sweep is attack-independent, "
                         "so any prior run's transforms section is valid for a new "
                         "--attack-dir). Sanity-checked against the current config; "
                         "only gallery templates + PCA + the attack-dir comparison "
                         "are recomputed.")
    args = ap.parse_args()

    if args.dataset == "dir":
        if args.image_dir is None:
            sys.exit("[!] --dataset dir requires --image-dir.")
        image_dir = args.image_dir
    else:
        image_dir = DATASET_DIRS[args.dataset]
    if not image_dir.is_dir():
        hint = ("run pipeline.py embed first" if args.dataset == "wm"
                else f"run: python download_datasets.py {args.dataset}")
        sys.exit(f"[!] {image_dir} not found — {hint}.")

    transforms = TRANSFORMS
    if args.only:
        wanted = {t.strip() for t in args.only.split(",")}
        unknown = wanted - set(TRANSFORMS)
        if unknown:
            sys.exit(f"[!] Unknown transforms {sorted(unknown)}; "
                     f"choose from {list(TRANSFORMS)}")
        # controls stay in: the verdict lines calibrate geometric ops against them
        transforms = {k: v for k, v in TRANSFORMS.items()
                      if k in wanted or not v[1]}

    print(f"[*] Loading landmarks (InsightFace buffalo_l, 106-pt) from {image_dir} ...")
    ext = LandmarkExtractor()
    gallery = load_gallery(image_dir, args.img_size, args.max_images, args.seed, ext)
    if len(gallery) < 5:
        sys.exit(f"[!] Only {len(gallery)} usable faces found — need more images.")
    print(f"[*] {len(gallery)} faces with templates. Fitting LampMark-style PCA "
          f"({args.n_bits} bits requested) ...")

    norm_templates = np.stack([lmk / args.img_size for _, _, lmk in gallery])
    lamp = LampMarkBits(norm_templates, args.n_bits)
    print(f"[*] PCA fitted with {lamp.n_bits} components/bits.")

    S = args.img_size
    results: dict = {}
    per_transform_aeds: dict[str, list] = {}     # kept for the AUC computation

    if args.reuse_transforms_from is not None:
        print(f"[*] Reusing transform sweep from {args.reuse_transforms_from} "
              f"(skipping the {len(transforms)}-transform x {len(gallery)}-image sweep)...")
        prior = json.loads(args.reuse_transforms_from.read_text())
        pcfg = prior["config"]
        mismatches = [
            (k, pcfg.get(k), v) for k, v in
            (("dataset", args.dataset), ("seed", args.seed),
             ("img_size", S), ("n_images", len(gallery)))
            if pcfg.get(k) != v
        ]
        if mismatches:
            details = "; ".join(f"{k}: prior={p!r} current={c!r}" for k, p, c in mismatches)
            sys.exit(f"[!] --reuse-transforms-from config mismatch ({details}) — "
                     f"the reused sweep would not match this run. Re-run without "
                     f"--reuse-transforms-from, or match --dataset/--seed/--img-size/"
                     f"--max-images to the prior run.")
        missing_t = set(transforms) - set(prior["transforms"])
        if missing_t:
            sys.exit(f"[!] {args.reuse_transforms_from} is missing transforms "
                     f"{sorted(missing_t)} (was it run with --only?) — cannot reuse.")
        results = {t: prior["transforms"][t] for t in transforms}
        per_transform_aeds = {t: prior["raw_aed_px"][t] for t in transforms}
        for tname in transforms:
            r = results[tname]
            print(f"    {tname:<16} AED {r['lidmark_aed_px_mean']:6.2f} px "
                  f"(p95 {r['lidmark_aed_px_p95']:6.2f})  "
                  f"flag {r['lidmark_flag_rate']:5.1%}  "
                  f"flips {r['lampmark_bitflip_mean']:5.1%}  (reused)")
    else:
        for tname, (tfn, is_geo) in tqdm(list(transforms.items()), desc="[*] transforms", unit="transform"):
            t0 = time.time()
            aeds, flips, det_fail = [], [], 0
            for name, img, template in tqdm(gallery, desc=f"    {tname}", unit="img", leave=False):
                frame = tfn(img).resize((S, S), Image.LANCZOS)   # verifier's fixed input
                redet = ext.landmarks(frame)
                if redet is None:
                    det_fail += 1
                    continue
                aeds.append(aed_px(template, redet))
                flips.append(lamp.flip_rate(template / S, redet / S))
            per_transform_aeds[tname] = aeds
            aeds_a = np.array(aeds) if aeds else np.array([np.nan])
            flips_a = np.array(flips) if flips else np.array([np.nan])
            results[tname] = {
                "geometric": is_geo,
                "n_ok": len(aeds),
                "n_det_fail": det_fail,
                "lidmark_aed_px_mean": float(np.nanmean(aeds_a)),
                "lidmark_aed_px_std": float(np.nanstd(aeds_a)),
                "lidmark_aed_px_p50": float(np.nanpercentile(aeds_a, 50)),
                "lidmark_aed_px_p95": float(np.nanpercentile(aeds_a, 95)),
                "lidmark_flag_rate": float(np.nanmean(aeds_a > LIDMARK_AED_THRESHOLD_PX)),
                "lampmark_bitflip_mean": float(np.nanmean(flips_a)),
                "lampmark_bitflip_std": float(np.nanstd(flips_a)),
            }
            print(f"    {tname:<16} AED {results[tname]['lidmark_aed_px_mean']:6.2f} px "
                  f"(p95 {results[tname]['lidmark_aed_px_p95']:6.2f})  "
                  f"flag {results[tname]['lidmark_flag_rate']:5.1%}  "
                  f"flips {results[tname]['lampmark_bitflip_mean']:5.1%}  "
                  f"(det_fail {det_fail}, {time.time() - t0:.0f}s)")

    # -----------------------------------------------------------------------
    # Verdict lines: geometric ops vs controls (attack-independent, printed once)
    # -----------------------------------------------------------------------
    ctrl = [v for v in results.values() if not v["geometric"]]
    geo  = [v for v in results.values() if v["geometric"]]
    ctrl_aed = float(np.mean([v["lidmark_aed_px_mean"] for v in ctrl]))
    geo_flag = float(np.mean([v["lidmark_flag_rate"] for v in geo]))
    print(f"\n[*] Controls mean AED {ctrl_aed:.2f} px (papers' robustness envelope; "
          f"threshold {LIDMARK_AED_THRESHOLD_PX} px)")
    print(f"[*] Geometric ops mean flag rate {geo_flag:.1%} — authentic images "
          f"read as tampered with zero pixels manipulated.")

    # optional: same statistics for genuine manipulations, for direct contrast.
    # The transform sweep above is attack-independent, so it runs once and is
    # reused for every --attack-dir given here instead of being redone per dir.
    def score_attack_dir(atk_dir: Path) -> dict | None:
        if not atk_dir.is_dir():
            print(f"[!] --attack-dir {atk_dir} not found or not a directory — "
                  f"skipping (attack stats will be null for this tag).")
            return None
        aeds, flips, matched = [], [], 0
        for name, _, template in tqdm(gallery, desc=f"[*] attack-dir compare ({atk_dir.name})", unit="img"):
            ap_ = atk_dir / name
            if not ap_.exists():
                continue
            matched += 1
            att = Image.open(ap_).convert("RGB").resize((S, S), Image.LANCZOS)
            redet = ext.landmarks(att)
            if redet is None:
                continue
            aeds.append(aed_px(template, redet))
            flips.append(lamp.flip_rate(template / S, redet / S))
        if not aeds:
            print(f"[!] --attack-dir {atk_dir}: 0 usable matches — check filenames "
                  f"line up with the gallery (attack stats will be null).")
            return None
        stats = {
            "dir": str(atk_dir), "n_matched": matched, "n_ok": len(aeds),
            "lidmark_aed_px_mean": float(np.mean(aeds)),
            "lidmark_aed_px_p50": float(np.percentile(aeds, 50)),
            "lidmark_flag_rate": float(np.mean(np.array(aeds) > LIDMARK_AED_THRESHOLD_PX)),
            "lampmark_bitflip_mean": float(np.mean(flips)),
        }
        print(f"    {'ATTACK':<16} AED {stats['lidmark_aed_px_mean']:6.2f} px  "
              f"flag {stats['lidmark_flag_rate']:5.1%}  "
              f"flips {stats['lampmark_bitflip_mean']:5.1%}")

        # Payload-usability AUCs: can the AED statistic assert "the FACE was
        # altered" rather than "this is not the original image"?
        #   paper-world : negatives = the papers' own benign envelope
        #                 (frame-preserving controls only)
        #   real-world  : negatives = controls + realistic geometric ops
        # A high paper AUC collapsing in the real-world column is the
        # quantitative form of exp 2's claim.
        from sklearn.metrics import roc_auc_score
        neg_paper = [a for t, v in transforms.items() if not v[1]
                     for a in per_transform_aeds.get(t, [])]
        neg_real = [a for t in per_transform_aeds for a in per_transform_aeds[t]]
        for key, neg in (("auc_paper_world", neg_paper), ("auc_real_world", neg_real)):
            if neg and aeds:
                y = [0] * len(neg) + [1] * len(aeds)
                stats[key] = float(roc_auc_score(y, neg + aeds))
        if "auc_paper_world" in stats:
            print(f"[*] Swap-vs-benign AUC of the verifier statistic: "
                  f"{stats['auc_paper_world']:.3f} against the papers' "
                  f"benign set  ->  {stats.get('auc_real_world', float('nan')):.3f} "
                  f"once realistic geometric ops are in the benign set.")
        print(f"[*] Genuine-manipulation AED {stats['lidmark_aed_px_mean']:.2f} px — "
              f"compare against geometric rows above for the separability argument.")
        return stats

    def tag_for(atk_dir: Path) -> str:
        if len(args.attack_dir) == 1 and args.tag:
            return args.tag
        name = atk_dir.name
        return name[len("deepfakes_"):] if name.startswith("deepfakes_") else name

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    base_out = {
        "config": {"dataset": args.dataset, "image_dir": str(image_dir),
                   "img_size": S, "seed": args.seed,
                   "n_images": len(gallery), "n_bits": lamp.n_bits,
                   "lidmark_aed_threshold_px": LIDMARK_AED_THRESHOLD_PX},
        "transforms": results,
        # raw per-image AEDs, for plots / recomputing ROC offline
        "raw_aed_px": {t: [round(a, 2) for a in v] for t, v in per_transform_aeds.items()},
    }

    targets = args.attack_dir if args.attack_dir else [None]
    for atk_dir in targets:
        tag = tag_for(atk_dir) if atk_dir is not None else (args.tag or args.dataset)
        attack_stats = score_attack_dir(atk_dir) if atk_dir is not None else None
        out_path = ANALYSIS_DIR / f"landmark_verifier_geometric_{tag}.json"
        out_path.write_text(json.dumps({**base_out, "attack": attack_stats}, indent=2))
        print(f"[*] Written {out_path}")


if __name__ == "__main__":
    main()
