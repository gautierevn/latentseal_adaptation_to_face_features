"""
experiments/face_size_stats_wider.py
=====================================
How big are faces in real photographs? Ground-truth statistics from the
WIDER FACE benchmark (train+val, 196k labeled faces over 16k images),
contrasted with the 128/256 px face crops LampMark and LIDMark are trained
and evaluated on.

Two views are reported:
  - all faces        : every valid ground-truth box (crowd faces included)
  - largest per image: the main subject a watermarking pipeline would target

Annotations are the official bbox ground truth (test split has no boxes).
The zip is downloaded automatically on first run (~3.5 MB).

Run:
    python experiments/face_size_stats_wider.py
"""
from __future__ import annotations

import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

ANALYSIS_DIR = Path("./results/analysis")
DATA_DIR = Path("./data/wider_face_split")
ANNOT_URL = ("http://shuoyang1213.me/WIDERFACE/support/"
             "bbx_annotation/wider_face_split.zip")
THRESHOLDS = [16, 32, 64, 128, 256]


def ensure_annotations() -> None:
    if (DATA_DIR / "wider_face_train_bbx_gt.txt").exists():
        return
    print(f"[wider] downloading annotations from {ANNOT_URL} ...")
    with urllib.request.urlopen(ANNOT_URL) as r:
        buf = io.BytesIO(r.read())
    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(buf) as z:
        z.extractall(DATA_DIR.parent)   # zip contains wider_face_split/
    print(f"[wider] extracted to {DATA_DIR}")


def parse(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """All valid face sides max(w,h), largest side per image, n invalid.

    File format: image path line, face-count line, then count lines of
    `x y w h blur expression illumination invalid occlusion pose`;
    zero-face images still carry one filler row.
    """
    sides, per_image, invalid = [], [], 0
    lines = path.read_text().splitlines()
    i = 0
    while i < len(lines):
        n = int(lines[i + 1])
        i += 2
        if n == 0:
            i += 1
            continue
        img_sides = []
        for j in range(n):
            vals = lines[i + j].split()
            w, h = float(vals[2]), float(vals[3])
            if int(vals[7]) or w <= 0 or h <= 0:
                invalid += 1
                continue
            img_sides.append(max(w, h))
        i += n
        sides.extend(img_sides)
        if img_sides:
            per_image.append(max(img_sides))
    return np.array(sides), np.array(per_image), invalid


def stats(a: np.ndarray) -> dict:
    return {
        "n": len(a),
        "percentiles_px": {f"p{p}": round(float(np.percentile(a, p)), 1)
                           for p in (10, 25, 50, 75, 90, 99)},
        "frac_below_px": {str(t): round(float(np.mean(a < t)), 4)
                          for t in THRESHOLDS},
    }


def main() -> None:
    ensure_annotations()
    all_sides, all_largest = [], []
    for split in ("train", "val"):
        s, l, inv = parse(DATA_DIR / f"wider_face_{split}_bbx_gt.txt")
        print(f"[wider] {split}: {len(s)} valid faces over {len(l)} images "
              f"({inv} invalid boxes excluded)")
        all_sides.append(s)
        all_largest.append(l)
    sides = np.concatenate(all_sides)
    largest = np.concatenate(all_largest)

    out = {
        "source": ANNOT_URL,
        "note": ("side = max(bbox w, h) in px; WIDER images are <=1024 px on "
                 "the long side; 'largest_per_image' is the main-subject view "
                 "a watermarking pipeline would target"),
        "all_faces": stats(sides),
        "largest_per_image": stats(largest),
    }
    for name, a in (("all faces", sides), ("largest per image", largest)):
        below128 = float(np.mean(a < 128))
        below256 = float(np.mean(a < 256))
        print(f"[wider] {name}: median {np.median(a):.0f} px, "
              f"{below128:.1%} below 128 px, {below256:.1%} below 256 px "
              f"(LampMark/LIDMark operate at 128/256)")

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ANALYSIS_DIR / "face_size_stats_wider.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[wider] Written {out_path}")


if __name__ == "__main__":
    main()
