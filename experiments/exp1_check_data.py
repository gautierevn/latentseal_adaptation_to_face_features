"""
experiments/exp1_check_data.py
===============================
Experiment 1 — server data & environment readiness check.

Verifies, without downloading anything:
  1. CelebA face images are readable at --celeba (count, sample decode, sizes)
  2. COCO val2017 full-scope images are readable at --coco
  3. The python stack imports (insightface, torch/CUDA, latseal) — latseal
     missing is a WARNING (exp 4 needs it), not a failure.
  4. Builds data/celeba_subset (--subset-n images, symlink/copy) for the
     exp 4 pipeline ablation, so pipeline.py never touches the read-only
     storage mount directly.

Exit code 0 = experiments 2-3 can run. Writes results/analysis/exp1_data_check.json.

Run:
    python experiments/exp1_check_data.py --celeba /path/to/celeba --coco /path/to/val2017
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ANALYSIS_DIR = Path("./results/analysis")


def check_image_dir(name: str, path: Path, n_probe: int = 3) -> dict:
    info: dict = {"path": str(path), "ok": False, "n_images": 0}
    if not path.is_dir():
        print(f"[exp1] {name}: MISSING at {path}")
        return info
    files = [p for p in path.rglob("*") if p.suffix.lower() in IMG_EXTS]
    info["n_images"] = len(files)
    sizes = []
    for p in files[:n_probe]:
        try:
            with Image.open(p) as im:
                sizes.append(list(im.size))
        except Exception as e:                            # noqa: BLE001
            print(f"[exp1] {name}: cannot decode {p.name}: {e}")
            return info
    info["probe_sizes"] = sizes
    info["ok"] = len(files) > 0 and len(sizes) == min(n_probe, len(files))
    print(f"[exp1] {name}: {len(files)} images at {path} "
          f"(probe sizes {sizes}) -> {'OK' if info['ok'] else 'FAIL'}")
    return info


def check_env() -> dict:
    env: dict = {}
    for mod, required in (("numpy", True), ("sklearn", True), ("cv2", True),
                          ("insightface", True), ("torch", True), ("latseal", False)):
        try:
            __import__(mod)
            env[mod] = "ok"
        except ImportError as e:
            env[mod] = f"MISSING ({e})"
            level = "ERROR" if required else "WARNING (experiment 4 will be skipped)"
            print(f"[exp1] {level}: python module '{mod}' not importable")
    try:
        import torch
        env["cuda"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "not available"
    except Exception:                                     # noqa: BLE001
        env["cuda"] = "unknown"
    print(f"[exp1] CUDA: {env.get('cuda')}")
    return env


def build_subset(src: Path, dst: Path, n: int) -> int:
    """Symlink (fallback: copy) n FACE-VERIFIED images into a local working dir.

    Every image is screened with the same detector pipeline.py embed uses, so
    all n subset images are guaranteed usable. Without this, a mount that
    mixes aligned crops with wild photos/annotations can yield < 256
    detectable faces out of n, which makes the 256-D data-driven projections
    rank-deficient and poisons every downstream stage.
    """
    from insightface.app import FaceAnalysis
    import cv2
    import numpy as np
    app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(160, 160))

    if dst.is_dir():                          # stale subsets may be unverified
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    made = scanned = 0
    for f in sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS):
        if made >= n:
            break
        scanned += 1
        try:
            img = Image.open(f).convert("RGB")
            bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            if not app.get(bgr):
                continue
        except Exception:                     # noqa: BLE001  undecodable file
            continue
        out = dst / f.name
        try:
            os.symlink(f.resolve(), out)
        except OSError:
            shutil.copy2(f, out)
        made += 1
        if made % 100 == 0:
            print(f"[exp1]   ... {made}/{n} verified ({scanned} scanned)")
    rate = made / scanned if scanned else 0.0
    print(f"[exp1] Subset: {made} face-verified images -> {dst} "
          f"({scanned} scanned, {rate:.0%} detection rate)")
    if made < n:
        print(f"[exp1] WARNING: source exhausted at {made} < {n} — if this is "
              f"aligned CelebA something is wrong with the mount.")
    return made


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    ap.add_argument("--celeba", type=Path, required=True)
    ap.add_argument("--coco", type=Path, required=True)
    ap.add_argument("--subset-n", type=int, default=400,
                    help="Images symlinked into data/celeba_subset for exp 4 "
                         "(>=300 so 256-D data-driven projections reach full rank)")
    ap.add_argument("--subset-dir", type=Path, default=Path("./data/celeba_subset"))
    args = ap.parse_args()

    report = {
        "celeba": check_image_dir("celeba", args.celeba),
        "coco": check_image_dir("coco", args.coco),
        "env": check_env(),
    }
    if report["celeba"]["ok"]:
        report["celeba_subset"] = {
            "dir": str(args.subset_dir),
            "n": build_subset(args.celeba, args.subset_dir, args.subset_n),
        }

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    out = ANALYSIS_DIR / "exp1_data_check.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"[exp1] Written {out}")

    hard_fail = (not report["celeba"]["ok"]
                 or any(v.startswith("MISSING") for k, v in report["env"].items()
                        if k in ("numpy", "sklearn", "cv2", "insightface", "torch")))
    if not report["coco"]["ok"]:
        print("[exp1] WARNING: COCO missing — experiment 3 will fail; 1-2 can still run.")
    sys.exit(1 if hard_fail else 0)


if __name__ == "__main__":
    main()
