"""
download_datasets.py
=====================
One-command dataset fetch into ./data, shared by pipeline.py and the
experiments/ scripts.

    python download_datasets.py lfw
    python download_datasets.py celeba
    python download_datasets.py celeba --limit 5000      # materialize a subset
    python download_datasets.py celeba --by-id           # + per-identity folders
    python download_datasets.py all

The base directory is ./data by default; override it with --data-dir or the
DATA_DIR env var (e.g. on the server, where datasets live on BIG_storage):

    python download_datasets.py celeba --data-dir /home/gevennou/BIG_storage
    DATA_DIR=/home/gevennou/BIG_storage python download_datasets.py celeba

Datasets land in <data-dir>/<dataset_name>/. The experiments' DATASET_DIRS
honor the same DATA_DIR env var, so exporting it once points both the
download and the consumers at the same tree.

What lands where (all under the base dir, same tree pipeline.py already uses):

    lfw     data/lfw_home/lfw_funneled/<Person>/*.jpg   (~13k imgs, 5.7k ids)
            Downloaded via sklearn — the exact same call/cache pipeline.py's
            `embed --dataset lfw` uses, so running this pre-warms that too.

    celeba  data/celeba/img_align_celeba/*.jpg          (202,599 aligned crops)
            data/celeba/identity_CelebA.txt             (image -> identity id)
            data/celeba/by_id/<identity>/*.jpg          (only with --by-id)

CelebA has no stable official mirror, so three backends are tried in order:
  1. kagglehub  (public dataset jessicali9530/celeba-dataset, no account
                 needed for anonymous download; `pip install kagglehub`)
  2. gdown      (official Google Drive zip — frequently quota-limited;
                 `pip install gdown`)
  3. manual instructions printed if both fail.

The identity file is NOT in the Kaggle mirror; it is fetched separately via
gdown from the official Drive and is optional (experiments/ scripts don't
need it; pipeline.py genuine/impostor protocols do).

Files are materialized from the kagglehub cache with NTFS hardlinks when
possible (instant, no duplicate disk) and copied otherwise.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

DATA_DIR   = Path(os.environ.get("DATA_DIR", "./data"))
CELEBA_DIR = DATA_DIR / "celeba"

# Official CelebA Google Drive file ids (same ones torchvision.datasets.CelebA
# uses — verify against torchvision if downloads 404).
GDRIVE_IMG_ALIGN_ZIP = "0B7EVK8r0v71pZjFTYXZWM3FlRnM"
GDRIVE_IDENTITY_TXT  = "1_ee_0u7vcNLOfNLegJRHmolfH5ICW-XS"

IMG_EXTS = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------------------
# LFW
# ---------------------------------------------------------------------------

def download_lfw() -> None:
    from sklearn.datasets import fetch_lfw_people
    print(f"[lfw] Fetching via sklearn into {DATA_DIR} (one-time ~200 MB download)...")
    # Same call family as pipeline._load_lfw -> shares the sklearn cache.
    fetch_lfw_people(min_faces_per_person=2, color=True, resize=1.0,
                     data_home=str(DATA_DIR))
    raw = DATA_DIR / "lfw_home" / "lfw_funneled"
    n = sum(1 for _ in raw.rglob("*.jpg"))
    print(f"[lfw] Done: {n} images under {raw}")


# ---------------------------------------------------------------------------
# CelebA
# ---------------------------------------------------------------------------

def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)              # NTFS hardlink: instant, no extra disk
    except OSError:
        shutil.copy2(src, dst)


def _materialize(src_files: list[Path], out_dir: Path, limit: int | None) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(src_files)[:limit] if limit else sorted(src_files)
    done = 0
    for f in files:
        dst = out_dir / f.name
        if not dst.exists():
            _link_or_copy(f, dst)
        done += 1
        if done % 20000 == 0:
            print(f"[celeba]   ... {done}/{len(files)}")
    return done


def _celeba_via_kagglehub(limit: int | None) -> bool:
    try:
        import kagglehub
    except ImportError:
        print("[celeba] kagglehub not installed (pip install kagglehub) — skipping backend 1.")
        return False
    try:
        print("[celeba] Backend 1: kagglehub jessicali9530/celeba-dataset (~1.4 GB, one-time)...")
        cache = Path(kagglehub.dataset_download("jessicali9530/celeba-dataset"))
    except Exception as e:                                    # noqa: BLE001
        print(f"[celeba] kagglehub failed: {e}")
        return False
    srcs = [p for p in cache.rglob("*") if p.suffix.lower() in IMG_EXTS]
    if not srcs:
        print(f"[celeba] kagglehub cache at {cache} contains no images — skipping.")
        return False
    print(f"[celeba] Materializing {limit or len(srcs)} of {len(srcs)} images "
          f"from kagglehub cache (hardlinks where possible)...")
    n = _materialize(srcs, CELEBA_DIR / "img_align_celeba", limit)
    print(f"[celeba] Done: {n} images under {CELEBA_DIR / 'img_align_celeba'}")
    return True


def _celeba_via_gdown(limit: int | None) -> bool:
    try:
        import gdown
    except ImportError:
        print("[celeba] gdown not installed (pip install gdown) — skipping backend 2.")
        return False
    CELEBA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = CELEBA_DIR / "img_align_celeba.zip"
    try:
        if not zip_path.exists():
            print("[celeba] Backend 2: gdown from official Google Drive (quota-limited)...")
            gdown.download(id=GDRIVE_IMG_ALIGN_ZIP, output=str(zip_path), quiet=False)
        if not zip_path.exists():
            return False
        print("[celeba] Extracting zip...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(CELEBA_DIR)
    except Exception as e:                                    # noqa: BLE001
        print(f"[celeba] gdown backend failed: {e}")
        return False
    out = CELEBA_DIR / "img_align_celeba"
    n = sum(1 for p in out.rglob("*") if p.suffix.lower() in IMG_EXTS) if out.is_dir() else 0
    print(f"[celeba] Done: {n} images under {out}")
    return n > 0


def _celeba_identity_file() -> None:
    dst = CELEBA_DIR / "identity_CelebA.txt"
    if dst.exists():
        return
    try:
        import gdown
        print("[celeba] Fetching identity_CelebA.txt (optional, ~3 MB)...")
        gdown.download(id=GDRIVE_IDENTITY_TXT, output=str(dst), quiet=True)
    except Exception as e:                                    # noqa: BLE001
        print(f"[celeba] identity file fetch failed ({e}) — not fatal; only "
              f"pipeline.py identity protocols need it. Manual: request via "
              f"https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html")


def _celeba_by_id() -> None:
    """data/celeba/by_id/<identity>/<img>.jpg via hardlinks, from the identity file."""
    id_file = CELEBA_DIR / "identity_CelebA.txt"
    img_dir = CELEBA_DIR / "img_align_celeba"
    if not id_file.exists():
        print("[celeba] --by-id skipped: identity_CelebA.txt missing (see above).")
        return
    print("[celeba] Building per-identity folders (hardlinks)...")
    made, missing = 0, 0
    for line in id_file.read_text().splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        img_name, identity = parts
        src = img_dir / img_name
        if not src.exists():             # possible with --limit subsets
            missing += 1
            continue
        dst_dir = CELEBA_DIR / "by_id" / identity
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / img_name
        if not dst.exists():
            _link_or_copy(src, dst)
        made += 1
        if made % 20000 == 0:
            print(f"[celeba]   ... {made} linked")
    print(f"[celeba] by_id done: {made} images linked"
          + (f" ({missing} not materialized — expected with --limit)" if missing else ""))


def download_celeba(limit: int | None, by_id: bool) -> None:
    img_dir = CELEBA_DIR / "img_align_celeba"
    have = sum(1 for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS) \
        if img_dir.is_dir() else 0
    want = limit or 202_599
    if have >= want:
        print(f"[celeba] Already have {have} images under {img_dir} — skipping download.")
    elif not (_celeba_via_kagglehub(limit) or _celeba_via_gdown(limit)):
        sys.exit(
            "[celeba] All automatic backends failed. Manual options:\n"
            "  1. Kaggle (free account): kaggle datasets download "
            "jessicali9530/celeba-dataset, unzip so images land in "
            "data/celeba/img_align_celeba/\n"
            "  2. Official (Drive/Baidu links): "
            "https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html\n"
            "Then re-run this script to fetch the identity file / build by_id."
        )
    _celeba_identity_file()
    if by_id:
        _celeba_by_id()


# ---------------------------------------------------------------------------

def main() -> None:
    global DATA_DIR, CELEBA_DIR
    ap = argparse.ArgumentParser(
        description="Fetch LFW / CelebA into <data-dir> (default ./data)")
    ap.add_argument("dataset", choices=["lfw", "celeba", "all"])
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="base directory for datasets, e.g. "
                         "/home/gevennou/BIG_storage (default: $DATA_DIR "
                         "or ./data); datasets land in <data-dir>/<name>/")
    ap.add_argument("--limit", type=int, default=None,
                    help="celeba: materialize only the first N images")
    ap.add_argument("--by-id", action="store_true",
                    help="celeba: also build <data-dir>/celeba/by_id/<identity>/ folders")
    args = ap.parse_args()

    if args.data_dir is not None:
        DATA_DIR = args.data_dir
        CELEBA_DIR = DATA_DIR / "celeba"
    print(f"[data] base directory: {DATA_DIR.resolve()}")

    if args.dataset in ("lfw", "all"):
        download_lfw()
    if args.dataset in ("celeba", "all"):
        download_celeba(args.limit, args.by_id)


if __name__ == "__main__":
    main()
