#!/usr/bin/env bash
# =============================================================================
# server/run_paper_experiments.sh — the three ICASSP paper experiments added
# 2026-07-16, companion to run_experiments.sh (same venv + conventions):
#
#   detrob   detector_robustness.py       CelebA n=2000, InsightFace-106 +
#                                         FAN-68 (LIDMark's detector)
#   locmark  local_mark_detectability.py  COCO singles, exact 44/42 dB PSNR
#                                         (needs data/coco_singles: run
#                                         run_experiments.sh 3 first if absent)
#   wider    face_size_stats_wider.py     WIDER FACE ground-truth size stats
#                                         (annotation zip auto-downloaded)
#
# Usage:
#   bash server/run_paper_experiments.sh [all|detrob|locmark|wider]
#
# Outputs land in results/analysis/ and are copied to $OUTDIR (like
# run_experiments.sh's save_outputs).
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

CELEBA_N="${CELEBA_N:-2000}"
# Same CelebA location as run_experiments.sh (Grid5000 storage). Override
# with CELEBA_DIR, or DATA_DIR for a download_datasets.py-managed tree.
CELEBA_DIR="${CELEBA_DIR:-/srv/storage/artishau1@storage3.rennes.grid5000.fr/pchaurand/Datasets/celeba}"
if [ ! -d "$CELEBA_DIR" ] && [ -d "${DATA_DIR:-./data}/celeba/img_align_celeba" ]; then
    CELEBA_DIR="${DATA_DIR:-./data}/celeba/img_align_celeba"
fi
OUTDIR="${OUTDIR:-./server_outputs}"
STEP="${1:-all}"

mkdir -p "$OUTDIR"

# --- venv: same one run_experiments.sh creates on BIG_storage ---------------
VENV_PATH="${VENV_PATH:-/home/gevennou/BIG_storage/face_wat}"
if [ ! -d "$VENV_PATH" ]; then
    echo "[setup] venv missing — creating $VENV_PATH ..."
    python3 -m venv "$VENV_PATH"
fi
# shellcheck disable=SC1091
source "$VENV_PATH/bin/activate"
python -m pip install --quiet -r server/requirements.txt
python -m pip install --quiet face-alignment    # FAN-68 backend (detrob)

# latseal (locmark only): TestPyPI, wheel in server/ takes precedence
if ! python -c "import latseal" 2>/dev/null; then
    if compgen -G "server/latseal-*.whl" > /dev/null; then
        python -m pip install --quiet server/latseal-*.whl
    else
        python -m pip install --quiet -i https://test.pypi.org/simple/ \
            --extra-index-url https://pypi.org/simple/ latseal || true
    fi
fi

# --- GPU detection, same convention as run_experiments.sh -------------------
if [ -z "${INSIGHTFACE_DEVICE:-}" ] && \
   python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    export INSIGHTFACE_DEVICE=cuda
fi
echo "[setup] INSIGHTFACE_DEVICE=${INSIGHTFACE_DEVICE:-cpu}"

save_outputs () {
    for f in "$@"; do
        cp -f "results/analysis/$f" "$OUTDIR/" && echo "[saved] $OUTDIR/$f"
    done
}

run_detrob () {
    if [ ! -d "$CELEBA_DIR" ]; then
        echo "[detrob] no CelebA at $CELEBA_DIR — set CELEBA_DIR, or run:"
        echo "         python download_datasets.py celeba [--data-dir ...]"
        exit 1
    fi
    echo "[detrob] CelebA: $CELEBA_DIR"
    python experiments/detector_robustness.py \
        --dataset dir --image-dir "$CELEBA_DIR" \
        --max-images "$CELEBA_N" --tag "celeba${CELEBA_N}"
    save_outputs "detector_robustness_celeba${CELEBA_N}.json"
}

run_locmark () {
    if [ ! -d data/coco_singles ]; then
        echo "[locmark] data/coco_singles missing — run: bash server/run_experiments.sh 3"
        exit 1
    fi
    n_singles=$(find data/coco_singles -type f,l | wc -l)
    python experiments/local_mark_detectability.py \
        --image-dir data/coco_singles --max-images "$n_singles" --tag coco
    save_outputs "local_mark_detectability_coco.json"
}

run_wider () {
    python experiments/face_size_stats_wider.py
    save_outputs "face_size_stats_wider.json"
}

case "$STEP" in
    all)     run_wider; run_detrob; run_locmark ;;
    detrob)  run_detrob ;;
    locmark) run_locmark ;;
    wider)   run_wider ;;
    *) echo "usage: $0 [all|detrob|locmark|wider]"; exit 1 ;;
esac
echo "[done] JSONs in $OUTDIR/"
