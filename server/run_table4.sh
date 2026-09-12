#!/usr/bin/env bash
# =============================================================================
# server/run_table4.sh — reproduce Table lgw-protb (the full-scope
# binding/fragile comparison, 5 generators), the one table with no committed
# backing artifact.
#
# Runs the whole chain inside a dedicated workdir so `pipeline.py embed`'s
# default results/ wipe never clobbers the aligned-CelebA artifacts.
#
# Usage:
#   bash server/run_table4.sh          # all steps, defaults
#   bash server/run_table4.sh 4        # resume from step 4 (skip 1-3)
#   MIN_TARGET=1688 MAX_IMAGES=2200 MIN_FACE=60 bash server/run_table4.sh
#
# Config via env vars (defaults below). Evidence lands in:
#   $WORKDIR/results/analysis/                        (benign FAR + miss rates)
#   $WORKDIR/server_bundle_fullscope/results/         (4 server generators)
#
# Non-negotiable hyperparameters (see ERRORS.md / commit 93bd39c):
#   SEED=42            fixes donor assignment at embed time (load-bearing)
#   --percentile 1.0   = the "1% FAR" operating point Table 4 is quoted at
#
# Runtime: ~6-10h end to end (protocol_b alone ~2.5h at n=2000; the 4 server
# generators are the other heavy part). Steps are idempotent-ish: 1 and 2 wipe
# and rebuild their own outputs, so re-running the whole script is safe too.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."     # repo root

# --- config ---------------------------------------------------------------
WORKDIR="${WORKDIR:-coco_fullscope}"
COCO_DIR="${COCO_DIR:-/home/gevennou/BIG_storage/Paper2/coco_dataset/train2017}"
MAX_IMAGES="${MAX_IMAGES:-2000}"     # over-provisioned: embed's 160px detector drops some singles
MIN_FACE="${MIN_FACE:-40}"
MIN_TARGET="${MIN_TARGET:-1688}"     # gate: embed must yield >= this many genuine images
SECRET_KEY="${SECRET_KEY:-2024}"
POWER="${POWER:-0.25}"
SEED="${SEED:-42}"
VENV_PATH="${VENV_PATH:-/home/gevennou/BIG_storage/face_wat}"
START_STEP="${1:-1}"

# --- venv ------------------------------------------------------------------
if [ ! -d "$VENV_PATH" ]; then
    echo "[setup] venv missing — creating $VENV_PATH"
    python3 -m venv "$VENV_PATH"
fi
# shellcheck disable=SC1091
source "$VENV_PATH/bin/activate"
python -m pip install --quiet -r server/requirements.txt

# latseal: TestPyPI only, PyPI as fallback index. Without --extra-index-url,
# pip can't fetch setuptools to build psutil and the install dies.
if ! python -c "import latseal" 2>/dev/null; then
    python -m pip install --quiet -i https://test.pypi.org/simple/ \
        --extra-index-url https://pypi.org/simple/ latseal
fi

# --- GPU -------------------------------------------------------------------
if [ -z "${INSIGHTFACE_DEVICE:-}" ] && \
   python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    export INSIGHTFACE_DEVICE=cuda
fi
echo "[setup] INSIGHTFACE_DEVICE=${INSIGHTFACE_DEVICE:-cpu}"

# --- workdir ---------------------------------------------------------------
mkdir -p "$WORKDIR"
cd "$WORKDIR"
echo "[workdir] $(pwd)"

step1() {
    echo "[1/6] full-scope COCO singles (max-images=$MAX_IMAGES, min-face=$MIN_FACE) ..."
    python ../experiments/exp3_fullscope_coco.py \
        --coco "$COCO_DIR" \
        --max-images "$MAX_IMAGES" \
        --min-face "$MIN_FACE" --min-brightness 0.2 --img-size 256 \
        --singles-out data/coco_singles
}

step2() {
    echo "[2/6] embed (self-pairs, pca, seed=$SEED) ..."
    python ../pipeline.py embed \
        --dataset dir --image-dir data/coco_singles \
        --self-pairs \
        --extractor arcface --projection pca \
        --secret-key "$SECRET_KEY" --power "$POWER" --seed "$SEED"

    N=$(python -c "import json; print(len(json.load(open('results/wm_metadata.json'))))")
    echo "[2/6] embedded N=$N watermarked images (Table 4 reports this as 'n genuine')"
    if [ "$N" -lt "$MIN_TARGET" ]; then
        echo "[!] N=$N < MIN_TARGET=$MIN_TARGET."
        echo "[!] Re-run with MAX_IMAGES=2500 and/or MIN_FACE=60 (bigger faces survive the 160px detector)."
        exit 1
    fi
}

step3() {
    echo "[3/6] inswapper attack ..."
    python ../pipeline.py attack --attack inswapper
}

step4() {
    echo "[4/6] server bundle + SimSwap/InfoSwap/StarGAN/UniFace ..."
    echo "[4/6] (InfoSwap is GATED — if setup_infoswap() prints a request for weights,"
    echo "       fetch them once and re-run this step; the other three auto-download.)"
    python ../create_server_bundle.py
    rm -rf server_bundle_fullscope && mkdir -p server_bundle_fullscope
    python -c "import zipfile; zipfile.ZipFile('server_bundle.zip').extractall('server_bundle_fullscope')"
    (
        cd server_bundle_fullscope
        python -m pip install --quiet -r requirements_server.txt
        python server_attack.py --attack simswap
        python server_attack.py --attack infoswap
        python server_attack.py --attack stargan
        python server_attack.py --attack uniface
    )
}

step5() {
    echo "[5/6] protocol B (all 5 attack dirs, one calibration pass) ..."
    python ../experiments/protocol_b_benign.py \
        --percentile 1.0 \
        --attack-dir results/deepfakes_inswapper \
                     server_bundle_fullscope/results/deepfakes_simswap \
                     server_bundle_fullscope/results/deepfakes_infoswap \
                     server_bundle_fullscope/results/deepfakes_stargan \
                     server_bundle_fullscope/results/deepfakes_uniface
}

step6() {
    echo "[6/6] recalibration diagnostic ..."
    python ../experiments/protocol_b_rethreshold.py \
        --percentile 1.0 \
        --calibrate-on jpeg_q90 resize_075 brightness_0.8 brightness_1.2 \
                       contrast_0.8 contrast_1.2 crop_090 jpeg_q50
}

verify() {
    echo ""
    echo "[done] evidence:"
    echo "  $WORKDIR/results/analysis/protocol_b_benign_base.json            (benign FAR)"
    echo "  $WORKDIR/results/analysis/protocol_b_benign_{generator}.json      (miss rates)"
    echo "  $WORKDIR/results/analysis/protocol_b_rethreshold_*.json           (calibration)"
    python - <<'PY'
import json
d = json.load(open("results/analysis/protocol_b_benign_base.json"))
print(f"\n[check] n_images={d['n_images']}   (paper: 1,688)")
print(f"[check] worst binding FAR: "
      f"{max(c['B_far'] for c in d['conditions'].values()):.2%} (expect blur_r2/jpeg_q50)")
for g in ["inswapper", "simswap", "infoswap", "stargan", "uniface"]:
    try:
        a = json.load(open(f"results/analysis/protocol_b_benign_{g}.json"))["attacked"]
        print(f"  {g:10} fragile miss {a['A_miss_rate']:.2%}   binding miss {a['B_miss_rate']:.2%}")
    except FileNotFoundError:
        print(f"  {g:10} (missing)")
PY
}

if [ "$START_STEP" -le 1 ]; then step1; fi
if [ "$START_STEP" -le 2 ]; then step2; fi
if [ "$START_STEP" -le 3 ]; then step3; fi
if [ "$START_STEP" -le 4 ]; then step4; fi
if [ "$START_STEP" -le 5 ]; then step5; fi
if [ "$START_STEP" -le 6 ]; then step6; fi
verify
