#!/usr/bin/env bash
# =============================================================================
# server/run_experiments.sh — Grid5000 protocol for the landmark-failure study
# (docs/research/direction3_landmark_geometric_failure.md) and the LatentSeal
# proposal + ablation.
#
# Usage (after git clone, on the server):
#     bash server/run_experiments.sh            # everything (1 -> 4)
#     bash server/run_experiments.sh 2          # one experiment
#     N_IMAGES=500 bash server/run_experiments.sh 3
#
# Experiments:
#   1  Data + environment readiness (CelebA path, COCO path, CUDA, latseal)
#   2  Landmark-referenced verifiers (LampMark/LIDMark) vs realistic geometric
#      ops on CelebA: benign-crop false positives crash detection, and the
#      swap-vs-benign AUC shows the payload answers "not the original image",
#      not "the face was altered".
#   3  Full-scope reality check on COCO: single-face filter pass, then
#      detector/bbox instability under JPEG alone breaks the crop frame that
#      landmark watermarks assume (no attacker, no editing).
#   4  LatentSeal whole-image watermarking: projection ablation on CelebA
#      (pca / dmsp / random_orth / truncate ...), full pipeline
#      embed -> inswapper attack -> extract -> compare, plus the headline
#      full-scope run on the COCO singles from experiment 3 and the
#      benign-robustness suite (protocol_b_benign). Needs latseal + GPU.
#
# All configuration via env vars (defaults below). Copies every result JSON
# into $OUTDIR because pipeline.py embed wipes results/ between runs.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."     # repo root

CELEBA_DIR="${CELEBA_DIR:-/srv/storage/artishau1@storage3.rennes.grid5000.fr/pchaurand/Datasets/celeba}"
# train2017 (118k images): val2017 only has 5k and tops out around ~1k
# single-face keepers, too few for N_IMAGES >= 2000.
# NOTE: an exported COCO_DIR in your shell overrides this default silently.
COCO_DIR="${COCO_DIR:-/home/gevennou/BIG_storage/Paper2/coco_dataset/train2017}"
N_IMAGES="${N_IMAGES:-200}"          # gallery size for exps 2 and 3
SUBSET_N="${SUBSET_N:-400}"          # exp 4 CelebA subset (>=300: 256-D projections need full rank)
PROJECTIONS="${PROJECTIONS:-pca dmsp random_orth truncate}"
SWAP_ATTACK="${SWAP_ATTACK:-inswapper}"   # inswapper (GPU) | proxy (CPU fallback)
SEED="${SEED:-0}"
OUTDIR="${OUTDIR:-./server_outputs}"
STEP="${1:-all}"

mkdir -p "$OUTDIR"

# ---------------------------------------------------------------------------
# Environment: venv on BIG_storage (home quota is too small for torch+cuda)
# ---------------------------------------------------------------------------
VENV_PATH="${VENV_PATH:-/home/gevennou/BIG_storage/face_wat}"

if [ ! -d "$VENV_PATH" ]; then
    echo "[setup] Creating face_wat in BIG_storage and installing requirements (one-time)..."
    python3 -m venv "$VENV_PATH"
fi
# shellcheck disable=SC1091
source "$VENV_PATH/bin/activate"
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r server/requirements.txt


# latseal: published on TestPyPI (not regular PyPI). A wheel dropped at
# server/latseal-*.whl takes precedence; --extra-index-url keeps latseal's
# own dependencies resolving from regular PyPI.
if ! python -c "import latseal" 2>/dev/null; then
    if compgen -G "server/latseal-*.whl" > /dev/null; then
        echo "[setup] Installing latseal wheel from server/ ..."
        python -m pip install --quiet server/latseal-*.whl
    else
        echo "[setup] Installing latseal from TestPyPI ..."
        python -m pip install --quiet -i https://test.pypi.org/simple/ \
            --extra-index-url https://pypi.org/simple/ latseal || true
    fi
fi
if python -c "import latseal" 2>/dev/null; then HAS_LATSEAL=1; else HAS_LATSEAL=0; fi
[ "$HAS_LATSEAL" = 0 ] && echo "[setup] latseal NOT importable -> experiment 4 will be skipped (see server/requirements.txt)."

# Face detection on GPU when available (5-10x faster; INSIGHTFACE_DEVICE=cpu
# to force off). feature_extractors.get_face_analysis raises if cuda is
# requested but onnxruntime cannot actually provide it — no silent fallback.
if [ -z "${INSIGHTFACE_DEVICE:-}" ] && python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    export INSIGHTFACE_DEVICE=cuda
fi
echo "[setup] INSIGHTFACE_DEVICE=${INSIGHTFACE_DEVICE:-cpu}"

# Capability check, not pip-metadata guesswork: the importable onnxruntime
# must actually ship the CUDA provider. insightface pip-depends on CPU
# 'onnxruntime', which shares the python package dir with 'onnxruntime-gpu'
# and can shadow or clobber it — so if CUDA EP is missing, wipe both and
# install the GPU build cleanly, then verify or die.
if [ "${INSIGHTFACE_DEVICE:-cpu}" = "cuda" ]; then
    ort_has_cuda='import onnxruntime, sys; sys.exit(0 if "CUDAExecutionProvider" in onnxruntime.get_available_providers() else 1)'
    if ! python -c "$ort_has_cuda"; then
        echo "[setup] Installed onnxruntime is the CPU build — replacing with onnxruntime-gpu..."
        python -m pip uninstall --quiet -y onnxruntime onnxruntime-gpu
        python -m pip install --quiet onnxruntime-gpu
        python -c "import onnxruntime; print('[setup] onnxruntime', onnxruntime.__version__, 'providers:', onnxruntime.get_available_providers())"
        python -c "$ort_has_cuda" || {
            echo "[setup] ERROR: onnxruntime-gpu still lacks CUDAExecutionProvider"
            echo "        (python/CUDA version mismatch?). Fix the env, or run with INSIGHTFACE_DEVICE=cpu."
            exit 1
        }
    fi
fi

save_outputs () {   # $1 = glob under results/analysis to copy into $OUTDIR
    cp -f results/analysis/$1 "$OUTDIR"/ 2>/dev/null || true
}

# ---------------------------------------------------------------------------
# Experiment 1 — data & environment readiness
# ---------------------------------------------------------------------------
run_exp1 () {
    echo "=============================== EXPERIMENT 1 ==============================="
    python experiments/exp1_check_data.py \
        --celeba "$CELEBA_DIR" --coco "$COCO_DIR" --subset-n "$SUBSET_N"
    save_outputs "exp1_data_check.json"
}

# ---------------------------------------------------------------------------
# Experiment 2 — landmark verifiers vs geometric ops + payload usability
# ---------------------------------------------------------------------------
run_exp2 () {
    echo "=============================== EXPERIMENT 2 ==============================="
    echo "[exp2] Generating face swaps ($SWAP_ATTACK) for the payload-usability AUC..."
    python experiments/generate_swaps.py \
        --image-dir "$CELEBA_DIR" --out-dir data/swaps_celeba \
        --attack "$SWAP_ATTACK" --max-images "$N_IMAGES" --seed "$SEED"
    echo "[exp2] Landmark verifier statistics (LIDMark AED / LampMark bit flips)..."
    python experiments/landmark_verifier_geometric.py \
        --dataset dir --image-dir "$CELEBA_DIR" --tag celeba \
        --attack-dir data/swaps_celeba --max-images "$N_IMAGES" --seed "$SEED"
    save_outputs "landmark_verifier_geometric_celeba.json"
}

# ---------------------------------------------------------------------------
# Experiment 3 — full-scope COCO: crop derivation is itself unstable
# ---------------------------------------------------------------------------
run_exp3 () {
    echo "=============================== EXPERIMENT 3 ==============================="
    python experiments/exp3_fullscope_coco.py \
        --coco "$COCO_DIR" --max-images "$N_IMAGES"
    save_outputs "exp3_fullscope_coco.json"
}

# ---------------------------------------------------------------------------
# Experiment 4 — LatentSeal: projection ablation + full-scope run
# ---------------------------------------------------------------------------
run_pipeline () {   # $1 = run label, $2 = image dir, $3 = projection
    echo "[exp4] ---- run '$1' (projection=$3, images=$2) ----"
    python pipeline.py embed --dataset dir --image-dir "$2" --self-pairs \
        --projection "$3" --seed 42
    python pipeline.py attack --attack "$SWAP_ATTACK"
    python pipeline.py extract --image-dir results/watermarked_images --out genuine.json
    python pipeline.py extract --image-dir "results/deepfakes_${SWAP_ATTACK}" --out attacked.json
    python pipeline.py compare --genuine results/vectors/genuine.json \
        --impostor results/vectors/attacked.json --protocol stored --label "${1}_stored"
    python pipeline.py compare --genuine results/vectors/genuine.json \
        --impostor results/vectors/attacked.json --protocol visible \
        --impostor-image-dir "results/deepfakes_${SWAP_ATTACK}" --label "${1}_visible"
    mkdir -p "ablation_runs/$1"
    cp -r results/scores "ablation_runs/$1/scores"
}

run_exp4 () {
    echo "=============================== EXPERIMENT 4 ==============================="
    if [ "$HAS_LATSEAL" = 0 ]; then
        echo "[exp4] SKIPPED: latseal not importable."
        return 0
    fi
    if [ ! -d data/celeba_subset ]; then
        echo "[exp4] data/celeba_subset missing — run experiment 1 first."; return 1
    fi
    for P in $PROJECTIONS; do
        run_pipeline "$P" data/celeba_subset "$P"
    done
    # Headline: whole-image watermarking on full-scope COCO singles (exp 3
    # output), plus the benign-manipulation suite (incl. crop) on that run —
    # the direct counterpart to the landmark FP rates from experiment 2.
    if [ -d data/coco_singles ]; then
        run_pipeline "fullscope_coco" data/coco_singles "pca"
        python experiments/protocol_b_benign.py \
            --attack-dir "results/deepfakes_${SWAP_ATTACK}" || true
        cp -f results/analysis/protocol_b_benign.json \
            "$OUTDIR/protocol_b_fullscope.json" 2>/dev/null || true
    else
        echo "[exp4] data/coco_singles missing — run experiment 3 first for the full-scope run."
    fi
    python experiments/exp4_collect_ablation.py
    cp -f ablation_runs/summary.json ablation_runs/summary.md "$OUTDIR"/ 2>/dev/null || true
}

# ---------------------------------------------------------------------------
case "$STEP" in
    all) run_exp1; run_exp2; run_exp3; run_exp4 ;;
    1) run_exp1 ;;
    2) run_exp2 ;;
    3) run_exp3 ;;
    4) run_exp4 ;;
    *) echo "usage: bash server/run_experiments.sh [all|1|2|3|4]"; exit 1 ;;
esac

echo ""
echo "[done] Result JSONs collected in $OUTDIR/"
ls -l "$OUTDIR" || true
