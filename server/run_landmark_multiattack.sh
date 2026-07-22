#!/usr/bin/env bash
# =============================================================================
# server/run_landmark_multiattack.sh — extend Table lgw-exp2 (main.tex) to all
# five face-swap generators via experiments/landmark_verifier_geometric.py's
# multi --attack-dir support: the 28-transform benign/geometric sweep runs
# ONCE and is reused across every attack dir, instead of once per generator.
#
# Prereqs:
#   - results/watermarked_images populated (pipeline.py embed)
#   - server_bundle/results/deepfakes_{simswap,infoswap,stargan,uniface}
#     populated (server_attack.py, via the bundle from create_server_bundle.py)
#   - results/deepfakes_inswapper populated, if using --include-inswapper
#
# Usage:
#   bash server/run_landmark_multiattack.sh                  # 4 newer generators, n=2000
#   bash server/run_landmark_multiattack.sh --include-inswapper
#   MAX_IMAGES=500 bash server/run_landmark_multiattack.sh   # smaller/faster run
#   bash server/run_landmark_multiattack.sh --reuse-from \
#       results/analysis/landmark_verifier_geometric_inswapper.json
#     # skips the expensive transform sweep entirely (attack-independent) and
#     # reuses it from any prior run's JSON with matching dataset/seed/img-size/
#     # max-images -- only gallery templates + the attack-dir comparison itself
#     # get recomputed, ~24x less detection work for a 4-generator sweep.
#
# INSIGHTFACE_DEVICE is hardcoded to cuda below (landmark detection is CPU by
# default otherwise — a silent 5-10x slowdown, see ERRORS.md). Override by
# exporting INSIGHTFACE_DEVICE=cpu yourself before calling this script.
#
# Outputs: results/analysis/landmark_verifier_geometric_{simswap,infoswap,
# stargan,uniface[,inswapper]}.json, copied to $OUTDIR.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."     # repo root

MAX_IMAGES="${MAX_IMAGES:-2000}"
OUTDIR="${OUTDIR:-./server_outputs}"
INCLUDE_INSWAPPER=0
REUSE_FROM="${REUSE_FROM:-}"
while [ $# -gt 0 ]; do
    case "$1" in
        --include-inswapper) INCLUDE_INSWAPPER=1; shift ;;
        --reuse-from)        REUSE_FROM="$2"; shift 2 ;;
        --reuse-from=*)      REUSE_FROM="${1#*=}"; shift ;;
        *) echo "usage: $0 [--include-inswapper] [--reuse-from <json>]"; exit 1 ;;
    esac
done

mkdir -p "$OUTDIR"

# --- venv: same one run_experiments.sh / run_paper_experiments.sh use -------
VENV_PATH="${VENV_PATH:-/home/gevennou/BIG_storage/face_wat}"
if [ ! -d "$VENV_PATH" ]; then
    echo "[setup] venv missing — creating $VENV_PATH ..."
    python3 -m venv "$VENV_PATH"
fi
# shellcheck disable=SC1091
source "$VENV_PATH/bin/activate"
python -m pip install --quiet -r server/requirements.txt

# --- GPU: hardcoded default so it's never forgotten (5-10x on this script) --
export INSIGHTFACE_DEVICE="${INSIGHTFACE_DEVICE:-cuda}"
echo "[setup] INSIGHTFACE_DEVICE=$INSIGHTFACE_DEVICE"

ATTACK_DIRS=(
    server_bundle/results/deepfakes_simswap
    server_bundle/results/deepfakes_infoswap
    server_bundle/results/deepfakes_stargan
    server_bundle/results/deepfakes_uniface
)
[ "$INCLUDE_INSWAPPER" = 1 ] && ATTACK_DIRS+=(results/deepfakes_inswapper)

# fail fast with a clear message rather than relying on the python script's
# per-dir "not found" warning after already committing to a 1h+ run
missing=0
for d in "${ATTACK_DIRS[@]}"; do
    if [ ! -d "$d" ]; then
        echo "[!] missing attack dir: $d"
        missing=1
    fi
done
[ "$missing" = 1 ] && { echo "[!] fix the paths above (or drop --include-inswapper) before running."; exit 1; }

PY_ARGS=(--max-images "$MAX_IMAGES" --attack-dir "${ATTACK_DIRS[@]}")
if [ -n "$REUSE_FROM" ]; then
    [ -f "$REUSE_FROM" ] || { echo "[!] --reuse-from file not found: $REUSE_FROM"; exit 1; }
    PY_ARGS+=(--reuse-transforms-from "$REUSE_FROM")
fi

echo "[*] max-images=$MAX_IMAGES, attack dirs: ${ATTACK_DIRS[*]}${REUSE_FROM:+, reusing transforms from $REUSE_FROM}"
python experiments/landmark_verifier_geometric.py "${PY_ARGS[@]}"

for tag in simswap infoswap stargan uniface; do
    f="landmark_verifier_geometric_${tag}.json"
    cp -f "results/analysis/$f" "$OUTDIR/" && echo "[saved] $OUTDIR/$f"
done
if [ "$INCLUDE_INSWAPPER" = 1 ]; then
    f="landmark_verifier_geometric_inswapper.json"
    cp -f "results/analysis/$f" "$OUTDIR/" && echo "[saved] $OUTDIR/$f"
fi
echo "[done] JSONs in $OUTDIR/"
