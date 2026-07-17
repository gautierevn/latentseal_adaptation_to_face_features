# LatentSeal × Face Features

Watermark face-recognition feature vectors (ArcFace, and an extension point for
AdaFace) into images with [LatentSeal](https://test.pypi.org/simple/latseal),
then stress-test survival of that watermark under face-swap / deepfake attacks.

Two independent parts of this repo:

| Part | Files | Needs real models? |
|---|---|---|
| **Synthetic metric-critique study** | `main.py`, `evaluate.py`, `baseline.py`, `metrics.py`, `projections.py` | No — pure numpy/torch simulation. Run `python main.py` out of the box. |
| **Real-image pipeline** | `pipeline.py`, `feature_extractors.py`, `attacks.py`, `create_server_bundle.py`, `generate_comparison_report.py` | Yes — LatentSeal, InsightFace, real face images. |

The rest of this README covers the real-image pipeline, since that's the part
with moving parts to reproduce.

## Install

```bash
pip install -r requirements.txt
pip install -i https://test.pypi.org/simple/ latseal   # separate index, pin a version once verified
```

Optional, only for the FLUX.1-dev attack (`pipeline.py attack --attack flux`):

```bash
pip install "diffusers>=0.30.0" "transformers>=4.40.0" "accelerate>=0.28.0" "bitsandbytes>=0.43.0"
```

The SimSwap attack and full-precision FLUX are server-only (see
[Server-side attacks](#server-side-attacks-heavy-gpu) below).

## The pipeline: 4 independent stages

Each stage reads only the previous stage's on-disk output under `results/`, so
you can re-run any one stage — try a new attack, swap the projection method,
re-extract after a LatentSeal version bump — without repeating the others.

```
1. embed    dataset image -> face features -> project to S^255 -> LatentSeal watermark
2. attack   watermarked images -> attacked images                  (no scoring)
3. extract  any image dir -> LatentSeal detect() -> vectors        (no comparison)
4. compare  extracted vectors vs. ground truth -> cosine + full metric suite
```

```bash
# 1. Embed: LFW dataset, ArcFace features, PCA projection (best from the synthetic study)
python pipeline.py embed --dataset lfw --n-ids 50 --imgs-per-id 3 \
    --extractor arcface --projection pca

# 2. Attack: pick one (or run several to compare)
python pipeline.py attack --attack proxy       # crude paste, no extra deps, fast sanity check
python pipeline.py attack --attack inswapper   # real GAN face swap (downloads ~500 MB once)
python pipeline.py attack --attack flux        # FLUX.1-dev diffusion inpaint (downloads ~12 GB once, needs GPU)

# 3. Extract: LatentSeal watermark from both the untouched and the attacked images
python pipeline.py extract --image-dir results/watermarked_images
python pipeline.py extract --image-dir results/deepfakes_inswapper

# 4. Compare: two protocols
#    stored  = cos(z_stored, z_extracted)                    -- needs a trusted vector DB
#    visible = cos(z_extracted, project(face_currently_in_image)) -- no DB, self-consistency
python pipeline.py compare \
    --genuine results/vectors/watermarked_images.json \
    --impostor results/vectors/deepfakes_inswapper.json \
    --protocol stored --label inswapper_stored

python pipeline.py compare \
    --genuine results/vectors/watermarked_images.json \
    --impostor results/vectors/deepfakes_inswapper.json \
    --protocol visible --label inswapper_visible \
    --genuine-image-dir results/watermarked_images \
    --impostor-image-dir results/deepfakes_inswapper
```

`compare` prints the full metric suite (`metrics.py`: TPR@FPR, pAUC, EER,
d-prime, Δcos, angular RMSE) and saves it plus the raw score arrays to
`results/scores/<label>.json` / `<label>_{genuine,impostor}.npy`.

Once you've run `compare` for the conditions you care about (see the labels
`generate_comparison_report.py` expects in its `CONDITIONS` dict), build the
final report:

```bash
python generate_comparison_report.py   # -> results/report/comparison_report.md + plots
```

## Code map: what talks to what, and what to edit

`pipeline.py` is the only file that imports the others — the modules below it
don't know about each other. That's what makes each one independently
swappable: change one, and everything upstream/downstream of it in the
`results/` on-disk contract keeps working unmodified.

```
pipeline.py   (CLI: embed / attack / extract / compare)
 │
 ├─ embed    → feature_extractors.py  (ArcFace / AdaFace)         → 512-D face vector
 │           → projections.py        (truncate/random_orth/      → 256-D unit vector
 │                                     half_sum/pca/dmsp)
 │           → latseal.embed()                                   → watermarked image
 │
 ├─ attack   → attacks.py             (Inswapper/FLUX/Proxy/      → attacked image
 │                                     SimSwap-stub)
 │
 ├─ extract  → latseal.detect()                                  → extracted 256-D vector
 │
 ├─ compare  → projections.py (protocol=visible only, re-projects the
 │             face currently in the image)
 └─ compare  → metrics.py             (evaluate_all: TPR@FPR, pAUC,
                                        EER, d-prime, Δcos...)

create_server_bundle.py, generate_comparison_report.py: standalone scripts,
NOT imported by pipeline.py — they only read/write files under results/.
```

**Quick lookup — "I want to change X, where do I edit?"**

| Want to change... | Edit | Notes |
|---|---|---|
| The face-feature backbone (ArcFace → AdaFace, etc.) | `feature_extractors.py` | Subclass `BaseFeatureExtractor`, register in `FEATURE_EXTRACTORS`. `--extractor <name>` picks it up automatically in `embed` and in `compare --protocol visible`. `arcface` is implemented; `adaface` is a registered stub that raises `NotImplementedError` — see the class docstring for what's needed to finish it. Nothing else needs touching. |
| How the 512-D face vector maps onto LatentSeal's 256-D sphere | `projections.py` | Subclass `BaseProjection`, register in `PROJECTIONS`. `--projection {truncate, random_orth, half_sum, pca, dmsp, dmsp_soft}` picks it up in `embed` (fit + save `projection.pkl`) and in `compare --protocol visible` (loads it back). `pca` is the current recommended default — see `projections.py`'s docstrings and `main.py --critique` for why. Shared with the synthetic study (`baseline.py`/`evaluate.py`) — changes here affect both. |
| Which dataset gets embedded | `pipeline.py`: `_load_lfw` / `_load_image_dir` | Both just need to return `[(identity, PIL.Image), ...]`. Add a new loader + a new `--dataset` choice in `cmd_embed` to support e.g. CelebA-HQ; nothing downstream (`attack`/`extract`/`compare`) needs to know which dataset was used. |
| An attack (add a new one, or tweak an existing one) | `attacks.py` (the attack class) + `pipeline.py`'s `cmd_attack` (one `elif` branch wiring it up) | **Gotcha:** `create_server_bundle.py` ships its own self-contained copy of the SimSwap/FLUX attack logic (the `SERVER_ATTACK_PY` string) for server-side runs — it does **not** import `attacks.py`, so a fix there must be mirrored manually if it also applies server-side. |
| The decision metric / what "genuine vs. attacked" means numerically | `metrics.py` | Consumed by `pipeline.py compare`, `baseline.py compare_all` (synthetic study), and `generate_comparison_report.py` — a new metric added to `evaluate_all()`'s returned dict shows up in all three automatically. |
| What the final write-up reports | `generate_comparison_report.py` | Reads `results/scores/<label>_{genuine,impostor}.npy` (written by `pipeline.py compare`) + `baseline.py.SOTA_BASELINES` for the literature comparison rows. |

## Research experiments (`experiments/` + `docs/research/`)

Ongoing research directions, each with a design doc and a runnable script that
consumes the pipeline's `results/` artifacts (outputs land in `results/analysis/`):

| Direction | Doc | Scripts |
|---|---|---|
| 1. LatentSeal as a noisy identity channel — capacity, and where re-ID is lost (projection vs channel) | `docs/research/direction1_channel_capacity.md` | `experiments/channel_capacity.py`, `experiments/learned_projection.py` |
| 2. Protocol B (database-free detection) — benign-manipulation false-alarm surface | `docs/research/direction2_protocol_b_benign.md` | `experiments/protocol_b_benign.py` |
| 3. Geometric failure of landmark-referenced verifiers (LampMark/LIDMark) — the case for whole-image marks | `docs/research/direction3_landmark_geometric_failure.md` | `experiments/landmark_verifier_geometric.py`, `experiments/generate_swaps.py`, `experiments/exp3_fullscope_coco.py`; full 4-experiment server protocol: `server/run_experiments.sh` (see doc §Server protocol) |
| 4. Landmark-detector robustness measured directly (InsightFace-106 vs FAN-68, LIDMark's own detector) — degradation jitter + effective-face-size sweep, frame held fixed | — | `experiments/detector_robustness.py` (needs `pip install face-alignment` for the FAN backend) |
| 5. How big are faces in real photos — WIDER FACE ground-truth size distribution vs the 128/256 px crops LampMark/LIDMark train on | — | `experiments/face_size_stats_wider.py` (auto-downloads the 3.5 MB annotation zip) |
| 6. Square-region watermarking reveals itself — blind residual-energy localization of a face-crop mark pasted into a full image, vs whole-image embedding | — | `experiments/local_mark_detectability.py` (uses `latseal` as a conservative proxy embedder) |
| 7. Landmark match ≠ identity — AED (deployed + Umeyama-realigned) vs ArcFace cosine on the same swap/benign pairs | — | `experiments/landmark_identity_decoupling.py` (needs swaps from `experiments/generate_swaps.py`, same seed) |

## Server experiments (Grid5000)

`bash server/run_experiments.sh [all|1|2|3|4]` runs the direction-3 study end
to end on a fresh clone (venv setup included): data checks, the landmark-
failure experiments on CelebA, the full-scope COCO study, and the LatentSeal
projection ablation. See `docs/research/direction3_landmark_geometric_failure.md`
§Server protocol. `latseal` is auto-installed from TestPyPI (a wheel dropped
in `server/` takes precedence); experiment 4 is skipped if neither works.

## Server-side attacks (heavy GPU)

SimSwap and full-precision FLUX need more VRAM than a typical local GPU. After
running `pipeline.py embed`:

```bash
python create_server_bundle.py     # zips watermarked images + a self-contained attack script
scp server_bundle.zip user@server:/path/
# on the server: unzip, pip install -r requirements_server.txt, bash run.sh
```

## `results/` layout (gitignored — fully regenerable)

```
results/
  watermarked_images/*.png     # stage 1 output
  gallery_images/*.png         # one image per identity, for Rank-1 re-ID
  wm_metadata.json             # canonical vector store: filename -> z_stored, bbox, identity, secret_key
  gallery_meta.json, gallery_proj.npy, gallery_ids.npy
  projection.pkl               # the fitted projection object (whatever --projection was used)
  run_config.json              # extractor/projection/secret_key used for this embed run
  deepfakes_<attack>/*.png     # stage 2 output, one dir per attack
  vectors/<dir>.json           # stage 3 output, one file per extracted image directory
  scores/<label>.json          # stage 4 output: metrics
  scores/<label>_{genuine,impostor}.npy
```

## Notes

- `main.py --critique` prints the argument for why AUC/TPR@1% are misleading
  metrics for this problem, and why this repo reports TPR@FPR≤0.1%/0.01%,
  pAUC, d-prime, and Rank-1 re-ID instead. See `report.md` for the literature
  survey these numbers are compared against.
- `latseal` is installed from TestPyPI, not the main PyPI index — pin a
  version once you've confirmed it works for you.
