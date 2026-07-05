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

## Swapping methods

**Face feature extractor** (point of comparison in stage 4, and what stage 1
embeds): `--extractor arcface` (implemented) or `--extractor adaface`
(registered extension point, currently raises `NotImplementedError` — see
`feature_extractors.py` for what's needed to finish it). Add a new backbone by
subclassing `BaseFeatureExtractor` and registering it in
`FEATURE_EXTRACTORS`.

**Vector projection** (512-D face embedding → LatentSeal's 256-D unit
hypersphere): `--projection {truncate, random_orth, half_sum, pca, dmsp,
dmsp_soft}` — see `projections.py` for the tradeoffs of each (the synthetic
study in `main.py --critique` and `evaluate.py` walks through why `pca` is
currently the recommended default). Add a new method by subclassing
`BaseProjection` and registering it in `PROJECTIONS`.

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
