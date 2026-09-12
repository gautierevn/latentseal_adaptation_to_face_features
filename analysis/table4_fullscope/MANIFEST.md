# Table 4 (lgw-protb) evidence — full-scope binding/fragile comparison

Reproduced 2026-09-12 on Grid5000 (`abacus26-1`), COCO train2017 singles,
$n{=}1{,}972$ genuine images. Produced by `server/run_table4.sh`
(`experiments/protocol_b_benign.py` + `experiments/protocol_b_rethreshold.py`).
The values below are the measured numbers reported in Table `lgw-protb` of
`main_icassp.tex` / `main_journal.tex` / `main.tex`.

## Per-file mapping

| File | Backs | Measured |
|---|---|---|
| `protocol_b_benign_base.json` | Table 4 benign-FAR rows (Fragile / Binding) | `n_images=1972`, thresholds at 1% FAR on clean genuine; binding FAR single-digit except blur-r2 39.43% and JPEG q50 5.78% |
| `protocol_b_benign_inswapper.json` | inswapper miss-rate row | fragile 97.52% / binding 0.16%, n=1936 |
| `protocol_b_benign_simswap.json` | SimSwap miss-rate row | 98.36% / 0.94%, n=1953 |
| `protocol_b_benign_infoswap.json` | InfoSwap miss-rate row | 98.85% / 0.29%, n=693 (MTCNN coverage caveat) |
| `protocol_b_benign_stargan.json` | StarGAN-v2 miss-rate row | 97.49% / 0.33%, n=1953 |
| `protocol_b_benign_uniface.json` | UniFace miss-rate row | 98.52% / 50.39%, n=1953 |
| `protocol_b_rethreshold_pct1_0_calib-jpeg_q90+resize_075+brightness_0.8+brightness_1.2+contrast_0.8+contrast_1.2+crop_090+jpeg_q50.json` | Calibration-sensitivity paragraph | recalibrated threshold (clean + benign, incl. jpeg_q50): fragile 97.8–99.0%; binding 0.2–1.6% for four generators, 65.5% for UniFace |

## Companion diagnostic (not in this directory)

UniFace's high binding miss is explained by its swaps mostly not changing
identity: median ArcFace cosine 0.742 between original and swapped face over
$n{=}1{,}943$ matched pairs, 97.3% above the identity-change threshold
(`experiments/diagnose_fullscope_swap.py`). Reported in the paper's UniFace
caveat.

## Repro

```bash
bash server/run_table4.sh      # steps 1-6; see header for env-var knobs
```
