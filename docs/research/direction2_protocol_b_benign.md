# Direction 2 — Protocol B (database-free detection) and its benign failure surface

## Research question

Protocol B scores `cos(z_extracted, z_visible)` — the watermark payload
against the *face currently visible in the image*, re-embedded and re-projected
at verification time. It needs **no stored-vector database**, which makes it
strictly more deployable than the stored-lookup protocols the literature
assumes (LampMark, LIDMark, etc. all compare against a trusted reference).

The untested risk: **benign manipulations that move `z_visible` without any
forgery**. A beautification filter, heavy JPEG, or a crop changes the visible
face's ArcFace embedding while leaving the watermark intact — Protocol A is
immune to this by construction, Protocol B is not. If Protocol B's false-alarm
rate explodes under the transformations social platforms apply *by default*,
it is not deployable; if it holds, "database-free proactive deepfake detection
with honest low-FPR evaluation" is a headline claim no surveyed method makes.

## Method (`experiments/protocol_b_benign.py`)

1. Take the watermarked images from a pipeline `embed` run (ground truth: all
   authentic, none attacked).
2. Apply a suite of benign perturbations, PIL-only so no new dependencies:
   - JPEG re-compression (quality 90 / 70 / 50)
   - Gaussian blur (radius 1 / 2)
   - Down-up resizing (75%, 50%)
   - Brightness ±20%, contrast ±20%
   - Center-crop to 90% + resize back (simulates platform smart-crop)
3. For every image × perturbation, compute BOTH protocols:
   - A: `cos(z_stored, z_extracted)` — the control (should degrade only via
     watermark damage)
   - B: `cos(z_extracted, z_visible)` — the hypothesis under test (degrades
     via watermark damage AND visible-embedding drift)
4. Calibrate a threshold per protocol on the *clean* genuine scores at a
   target percentile (default 1%, mirroring `baseline.calibrate_threshold`),
   then report per perturbation: mean±std score, score drop vs clean, and the
   **benign false-alarm rate** (fraction of authentic-but-perturbed images
   flagged fake).
5. Face-detection failures on perturbed images are counted separately — in
   deployment those are also effectively false alarms for Protocol B (no
   visible face ⇒ no score), so both numbers matter.

Optionally pass `--attack-dir results/deepfakes_<attack>` to print the miss
rate on genuinely attacked images under the same thresholds, so the
false-alarm numbers have context.

## How to run

```bash
# Prereq: pipeline.py embed has been run (needs results/watermarked_images,
# wm_metadata.json, projection.pkl, run_config.json)
python experiments/protocol_b_benign.py
python experiments/protocol_b_benign.py --attack-dir results/deepfakes_proxy
python experiments/protocol_b_benign.py --percentile 0.1     # stricter calibration
```

Outputs go to `results/analysis/protocol_b_benign.json`.

## Decision criteria

- **B false-alarm rate ≈ A false-alarm rate across the suite** → Protocol B
  survives platform-realistic transformations → write it up as the headline
  contribution.
- **B fails on specific perturbations** (e.g. only at JPEG q50 + blur) → map
  the failure surface; a hybrid protocol (B with A fallback when a database
  entry exists) or a drift-tolerant threshold may recover it. The breakdown
  analysis is a contribution either way.
- Watch the face-detection failure column: if perturbations kill detection
  before they kill the score, the binding constraint is the detector
  (`feature_extractors.py`), not the protocol.

## Follow-ups not covered by the script (yet)

- Adversarial edge: attribute-editing attacks that shift identity *slightly*
  (age/makeup GANs) — sits between benign and full swap; needs an attack
  implementation in `attacks.py` first.
- Beautification-filter perturbations (bilateral smoothing, eye enlargement)
  need either OpenCV implementations or a filter-app dataset; the current
  PIL-only suite is the lower bound of what platforms do.
- Threshold transfer: calibrate τ on one dataset, test on another (does the
  1%-percentile threshold generalize across image resolutions?).
