# Direction 3 — The geometric failure of landmark-referenced watermarks (LampMark, LIDMark)

## Claim under test

LampMark and LIDMark verify authenticity by comparing a landmark template
recovered from the watermark against landmarks **re-detected from the image
under inspection**. Both templates live in *frame-normalized pixel
coordinates*. Therefore any operation that changes the coordinate frame —
crop, rotation, padding, aspect-ratio change, or simply re-cropping the face
with a different detector margin — moves the re-detected landmarks relative to
the embedded template **without touching a single facial pixel**. The
detection statistic cannot distinguish "landmarks moved because the face was
swapped" from "landmarks moved because the frame moved".

This is not a robustness gap that better training closes: geometric ops
corrupt the **reference**, not the channel. A hypothetically crop-robust
decoder that recovers the payload perfectly still fails, because the
recomputed side of the comparison changed. The fix has to be architectural —
a geometry-invariant reference — which is exactly what an identity-embedding
reference over the whole image (this repo's approach) provides.

## Evidence from the released code (reviewed 2026-07-08)

Both official repositories confirm the paper-level gaps recorded in
`docs/literature/concurrent_methods_datasets.md` at the code level.

### LIDMark (`vpsg-research/LIDMark`)

- **Verifier**: `tester.py` re-detects 68 landmarks with the `face_alignment`
  FAN detector (`fa.get_landmarks(img_manipulated_np)`); `utils.py:
  calculate_metrics` computes AED as
  `torch.norm(decoded_landmarks_pixels - gt_landmarks_pixels)` averaged over
  points, after multiplying [0,1]-normalized coordinates by `img_size`.
  Decision threshold: **3.24 px AED at 256×256** (paper).
- **Distortion pool** (`model/distortions.py`, exhaustive): `Identity`,
  `Resize` (down-up, **restores original dimensions**), `GaussianBlur`,
  `MedBlur`, `JpegTest`, `JpegMask`. **No crop, rotation, translation,
  affine, perspective, or flip exists anywhere in the file.** Every tested
  distortion is coordinate-frame-preserving by construction.
- **Fixed-frame assumption**: images enter the pipeline pre-cropped
  (CelebA-HQ) at exactly the embedding resolution; there is no code path from
  a full photograph to the face crop. Embed frame ≡ verify frame is assumed,
  never established.
- Curiosity worth flagging: the training `ImageDataset` applies
  `Resize(1.1·S)` + `RandomCrop(S)` — which would desynchronize the
  precomputed landmark payloads (`.npy`) from the pixels unless landmarks are
  recomputed post-crop (not visible in the code we inspected). Either way,
  the *test-time* pool definitively contains no geometric op.

### LampMark (`wangty1/LampMark`)

- **Landmarks**: per the README, "the landmarks with 106 points are extracted
  via Face++ with paid services" — the verifier depends on a commercial
  third-party API being reachable and version-stable. Watermarks are shipped
  as precomputed `.npy` files keyed by filename; the construction
  (normalize → PCA → binarize → Rule-30 CA) is not in the repo at all, so
  the released code **cannot recompute a watermark for a new image**.
- **Manipulation pool** (`model/common_manipulations.py`, exhaustive):
  `Identity`, `Dropout`, `Resize` (restores dimensions), `GaussianNoise`,
  `GaussianBlur`, `SaltPepper`, `MedBlur`, `Brightness`, `Contrast`,
  `Saturation`, `Hue`, four JPEG variants. **No coordinate-frame-changing
  operation.**
- Detection = similarity between the recovered bits and bits recomputed from
  the suspect image's landmarks. Frame-normalized coordinates feed a PCA
  projection fitted on CelebA-HQ geometry, then a **sign binarization** —
  so coefficients near zero flip under sub-pixel coordinate shifts. A crop
  shifts *every* coordinate coherently.

## The arithmetic of failure (LIDMark's 3.24 px threshold)

Let S = 256 be the verifier frame, u = x/W a landmark's normalized
x-coordinate. Granting the decoder **perfect payload recovery** (generous —
real decoders trained only on blur/JPEG also degrade):

- **One-sided crop of fraction f** (platform sliver-crop, subject
  recentering): displacement = `S·f·(1−u)/(1−f)` px. Averaged over a centered
  face (⟨1−u⟩ ≈ 0.5), AED ≈ **S·f/2 ≈ 128·f**. The 3.24 px threshold is
  crossed at **f ≈ 2.5%** — a 6-pixel sliver off a 256 px image.
- **Center crop keeping k** (zoom): displacement =
  `S·((1−k)/k)·|u−½|` per axis. The mild `crop_090` already in this repo's
  Protocol-B benign suite (k = 0.9, ⟨|u−½|⟩ ≈ 0.15) gives ≈ 4.3 px per axis,
  ≈ **6 px AED — 2× threshold**. Instagram's 1:1→4:5 conversion (k = 0.8 on
  width) gives ≈ 10 px on x alone — **3× threshold**.
- **Rotation by θ** (phone auto-straighten, typically 1–4°): displacement =
  r·θ for a landmark at radius r from center. With ⟨r⟩ ≈ 60 px at 256²,
  AED ≈ 1.05·θ° px: **≈ 3–4° crosses the threshold**, before accounting for
  the implicit crop-and-zoom that straightening applies.
- **Padding p px** (screenshot UI chrome, story/meme borders): a top pad of
  p rescales and shifts every y-coordinate by `p·(S−y)/(S+p)`; p = 24 px
  gives ≈ **11 px AED — 3.4× threshold**.

LampMark has no published per-op threshold, but its detection signal *is* the
bit flips that manipulations induce; if benign crops flip bits at the same
rate face swaps do, AUC on realistic traffic collapses regardless of where
the threshold sits. The experiment below measures exactly that flip rate.

## The realistic failure scenario

**No attacker required — deployment alone breaks it.** In the wild the
verifier receives a full photograph, not the 256×256 CelebA-HQ-style crop the
mark was embedded in. It must re-derive the face crop with whatever detector
it has. A different detector, margin convention, or box jitter yields a
different coordinate frame than the embedder's — the desync above, at zero
platform edits, on 100% of traffic. Neither repo contains the
full-photo → crop code path, so this failure is invisible in both papers.

**The reposted photo (benign FP cascade).** A watermarked photo is posted to
Instagram (4:5 crop), screenshotted (UI chrome padding), re-cropped freehand,
auto-straightened by Google Photos (~2–3°), and re-shared via WhatsApp
(resize + JPEG — the only steps these methods survive). Every face pixel is
authentic. LIDMark reads AED ≫ 3.24 px → "TAMPERED", and its region-level
localization will confidently label facial components as manipulated on an
authentic image. LampMark's recomputed bits diverge → "fake".

**The deniability attack (adversarial direction).** An attacker swaps the
face in a watermarked image, then applies any mild geometric op before
distribution. The deployer now has two options, both losing:

1. *Keep the published threshold* → every benignly-cropped authentic image
   also flags → positives carry no evidential weight. At realistic base
   rates (geometric ops on most reshared media vs. rare swaps), the
   positive predictive value of a "fake" verdict approaches zero — the
   attacker gets deniability for free.
2. *Add geometric normalization* (re-align the face to a canonical frame
   before verifying) → the re-alignment is driven by the **observed**
   landmarks, so a swapped face is also normalized toward the canonical
   template — and face swaps preserve pose/expression by design, so
   re-alignment shrinks exactly the AED signal detection relies on. The
   resampling also feeds the fixed decoder inputs it was never trained on.

## Why this argues for whole-image watermarking

Two separable arguments, matching this repo's design:

1. **Reference invariance.** LatentSeal-style verification compares identity
   *embeddings* (ArcFace), not frame coordinates. The recognition pipeline
   internally detects and canonically aligns the face, so the reference is
   approximately invariant to crop/rotation/padding by construction — the
   same reason face recognition works on arbitrary crops. Geometric ops can
   still damage the *channel* (watermark bits), but channel synchronization
   under geometry is a classical, solvable watermarking problem; an
   invariant reference makes it the *only* problem. For landmark methods the
   reference itself is frame-bound — unfixable without abandoning the design.
2. **Spatial coverage.** A mark confined to an aligned face crop dies with
   that crop's frame and is blind to edits outside the landmark hull
   (background splices, context edits). A whole-image mark with spatial
   redundancy survives any crop that keeps enough marked area, and keeps
   non-face tampering in scope.

Honest caveat to carry into the write-up: this repo's own channel robustness
to geometric ops must be measured under the same suite (Direction 2's
`crop_090` is the start). The claim is not "LatentSeal survives all crops" —
it is "an identity-embedding reference makes geometric robustness a channel
property you can engineer, whereas a landmark reference makes it a semantic
contradiction you cannot."

## Method (`experiments/landmark_verifier_geometric.py`)

The failure lives entirely on the **verifier/reference side**, so it can be
measured faithfully without either method's trained weights, granting them a
best-case decoder (perfect payload recovery under every transform):

1. For each face image (default: this repo's `results/watermarked_images`;
   any face gallery works — watermark pixels are irrelevant to the
   statistic), detect 106 landmarks with InsightFace buffalo_l
   (`landmark_2d_106` — the same 106-point scheme as LampMark's Face++
   source; already a repo dependency). Freeze them as the embedded template.
2. Apply a transform suite aligned with the LatentSeal paper's robustness
   table, so "LatentSeal survives op X" and "the landmark verifier
   false-positives on op X" are measured on the same operations:
   non-geometric **controls** (JPEG 50/40, Gaussian blur r2/r5, Gaussian
   noise σ10, down-up resize 50%, brightness/contrast/saturation 0.5 & 1.5,
   hue ±0.1 — the papers' own benign envelope) and **realistic geometric
   ops** (5% sliver crop, 90% center crop, Instagram 4:5, 16:9 thumbnail,
   rotation 2/4/5/10/90°, horizontal flip, perspective 0.3/0.5, 24 px
   UI-chrome padding), each followed by a resize back to the verifier
   frame, mimicking both pipelines' fixed-size input.
3. Re-detect landmarks and compute both verifier statistics:
   - **LIDMark**: AED in px vs the frozen template; flag rate against the
     paper's 3.24 px threshold.
   - **LampMark**: fit PCA on the gallery's frame-normalized landmark
     vectors (mimicking the training-free CelebA-HQ construction), sign-
     binarize to `--n-bits` bits, report the bit-flip fraction per transform.
4. Optionally `--attack-dir results/deepfakes_<attack>` (matching filenames)
   computes the same statistics for genuine face swaps, so the geometric-op
   numbers can be compared directly against the signal detection depends on.

Detection failures after a transform are counted separately — in deployment
they are verification failures too.

## How to run

```bash
# Locally — any face gallery works; defaults to results/watermarked_images
python experiments/landmark_verifier_geometric.py
python experiments/landmark_verifier_geometric.py --dataset lfw --max-images 500
python experiments/landmark_verifier_geometric.py --attack-dir results/deepfakes_proxy
```

Outputs go to `results/analysis/landmark_verifier_geometric_<tag>.json`.

## Server protocol (Grid5000): `server/run_experiments.sh`

The full study runs on the server from a fresh clone — `bash
server/run_experiments.sh [all|1|2|3|4]` creates `.venv`, installs
`server/requirements.txt`, and collects every result JSON into
`server_outputs/`. Dataset paths are env-var overridable (`CELEBA_DIR`,
`COCO_DIR`); defaults point at the Rennes storage mounts.

1. **Data & environment readiness** (`experiments/exp1_check_data.py`):
   CelebA/COCO readable, CUDA visible, `latseal` importable (auto-installed
   from TestPyPI: `pip install -i https://test.pypi.org/simple/
   --extra-index-url https://pypi.org/simple/ latseal`; a wheel at
   `server/latseal-*.whl` takes precedence; without either, only experiment 4
   is skipped). Builds `data/celeba_subset` (symlinks) for experiment 4.
2. **Landmark verifiers vs realistic geometry + payload usability**
   (`experiments/generate_swaps.py` + `landmark_verifier_geometric.py
   --attack-dir`): reproduces the papers' benign robustness, shows the
   geometric flag-rate explosion, and reports the pair of AUCs —
   swap-vs-benign under the *papers'* benign set vs under a *realistic*
   benign set. The papers report payload BER but never test whether the
   payload can assert "the face was altered" rather than "this is not the
   original image"; the real-world AUC is exactly that test. (6-image local
   smoke run: AUC 1.00 → 0.70, swap AED 7.8 px inside the benign-crop
   6.4–26 px range.)
3. **Full-scope reality check** (`experiments/exp3_fullscope_coco.py`):
   CelebA/LFW-style aligned crops assume the verifier receives the exact
   embedding-time frame. On COCO val2017: a single-face filter pass, then
   JPEG/resize degradations → re-detection. Measures detector failure rate,
   bbox shift, and the AED between the crop frame derived from the clean vs
   degraded detection — if crop re-derivation alone crosses 3.24 px, the
   landmark design can't reach its assumed operating point in the wild.
   Also reports face-area fraction (a face-crop watermark covers a sliver
   of a real photo). The kept singles land in `data/coco_singles` for
   experiment 4.
4. **LatentSeal proposal + ablation** (pipeline runs archived to
   `ablation_runs/`, summarized by `experiments/exp4_collect_ablation.py`):
   full embed → inswapper → extract → compare over the projection ablation
   (`pca`, `dmsp`, `random_orth`, `truncate`; extend via `PROJECTIONS` env
   var — extractor ablation beyond ArcFace waits on the AdaFace stub in
   `feature_extractors.py`), plus the headline whole-image run on the COCO
   singles and the benign suite (`protocol_b_benign.py`, includes crop) as
   the direct counterpart to experiment 2's landmark false-positive rates.
   Uses `pipeline.py embed --self-pairs` (added for one-image-per-identity
   corpora).

## Decision criteria

- **Controls reproduce their claims** (AED ≪ 3.24 px, flip rate ≈ 0 under
  JPEG/blur/resize) **and geometric ops blow past threshold** → the failure
  scenario is validated end-to-end and quotable with numbers: "operation X,
  applied by default by platform Y, produces a Z× threshold violation with
  zero pixels manipulated."
- **Geometric AED ≈ swap AED** (with `--attack-dir`) → the stronger claim:
  the decision statistic has no separation between cropped-authentic and
  swapped, i.e. chance-level ROC on realistic traffic.
- If controls do NOT reproduce (large detector jitter under blur/JPEG), the
  interesting finding is that the 3.24 px budget is largely consumed by
  landmark-detector noise alone — report that instead; it is a different
  fragility of the same design.

## Caveats

- InsightFace's 106-point detector stands in for FAN-68 (LIDMark) and
  Face++ 106 (LampMark). The statistic measured is verifier-side geometric
  displacement; the detector brand is second-order, but say so when citing.
- Perfect payload recovery is granted under every transform. Real systems
  are strictly worse: their decoders were trained on blur/JPEG only, and the
  papers report no geometric robustness for the channel either.
- The 3.24 px threshold is resolution-specific (256²); the script defaults
  to that frame.
- LampMark's exact PCA basis and Rule-30 keystream are unreleased; the
  gallery-fitted PCA + sign binarization here mirrors the construction, and
  bit-flip *rates* (not absolute bit values) are the quantity of interest.

## Sources

- [LIDMark repo](https://github.com/vpsg-research/LIDMark) — `model/distortions.py`, `tester.py`, `utils.py`
- [LampMark repo](https://github.com/wangty1/LampMark) — `model/common_manipulations.py`, README (Face++ 106-pt, shipped `.npy` watermarks)
- [LIDMark / "All in One" (arXiv 2602.23523, CVPR 2026)](https://arxiv.org/abs/2602.23523)
- [LampMark (arXiv 2411.17209, ACM MM 2024)](https://arxiv.org/abs/2411.17209)
- Paper-level gap analyses: `docs/literature/concurrent_methods_datasets.md`
