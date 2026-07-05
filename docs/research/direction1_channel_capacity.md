# Direction 1 — LatentSeal as a noisy identity channel

## Research question

How many bits of *identity* actually survive the full path
`ArcFace 512-D → projection → S^255 → LatentSeal embed → image → detect → S^255`,
and is the weak Rank-1 re-ID we observe a **projection problem** (fixable by a
better projection) or a **channel-capacity limit** (fundamental to LatentSeal)?

## Why it matters

The synthetic study already showed the tension: full whitening (DMSP) matches
LatentSeal's training distribution but collapses re-ID to near-random, while
PCA keeps re-ID at ~0.78. Nobody knows *where the identity information is
lost*. Answering that with numbers turns "DMSP fails" into a publishable *why*,
and tells us whether investing in a learned projection is worth it.

## Method

**Step 1 — measure the channel** (`experiments/channel_capacity.py`)

Model authentic extraction as isotropic Gaussian noise on the sphere:

    z_ext = normalize(z_stored + σ·n),   n ~ N(0, I_d),  d = 256

For unit-norm z and small noise, `E[cos(z, z_ext)] ≈ 1/√(1 + σ²d)`, so the
per-component noise level is estimated from the measured genuine cosines:

    σ̂ = √((1/E[cos]² − 1) / d)

Treating each dimension as an AWGN sub-channel with per-dim signal power 1/d:

    C ≈ (d/2) · log₂(1 + 1/(σ̂²d))   bits per image

Distinguishing G identities needs only log₂(G) bits in the codebook sense —
so if C ≫ log₂(G) but re-ID is still poor, capacity is NOT the bottleneck and
the loss is structural (face embeddings don't use the sphere efficiently:
check the participation ratio of the projected gallery to quantify this).

**Step 2 — decompose the loss**

Rank-1 re-ID with two query sets against the same stored gallery:

| Queries | Isolates |
|---|---|
| `z_stored` (never watermarked) | projection loss only |
| `z_extracted` from authentic watermarked images | projection + channel loss |

The gap between the two rows is the channel's contribution; the gap between
row 1 and raw-ArcFace re-ID is the projection's contribution. Also sweep
gallery size G to see how fast re-ID degrades as the identity set grows.

**Step 3 — learned projection** (`experiments/learned_projection.py`)

If Step 2 shows the projection dominates the loss, train a projection head
(linear and small MLP, 512→256, output normalized) **through a differentiable
model of the channel**: inject the measured σ̂ noise during training and
optimize a cosine-softmax identity loss. Evaluate open-set (train/test split
by identity) against PCA and random-orthogonal under the *same* noise.
This is the first data point between closed-form projections and retraining
LatentSeal itself.

## How to run

```bash
# Prereq: a completed pipeline run (embed + extract on watermarked_images,
# optionally extract on one or more deepfakes_* dirs)
python experiments/channel_capacity.py                       # uses results/ artifacts
python experiments/channel_capacity.py --attack proxy        # add an attacked condition

python experiments/learned_projection.py --synthetic         # no models needed
python experiments/learned_projection.py --synthetic --sigma 0.034  # use measured σ̂
```

Outputs go to `results/analysis/`.

## Decision criteria

- **C ≫ log₂(G) and channel gap small** → projection is the bottleneck →
  learned projection is the right investment; DMSP-style whitening is solving
  a non-problem.
- **C close to log₂(G) or channel gap large** → LatentSeal's payload channel
  itself limits re-ID → argue for higher-capacity watermark decoders, or
  quantized/error-corrected payloads (FaceSigns-style bits + ECC) instead of
  raw hyperspherical vectors.
- Attacked-condition capacity ≈ 0 confirms the detection story is unaffected
  either way.

## Limitations

- The isotropic-noise model is an approximation; the script reports the full
  empirical cosine distribution so anisotropy is visible if present.
- Sanity-scale runs (few identities) make the re-ID sweeps trivial; run embed
  with `--n-ids 100+` before reading anything into the numbers.
