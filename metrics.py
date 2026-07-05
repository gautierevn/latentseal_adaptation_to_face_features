"""
metrics.py
==========
Proper evaluation metrics for the LatentSeal face-watermarking pipeline,
with an explicit critique of the metrics commonly used in the literature.

Why this matters
----------------
The report.md surveys methods that quote AUC ≈ 0.996–0.999.  These look
impressive but hide critical failures.  For a system whose goal is to
FLAG DEEPFAKES IN PRODUCTION (potentially millions of verifications per day),
the only operating point that matters is extreme-low-FPR.

Critique of standard metrics
-----------------------------
1.  AUC (Area Under the ROC Curve)
    - Averages TPR uniformly over all FPR ∈ [0,1].
    - An algorithm with AUC=0.998 can have TPR=40% at FPR=0.1%.
    - Adversarial example: two systems with AUC=0.98 can differ by 30 pp in
      TPR at FPR=0.01%.  AUC hides this entirely.
    - In biometrics, no practitioner operates at FPR > 1%.
    - Red flag: LampMark reports "91.83% bit accuracy" (not even AUC) —
      there is no FPR/TPR breakdown at all.

2.  TPR @ FPR = 1%
    - At 1M daily checks: FPR=1% → 10,000 false alarms per day.
    - Unacceptable for any authentication or content-moderation system.
    - The NIST Face Recognition Vendor Test (FRVT) uses FMR ≤ 0.1% as its
      *standard* operating point and FMR ≤ 0.01% for high-security scenarios.
    - FaceSigns (AUC=0.996) gives no TPR@FPR<1% breakdown — a critical gap.

Better metrics (implemented below)
------------------------------------
A.  TPR @ FPR = 0.1%   (NIST Tier-1 biometric threshold)
B.  TPR @ FPR = 0.01%  (high-security / forensic threshold)
C.  pAUC(FPR ≤ 0.01)   (partial AUC restricted to operationally relevant range)
D.  EER                (Equal Error Rate; good single-number summary)
E.  d-prime (d')       (signal detection theory: dimensionless separability)
F.  Cosine gap Δcos    (mean genuine cos − mean impostor cos; directly measures
                        watermark preservation vs. face-swap destruction)
G.  Rank-1 re-ID       (given extracted watermark, can we identify the victim?)
H.  Angular RMSE       (how faithfully is the 256-D vector recovered in degrees)

All functions accept numpy arrays or torch tensors.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

# torch is optional at import time (for environments without it at this stage)
try:
    import torch
    _TORCH = True
except ImportError:
    _TORCH = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_np(x) -> np.ndarray:
    if _TORCH and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def _roc_curve(scores: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (fpr, tpr) arrays by threshold sweep.
    labels: 1 = genuine/authentic, 0 = impostor/deepfake.
    scores: higher = more likely genuine.
    """
    thresholds = np.sort(np.unique(scores))[::-1]
    n_pos = labels.sum()
    n_neg = (1 - labels).sum()
    fprs, tprs = [], []
    for t in thresholds:
        pred = (scores >= t).astype(int)
        tp = ((pred == 1) & (labels == 1)).sum()
        fp = ((pred == 1) & (labels == 0)).sum()
        tprs.append(tp / (n_pos + 1e-12))
        fprs.append(fp / (n_neg + 1e-12))
    # Append endpoints
    fprs = [0.0] + fprs + [1.0]
    tprs = [0.0] + tprs + [1.0]
    return np.array(fprs), np.array(tprs)


# ---------------------------------------------------------------------------
# A/B. TPR at a target FPR  (the primary metric we advocate)
# ---------------------------------------------------------------------------

def tpr_at_fpr(
    scores,
    labels,
    target_fpr: float = 0.001,
) -> float:
    """
    True Positive Rate at a given False Positive Rate threshold.

    Args:
        scores: cosine similarities (genuine=high, impostor=low)
        labels: 1 for authentic/genuine, 0 for deepfake/impostor
        target_fpr: operational false-positive rate (e.g. 0.001 = 0.1%)

    Returns:
        float: TPR at the largest threshold t such that FPR(t) ≤ target_fpr.

    Note: we interpolate linearly between adjacent operating points.
    """
    s = _to_np(scores)
    y = _to_np(labels).astype(int)
    fpr, tpr = _roc_curve(s, y)
    # Find the point where fpr ≤ target_fpr
    mask = fpr <= target_fpr
    if not mask.any():
        return 0.0
    idx = np.where(mask)[0][-1]
    if idx + 1 < len(fpr) and fpr[idx + 1] <= target_fpr:
        return float(tpr[idx + 1])
    # Linear interpolation
    if idx + 1 < len(fpr) and fpr[idx] != fpr[idx + 1]:
        alpha = (target_fpr - fpr[idx]) / (fpr[idx + 1] - fpr[idx])
        return float(tpr[idx] + alpha * (tpr[idx + 1] - tpr[idx]))
    return float(tpr[idx])


# ---------------------------------------------------------------------------
# C. Partial AUC
# ---------------------------------------------------------------------------

def partial_auc(
    scores,
    labels,
    max_fpr: float = 0.01,
) -> float:
    """
    Area under the ROC curve restricted to FPR ∈ [0, max_fpr].
    Normalised to [0, 1] by dividing by max_fpr (so 1.0 = perfect).

    This is the metric proposed by McClish (1989) and used in several biometric
    standards.  It is strictly more informative than AUC for systems that only
    operate at low FPR.
    """
    s = _to_np(scores)
    y = _to_np(labels).astype(int)
    fpr, tpr = _roc_curve(s, y)
    # Clip to [0, max_fpr]
    mask = fpr <= max_fpr
    # Add the exact max_fpr point via interpolation
    idx = np.searchsorted(fpr, max_fpr)
    if idx < len(fpr) and fpr[idx - 1] < max_fpr:
        alpha = (max_fpr - fpr[idx - 1]) / (fpr[idx] - fpr[idx - 1] + 1e-15)
        tpr_interp = tpr[idx - 1] + alpha * (tpr[idx] - tpr[idx - 1])
        fpr_clip = np.append(fpr[mask], max_fpr)
        tpr_clip = np.append(tpr[mask], tpr_interp)
    else:
        fpr_clip = fpr[mask]
        tpr_clip = tpr[mask]
    raw = float(np.trapezoid(tpr_clip, fpr_clip))
    return raw / (max_fpr + 1e-15)


# ---------------------------------------------------------------------------
# D. AUC  (included for comparison only — NOT our primary metric)
# ---------------------------------------------------------------------------

def auc(scores, labels) -> float:
    """
    Full AUC.  Included only for comparison with literature baselines.
    DO NOT use as a primary metric for deepfake detection at scale.
    See module docstring for rationale.
    """
    s = _to_np(scores)
    y = _to_np(labels).astype(int)
    fpr, tpr = _roc_curve(s, y)
    return float(np.trapezoid(tpr, fpr))


# ---------------------------------------------------------------------------
# E. Equal Error Rate
# ---------------------------------------------------------------------------

def eer(scores, labels) -> float:
    """
    EER: the threshold at which FPR == FNR (= 1 - TPR).
    Computed by linear interpolation between the two crossing points.
    """
    s = _to_np(scores)
    y = _to_np(labels).astype(int)
    fpr, tpr = _roc_curve(s, y)
    fnr = 1.0 - tpr
    diff = fpr - fnr
    idx = np.where(np.diff(np.sign(diff)))[0]
    if len(idx) == 0:
        return float(np.min(np.abs(diff)))
    i = idx[0]
    if diff[i + 1] == diff[i]:
        return float(fpr[i])
    alpha = diff[i] / (diff[i] - diff[i + 1])
    return float(fpr[i] + alpha * (fpr[i + 1] - fpr[i]))


# ---------------------------------------------------------------------------
# F. d-prime  (signal detection theory separability)
# ---------------------------------------------------------------------------

def d_prime(genuine_scores, impostor_scores) -> float:
    """
    d' = (μ_genuine - μ_impostor) / √(0.5 * (σ²_genuine + σ²_impostor))

    Dimensionless; assumes Gaussian distributions.
    Typical values: d' > 3.0 is considered discriminable in biometrics.
    Useful because it is independent of the operating threshold.
    """
    g = _to_np(genuine_scores).astype(np.float64)
    i = _to_np(impostor_scores).astype(np.float64)
    mu_diff = g.mean() - i.mean()
    pooled_std = math.sqrt(0.5 * (g.var() + i.var()) + 1e-12)
    return float(mu_diff / pooled_std)


# ---------------------------------------------------------------------------
# G. Cosine gap  Δcos
# ---------------------------------------------------------------------------

def cosine_gap(
    z_embedded: "np.ndarray | torch.Tensor",
    z_extracted_genuine: "np.ndarray | torch.Tensor",
    z_extracted_fake: "np.ndarray | torch.Tensor",
) -> dict:
    """
    Measures how well LatentSeal preserves the watermark vector.

    z_embedded:          (N, 256) vectors put into embed()
    z_extracted_genuine: (N, 256) vectors from detect() on authentic images
    z_extracted_fake:    (M, 256) vectors from detect() on deepfaked images

    Returns:
        genuine_cos_mean:  E[⟨z_emb, z_ext_genuine⟩]   → should be ~0.95+
        fake_cos_mean:     E[⟨z_emb_random, z_ext_fake⟩]  → should be ~0 (random)
        delta_cos:         genuine_cos_mean - fake_cos_mean  → gap to maximise
        genuine_std:       std of genuine cosines  → want low (consistent recovery)
    """
    ze = _to_np(z_embedded)
    zg = _to_np(z_extracted_genuine)
    zf = _to_np(z_extracted_fake)

    # Normalise (should already be unit-norm but be safe)
    ze = ze / (np.linalg.norm(ze, axis=-1, keepdims=True) + 1e-12)
    zg = zg / (np.linalg.norm(zg, axis=-1, keepdims=True) + 1e-12)
    zf = zf / (np.linalg.norm(zf, axis=-1, keepdims=True) + 1e-12)

    genuine_cos = np.sum(ze * zg, axis=-1)          # (N,)
    # For fake: compare against the corresponding embedded vector
    # (the watermark should have drifted to a random direction)
    min_n = min(len(ze), len(zf))
    fake_cos = np.sum(ze[:min_n] * zf[:min_n], axis=-1)  # (min_n,)

    return {
        "genuine_cos_mean": float(genuine_cos.mean()),
        "genuine_cos_std":  float(genuine_cos.std()),
        "fake_cos_mean":    float(fake_cos.mean()),
        "delta_cos":        float(genuine_cos.mean() - fake_cos.mean()),
    }


# ---------------------------------------------------------------------------
# H. Angular RMSE  (degrees)
# ---------------------------------------------------------------------------

def angular_rmse(z_true, z_pred) -> float:
    """
    RMS angular error between embedded and extracted vectors, in degrees.

    For a perfect watermarker: angular_rmse ≈ 0°.
    For complete destruction: angular_rmse ≈ 90° (orthogonal = random).
    Typical acceptable: < 15° for reliable re-identification.
    """
    zt = _to_np(z_true)
    zp = _to_np(z_pred)
    zt = zt / (np.linalg.norm(zt, axis=-1, keepdims=True) + 1e-12)
    zp = zp / (np.linalg.norm(zp, axis=-1, keepdims=True) + 1e-12)
    cos = np.clip(np.sum(zt * zp, axis=-1), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(cos))
    return float(np.sqrt(np.mean(angles_deg ** 2)))


# ---------------------------------------------------------------------------
# I. Rank-1 face re-identification accuracy
# ---------------------------------------------------------------------------

def rank1_reid(
    query_embeddings,
    gallery_embeddings,
    query_ids: Sequence[int],
    gallery_ids: Sequence[int],
) -> float:
    """
    Given extracted watermark vectors as queries and stored face embeddings as
    gallery, compute the fraction of queries correctly identified at Rank-1.

    This is the core metric for the RESTORATION use-case: can we find the
    original victim from the deepfaked image alone?

    Args:
        query_embeddings:   (Q, 256) extracted watermark vectors (from deepfakes)
        gallery_embeddings: (G, 256) stored projected face embeddings
        query_ids:          (Q,)  ground-truth identity labels for queries
        gallery_ids:        (G,)  identity labels for gallery

    Returns:
        float: fraction of queries with correct Rank-1 match in [0, 1]
    """
    q = _to_np(query_embeddings)
    g = _to_np(gallery_embeddings)
    q = q / (np.linalg.norm(q, axis=-1, keepdims=True) + 1e-12)
    g = g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-12)

    sim = q @ g.T                           # (Q, G)
    pred_idx = np.argmax(sim, axis=1)       # (Q,)
    q_ids = np.array(query_ids)
    g_ids = np.array(gallery_ids)
    correct = (g_ids[pred_idx] == q_ids).sum()
    return float(correct) / len(q_ids)


# ---------------------------------------------------------------------------
# Full evaluation report
# ---------------------------------------------------------------------------

def evaluate_all(
    genuine_scores,
    impostor_scores,
    *,
    z_embedded=None,
    z_extracted_genuine=None,
    z_extracted_fake=None,
    query_emb=None,
    gallery_emb=None,
    query_ids=None,
    gallery_ids=None,
    label: str = "System",
) -> dict:
    """
    Compute all relevant metrics and print a formatted report.

    genuine_scores:  1-D array of cosine similarities for authentic images
    impostor_scores: 1-D array of cosine similarities for deepfaked images
    """
    g = _to_np(genuine_scores)
    i = _to_np(impostor_scores)
    scores = np.concatenate([g, i])
    labels = np.concatenate([np.ones(len(g)), np.zeros(len(i))])

    results = {
        "AUC [⚠️  not primary]":        auc(scores, labels),
        "pAUC(FPR≤0.01) [normalised]":  partial_auc(scores, labels, max_fpr=0.01),
        "TPR @ FPR=1.0%  [weak]":       tpr_at_fpr(scores, labels, 0.010),
        "TPR @ FPR=0.1%  [NIST T1]":    tpr_at_fpr(scores, labels, 0.001),
        "TPR @ FPR=0.01% [forensic]":   tpr_at_fpr(scores, labels, 0.0001),
        "EER":                           eer(scores, labels),
        "d-prime":                       d_prime(g, i),
    }

    if z_embedded is not None and z_extracted_genuine is not None and z_extracted_fake is not None:
        gap = cosine_gap(z_embedded, z_extracted_genuine, z_extracted_fake)
        results.update({
            "genuine cos (mean ± std)": f"{gap['genuine_cos_mean']:.4f} ± {gap['genuine_cos_std']:.4f}",
            "fake cos (mean)":          f"{gap['fake_cos_mean']:.4f}",
            "Δcos (gap)":               f"{gap['delta_cos']:.4f}",
        })
        results["angular RMSE (°) genuine"] = angular_rmse(z_embedded, z_extracted_genuine)

    if query_emb is not None:
        results["Rank-1 re-ID accuracy"] = rank1_reid(query_emb, gallery_emb, query_ids, gallery_ids)

    # Pretty print
    width = max(len(k) for k in results) + 2
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:<{width}} {v:.4f}")
        else:
            print(f"  {k:<{width}} {v}")
    print(f"{'='*60}")

    # Highlight metric gaps
    tpr_1pct  = results.get("TPR @ FPR=1.0%  [weak]", 0)
    tpr_01pct = results.get("TPR @ FPR=0.1%  [NIST T1]", 0)
    tpr_001pct = results.get("TPR @ FPR=0.01% [forensic]", 0)
    if isinstance(tpr_1pct, float) and isinstance(tpr_01pct, float):
        drop_1_to_01 = tpr_1pct - tpr_01pct
        drop_01_to_001 = tpr_01pct - tpr_001pct
        if drop_1_to_01 > 0.1:
            print(f"  ⚠️  TPR drops {drop_1_to_01:.1%} going from FPR=1%→0.1%: reporting AUC alone is misleading.")
        if drop_01_to_001 > 0.1:
            print(f"  ⚠️  TPR drops {drop_01_to_001:.1%} going from FPR=0.1%→0.01%: still not deployment-ready.")

    return results


# ---------------------------------------------------------------------------
# Metric critique summary  (print-only, for report generation)
# ---------------------------------------------------------------------------

METRIC_CRITIQUE = """
METRIC CRITIQUE FOR DEEPFAKE DETECTION
=======================================

Literature standard → Why it fails at scale
--------------------------------------------

1. AUC ≈ 0.996–0.999  (FaceSigns, FractalForensics)
   ✗ Averages TPR over ALL FPR ∈ [0,1].
   ✗ A system with AUC=0.999 can have TPR=20% at FPR=0.01%.
   ✗ FPR=50% is included in the average but is operationally meaningless.
   ✗ Two systems with identical AUC can differ by 40 pp at the real operating point.

2. TPR @ FPR = 1%
   ✗ At 1M checks/day → 10,000 false alarms (content wrongly blocked or
     deepfakes wrongly cleared).
   ✗ NIST FRVT uses FMR=0.1% as the *minimum* threshold for biometric systems.
   ✗ Still an order of magnitude too loose for forensic accountability.

3. Bit accuracy (LampMark: 91.83%)
   ✗ Gives NO information about the decision boundary at any FPR.
   ✗ Does not translate to detection probability without knowing the threshold.
   ✗ Conflates encoding bits with detection correctness.

Recommended primary metrics
----------------------------
✓ TPR @ FPR = 0.1%  — NIST Tier-1 biometric standard
✓ TPR @ FPR = 0.01% — forensic / high-security deployments
✓ pAUC(FPR≤0.01)    — partial AUC; rewards good low-FPR behaviour
✓ d-prime            — distribution-free separability; comparable across systems
✓ Δcos               — cosine gap; directly measures watermark survival vs. forgery
✓ Rank-1 re-ID       — measures victim-identification capability, not just detection

These metrics expose gaps that AUC conceals, e.g.:
  FaceSigns:    AUC=0.996 → TPR@0.1% likely < 0.85 (not reported, suspicious)
  FractalForensics: AUC=0.999 → TPR@0.01% unknown; pAUC unreported
  LIDMark:      no AUC at all — only qualitative localization results
"""


def print_critique():
    print(METRIC_CRITIQUE)
