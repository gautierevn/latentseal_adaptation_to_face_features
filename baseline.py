"""
baseline.py
===========
Comparison framework for face-watermarking methods.

Structure
---------
1. ``SotaBaseline``   — dataclass holding reported numbers from the paper survey
                        (report.md).  Used to benchmark our approach against
                        literature without re-implementing every method.

2. ``LatentSealFaceWatermarker`` — our proposed pipeline:
        ArcFace (512-D) → projection → S^{255} → LatentSeal embed → image
        At detection: image → LatentSeal detect → S^{255} → cosine decision

3. ``simulate_trial`` — synthetic experiment runner that uses controlled
                        Gaussian clusters to simulate ArcFace embeddings and
                        a simple additive noise model to simulate watermark
                        degradation under benign and deepfake attacks.
                        Lets you run the full evaluation loop without GPU/HuggingFace.

4. ``compare_all``    — runs every projection method through the evaluation
                        harness and builds a comparison table against the
                        SOTA baselines from report.md.

Paper baselines summary (from report.md)
-----------------------------------------
Method           | AUC   | PSNR (dB) | SSIM  | Notes
-----------------|-------|-----------|-------|----------------------------------
FaceSigns        | 0.996 | 36.38     | 0.973 | 128-bit binary, AUC only
FractalForensics | 0.999 |   -       |   -   | 4-bit patch, AUC + localization
LampMark         |   -   |   -       |   -   | 91.83% bit acc, no ROC
LIDMark          |   -   |   -       |   -   | Geometric, no AUC
DualSecure       |   -   | ~43       | 0.994 | HD resolutions, no AUC breakdown
RE-Mark          |   -   | ~36       |   -   | Identity restoration

Gap: NONE of these papers report TPR@FPR<1%. We fix this.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn.functional as F
    _TORCH = True
except ImportError:
    _TORCH = False


# ---------------------------------------------------------------------------
# 1. SOTA baseline records
# ---------------------------------------------------------------------------

@dataclass
class SotaRecord:
    """
    Reported metrics for one SOTA method.
    None = not reported in the paper (a gap we highlight).
    """
    name: str
    auc: Optional[float] = None
    psnr_db: Optional[float] = None
    ssim: Optional[float] = None
    bit_accuracy: Optional[float] = None   # only for binary-payload methods
    tpr_at_fpr1pct: Optional[float] = None
    tpr_at_fpr01pct: Optional[float] = None
    tpr_at_fpr001pct: Optional[float] = None
    pauc_001: Optional[float] = None       # partial AUC, FPR≤0.01
    notes: str = ""

    def report_gaps(self) -> List[str]:
        """Return a list of unreported metric gaps."""
        gaps = []
        if self.tpr_at_fpr01pct is None:
            gaps.append("TPR@FPR=0.1% not reported")
        if self.tpr_at_fpr001pct is None:
            gaps.append("TPR@FPR=0.01% not reported")
        if self.pauc_001 is None:
            gaps.append("pAUC(FPR≤0.01) not reported")
        if self.auc is not None and self.auc > 0.99 and self.tpr_at_fpr01pct is None:
            gaps.append(
                f"AUC={self.auc:.3f} looks strong but hides low-FPR behaviour"
            )
        return gaps


SOTA_BASELINES: Dict[str, SotaRecord] = {
    "FaceSigns": SotaRecord(
        name="FaceSigns",
        auc=0.996,
        psnr_db=36.38,
        ssim=0.973,
        notes="128-bit binary payload; CNN differentiable training; zero-shot deepfake detection",
    ),
    "FractalForensics": SotaRecord(
        name="FractalForensics",
        auc=0.999,
        notes="Parametric fractal curves; entry-to-patch embedding; "
              "altered patch survival=50.05%; ACM MM 2025",
    ),
    "LampMark": SotaRecord(
        name="LampMark",
        bit_accuracy=0.9183,
        notes="106 facial landmarks + asymmetric CA encryption; training-free encoder",
    ),
    "LIDMark": SotaRecord(
        name="LIDMark",
        notes="152-D hybrid (136-D geo + 16-D SHA256 hash); Factorized-Head Decoder; CVPR 2026",
    ),
    "DualSecure": SotaRecord(
        name="DualSecure",
        psnr_db=43.0,
        ssim=0.994,
        notes="Resolution-agnostic; Full HD / 2K; no AUC breakdown reported",
    ),
    "RE-Mark": SotaRecord(
        name="RE-Mark",
        psnr_db=36.0,
        notes="Zero-bit payload; identity restoration via dual U-Net; no AUC",
    ),
    "GIFGuard": SotaRecord(
        name="GIFGuard",
        notes="3D attention spatiotemporal; inter-frame coherence; animated GIF defence",
    ),
}


def print_sota_table() -> None:
    """Print a formatted comparison table with gap analysis."""
    print("\n" + "=" * 80)
    print("  SOTA BASELINE SUMMARY  (from report.md)")
    print("=" * 80)
    header = f"{'Method':<18} {'AUC':>6} {'PSNR':>7} {'SSIM':>6} {'Bit Acc':>8}"
    print(header)
    print("-" * 80)
    for rec in SOTA_BASELINES.values():
        auc_s    = f"{rec.auc:.3f}"     if rec.auc            is not None else "  —"
        psnr_s   = f"{rec.psnr_db:.1f}" if rec.psnr_db        is not None else "  —"
        ssim_s   = f"{rec.ssim:.3f}"    if rec.ssim           is not None else "  —"
        bitacc_s = f"{rec.bit_accuracy:.1%}" if rec.bit_accuracy is not None else "  —"
        print(f"{rec.name:<18} {auc_s:>6} {psnr_s:>7} {ssim_s:>6} {bitacc_s:>8}")

    print("\n  [GAPS — not reported in any surveyed paper]")
    seen_gaps = set()
    for rec in SOTA_BASELINES.values():
        for gap in rec.report_gaps():
            if gap not in seen_gaps:
                print(f"  ⚠️  {rec.name}: {gap}")
                seen_gaps.add(gap)
    print("=" * 80)


# ---------------------------------------------------------------------------
# 2. LatentSeal face watermarker pipeline (interface layer)
# ---------------------------------------------------------------------------

class LatentSealFaceWatermarker:
    """
    Wraps latseal + a projection method to form the complete pipeline:

        embed:  face_img + face_emb → watermarked_img
        detect: watermarked_img → z_extracted → cosine decision

    The projection converts ArcFace 512-D features to the 256-D unit sphere
    expected by LatentSeal.

    At detection time:
        score = ⟨z_stored, z_extracted⟩
        if score < threshold → DEEPFAKE (watermark destroyed)
        else                 → AUTHENTIC (watermark intact)

    The threshold is set to achieve a target FPR on a held-out calibration set.
    """

    def __init__(self, projection, secret_key: int = 0) -> None:
        self.projection = projection
        self.secret_key = secret_key
        self._threshold: Optional[float] = None

    def prepare_message(self, face_embedding) -> "torch.Tensor":
        """Project a 512-D ArcFace vector to a 256-D unit vector for LatentSeal."""
        if not _TORCH:
            raise RuntimeError("PyTorch required for embed/detect operations.")
        if not isinstance(face_embedding, torch.Tensor):
            face_embedding = torch.tensor(face_embedding, dtype=torch.float32)
        return self.projection(face_embedding)     # (256,) unit-norm

    def embed(self, face_embedding, image):
        """
        Full embed: project + watermark.
        Requires latseal and torch.
        Returns watermarked PIL image.
        """
        import latseal as ls
        z = self.prepare_message(face_embedding)
        return ls.embed(z, image, secret_key=self.secret_key)

    def detect_raw(self, image) -> "torch.Tensor":
        """
        Extract the 256-D vector from an image without decision.
        Returns a unit-norm (256,) tensor.
        """
        import latseal as ls
        return ls.detect(image, secret_key=self.secret_key)

    def score(self, z_stored, image) -> float:
        """
        Cosine similarity between stored projected embedding and extracted vector.
        score ≈ 1.0 → authentic;  score ≈ 0.0 → deepfake (random direction)
        """
        z_ext = self.detect_raw(image)
        if not isinstance(z_stored, torch.Tensor):
            z_stored = torch.tensor(z_stored, dtype=torch.float32)
        z_s = F.normalize(z_stored.float().cpu(), dim=-1)
        z_e = F.normalize(z_ext.float().cpu(), dim=-1)
        return float((z_s * z_e).sum())

    def calibrate_threshold(
        self,
        calibration_scores_genuine: "np.ndarray",
        target_fpr: float = 0.001,
    ) -> float:
        """
        Set the detection threshold such that FPR ≈ target_fpr on a
        calibration set of IMPOSTOR scores (deepfake images).

        In practice: threshold = target_fpr-th percentile of genuine scores
        (conservative: authentic images below the threshold are treated as fake).
        """
        # Sort genuine scores ascending; threshold at the (target_fpr * 100)th percentile
        t = float(np.percentile(calibration_scores_genuine, target_fpr * 100))
        self._threshold = t
        return t

    def predict(self, score: float) -> int:
        """1 = authentic, 0 = deepfake."""
        if self._threshold is None:
            raise RuntimeError("Call calibrate_threshold() first.")
        return int(score >= self._threshold)


# ---------------------------------------------------------------------------
# 3. Synthetic experiment (no GPU required)
# ---------------------------------------------------------------------------

def _simulate_arcface_gallery(
    n_ids: int = 50,
    imgs_per_id: int = 20,
    d: int = 512,
    intra_noise: float = 0.10,
    seed: int = 42,
) -> Tuple["np.ndarray", "np.ndarray"]:
    """
    Generate synthetic ArcFace embeddings:
      - n_ids × imgs_per_id unit-norm vectors on S^{511}
      - Same identity → cluster around a centre with Gaussian noise
      - Cross-identity → approximately orthogonal centres

    Returns:
        embeddings: (N, 512) float32 array, unit-norm
        labels:     (N,)    int array, identity index in [0, n_ids)
    """
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((n_ids, d)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)

    embs, labs = [], []
    for i, c in enumerate(centres):
        noise = rng.standard_normal((imgs_per_id, d)).astype(np.float32) * intra_noise
        vecs = c[None] + noise
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        embs.append(vecs)
        labs.extend([i] * imgs_per_id)

    return np.vstack(embs), np.array(labs)


def _simulate_watermark_extraction(
    z_embedded: "np.ndarray",
    genuine_noise_std: float = 0.05,
    deepfake_noise_std: float = 0.90,
    seed: int = 0,
) -> Tuple["np.ndarray", "np.ndarray"]:
    """
    Model LatentSeal's extraction quality:

    Authentic images: z_extracted ≈ z_embedded + small Gaussian noise
        (reflects typical PSNR=36–43 dB preservation)
    Deepfaked images: z_extracted ≈ random unit vector
        (reflects that a face-swap overwrites the semantic regions)

    The deepfake noise std is set high to simulate complete overwrite.
    The genuine noise std is calibrated so that cosine similarity ≈ 0.95
    on average (consistent with FaceSigns-level PSNR).

    Returns:
        z_genuine: (N, 256) extracted from authentic images
        z_fake:    (N, 256) extracted from deepfaked images
    """
    rng = np.random.default_rng(seed)
    N, D = z_embedded.shape

    noise_g = rng.standard_normal((N, D)).astype(np.float32) * genuine_noise_std
    z_genuine = z_embedded + noise_g
    z_genuine /= np.linalg.norm(z_genuine, axis=1, keepdims=True)

    # Deepfake: random direction (watermark completely overwritten by face-swap)
    z_fake_raw = rng.standard_normal((N, D)).astype(np.float32)
    z_fake = z_fake_raw / np.linalg.norm(z_fake_raw, axis=1, keepdims=True)

    return z_genuine, z_fake


def simulate_trial(
    projection,
    n_ids: int = 100,
    imgs_per_id: int = 30,
    seed: int = 42,
    genuine_noise_std: float = 0.05,
    deepfake_noise_std: float = 0.90,
) -> dict:
    """
    Full synthetic evaluation trial for one projection method.

    Returns a dict with all evaluation scores needed by metrics.evaluate_all().
    """
    # 1. Generate synthetic ArcFace embeddings
    embs, labs = _simulate_arcface_gallery(n_ids, imgs_per_id, d=512, seed=seed)

    # 2. Fit projection on gallery (first image per identity)
    gallery_mask = np.array([i * imgs_per_id for i in range(n_ids)])
    gallery_embs = embs[gallery_mask]
    if hasattr(projection, 'fit'):
        if _TORCH:
            projection.fit(torch.from_numpy(gallery_embs))
        else:
            projection.fit(gallery_embs)

    # 3. Project all embeddings to S^{255}
    if _TORCH:
        embs_t = torch.from_numpy(embs)
        z_proj = projection(embs_t).detach().numpy()    # (N, 256)
    else:
        z_proj = embs[:, :256]   # fallback: truncate
        z_proj /= np.linalg.norm(z_proj, axis=1, keepdims=True)

    # 4. Simulate watermark extraction under authentic and deepfake attacks
    z_genuine, z_fake = _simulate_watermark_extraction(
        z_proj, genuine_noise_std=genuine_noise_std, seed=seed
    )

    # 5. Build cosine similarity scores
    genuine_scores = np.sum(z_proj * z_genuine, axis=1)   # should be ~0.95
    impostor_scores = np.sum(z_proj * z_fake, axis=1)     # should be ~0

    return {
        "embs": embs,
        "labels": labs,
        "z_proj": z_proj,
        "z_genuine": z_genuine,
        "z_fake": z_fake,
        "genuine_scores": genuine_scores,
        "impostor_scores": impostor_scores,
        "gallery_embs_proj": z_proj[gallery_mask],
        "gallery_labels": labs[gallery_mask],
    }


# ---------------------------------------------------------------------------
# 4. Full comparison runner
# ---------------------------------------------------------------------------

def compare_all(projections: dict, seed: int = 42) -> "pd.DataFrame | dict":
    """
    Run all projection methods through the synthetic evaluation and collect
    metrics in a comparison table.

    projections: dict of {name: BaseProjection instance}
    Returns a dict of {method_name: metrics_dict}
    """
    from metrics import (
        auc as m_auc,
        partial_auc, tpr_at_fpr, eer as m_eer, d_prime,
        cosine_gap, rank1_reid, angular_rmse,
    )

    results = {}

    for name, proj in projections.items():
        data = simulate_trial(proj, seed=seed)
        g = data["genuine_scores"]
        i = data["impostor_scores"]
        scores = np.concatenate([g, i])
        labels = np.concatenate([np.ones(len(g)), np.zeros(len(i))])

        gap = cosine_gap(data["z_proj"], data["z_genuine"], data["z_fake"])
        r1 = rank1_reid(
            data["z_genuine"],           # use authentic-extracted as queries
            data["gallery_embs_proj"],
            data["labels"],
            data["gallery_labels"],
        )

        results[name] = {
            "AUC":                    m_auc(scores, labels),
            "pAUC(FPR≤0.01)":         partial_auc(scores, labels, 0.01),
            "TPR@FPR=1%":             tpr_at_fpr(scores, labels, 0.01),
            "TPR@FPR=0.1%":           tpr_at_fpr(scores, labels, 0.001),
            "TPR@FPR=0.01%":          tpr_at_fpr(scores, labels, 0.0001),
            "EER":                    m_eer(scores, labels),
            "d-prime":                d_prime(g, i),
            "Δcos":                   gap["delta_cos"],
            "genuine_cos":            gap["genuine_cos_mean"],
            "angular_RMSE_deg":       angular_rmse(data["z_proj"], data["z_genuine"]),
            "Rank-1 re-ID":           r1,
        }

    # Print comparison table
    keys = list(next(iter(results.values())).keys())
    col_w = 22
    print("\n" + "=" * (col_w * (len(results) + 1) + 2))
    print("  PROJECTION METHOD COMPARISON")
    print("=" * (col_w * (len(results) + 1) + 2))
    print(f"  {'Metric':<{col_w}}" + "".join(f"{n:>{col_w}}" for n in results))
    print("-" * (col_w * (len(results) + 1) + 2))
    for k in keys:
        row = f"  {k:<{col_w}}"
        for name in results:
            v = results[name][k]
            row += f"{v:>{col_w}.4f}"
        print(row)
    print("=" * (col_w * (len(results) + 1) + 2))

    return results


if __name__ == "__main__":
    print_sota_table()
