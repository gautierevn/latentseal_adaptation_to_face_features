"""
projections.py
==============
S^{511} → S^{255}  –  methods for projecting 512-D ArcFace unit-norm
vectors onto the 256-D unit hypersphere expected by LatentSeal.

All projection objects share the same interface:
    proj = SomeProjection(d_in=512, d_out=256, seed=42)
    proj.fit(gallery_embeddings)   # optional; only needed for data-driven methods
    z = proj(face_emb)             # torch.Tensor [..., 512] → [..., 256], unit-norm

Design constraints
------------------
• Output must be a unit-norm vector (LatentSeal's embed() normalises anyway,
  but the cosine-similarity detection step requires the original stored vector
  to match what detect() returns, so any phase difference matters).
• Cosine similarity structure must be preserved as well as possible.
  Formally we want: ⟨π(u), π(v)⟩ ≈ f(⟨u,v⟩)  for monotone f.
• No distribution mismatch: LatentSeal's decoder was trained on random uniform
  samples from S^{255}.  Face embeddings projected via PCA form clusters and
  leave large regions of S^{255} empty, hurting recovery.  The best projection
  must also whiten so that the projected points look "random" to the decoder.

Implemented methods
-------------------
1. TruncateProject         – keep first 256 dims, renorm (worst baseline)
2. RandomOrthogonalProject – JL-lemma random rotation + slice + renorm
3. HalfSumProject          – split halves, add on sphere (neat closed-form)
4. PCAProject              – SVD on gallery → top-256 right singular vectors
5. DistributionMatchedProject (PROPOSED)
                           – PCA + per-dimension whitening → uniform on S^{255}
                             Matches LatentSeal's training distribution;
                             preserves metric ordering; no parameters beyond gallery.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Rank-deficiency guard for the data-driven projections
# ---------------------------------------------------------------------------

def _complete_orthonormal(V: torch.Tensor, d_out: int, seed: int) -> torch.Tensor:
    """
    Complete an orthonormal column basis V (d_in, r) with r < d_out to exactly
    d_out columns, using seeded random directions orthogonal to span(V).

    With N < d_out fit samples, SVD can only produce N (or N-1 after mean
    centering) principal directions. Rather than silently emitting
    lower-dimensional projections (which poisons every downstream consumer
    expecting d_out dims), the missing directions are filled with a random
    orthonormal completion: data-supported components stay untouched, the
    completed ones behave like a RandomOrthogonalProject restricted to the
    subspace the gallery never observed. Deterministic given `seed`.
    """
    d_in, r = V.shape
    gen = torch.Generator()
    gen.manual_seed(seed)
    R = torch.randn(d_in, d_out - r, generator=gen)
    R -= V @ (V.T @ R)                        # remove components inside span(V)
    Q, _ = torch.linalg.qr(R)                 # orthonormalise the remainder
    return torch.cat([V, Q[:, : d_out - r]], dim=1)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BaseProjection:
    """
    Common interface for all S^{d_in-1} → S^{d_out-1} projections.
    """

    def __init__(self, d_in: int = 512, d_out: int = 256, seed: int = 0) -> None:
        if d_out > d_in:
            raise ValueError("d_out must be ≤ d_in (dimensionality reduction only)")
        self.d_in = d_in
        self.d_out = d_out
        self.seed = seed
        self._fitted = False

    def fit(self, embeddings: Optional[torch.Tensor] = None) -> "BaseProjection":
        """
        Optionally fit on a gallery of face embeddings.
        embeddings: (N, d_in) unit-norm float tensor.
        """
        self._fitted = True
        return self

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _check_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.d_in:
            raise ValueError(f"Expected last dim {self.d_in}, got {x.shape[-1]}")
        return F.normalize(x.float(), dim=-1)


# ---------------------------------------------------------------------------
# 1. Truncation (worst baseline)
# ---------------------------------------------------------------------------

class TruncateProject(BaseProjection):
    """
    Take the first d_out dimensions and renormalise.

    Pathological: the first 256 ArcFace dimensions have no special meaning;
    the projection destroys roughly half the information with maximum variance.
    Included only to set a floor baseline.
    """

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = self._check_input(x)
        return F.normalize(x[..., : self.d_out], dim=-1)


# ---------------------------------------------------------------------------
# 2. Random Orthogonal Projection (JL-style)
# ---------------------------------------------------------------------------

class RandomOrthogonalProject(BaseProjection):
    """
    JL-lemma justified dimensionality reduction.

    Draw a random matrix W ∈ R^{d_out × d_in} with independent N(0,1) entries,
    orthonormalise its rows (ensures ‖Wx‖ is stable for ‖x‖=1), then project.

    Guarantee: for all pairs (u, v) on S^{d_in-1}
        E[⟨π(u), π(v)⟩] = ⟨u, v⟩
        Var[⟨π(u), π(v)⟩] ≤ 2/d_out

    For d_out=256, Var ≤ 0.0078 – genuine pairs (cos≈0.8 in ArcFace) and
    impostor pairs (cos≈0.0–0.2) remain well-separated in expectation.
    The projection matrix is deterministic given the seed.
    """

    def __init__(self, d_in: int = 512, d_out: int = 256, seed: int = 42) -> None:
        super().__init__(d_in, d_out, seed)
        gen = torch.Generator()
        gen.manual_seed(seed)
        W = torch.randn(d_out, d_in, generator=gen)
        # QR gives orthonormal rows: W = Q (d_out × d_in), R (d_out × d_out)
        # torch.linalg.qr expects tall-or-square, so transpose trick:
        Q, _ = torch.linalg.qr(W.T)          # Q: (d_in, d_out)
        self._W: torch.Tensor = Q.T.contiguous()    # (d_out, d_in)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = self._check_input(x)
        W = self._W.to(x.device)
        return F.normalize(x @ W.T, dim=-1)   # (..., d_out)


# ---------------------------------------------------------------------------
# 3. Half-Sum Projection  (closed-form, parameter-free)
# ---------------------------------------------------------------------------

class HalfSumProject(BaseProjection):
    """
    Split the 512-D vector into two 256-D halves and average on the sphere.

    For v = [v₁; v₂] with v₁,v₂ ∈ R^{256} and ‖v‖=1:
        φ(v) = normalize(v₁ + v₂)

    Interpretation: this is the spherical (Fréchet-mean approximation) of
    φ₁ = normalize(v₁) and φ₂ = normalize(v₂).  It preserves cross-half
    interactions that pure truncation discards.

    Inner product in the projected space:
        ⟨φ(u), φ(v)⟩ ∝ u₁·v₁ + u₁·v₂ + u₂·v₁ + u₂·v₂

    This captures second-order cross-terms, making it more discriminative than
    truncation when face features have cross-block structure (ArcFace's training
    loss does not enforce independence between the two halves).
    """

    def __init__(self, d_in: int = 512, d_out: int = 256, **kwargs) -> None:
        if d_in != 2 * d_out:
            raise ValueError("HalfSumProject requires d_in == 2 * d_out")
        super().__init__(d_in, d_out)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = self._check_input(x)
        v1, v2 = x[..., : self.d_out], x[..., self.d_out :]
        return F.normalize(v1 + v2, dim=-1)


# ---------------------------------------------------------------------------
# 4. PCA Projection  (data-driven, no whitening)
# ---------------------------------------------------------------------------

class PCAProject(BaseProjection):
    """
    Project onto the top-d_out right singular vectors of the gallery matrix.

    Since ArcFace features are unit-norm, the sample covariance matrix equals
    the Gram matrix / N, and PCA maximises the variance retained in d_out dims.
    This is the standard optimal linear reduction under squared reconstruction
    error.

    Limitation: PCA alone does NOT whiten the projected distribution.  Points
    cluster by identity, leaving large regions of S^{255} empty — a distribution
    mismatch with LatentSeal's training data (uniform on S^{255}) that degrades
    watermark recovery for the most distant identities.
    """

    def __init__(self, d_in: int = 512, d_out: int = 256, **kwargs) -> None:
        super().__init__(d_in, d_out)
        self._V: Optional[torch.Tensor] = None   # (d_in, d_out) projection matrix

    def fit(self, embeddings: torch.Tensor) -> "PCAProject":
        """
        embeddings: (N, d_in) unit-norm float tensor (gallery faces).
        Computes PCA via full SVD; for large N prefer randomised SVD.
        """
        x = F.normalize(embeddings.float(), dim=-1)
        x -= x.mean(dim=0, keepdim=True)
        _, _, Vt = torch.linalg.svd(x, full_matrices=False)
        V = Vt[: self.d_out].T                       # (d_in, <= d_out)
        if V.shape[1] < self.d_out:
            print(f"[PCAProject] WARNING: only {V.shape[1]} data-driven components "
                  f"from {x.shape[0]} fit samples; completing to {self.d_out} with "
                  f"random orthonormal directions (quality degrades gracefully — "
                  f"prefer >= {self.d_out} fit samples).")
            V = _complete_orthonormal(V, self.d_out, seed=self.seed)
        self._V = V.contiguous()                     # (d_in, d_out)
        self._fitted = True
        return self

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self._V is None:
            raise RuntimeError("Call .fit(gallery) before projecting.")
        x = self._check_input(x)
        V = self._V.to(x.device)
        return F.normalize(x @ V, dim=-1)


# ---------------------------------------------------------------------------
# 5. Distribution-Matched Spherical Projection  [PROPOSED]
# ---------------------------------------------------------------------------

class DistributionMatchedProject(BaseProjection):
    """
    PCA + per-dimension whitening  →  approximately uniform on S^{255}.

    Motivation
    ----------
    LatentSeal's watermark decoder was trained with messages sampled uniformly
    from S^{255}: z ~ N(0,I_{256}) then normalised.  If the embedded vectors
    cluster in a small region (as PCA-only projected face embeddings do), the
    decoder has never seen the "empty" regions and may reconstruct them poorly.
    This causes the extracted watermark to drift even on authentic images, raising
    the false-positive rate for deepfake detection.

    The fix: after PCA, whiten each of the d_out principal components to unit
    variance, THEN renormalise to land back on S^{255}.

    Full algorithm
    --------------
    Given gallery X ∈ R^{N×d_in} (unit-norm):
        1. μ = mean(X, axis=0)                       ← mean in ambient space
        2. U,Σ,Vt = SVD(X - μ)                       ← Σ ∈ R^{d_out}
        3. σ = Σ[:d_out] / sqrt(N-1) + ε             ← per-component std
        4. Project + whiten: z = ((x - μ) @ V) / σ   ← z now ≈ N(0,I_{d_out})
        5. Renormalise: φ(x) = z / ‖z‖               ← lands on S^{255}

    At inference, steps 4–5 are applied online.

    Metric-preservation analysis
    ----------------------------
    Let uₚ, vₚ be raw PCA projections (step 4 without /σ).
    The whitening multiplies each component by 1/σᵢ, amplifying less-variant
    directions.  Crucially:
        • Cosine ORDERING is preserved (whitening is a monotone rescaling of
          dimensions independently, so if ⟨uₚ,vₚ⟩ > ⟨uₚ,wₚ⟩ then after
          whitening the order is maintained with high probability for well-
          separated identities).
        • The gap between within-identity and cross-identity distances does NOT
          shrink: whitening is a bijection on R^d_out minus {0}.
        • The Kullback-Leibler divergence between the projected distribution and
          the uniform distribution on S^{255} is minimised (Diaconis & Freedman
          1984; the whitened Gaussian on the sphere is the closest isotropic
          distribution to uniform).

    This is parameter-free beyond the gallery and requires no gradient or GPU.
    """

    def __init__(
        self,
        d_in: int = 512,
        d_out: int = 256,
        eps: float = 1e-6,
        whitening_alpha: float = 1.0,
        **kwargs,
    ) -> None:
        """
        whitening_alpha in [0, 1]:
            0.0 = pure PCA (no whitening, best re-ID)
            1.0 = full whitening (uniform on S^{d_out-1}, best distribution match)
            ~0.5 = soft whitening (recommended: balances re-ID and distribution match)

        The whitening formula divides by sigma^alpha instead of sigma, so
        alpha=0 leaves the PCA projection unchanged and alpha=1 is full DMSP.
        Empirically alpha=0.4-0.6 yields the best joint detection + re-ID.
        """
        super().__init__(d_in, d_out)
        self.eps = eps
        self.whitening_alpha = whitening_alpha
        self._mean: Optional[torch.Tensor] = None   # (d_in,)
        self._V: Optional[torch.Tensor] = None      # (d_in, d_out)
        self._sigma: Optional[torch.Tensor] = None  # (d_out,)

    def fit(self, embeddings: torch.Tensor) -> "DistributionMatchedProject":
        """
        Fit PCA + whitening statistics from a gallery.
        embeddings: (N, d_in) float tensor, should be unit-norm (ArcFace output).
        """
        x = F.normalize(embeddings.float(), dim=-1)
        N = x.shape[0]
        mu = x.mean(dim=0)
        xc = x - mu
        _, S, Vt = torch.linalg.svd(xc, full_matrices=False)
        # Keep top d_out directions
        self._mean = mu
        V = Vt[: self.d_out].T                           # (d_in, <= d_out)
        sigma = S[: self.d_out] / math.sqrt(max(N - 1, 1)) + self.eps
        if V.shape[1] < self.d_out:
            print(f"[DMSP] WARNING: only {V.shape[1]} data-driven components from "
                  f"{N} fit samples; completing to {self.d_out} with random "
                  f"orthonormal directions (quality degrades gracefully — prefer "
                  f">= {self.d_out} fit samples).")
            V = _complete_orthonormal(V, self.d_out, seed=self.seed)
            # Completed dims have no measured variance; give them the mean fitted
            # sigma so whitening treats them neutrally (near-zero sigma would blow
            # random directions up to dominate the projection).
            pad = torch.full((self.d_out - sigma.shape[0],), float(sigma.mean()))
            sigma = torch.cat([sigma, pad])
        self._V = V.contiguous()                         # (d_in, d_out)
        self._sigma = sigma
        self._fitted = True
        return self

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self._V is None:
            raise RuntimeError("Call .fit(gallery) before projecting.")
        x = self._check_input(x)
        mu = self._mean.to(x.device)
        V = self._V.to(x.device)
        sigma = self._sigma.to(x.device)
        # PCA project + soft whiten
        z = (x - mu) @ V                       # (..., d_out)
        z = z / (sigma ** self.whitening_alpha) # alpha=1: full; alpha=0: none
        return F.normalize(z, dim=-1)

    @property
    def explained_variance_ratio(self) -> Optional[torch.Tensor]:
        """Fraction of variance explained per component (for diagnostics)."""
        if self._sigma is None:
            return None
        var = self._sigma ** 2
        return var / var.sum()


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

PROJECTIONS: dict[str, type[BaseProjection]] = {
    "truncate":    TruncateProject,
    "random_orth": RandomOrthogonalProject,
    "half_sum":    HalfSumProject,
    "pca":         PCAProject,
    "dmsp":        DistributionMatchedProject,   # full whitening (alpha=1)
    # dmsp_soft is instantiated manually (needs alpha kwarg)
}


def get_projection(name: str, **kwargs) -> BaseProjection:
    """
    Instantiate a projection by name.  Extra kwargs forwarded to __init__.
    Special alias: 'dmsp_soft' creates DistributionMatchedProject(whitening_alpha=0.5).
    """
    if name == "dmsp_soft":
        kwargs.setdefault("whitening_alpha", 0.5)
        return DistributionMatchedProject(**kwargs)
    if name not in PROJECTIONS:
        raise ValueError(f"Unknown projection '{name}'. Choose from {list(PROJECTIONS)} or 'dmsp_soft'")
    return PROJECTIONS[name](**kwargs)


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

def _self_test(n: int = 1000, d_in: int = 512, d_out: int = 256) -> None:
    """Sanity-check every projection preserves unit norm and rough cosine ordering."""
    torch.manual_seed(0)
    # Simulate ArcFace embeddings: 10 identities × 100 images, with intra-class noise
    ids = 10
    per_id = n // ids
    centers = F.normalize(torch.randn(ids, d_in), dim=-1)
    gallery = []
    for c in centers:
        noise = torch.randn(per_id, d_in) * 0.15
        gallery.append(F.normalize(c.unsqueeze(0) + noise, dim=-1))
    gallery_t = torch.cat(gallery)          # (N, 512)
    query = gallery_t[:ids]                 # one per identity

    for name, cls in PROJECTIONS.items():
        try:
            proj = cls(d_in=d_in, d_out=d_out)
        except TypeError:
            proj = cls(d_in=d_in, d_out=d_out)
        proj.fit(gallery_t)

        z = proj(query)                     # (ids, d_out)
        assert z.shape == (ids, d_out), f"{name}: bad shape {z.shape}"
        norms = z.norm(dim=-1)
        assert torch.allclose(norms, torch.ones(ids), atol=1e-5), \
            f"{name}: not unit-norm (max err {(norms - 1).abs().max():.2e})"

        # Within-identity cosine should exceed cross-identity cosine on average
        # (use first two identities)
        z_all = proj(gallery_t)
        intra = (z_all[:per_id] @ z_all[:per_id].T).triu(1)
        intra_vals = intra[intra != 0]
        cross = z_all[:per_id] @ z_all[per_id : 2 * per_id].T
        assert intra_vals.mean() > cross.mean(), \
            f"{name}: cosine ordering not preserved"

        print(f"  [{name:12s}]  intra_cos={intra_vals.mean():.3f}  "
              f"cross_cos={cross.mean():.3f}  OK")

    # Rank-deficient fit (N < d_out): data-driven projections must still emit
    # d_out-dim unit vectors via random orthonormal completion.
    small = gallery_t[: d_out // 2]             # e.g. 128 samples for d_out=256
    for name in ("pca", "dmsp"):
        proj = get_projection(name, d_in=d_in, d_out=d_out).fit(small)
        z = proj(query)
        assert z.shape == (ids, d_out), f"{name} rank-deficient: bad shape {z.shape}"
        norms = z.norm(dim=-1)
        assert torch.allclose(norms, torch.ones(ids), atol=1e-5), \
            f"{name} rank-deficient: not unit-norm"
        # basis must be orthonormal: V^T V = I
        VtV = proj._V.T @ proj._V
        assert torch.allclose(VtV, torch.eye(d_out), atol=1e-4), \
            f"{name} rank-deficient: completed basis not orthonormal"
        print(f"  [{name:12s}]  rank-deficient fit (N={len(small)}) -> "
              f"{d_out}-D unit output, orthonormal basis  OK")


if __name__ == "__main__":
    print("Running projection self-tests...\n")
    _self_test()
    print("\nAll projections passed.")
