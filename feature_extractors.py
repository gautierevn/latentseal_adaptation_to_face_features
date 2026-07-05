"""
feature_extractors.py
======================
Image -> face-recognition feature vector.  This is the step BEFORE
projections.py (which maps that vector onto LatentSeal's S^{255}).

All extractor objects share the same interface:
    ext = get_feature_extractor("arcface")
    result = ext.extract(pil_img)          # None if no face detected
    emb, bbox = result                     # emb: (ext.dim,) unit-norm np.float32

Design constraints
------------------
* `dim` must match what projections.get_projection(..., d_in=ext.dim) expects
  (512 for ArcFace/AdaFace-style embeddings).
* `extract()` returns None on failed face detection instead of raising, so
  pipeline code can skip images uniformly regardless of backend.
* Swapping backbones should be a one-line change (`--extractor adaface`),
  never a code edit — that's the whole point of this file existing.

Implemented
-----------
1. ArcFaceExtractor  – InsightFace buffalo_l (ArcFace), CPU inference.
                       This is the backbone used throughout this repo so far.
2. AdaFaceExtractor  – registered but NOT implemented yet (see class docstring
                       for what's needed to finish it). Kept as an explicit
                       extension point rather than a silent fallback.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Base interface
# ---------------------------------------------------------------------------

class BaseFeatureExtractor:
    """Common interface for all image -> unit-norm face-embedding extractors."""

    dim: int = 512

    def extract(self, pil_img: Image.Image) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        """
        Returns (embedding, bbox) or None if no face was detected.
        embedding: (self.dim,) float32, unit-norm.
        bbox: (x1, y1, x2, y2) in pixel coordinates of the source image.
        """
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 1. ArcFace (InsightFace buffalo_l)
# ---------------------------------------------------------------------------

class ArcFaceExtractor(BaseFeatureExtractor):
    """
    InsightFace buffalo_l ArcFace embeddings (512-D, unit-norm).

    Downloads ~400 MB to ~/.insightface/models/ on first use.
    Runs on CPU by default: onnxruntime-gpu makes InsightFace return CUDA
    tensors internally that its own postprocessing then calls .numpy() on,
    which crashes detection. LatentSeal (PyTorch) can still use the GPU
    independently; ArcFace on CPU is fast enough for dataset-scale runs.
    """

    dim = 512

    def __init__(self, det_size: Tuple[int, int] = (160, 160)) -> None:
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=det_size)

    def extract(self, pil_img: Image.Image) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
        import cv2
        img_bgr = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
        faces = self.app.get(img_bgr)
        if not faces:
            return None
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        emb = face.normed_embedding.astype(np.float32)
        bbox = tuple(int(c) for c in face.bbox)
        return emb, bbox


# ---------------------------------------------------------------------------
# 2. AdaFace  (extension point — not implemented)
# ---------------------------------------------------------------------------

class AdaFaceExtractor(BaseFeatureExtractor):
    """
    AdaFace (512-D, unit-norm) — NOT YET IMPLEMENTED.

    Unlike ArcFace, AdaFace has no pip-installable inference package with
    bundled weights; the reference implementation is
    https://github.com/mk-minchul/AdaFace and requires manually downloading
    a checkpoint (e.g. ir_101 trained on WebFace4M/MS1MV2) and loading its
    net.py architecture directly.

    To finish this:
      1. Vendor or pip-install AdaFace's model definition (net.py) alongside
         a downloaded .ckpt.
      2. Implement `extract()` doing: detect face (reuse ArcFaceExtractor's
         detector or another aligner) -> align/crop to 112x112 -> run through
         the AdaFace backbone -> L2-normalize the 512-D output.
      3. Register it below (already wired into FEATURE_EXTRACTORS).

    Left as a stub (raises NotImplementedError) rather than silently aliasing
    to ArcFace, so a mistaken `--extractor adaface` fails loudly instead of
    producing misleading results.
    """

    dim = 512

    def __init__(self, checkpoint_path: Optional[str] = None) -> None:
        raise NotImplementedError(
            "AdaFaceExtractor is a registered extension point, not implemented yet. "
            "See the class docstring in feature_extractors.py for what's needed."
        )

    def extract(self, pil_img: Image.Image):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

FEATURE_EXTRACTORS = {
    "arcface": ArcFaceExtractor,
    "adaface": AdaFaceExtractor,
}

_INSTANCE_CACHE: dict = {}


def get_feature_extractor(name: str, cached: bool = True, **kwargs) -> BaseFeatureExtractor:
    """
    Instantiate (or fetch a cached instance of) a feature extractor by name.

    cached=True reuses one instance per name+kwargs for the process lifetime —
    extractors load onnx/torch models, which is expensive to repeat per call.
    """
    if name not in FEATURE_EXTRACTORS:
        raise ValueError(f"Unknown extractor '{name}'. Choose from {list(FEATURE_EXTRACTORS)}")
    key = (name, tuple(sorted(kwargs.items())))
    if cached and key in _INSTANCE_CACHE:
        return _INSTANCE_CACHE[key]
    inst = FEATURE_EXTRACTORS[name](**kwargs)
    if cached:
        _INSTANCE_CACHE[key] = inst
    return inst
