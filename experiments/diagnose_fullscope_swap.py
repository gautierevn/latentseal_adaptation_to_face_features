"""
experiments/diagnose_fullscope_swap.py
========================================
Diagnoses two things about a full-scope swap directory against the
watermarked originals it was generated from:

  1. Coverage: how many wm_metadata.json-listed images are MISSING from
     --swap-dir (the generator's swap_fn returned None / raised, per
     score_and_save's own exception handling in create_server_bundle.py)
     vs present.
  2. For present pairs, cos-id (ArcFace cosine between the ORIGINAL
     watermarked image and the swap output), using det_size=(640,640) --
     full-scope photos, NOT the (160,160) crop-tuned detector used
     elsewhere in this repo (exp3_fullscope_coco.py's own rationale for
     640x640 applies here identically). This distinguishes "the binding
     protocol failed to flag a real identity change" from "the swap
     barely changed the visible identity in the first place", which would
     explain a surprisingly low miss rate without anything being wrong
     with the protocol.

Run:
    python experiments/diagnose_fullscope_swap.py \\
        --wm-dir coco_fullscope/results/watermarked_images \\
        --wm-meta coco_fullscope/results/wm_metadata.json \\
        --swap-dir coco_fullscope/server_bundle_fullscope/results/deepfakes_uniface
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

TAU_ID_FALLBACK = 0.226   # sec:lgw-decoup's FPR-1e-3 calibration; see --tau-from


class FullSceneReader:
    """ArcFace embedding of the largest face, full-scene det_size (not the
    (160,160) crop-tuned detector used elsewhere in this repo)."""

    def __init__(self) -> None:
        from feature_extractors import get_face_analysis
        self.app = get_face_analysis(det_size=(640, 640))

    def embed(self, img: Image.Image):
        import cv2
        bgr = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        faces = self.app.get(bgr)
        if not faces:
            return None
        f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        emb = getattr(f, "normed_embedding", None)
        return np.asarray(emb, dtype=np.float32) if emb is not None else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    ap.add_argument("--wm-dir", type=Path, required=True)
    ap.add_argument("--wm-meta", type=Path, required=True)
    ap.add_argument("--swap-dir", type=Path, required=True)
    ap.add_argument("--tau-from", type=Path, default=None,
                    help="Load cos-id threshold from a landmark_identity_decoupling_"
                         "*.json's summary.tau_far_0p1pct instead of the hardcoded "
                         "fallback (see build_qualitative_figure.py's --tau-from).")
    args = ap.parse_args()

    for p in (args.wm_dir, args.swap_dir, args.wm_meta):
        if not p.exists():
            sys.exit(f"[!] {p} not found.")

    if args.tau_from is not None:
        tau_id = json.loads(args.tau_from.read_text())["summary"]["tau_far_0p1pct"]
        print(f"[*] tau={tau_id:.4f} (from {args.tau_from})")
    else:
        tau_id = TAU_ID_FALLBACK
        print(f"[*] tau={tau_id:.4f} (hardcoded fallback -- pass --tau-from for the "
              f"exact calibrated value)")

    wm_meta = json.loads(args.wm_meta.read_text())
    n_total = len(wm_meta)
    present = [m for m in wm_meta if (args.swap_dir / m["filename"]).exists()]
    missing = n_total - len(present)
    print(f"[*] {n_total} images in wm_metadata.json, {len(present)} present in "
          f"{args.swap_dir} ({missing} missing = swap_fn failed on those)")

    rd = FullSceneReader()
    cos_scores = []
    orig_det_fail = swap_det_fail = 0
    from tqdm import tqdm
    for m in tqdm(present, desc="cos-id", unit="img"):
        orig = Image.open(args.wm_dir / m["filename"]).convert("RGB")
        swap = Image.open(args.swap_dir / m["filename"]).convert("RGB")
        e0 = rd.embed(orig)
        if e0 is None:
            orig_det_fail += 1
            continue
        e1 = rd.embed(swap)
        if e1 is None:
            swap_det_fail += 1
            continue
        cos_scores.append(float(np.dot(e0, e1)))

    if not cos_scores:
        sys.exit(f"[!] No usable pairs (orig det-fail {orig_det_fail}, "
                 f"swap det-fail {swap_det_fail}) -- can't compute cos-id.")

    cos = np.array(cos_scores)
    above_tau = float(np.mean(cos >= tau_id))
    print(f"\n[*] cos-id over {len(cos)} pairs (orig det-fail {orig_det_fail}, "
          f"swap det-fail {swap_det_fail}):")
    print(f"    mean {cos.mean():.4f}  median {np.median(cos):.4f}  "
          f"std {cos.std():.4f}")
    print(f"    {above_tau:.1%} of swaps have cos-id >= tau ({tau_id:.4f}) -- "
          f"i.e. ArcFace does NOT register these as a changed identity at all.")
    if above_tau > 0.2:
        print(f"[!] {above_tau:.1%} is high -- this generator's full-scope swaps may "
              f"often be failing to change the visible identity, which would show up "
              f"as a low binding-protocol miss rate for a reason unrelated to the "
              f"protocol itself. Worth eyeballing a few images in {args.swap_dir}.")


if __name__ == "__main__":
    main()
