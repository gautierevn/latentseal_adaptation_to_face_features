# Datasets used by concurrent proactive-watermarking methods

Compiled 2026-07-05 via live web search (most of these papers are 2024–2026 and
outside static training knowledge — do not treat this as memorized fact,
spot-check the primary sources below before citing). Covers every method
referenced in `report.md` / `baseline.py`'s `SOTA_BASELINES`.

## Summary table

| Method | Training dataset | Eval dataset(s) | Attacks tested against |
|---|---|---|---|
| **FaceSigns** | CelebA (256×256, center-cropped/resized, one face/image) | CelebA held-out split | Benign transforms + simulated face-swap/reenactment during training |
| **LampMark** | CelebA-HQ | CelebA-HQ + LFW | SimSwap, InfoSwap, UniFace, E4S, StarGAN, StyleMask, HyperReenact |
| **FractalForensics** | CelebA-HQ (30,000 images) | CelebA-HQ + LFW (5,749 identities, generalization test) | Face-swap family (specific generators not stated in available sources) |
| **LIDMark** ("All in One", CVPR 2026) | CelebA-HQ (30,000 images, 128×128 & 256×256) | CelebA-HQ + LFW (2,000 test images) | Common distortions (Identity, Resize, GaussBlur, MedBlur, JpegTest, JpegMask) + deepfakes: SimSwap, UniFace, CSCS, StarGAN-v2 (trained), InfoSwap (held out). No geometric attacks, no diffusion editors. See gap analysis below. |
| **RE-Mark** | VGGFace2 (3.31M images, 9,131 identities) | VGGFace2 | 5 different face-swap engines + Gaussian noise/blur, mixed during training |
| **Diff-ID** | — | FaceForensics++ (FF++: DeepFakes, FaceSwap, FaceSwap-Kowalski, FaceShifter, Face2Face, NeuralTextures) | The FF++ manipulation families themselves |
| **FaceProtect** (GODWGM) | Dlib 128-D vectors from CelebA/FaceForensics-family images (exact split unconfirmed) | same family | Not confirmed in available sources |
| **SAiW** | IndicSideFace (984 genuine images / 164 Indian subjects + 21,648 deepfakes via 5 identity-swap + 1 attribute method) | + FaceForensics (FF), FF++, CelebA | 5 identity-swap methods + 1 attribute-editing tool |
| **GIFGuard** | GIFfaces — new dataset built by the authors, 50,000 GIF samples | GIFfaces | Video/GIF-domain deepfakes (frame drops, desync) |
| **FakeTracer** | CelebDF | CelebDF | Face-swap DeepFakes (trace implanted into the *generator's* training, not the image) |
| **ID-Eraser** | Cross-dataset (exact training set unconfirmed) | 5 face-swap models + Tencent commercial API (black-box) | Face-swapping systems directly |
| **AdvMark / ConMark** | Not confirmed | Not confirmed | Deepfake detectors themselves (attack = passive-detector evasion, not a face-swap) |
| **DualSecure** | **Could not verify as a real paper.** No arXiv/ScienceDirect hit matches this exact name + the PSNR≈43dB/SSIM≈0.994 figures in `report.md`. Closest numeric match found: Meta's WAM (Watermark Anything Model, PSNR 42.25 / SSIM 0.994) — `report.md` may have renamed or paraphrased it. Treat this row skeptically until re-verified. |
| **Locality-hypothesis study** (unnamed, cited in `report.md`) | VGGFace2, 6 face-swap generator families, region-aware protocol | VGGFace2 | 6 face-swap families |

## Gap analysis: LIDMark ("All in One", arXiv 2602.23523, CVPR 2026)

Method recap: embeds a 152-D watermark = 136-D fragile landmark template (68
normalized (x,y) coordinates) + 16-bit robust source ID (SHA-256 of filename).
Detection/localization = compare decoder-recovered landmarks against landmarks
re-detected from the image (AED vs. a 3.24 px threshold); tracing = decode the
16-bit ID. Reviewed 2026-07-06 from the arXiv HTML (v1) — verify against the
camera-ready before citing specifics.

Gaps, roughly by severity — each is a potential differentiator for this repo:

1. **No geometric attacks, and the design is structurally broken by them.**
   Distortion pool is Identity/Resize/blur/JPEG only. Landmarks are normalized
   to image width/height, so any benign **crop** desynchronizes the coordinate
   frame → every cropped-but-authentic image flags as fake. Social-media
   auto-crop makes this a deployment blocker, not an edge case.
2. **No false-positive story for unwatermarked images.** Eval only compares
   manipulated-watermarked vs. benign-watermarked. A never-watermarked photo
   decodes to garbage landmarks → large AED → "fake". No watermark-presence
   gate, and 16 bits is too small to serve as one at scale (1/65k random
   match; birthday collisions across any real database).
3. **Zero security analysis; the ID is not a security mechanism.** ID =
   SHA-256(filename) truncated to 16 bits — no secret key, computable by
   anyone. Forgery is trivial: run face alignment on the deepfake, re-embed
   its own landmarks + a copied ID → passes the consistency check. No
   removal attacks tested (no VAE/diffusion regeneration attacks), no
   adaptive attacker.
4. **Detection only sees what moves landmarks.** 68-point scheme covers
   brows/eyes/nose/mouth/jawline — no forehead, cheeks, ears, hair,
   background. Texture-only edits (retouching, makeup/skin/age edits,
   inpainting outside the landmark hull) are invisible by construction. Face
   swaps preserve pose/expression by design, so the detectable residue is
   subtle → detection AUC 0.9388 (mediocre vs. passive detectors), threshold
   tuned via Youden's J on the test distribution (leakage).
5. **"Localization" is region-level labels, not masks.** Only "which facial
   component is inconsistent", only for landmark-covered regions; no IoU/Dice
   or any quantitative localization metric reported (contrast EditGuard's
   pixel masks).
6. **Verifier inherits the off-the-shelf landmark detector's failure modes.**
   Occlusion/profile pose/low light add px-scale alignment error against a
   3.24 px threshold; also a soft target for adversarial perturbations that
   nudge the *detector* back into agreement.
7. **Narrow evaluation scope.** 128×128 and 256×256 only (px thresholds won't
   transfer to 1080p); no video; trained on 4 specific manipulation methods
   with 1 held out; no diffusion-based editors; admits 16.4% BER on
   StarGAN-v2 — i.e. **tracing fails exactly on regeneration-style fakes**,
   the case where tracing matters most.

Capacity note: the headline "152-dim watermark" is misleading — the robust,
traceable payload is **16 bits**, smaller than every baseline it compares
against (MBRS/SepMark/etc. carry 30–128 bits); the other 136 dims are a
fragile template. A keyed hash of the quantized landmark configuration
(a few bits, or ~6–10 per-region checksums for their coarse localization)
would buy the same detection signal at a fraction of the payload.

## Pattern across the literature

CelebA-HQ is the dominant **training** set (LampMark, LIDMark, FractalForensics,
FaceSigns-adjacent work), with **LFW used almost exclusively as a secondary /
generalization eval set**, never for training. FF++, CelebDF, and VGGFace2 show
up specifically when a paper needs many *identities* (VGGFace2) or curated
*manipulation families* (FF++, CelebDF) for attack evaluation.

This matches how this repo's `pipeline.py` currently uses LFW (`--dataset
lfw`): fit the projection on a small in-repo gallery, no retraining — i.e. the
same "LFW as eval/generalization corpus" role it plays in LampMark/LIDMark,
not the "CelebA-HQ as training corpus" role.

## Extending `pipeline.py` to match

CelebA-HQ isn't sklearn-downloadable like LFW, so adding a `--dataset
celeba-hq` option to `pipeline.py`'s embed stage would need a manual download
step, but otherwise reuses the same `_load_image_dir`-style loader already in
`pipeline.py` — no new abstraction needed for closer apples-to-apples
comparison with this literature later.

## Sources

- [FaceSigns (arXiv 2204.01960)](https://arxiv.org/abs/2204.01960)
- [LampMark (arXiv 2411.17209)](https://arxiv.org/html/2411.17209v1)
- [FractalForensics (arXiv 2504.09451)](https://arxiv.org/abs/2504.09451)
- [LIDMark / "All in One" (arXiv 2602.23523, CVPR 2026)](https://arxiv.org/abs/2602.23523)
- [RE-Mark (TechRxiv)](https://www.techrxiv.org/users/958030/articles/1327229)
- [Diff-ID (arXiv 2303.18174)](https://arxiv.org/abs/2303.18174)
- [FaceProtect / "Facial Features Matter" (arXiv 2411.14798)](https://arxiv.org/abs/2411.14798)
- [SAiW (arXiv 2603.23178)](https://arxiv.org/abs/2603.23178)
- [GIFGuard (arXiv 2604.26519)](https://arxiv.org/abs/2604.26519)
- [FakeTracer (arXiv 2307.14593)](https://arxiv.org/abs/2307.14593)
- [ID-Eraser (arXiv 2604.21465)](https://arxiv.org/abs/2604.21465)
- [Are Watermarks Bugs for Deepfake Detectors? (AdvMark, arXiv 2404.17867)](https://arxiv.org/abs/2404.17867)
- [Versatile and harmless deepfake proactive forensics via conditional watermarking (ConMark)](https://www.sciencedirect.com/science/article/abs/pii/S0020025525011673)
