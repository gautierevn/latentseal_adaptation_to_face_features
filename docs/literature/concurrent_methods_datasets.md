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
| **LIDMark** ("All in One", CVPR 2026) | CelebA-HQ | CelebA-HQ + LFW | Not fully specified in available sources |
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
