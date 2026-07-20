"""
attacks.py  –  Deepfake / face-swap attacks for watermark stress-testing
===============================================================================

Attack 1  InswapperAttack    InsightFace inswapper_128 ONNX GAN swap
Attack 2  FluxInpaintAttack  FLUX.1-dev diffusion face regeneration (4-bit local)
Attack 3  SimSwapAttack      SimSwap neural swap        (server bundle only)
Attack 4  InfoSwapAttack     InfoSwap identity swap      (server bundle only)
Attack 5  UniFaceAttack      UniFace reenact+swap        (server bundle only)
Attack 6  StarGANv2Attack    StarGAN-v2 reference synth  (server bundle only)

Attacks 3-6 are the deepfake generators used as baselines by the LampMark
(wangty1/LampMark) and LIDMark (vpsg-research/LIDMark) watermarking papers:
    SimSwap, InfoSwap, UniFace, StarGAN-v2   – shared by both papers
    CSCS                                      – LIDMark only
    E4S, StyleMask, HyperReenact              – LampMark only
None of them are self-contained downloads like inswapper_128 – each requires
cloning the method's own upstream repo and placing pretrained checkpoints
(some gated behind a manual request form, e.g. InfoSwap). That setup is too
heavy for a local dev box, so – like SimSwapAttack – these are stubs here;
the real implementation lives in create_server_bundle.py / server_attack.py
for a dedicated GPU server.

Local run (RTX 5070 Ti 16 GB):
    attack1 = InswapperAttack()
    attack2 = FluxInpaintAttack()          # downloads ~12 GB FLUX on first use
    result  = attack1.attack(wm_img, donor_img, face_app)
    result2 = attack2.attack(wm_img, face_bbox)

Server bundle (SimSwap / InfoSwap / UniFace / StarGAN-v2 / FLUX full bf16):
    python create_server_bundle.py          # zips watermarked images + script
"""

from __future__ import annotations

import os
import cv2
import json
import numpy as np
import torch
from pathlib import Path
from typing import Optional, Tuple
from PIL import Image, ImageDraw, ImageFilter
from tqdm import tqdm

MODELS_DIR  = Path("./models")
RESULTS_DIR = Path("./results")
os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Attack 1 – InsightFace inswapper_128  (GAN face swap, local GPU)
# ---------------------------------------------------------------------------

class InswapperAttack:
    """
    InsightFace inswapper_128.onnx  –  state-of-the-art GAN face swap.

    Replaces the face in the watermarked image with a donor identity.
    Downloads ~500 MB model from HuggingFace on first use.
    Runs on GPU via onnxruntime-gpu (CUDAExecutionProvider).
    """

    HF_REPO = "ezioruan/inswapper_128.onnx"
    HF_FILE = "inswapper_128.onnx"

    def __init__(self):
        self.model_path = MODELS_DIR / self.HF_FILE
        if not self.model_path.exists():
            self._download()
        self._load()

    def _download(self) -> None:
        from huggingface_hub import hf_hub_download
        print("[InswapperAttack] Downloading inswapper_128.onnx (~500 MB) ...")
        hf_hub_download(
            repo_id=self.HF_REPO,
            filename=self.HF_FILE,
            local_dir=str(MODELS_DIR),
        )
        print("[InswapperAttack] Download complete.")

    def _load(self) -> None:
        import onnxruntime as ort
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if torch.cuda.is_available()
            else ["CPUExecutionProvider"]
        )
        # InsightFace model zoo handles the ONNX session setup
        from insightface.model_zoo import get_model
        self.swapper = get_model(str(self.model_path), providers=providers)
        print(f"[InswapperAttack] Loaded  (providers={providers[0]})")

    def attack(
        self,
        watermarked_img: Image.Image,
        donor_img: Image.Image,
        face_app,           # insightface.app.FaceAnalysis instance
    ) -> Optional[Image.Image]:
        """
        Swap the face in watermarked_img with the identity from donor_img.
        Returns None if face detection fails on either image.
        """
        def _to_bgr(pil: Image.Image) -> np.ndarray:
            return cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)

        def _largest_face(faces):
            return max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))

        target_bgr = _to_bgr(watermarked_img)
        donor_bgr  = _to_bgr(donor_img)

        target_faces = face_app.get(target_bgr)
        donor_faces  = face_app.get(donor_bgr)

        if not target_faces or not donor_faces:
            return None

        result_bgr = self.swapper.get(
            target_bgr,
            _largest_face(target_faces),
            _largest_face(donor_faces),
            paste_back=True,
        )
        return Image.fromarray(cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB))


# ---------------------------------------------------------------------------
# Attack 2 – FLUX.1-dev diffusion inpainting  (identity regeneration, local)
# ---------------------------------------------------------------------------

class FluxInpaintAttack:
    """
    FLUX.1-dev face inpainting  –  diffusion-based identity regeneration.

    The face region (from bbox) is masked and FLUX generates a completely
    new identity conditioned on the surrounding context.  This destroys all
    GAN-specific artefacts that inswapper leaves behind, giving a qualitatively
    different attack distribution.

    Memory footprint with 4-bit quantization on RTX 5070 Ti (16 GB):
        transformer  ~3.5 GB (nf4)
        T5-XXL       ~2.5 GB (nf4, CPU-offloaded when not in use)
        VAE          ~0.4 GB
        Total GPU    ~6-8 GB  (well within 16 GB)

    First use downloads ~12 GB from black-forest-labs/FLUX.1-dev.
    Requires: pip install diffusers>=0.30 transformers accelerate bitsandbytes
    """

    MODEL_ID   = "black-forest-labs/FLUX.1-dev"
    PROMPT     = (
        "photorealistic face of a completely different person, "
        "same head pose, same ambient lighting, same background, "
        "sharp, high resolution, consistent skin tone"
    )
    N_STEPS    = 28
    GUIDANCE   = 3.5
    STRENGTH   = 0.99
    SEED       = 42
    TARGET_SZ  = 512       # FLUX inpaints at this resolution, result is resized back

    def __init__(self, use_4bit: bool = True):
        self.use_4bit = use_4bit
        self.pipe     = None
        self._ok      = None

    # ------------------------------------------------------------------
    def is_available(self) -> bool:
        """Returns True if FLUX loaded successfully."""
        if self._ok is None:
            try:
                self._load_pipeline()
                self._ok = True
            except Exception as exc:
                print(f"[FluxInpaintAttack] Failed to load locally: {exc}")
                self._ok = False
        return self._ok

    def _load_pipeline(self) -> None:
        # diffusers >=0.30 requires quantization to be applied per-component,
        # not via quantization_config on the pipeline itself.
        # We quantize only the transformer (the largest component, ~12 GB bf16
        # -> ~3.5 GB nf4). T5 text encoder stays in bf16 and is CPU-offloaded.
        from diffusers import FluxInpaintPipeline, FluxTransformer2DModel

        print(f"[FluxInpaintAttack] Loading {self.MODEL_ID} "
              f"(first run: ~24 GB download) ...")

        if self.use_4bit:
            try:
                from transformers import BitsAndBytesConfig
                bnb = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )
                print("[FluxInpaintAttack] Loading transformer in nf4 ...")
                transformer = FluxTransformer2DModel.from_pretrained(
                    self.MODEL_ID,
                    subfolder="transformer",
                    quantization_config=bnb,
                    torch_dtype=torch.bfloat16,
                )
                pipe = FluxInpaintPipeline.from_pretrained(
                    self.MODEL_ID,
                    transformer=transformer,
                    torch_dtype=torch.bfloat16,
                )
            except ImportError:
                print("[FluxInpaintAttack] bitsandbytes not found; loading bf16.")
                pipe = FluxInpaintPipeline.from_pretrained(
                    self.MODEL_ID, torch_dtype=torch.bfloat16)
        else:
            pipe = FluxInpaintPipeline.from_pretrained(
                self.MODEL_ID, torch_dtype=torch.bfloat16)

        pipe.enable_model_cpu_offload()   # moves layers CPU<->GPU as needed
        try:
            pipe.enable_vae_slicing()
        except AttributeError:
            pass
        self.pipe = pipe
        print("[FluxInpaintAttack] Ready.")

    # ------------------------------------------------------------------
    @staticmethod
    def _face_mask(img: Image.Image, bbox: Tuple[int,int,int,int],
                   expand: float = 0.20) -> Image.Image:
        """Soft elliptical mask around the face bbox."""
        w, h = img.size
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        px, py = int(bw * expand), int(bh * expand)
        x1 = max(0, x1 - px); y1 = max(0, y1 - py)
        x2 = min(w, x2 + px); y2 = min(h, y2 + py)
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).ellipse([x1, y1, x2, y2], fill=255)
        blur_r = max(3, min(bw, bh) // 8)
        return mask.filter(ImageFilter.GaussianBlur(radius=blur_r))

    def attack(
        self,
        watermarked_img: Image.Image,
        face_bbox: Tuple[int,int,int,int],
    ) -> Optional[Image.Image]:
        """
        Replace face with FLUX-generated different identity.
        Image is upscaled to TARGET_SZ for inference, then restored to original size.
        """
        if self.pipe is None:
            self._load_pipeline()

        orig_w, orig_h = watermarked_img.size
        sz = self.TARGET_SZ

        # Upscale (LFW images are 125x94; FLUX needs >=512)
        img_up = watermarked_img.resize((sz, sz), Image.LANCZOS)
        sx, sy = sz / orig_w, sz / orig_h
        x1, y1, x2, y2 = face_bbox
        bbox_up = (int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy))
        mask_up = self._face_mask(img_up, bbox_up)

        gen = torch.Generator("cuda").manual_seed(self.SEED)
        out = self.pipe(
            prompt=self.PROMPT,
            image=img_up,
            mask_image=mask_up,
            num_inference_steps=self.N_STEPS,
            strength=self.STRENGTH,
            guidance_scale=self.GUIDANCE,
            generator=gen,
        ).images[0]

        return out.resize((orig_w, orig_h), Image.LANCZOS)


# ---------------------------------------------------------------------------
# Attack 3 – SimSwap  (server bundle stub)
# ---------------------------------------------------------------------------

class SimSwapAttack:
    """
    SimSwap face swap (neuralchen/SimSwap).

    Architecturally distinct from inswapper_128 (uses a different identity
    injection mechanism via adaptive instance normalisation layers).
    Setup is non-trivial and best run on a server; see create_server_bundle().

    This stub raises NotImplementedError locally and is fully implemented
    in server_bundle/server_attack.py.
    """

    def is_available(self) -> bool:
        return False

    def attack(self, *args, **kwargs):
        raise NotImplementedError(
            "SimSwap is not set up locally. "
            "Run: python create_server_bundle.py  →  unzip on server  →  "
            "bash run.sh --attack simswap"
        )


# ---------------------------------------------------------------------------
# Attack 4 – InfoSwap  (server bundle stub)
# ---------------------------------------------------------------------------

class InfoSwapAttack:
    """
    InfoSwap face swap (GGGHSL/InfoSwap-master, CVPR 2021).

    Information-bottleneck-disentangled identity swap. Used as the unseen
    (test-only) deepfake generator in LIDMark and as a training/eval target
    in LampMark.

    Pretrained weights are NOT publicly downloadable: the authors require an
    emailed request ("APPLY FOR MODELS" to grace.heseri@gmail.com from an
    institutional address) before releasing checkpoints_512/*.pth and the
    IR-SE50 encoder weights. See server_attack.py's setup_infoswap() for the
    exact files/paths expected once you have them.

    This stub raises NotImplementedError locally and is fully implemented
    in server_bundle/server_attack.py.
    """

    def is_available(self) -> bool:
        return False

    def attack(self, *args, **kwargs):
        raise NotImplementedError(
            "InfoSwap is not set up locally. "
            "Run: python create_server_bundle.py  →  unzip on server  →  "
            "bash run.sh --attack infoswap"
        )


# ---------------------------------------------------------------------------
# Attack 5 – UniFace  (server bundle stub)
# ---------------------------------------------------------------------------

class UniFaceAttack:
    """
    UniFace face swap (xc-csc101/UniFace, ECCV 2022).

    Unified reenactment + swapping framework (StyleMapGAN-based encoder/
    generator). Used as a training/eval baseline in both LampMark and
    LIDMark.

    Pretrained "swap" checkpoint is on Google Drive (publicly shared, no
    request form): see server_attack.py's setup_uniface() which fetches it
    via gdown. Requires CUDA (the official inference path runs the model in
    fp16 and has no CPU fallback).

    This stub raises NotImplementedError locally and is fully implemented
    in server_bundle/server_attack.py.
    """

    def is_available(self) -> bool:
        return False

    def attack(self, *args, **kwargs):
        raise NotImplementedError(
            "UniFace is not set up locally. "
            "Run: python create_server_bundle.py  →  unzip on server  →  "
            "bash run.sh --attack uniface"
        )


# ---------------------------------------------------------------------------
# Attack 6 – StarGAN-v2  (server bundle stub)
# ---------------------------------------------------------------------------

class StarGANv2Attack:
    """
    StarGAN-v2 reference-guided synthesis (clovaai/stargan-v2, CVPR 2020).

    Used as a training/eval baseline in both LampMark and LIDMark. Note this
    is a domain-conditioned style-transfer/reenactment method, not a
    donor-identity swap like the others: the "attack" restyles the face
    toward a reference image's domain (e.g. the CelebA-HQ male/female split)
    rather than transplanting a specific identity.

    Pretrained CelebA-HQ checkpoint + face-alignment (wing) weights are
    public, direct-download Dropbox links (no login/gating) – the only one
    of these four that's fully auto-downloadable. See server_attack.py's
    setup_stargan().

    This stub raises NotImplementedError locally and is fully implemented
    in server_bundle/server_attack.py.
    """

    def is_available(self) -> bool:
        return False

    def attack(self, *args, **kwargs):
        raise NotImplementedError(
            "StarGAN-v2 is not set up locally. "
            "Run: python create_server_bundle.py  →  unzip on server  →  "
            "bash run.sh --attack stargan"
        )


# ---------------------------------------------------------------------------
# Attack 7 – Proxy paste  (crude baseline, no GPU/models beyond the extractor)
# ---------------------------------------------------------------------------

class ProxyPasteAttack:
    """
    Crude deepfake simulation: paste a donor's face region onto the
    watermarked image via a feathered elliptical mask.

    Not a real deepfake (no GANs/diffusion) but models the key property any
    face-swap shares: the watermarked face region is overwritten by a
    different identity's pixels. Useful as a fast, dependency-free floor
    baseline before running inswapper/FLUX.
    """

    def attack(
        self,
        watermarked_img: Image.Image,
        donor_img: Image.Image,
        victim_bbox: Tuple[int, int, int, int],
        extractor,   # feature_extractors.BaseFeatureExtractor, used to locate the donor's face
    ) -> Optional[Image.Image]:
        res = extractor.extract(donor_img)
        if res is None:
            donor_crop = donor_img
        else:
            _, (dx1, dy1, dx2, dy2) = res
            dx1, dy1 = max(0, dx1), max(0, dy1)
            dx2, dy2 = min(donor_img.width, dx2), min(donor_img.height, dy2)
            donor_crop = donor_img.crop((dx1, dy1, dx2, dy2)) if dx2 > dx1 and dy2 > dy1 else donor_img

        x1, y1, x2, y2 = victim_bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(watermarked_img.width, x2), min(watermarked_img.height, y2)
        if x2 <= x1 or y2 <= y1:
            return None

        face_w, face_h = x2 - x1, y2 - y1
        donor_face = donor_crop.resize((face_w, face_h), Image.LANCZOS).convert("RGB")

        mask = Image.new("L", (face_w, face_h), 0)
        ImageDraw.Draw(mask).ellipse(
            [face_w // 8, face_h // 8, face_w * 7 // 8, face_h * 7 // 8], fill=255
        )
        mask = mask.filter(ImageFilter.GaussianBlur(radius=max(1, face_w // 10)))

        result = watermarked_img.copy()
        result.paste(donor_face, (x1, y1), mask)
        return result


# ---------------------------------------------------------------------------
# Utility – run one attack on saved watermarked images and score
# ---------------------------------------------------------------------------

def evaluate_attack(
    attack_name: str,
    attack_fn,                    # callable(wm_img, ...) -> fake_img | None
    wm_dir: Path,
    metadata: list,
    wm_model,                     # latseal watermarker
    gallery_proj: np.ndarray,     # (N, 256) projected gallery embeddings
    gallery_ids: list,
    projection,                   # fitted projection callable
) -> dict:
    """
    Run attack_fn on every watermarked image; extract watermark from result;
    compute cosine scores against stored embeddings.

    Returns dict with genuine_scores, impostor_scores, and all metric fields.
    """
    import latseal as ls
    from metrics import evaluate_all, rank1_reid

    genuine_scores, impostor_scores = [], []
    z_stored_list, z_auth_list, z_fake_list = [], [], []
    id_labels = []

    print(f"\n{'='*60}")
    print(f"  Attack: {attack_name}  ({len(metadata)} images)")
    print(f"{'='*60}")

    pbar = tqdm(list(enumerate(metadata)), desc=attack_name, unit="img")
    for i, meta in pbar:
        wm_path = wm_dir / meta["filename"]
        if not wm_path.exists():
            continue

        img_wm = Image.open(wm_path).convert("RGB")
        z      = np.array(meta["z_stored"], dtype=np.float32)   # (256,)
        z      = z / (np.linalg.norm(z) + 1e-10)

        # Extract genuine score (same image, no attack)
        z_auth_t = ls.detect(img_wm, secret_key=meta["secret_key"])
        z_auth   = z_auth_t.detach().cpu().numpy()
        s_auth   = float(np.dot(z, z_auth) / (np.linalg.norm(z_auth) + 1e-10))
        genuine_scores.append(s_auth)
        z_stored_list.append(z)
        z_auth_list.append(z_auth)
        id_labels.append(meta["identity"])

        # Apply attack
        try:
            fake_img = attack_fn(img_wm, meta)
            if fake_img is None:
                raise ValueError("attack returned None")
            z_fake_t = ls.detect(fake_img, secret_key=meta["secret_key"])
            z_fake   = z_fake_t.detach().cpu().numpy()
            s_fake   = float(np.dot(z, z_fake) / (np.linalg.norm(z_fake) + 1e-10))
            impostor_scores.append(s_fake)
            z_fake_list.append(z_fake)
        except Exception as exc:
            pbar.write(f"  [warn] attack failed img {i}: {exc}")

        if impostor_scores:
            pbar.set_postfix(genuine=f"{np.mean(genuine_scores):.3f}",
                              impostor=f"{np.mean(impostor_scores):.3f}")

    g   = np.array(genuine_scores)
    imp = np.array(impostor_scores) if impostor_scores else np.zeros(max(1, len(g)))
    z_s = np.stack(z_stored_list)
    z_a = np.stack(z_auth_list)
    z_f = np.stack(z_fake_list) if z_fake_list else np.random.randn(*z_s.shape).astype(np.float32)
    z_f = z_f / (np.linalg.norm(z_f, axis=1, keepdims=True) + 1e-10)

    results = evaluate_all(
        g, imp,
        z_embedded=z_s,
        z_extracted_genuine=z_a,
        z_extracted_fake=z_f,
        label=attack_name,
    )

    r1 = rank1_reid(z_a, gallery_proj, id_labels, gallery_ids)
    print(f"  Rank-1 re-ID (extracted vs gallery): {r1:.4f}")
    results["rank1_reid"] = r1

    return results
