"""
create_server_bundle.py  –  Package data + scripts for server-side attacks
==========================================================================

Creates server_bundle.zip containing:
  watermarked_images/     all watermarked PNGs
  gallery_images/         gallery donor PNGs
  wm_metadata.json        per-image metadata (z, bbox, identity, donor)
  gallery_meta.json       gallery identity metadata
  gallery_proj.npy        (N, 256) projected gallery embeddings
  gallery_ids.npy         gallery identity labels
  server_attack.py        self-contained script: SimSwap + FLUX (full bf16)
  requirements_server.txt dependencies
  run.sh                  one-liner entrypoint

Usage:
    python create_server_bundle.py

On the server:
    unzip server_bundle.zip -d server_bundle/
    cd server_bundle/
    pip install -r requirements_server.txt
    # Accept FLUX.1-dev license on HuggingFace, then:
    huggingface-cli login
    bash run.sh
"""

from __future__ import annotations

import os
import zipfile
import textwrap
from pathlib import Path

RESULTS_DIR = Path("./results")
BUNDLE_ZIP  = Path("./server_bundle.zip")

SERVER_ATTACK_PY = textwrap.dedent("""\
\"\"\"
server_attack.py  –  SimSwap + FLUX.1-dev attacks (server / big-GPU version)
=============================================================================

Requires: NVIDIA GPU with >= 24 GB VRAM for FLUX full bf16 (or >= 16 GB with 4-bit)
          SimSwap setup below is handled automatically on first run.

Run: python server_attack.py
     python server_attack.py --attack simswap    # SimSwap only
     python server_attack.py --attack flux       # FLUX only
     python server_attack.py --attack both       # SimSwap + FLUX
\"\"\"
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys
import numpy as np
import torch
from pathlib import Path
from PIL import Image

WM_DIR      = Path("watermarked_images")
GALLERY_DIR = Path("gallery_images")
OUT_DIR     = Path("results")
os.makedirs(OUT_DIR, exist_ok=True)

SECRET_KEY = 2024


def load_meta():
    with open("wm_metadata.json")  as f: wm_meta  = json.load(f)
    with open("gallery_meta.json") as f: gal_meta = json.load(f)
    return wm_meta, gal_meta


def build_donor_map(gal_meta):
    return {g["identity"]: Image.open(GALLERY_DIR / g["filename"]).convert("RGB")
            for g in gal_meta if (GALLERY_DIR / g["filename"]).exists()}


# ---------------------------------------------------------------------------
# SimSwap setup (auto-clones neuralchen/SimSwap, downloads pretrained model)
# ---------------------------------------------------------------------------

SIMSWAP_DIR   = Path("./SimSwap")
SIMSWAP_MODEL = "people.h5"   # SimSwap's default checkpoint (~500 MB)

def setup_simswap() -> bool:
    if not SIMSWAP_DIR.exists():
        print("[SimSwap] Cloning neuralchen/SimSwap ...")
        ret = subprocess.run(
            ["git", "clone", "--depth=1",
             "https://github.com/neuralchen/SimSwap.git",
             str(SIMSWAP_DIR)],
            capture_output=True, text=True
        )
        if ret.returncode != 0:
            print(f"[SimSwap] git clone failed: {ret.stderr}")
            return False

    # Install SimSwap requirements
    req = SIMSWAP_DIR / "requirements.txt"
    if req.exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(req), "-q"])

    # Download pretrained model if needed
    model_dir = SIMSWAP_DIR / "arcface_model"
    os.makedirs(model_dir, exist_ok=True)
    checkpoint = SIMSWAP_DIR / "checkpoints" / "people" / "latest_net_G.pth"
    if not checkpoint.exists():
        print("[SimSwap] Downloading pretrained model (~500 MB) ...")
        try:
            from huggingface_hub import hf_hub_download
            # Community mirror of SimSwap checkpoint on HuggingFace
            hf_hub_download(
                repo_id="liuhaotian/simswap_pretrained",
                filename="latest_net_G.pth",
                local_dir=str(SIMSWAP_DIR / "checkpoints" / "people"),
            )
        except Exception as e:
            print(f"[SimSwap] Model download failed: {e}")
            print("  Manually download from https://github.com/neuralchen/SimSwap")
            return False
    return True


def run_simswap(wm_meta, donor_map) -> None:
    \"\"\"
    Run SimSwap inference via subprocess call to their test_video_swapin_image.py.
    We batch by writing temp source/target lists then calling their inference script.
    \"\"\"
    if not setup_simswap():
        print("[SimSwap] Setup failed; skipping.")
        return

    sys.path.insert(0, str(SIMSWAP_DIR))
    try:
        from models.models import create_model
        from options.test_options import TestOptions
    except ImportError as e:
        print(f"[SimSwap] Import failed after setup: {e}")
        return

    import cv2
    out_dir = OUT_DIR / "deepfakes_simswap"
    os.makedirs(out_dir, exist_ok=True)

    # Minimal SimSwap option mock
    class Opt:
        Arc_path     = str(SIMSWAP_DIR / "arcface_model" / "arcface_checkpoint.tar")
        checkpoints_dir = str(SIMSWAP_DIR / "checkpoints")
        name         = "people"
        gpu_ids      = [0] if torch.cuda.is_available() else []
        isTrain      = False
        use_mask     = False
        no_simswaplogo = True
        verbose      = False
        suffix       = ""

    opt   = Opt()
    model = create_model(opt)
    model.eval()

    import latseal as ls
    genuine_scores, impostor_scores = [], []

    for i, meta in enumerate(wm_meta):
        wm_path = WM_DIR / meta["filename"]
        if not wm_path.exists():
            continue
        donor_id = meta.get("donor_id")
        if donor_id is None or donor_id not in donor_map:
            continue

        img_wm    = Image.open(wm_path).convert("RGB")
        donor_img = donor_map[donor_id]

        z      = np.array(meta["z_stored"], dtype=np.float32)
        z      = z / (np.linalg.norm(z) + 1e-10)

        # Genuine
        z_auth = ls.detect(img_wm, secret_key=meta["secret_key"]).detach().cpu().numpy()
        genuine_scores.append(float(np.dot(z, z_auth) / (np.linalg.norm(z_auth)+1e-10)))

        # SimSwap
        try:
            target_np = cv2.cvtColor(np.array(img_wm), cv2.COLOR_RGB2BGR)
            donor_np  = cv2.cvtColor(np.array(donor_img), cv2.COLOR_RGB2BGR)
            with torch.no_grad():
                result_np = model.inference_one(donor_np, target_np)
            result_img = Image.fromarray(cv2.cvtColor(result_np, cv2.COLOR_BGR2RGB))
            result_img.save(out_dir / meta["filename"])
            z_fake = ls.detect(result_img, secret_key=meta["secret_key"]).detach().cpu().numpy()
            impostor_scores.append(float(np.dot(z, z_fake) / (np.linalg.norm(z_fake)+1e-10)))
        except Exception as e:
            print(f"  [warn] SimSwap img {i}: {e}")

        if (i+1) % 20 == 0:
            print(f"  SimSwap {i+1}/{len(wm_meta)}")

    np.save(OUT_DIR / "simswap_genuine.npy",  np.array(genuine_scores))
    np.save(OUT_DIR / "simswap_impostor.npy", np.array(impostor_scores))
    g, imp = np.array(genuine_scores), np.array(impostor_scores)
    print(f"  SimSwap done. Genuine={len(g)}  Impostor={len(imp)}")
    if len(imp):
        print(f"    genuine cos:  {g.mean():.4f} +/- {g.std():.4f}")
        print(f"    impostor cos: {imp.mean():.4f} +/- {imp.std():.4f}")
        print(f"    delta cos:    {g.mean()-imp.mean():.4f}")


# ---------------------------------------------------------------------------
# FLUX.1-dev inpainting (full bf16 for server GPUs >= 24 GB)
# ---------------------------------------------------------------------------

class FluxServerAttack:
    MODEL_ID = "black-forest-labs/FLUX.1-dev"
    PROMPT   = (
        "photorealistic face of a completely different person, "
        "same head pose, same ambient lighting, same background, "
        "sharp, high resolution, consistent skin tone"
    )

    def __init__(self, use_4bit=False):
        from diffusers import FluxInpaintPipeline
        from PIL import ImageFilter, ImageDraw

        kwargs = dict(torch_dtype=torch.bfloat16)
        if use_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)

        print(f"[FLUX] Loading {self.MODEL_ID} ...")
        pipe = FluxInpaintPipeline.from_pretrained(self.MODEL_ID, **kwargs)
        if not use_4bit:
            pipe = pipe.to("cuda")
        else:
            pipe.enable_model_cpu_offload()
        pipe.enable_vae_slicing()
        self.pipe = pipe
        self.ImageFilter = ImageFilter
        self.ImageDraw   = ImageDraw

    def attack(self, img_wm, bbox, size=512):
        from PIL import Image as PILImage
        ow, oh = img_wm.size
        img_up = img_wm.resize((size, size), PILImage.LANCZOS)
        sx, sy = size/ow, size/oh
        x1,y1,x2,y2 = bbox
        bx = (int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy))
        mask = PILImage.new("L", (size, size), 0)
        pad  = int((bx[2]-bx[0])*0.20)
        ex   = (max(0,bx[0]-pad), max(0,bx[1]-pad),
                min(size,bx[2]+pad), min(size,bx[3]+pad))
        self.ImageDraw.Draw(mask).ellipse(ex, fill=255)
        mask = mask.filter(self.ImageFilter.GaussianBlur(max(3,(ex[2]-ex[0])//8)))
        result = self.pipe(
            prompt=self.PROMPT, image=img_up, mask_image=mask,
            num_inference_steps=28, strength=0.99, guidance_scale=3.5,
            generator=torch.Generator("cuda").manual_seed(42),
        ).images[0]
        return result.resize((ow, oh), PILImage.LANCZOS)


def run_flux_server(wm_meta, use_4bit=False) -> None:
    atk     = FluxServerAttack(use_4bit=use_4bit)
    out_dir = OUT_DIR / "deepfakes_flux"
    os.makedirs(out_dir, exist_ok=True)
    import latseal as ls

    genuine_scores, impostor_scores = [], []

    for i, meta in enumerate(wm_meta):
        wm_path = WM_DIR / meta["filename"]
        if not wm_path.exists():
            continue
        img_wm = Image.open(wm_path).convert("RGB")
        z      = np.array(meta["z_stored"], dtype=np.float32)
        z      = z / (np.linalg.norm(z) + 1e-10)
        bbox   = tuple(meta["bbox"])

        z_auth = ls.detect(img_wm, secret_key=meta["secret_key"]).detach().cpu().numpy()
        genuine_scores.append(float(np.dot(z, z_auth)/(np.linalg.norm(z_auth)+1e-10)))

        try:
            fake   = atk.attack(img_wm, bbox)
            fake.save(out_dir / meta["filename"])
            z_fake = ls.detect(fake, secret_key=meta["secret_key"]).detach().cpu().numpy()
            impostor_scores.append(float(np.dot(z, z_fake)/(np.linalg.norm(z_fake)+1e-10)))
        except Exception as e:
            print(f"  [warn] FLUX img {i}: {e}")

        if (i+1) % 5 == 0:
            print(f"  FLUX {i+1}/{len(wm_meta)}")

    np.save(OUT_DIR / "flux_genuine.npy",  np.array(genuine_scores))
    np.save(OUT_DIR / "flux_impostor.npy", np.array(impostor_scores))
    g, imp = np.array(genuine_scores), np.array(impostor_scores)
    print(f"  FLUX done. Genuine={len(g)}  Impostor={len(imp)}")
    if len(imp):
        print(f"    genuine cos:  {g.mean():.4f} +/- {g.std():.4f}")
        print(f"    impostor cos: {imp.mean():.4f} +/- {imp.std():.4f}")
        print(f"    delta cos:    {g.mean()-imp.mean():.4f}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--attack", choices=["simswap","flux","both"], default="both")
    p.add_argument("--flux-4bit", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    wm_meta, gal_meta = load_meta()
    donor_map = build_donor_map(gal_meta)
    print(f"Loaded {len(wm_meta)} watermarked images, {len(donor_map)} donors.")
    if args.attack in ("simswap","both"):
        run_simswap(wm_meta, donor_map)
    if args.attack in ("flux","both"):
        run_flux_server(wm_meta, use_4bit=args.flux_4bit)
""")

REQUIREMENTS_SERVER_TXT = textwrap.dedent("""\
torch>=2.0.0
torchvision
onnxruntime-gpu
insightface
opencv-python-headless
pillow
numpy
huggingface_hub
diffusers>=0.30.0
transformers>=4.40.0
accelerate>=0.28.0
bitsandbytes>=0.43.0
latseal
scikit-learn
""")

RUN_SH = textwrap.dedent("""\
#!/usr/bin/env bash
# Run SimSwap + FLUX.1-dev attacks on the bundled watermarked images
# Requires: GPU >= 24 GB VRAM (or use --flux-4bit for 16 GB)

set -e
pip install -r requirements_server.txt -q

# Log into HuggingFace to access FLUX.1-dev (accept license at hf.co first)
# huggingface-cli login

python server_attack.py --attack both
echo "Done. Results written to results/"
""")


def create_bundle() -> None:
    needed = [
        RESULTS_DIR / "wm_metadata.json",
        RESULTS_DIR / "gallery_meta.json",
        RESULTS_DIR / "gallery_proj.npy",
        RESULTS_DIR / "gallery_ids.npy",
        RESULTS_DIR / "watermarked_images",
        RESULTS_DIR / "gallery_images",
    ]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        print("ERROR: missing files/dirs (run `python pipeline.py embed` first):")
        for m in missing:
            print(f"  {m}")
        return

    print(f"Creating {BUNDLE_ZIP} ...")
    with zipfile.ZipFile(BUNDLE_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        # Watermarked images
        wm_dir = RESULTS_DIR / "watermarked_images"
        for img_path in sorted(wm_dir.glob("*.png")):
            zf.write(img_path, f"watermarked_images/{img_path.name}")

        # Gallery images
        gal_dir = RESULTS_DIR / "gallery_images"
        for img_path in sorted(gal_dir.glob("*.png")):
            zf.write(img_path, f"gallery_images/{img_path.name}")

        # Metadata / numpy
        for fname in ("wm_metadata.json", "gallery_meta.json",
                      "gallery_proj.npy", "gallery_ids.npy"):
            zf.write(RESULTS_DIR / fname, fname)

        # Scripts
        zf.writestr("server_attack.py",        SERVER_ATTACK_PY)
        zf.writestr("requirements_server.txt",  REQUIREMENTS_SERVER_TXT)
        zf.writestr("run.sh",                   RUN_SH)

    size_mb = BUNDLE_ZIP.stat().st_size / 1e6
    print(f"Bundle created: {BUNDLE_ZIP}  ({size_mb:.1f} MB)")
    print()
    print("On your server:")
    print(f"  scp {BUNDLE_ZIP} user@server:/path/")
    print("  ssh user@server")
    print("  unzip server_bundle.zip -d server_bundle && cd server_bundle")
    print("  huggingface-cli login   # accept FLUX.1-dev license first")
    print("  bash run.sh")


if __name__ == "__main__":
    create_bundle()
