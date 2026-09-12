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
  server_attack.py        self-contained script: SimSwap, InfoSwap, UniFace,
                           StarGAN-v2 (the LampMark/LIDMark baseline deepfake
                           generators) + FLUX (full bf16)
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
    bash run.sh                       # runs every attack
    python server_attack.py --attack simswap    # one attack at a time

Checkpoint availability (see server_attack.py setup_*() docstrings):
    SimSwap    – public Google Drive folder, auto-fetched via gdown
    UniFace    – public Google Drive file, auto-fetched via gdown
    StarGAN-v2 – public Dropbox links, auto-fetched via urllib
    InfoSwap   – GATED: authors require an emailed request for weights.
                 setup_infoswap() checks for the files and prints the
                 request instructions if they're missing; it does not
                 (cannot) auto-download them.
"""

from __future__ import annotations

import os
import zipfile
import textwrap
from pathlib import Path

RESULTS_DIR = Path("./results")
BUNDLE_ZIP  = Path("./server_bundle.zip")
# Repo-root source files that must be bundled regardless of the cwd this script
# is invoked from (e.g. a full-scope workdir like coco_fullscope/). RESULTS_DIR
# stays cwd-relative on purpose: the bundle should package the CURRENT workdir's
# results/, not the repo root's.
REPO_ROOT   = Path(__file__).resolve().parent

SERVER_ATTACK_PY = textwrap.dedent("""\
\"\"\"
server_attack.py  –  Deepfake attacks (server / big-GPU version)
=============================================================================

Baseline deepfake generators used by the LampMark and LIDMark watermarking
papers (SimSwap, InfoSwap, UniFace, StarGAN-v2), plus FLUX.1-dev inpainting.
Each generator's setup_*() clones the method's own upstream repo and fetches
pretrained checkpoints where that's possible without manual gating; run_*()
then applies it to every watermarked image and scores the extracted
watermark against the stored embedding, mirroring attacks.evaluate_attack().

Requires: NVIDIA GPU (UniFace's official inference path is fp16/CUDA-only;
          the others fall back to CPU but are impractically slow there).

Run: python server_attack.py                     # every attack
     python server_attack.py --attack simswap     # one at a time
     python server_attack.py --attack infoswap
     python server_attack.py --attack uniface
     python server_attack.py --attack stargan
     python server_attack.py --attack flux
\"\"\"
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
from tqdm import tqdm

# torch>=2.6 defaulted torch.load's weights_only to True. Every checkpoint this
# script touches comes from a source we deliberately chose (official releases,
# or gated weights obtained directly from the paper authors) -- not arbitrary
# user uploads -- so the restriction is not protecting against anything here.
# It breaks not just our own torch.load calls but also internal ones inside
# the cloned upstream repos (SimSwap's fs_model.py, etc.) that predate this
# change and pickle custom classes/argparse.Namespace. Patch the default back
# to False globally instead of chasing every call site, ours and theirs.
_torch_load_orig = torch.load
def _torch_load_patched(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _torch_load_orig(*args, **kwargs)
torch.load = _torch_load_patched

WM_DIR      = Path("watermarked_images")
GALLERY_DIR = Path("gallery_images")
OUT_DIR     = Path("results")
os.makedirs(OUT_DIR, exist_ok=True)

SECRET_KEY = 2024
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"


def load_meta():
    with open("wm_metadata.json")  as f: wm_meta  = json.load(f)
    with open("gallery_meta.json") as f: gal_meta = json.load(f)
    return wm_meta, gal_meta


def build_donor_map(gal_meta):
    return {g["identity"]: Image.open(GALLERY_DIR / g["filename"]).convert("RGB")
            for g in gal_meta if (GALLERY_DIR / g["filename"]).exists()}


def load_donor_proj() -> dict:
    \"\"\"identity -> (256,) unit-norm projected vector, from the SAME embed run
    that produced z_stored -- i.e. the donor's own canonical identity vector,
    computed straight from their gallery photo (no attack involved). Lets us
    check whether a swap's extracted payload drifted TOWARD the donor's
    identity, not just away from the original's.\"\"\"
    gallery_proj = np.load("gallery_proj.npy")
    gallery_ids = np.load("gallery_ids.npy", allow_pickle=True)
    return {str(gid): gallery_proj[i] / (np.linalg.norm(gallery_proj[i]) + 1e-10)
            for i, gid in enumerate(gallery_ids)}


def load_visible_id_fn():
    \"\"\"
    Builds visible_id(img) -> unit-norm (256,) vector | None: the SAME
    extractor + projection pipeline.py embed used, re-run on whatever face is
    CURRENTLY visible in an image. This is Protocol B (see
    experiments/protocol_b_benign.py): the question it answers is whether
    LatentSeal is usable as an identity-verification signal at all --
    cos(z_extracted, z_visible) should be HIGH on a genuine image (the
    watermark's payload matches the face actually in the picture) and LOW
    after a face swap (the payload does NOT just parrot whatever face is
    currently shown, so a mismatch positively flags tampering instead of
    silently re-encoding the attacker's identity as if it were legitimate).
    \"\"\"
    import pickle
    from feature_extractors import get_feature_extractor

    with open("run_config.json") as f:
        config = json.load(f)
    extractor = get_feature_extractor(config["extractor"])
    with open("projection.pkl", "rb") as f:
        proj = pickle.load(f)

    def visible_id(img: Image.Image):
        res = extractor.extract(img)
        if res is None:
            return None
        emb, _ = res
        z = proj(torch.from_numpy(emb)).numpy()
        return z / (np.linalg.norm(z) + 1e-10)

    return visible_id


# ---------------------------------------------------------------------------
# Shared face-detection / crop-paste-back helpers
# (avoids depending on each upstream repo's own bundled face aligner, which
#  is usually the part gated behind a separate manual download)
# ---------------------------------------------------------------------------

_FACE_APP = None

def get_face_app():
    \"\"\"Lazy singleton insightface FaceAnalysis (buffalo_l), shared by every attack.\"\"\"
    global _FACE_APP
    if _FACE_APP is None:
        from insightface.app import FaceAnalysis
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if torch.cuda.is_available() else ["CPUExecutionProvider"])
        _FACE_APP = FaceAnalysis(name="buffalo_l", providers=providers)
        _FACE_APP.prepare(ctx_id=0 if torch.cuda.is_available() else -1, det_size=(320, 320))
    return _FACE_APP


def largest_face(faces):
    return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))


def detect_face(img_rgb: Image.Image):
    \"\"\"Returns the largest detected insightface Face (with .bbox, .kps) or None.\"\"\"
    bgr = cv2.cvtColor(np.array(img_rgb.convert("RGB")), cv2.COLOR_RGB2BGR)
    faces = get_face_app().get(bgr)
    return largest_face(faces) if faces else None


def bbox_crop(img: Image.Image, bbox, expand: float = 0.25) -> Image.Image:
    \"\"\"Square-ish crop around bbox with margin, for methods without their own aligner.\"\"\"
    w, h = img.size
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    px, py = bw * expand, bh * expand
    x1 = max(0, int(x1 - px)); y1 = max(0, int(y1 - py))
    x2 = min(w, int(x2 + px)); y2 = min(h, int(y2 + py))
    return img.crop((x1, y1, x2, y2)), (x1, y1, x2, y2)


def paste_back(orig: Image.Image, fake_crop: Image.Image, crop_bbox) -> Image.Image:
    \"\"\"Feathered-ellipse paste of a generated face crop back into the full image.\"\"\"
    x1, y1, x2, y2 = crop_bbox
    cw, ch = x2 - x1, y2 - y1
    if cw <= 0 or ch <= 0:
        return orig
    fake_resized = fake_crop.resize((cw, ch), Image.LANCZOS).convert("RGB")
    mask = Image.new("L", (cw, ch), 0)
    ImageDraw.Draw(mask).ellipse([cw // 10, ch // 10, cw * 9 // 10, ch * 9 // 10], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=max(1, min(cw, ch) // 12)))
    result = orig.copy()
    result.paste(fake_resized, (x1, y1), mask)
    return result


def score_and_save(name: str, wm_meta, donor_map, swap_fn, out_subdir: str,
                   donor_proj: dict | None = None, visible_id_fn=None) -> None:
    \"\"\"
    Shared per-attack loop: for every watermarked image with a resolvable donor,
    compute the genuine (no-attack) score, apply swap_fn(img_wm, donor_img, meta)
    -> PIL.Image | None, then the post-attack (impostor) score. Saves
    <name>_genuine.npy / <name>_impostor.npy and prints a summary, matching
    attacks.evaluate_attack()'s scoring convention.

    If donor_proj is given (identity -> canonical projected vector, from
    load_donor_proj()), also scores cos(z_fake, donor's own clean-photo
    vector) -- saved as <name>_donor.npy.

    If visible_id_fn is given (from load_visible_id_fn()), scores THE
    question this whole pipeline exists to answer -- is the watermark usable
    as an identity-verification signal at all:
        cos(z_extracted, z_visible)   where z_visible is re-extracted from
                                       whatever face is CURRENTLY in the image
    On the genuine image this should be HIGH (payload matches the face
    that's actually shown). On the attacked image this should be LOW -- if
    it stays high, the extracted payload is just parroting whatever face is
    currently visible instead of discriminating original vs. new identity,
    which would make it useless for catching a swap. Saved as
    <name>_visible_genuine.npy / <name>_visible_attacked.npy.
    \"\"\"
    import latseal as ls
    out_dir = OUT_DIR / out_subdir
    os.makedirs(out_dir, exist_ok=True)

    genuine_scores, impostor_scores, donor_scores = [], [], []
    visible_genuine_scores, visible_attacked_scores = [], []
    pbar = tqdm(list(enumerate(wm_meta)), desc=name, unit="img")
    for i, meta in pbar:
        wm_path = WM_DIR / meta["filename"]
        if not wm_path.exists():
            continue
        donor_id = meta.get("donor_id")
        if donor_id is None or donor_id not in donor_map:
            continue

        img_wm    = Image.open(wm_path).convert("RGB")
        donor_img = donor_map[donor_id]

        z = np.array(meta["z_stored"], dtype=np.float32)
        z = z / (np.linalg.norm(z) + 1e-10)

        z_auth = ls.detect(img_wm, secret_key=meta["secret_key"]).detach().cpu().numpy()
        z_auth_unit = z_auth / (np.linalg.norm(z_auth) + 1e-10)
        genuine_scores.append(float(np.dot(z, z_auth_unit)))
        if visible_id_fn is not None:
            z_vis_genuine = visible_id_fn(img_wm)
            if z_vis_genuine is not None:
                visible_genuine_scores.append(float(np.dot(z_auth_unit, z_vis_genuine)))

        try:
            fake_img = swap_fn(img_wm, donor_img, meta)
            if fake_img is None:
                raise ValueError("swap_fn returned None (no face detected)")
            fake_img.save(out_dir / meta["filename"])
            z_fake = ls.detect(fake_img, secret_key=meta["secret_key"]).detach().cpu().numpy()
            z_fake_unit = z_fake / (np.linalg.norm(z_fake) + 1e-10)
            impostor_scores.append(float(np.dot(z, z_fake_unit)))
            if donor_proj is not None and donor_id in donor_proj:
                donor_scores.append(float(np.dot(donor_proj[donor_id], z_fake_unit)))
            if visible_id_fn is not None:
                z_vis_attacked = visible_id_fn(fake_img)
                if z_vis_attacked is not None:
                    visible_attacked_scores.append(float(np.dot(z_fake_unit, z_vis_attacked)))
        except Exception as e:
            pbar.write(f"  [warn] {name} img {i}: {e}")

        postfix = {}
        if impostor_scores:
            postfix["genuine"] = f"{np.mean(genuine_scores):.3f}"
            postfix["impostor"] = f"{np.mean(impostor_scores):.3f}"
            postfix["fails"] = i + 1 - len(impostor_scores)
        if donor_scores:
            postfix["donor_id"] = f"{np.mean(donor_scores):.3f}"
        if visible_attacked_scores:
            postfix["vis_atk"] = f"{np.mean(visible_attacked_scores):.3f}"
        if postfix:
            pbar.set_postfix(**postfix)

    g, imp, dn = np.array(genuine_scores), np.array(impostor_scores), np.array(donor_scores)
    vg, va = np.array(visible_genuine_scores), np.array(visible_attacked_scores)
    np.save(OUT_DIR / f"{name}_genuine.npy",  g)
    np.save(OUT_DIR / f"{name}_impostor.npy", imp)
    if len(dn):
        np.save(OUT_DIR / f"{name}_donor.npy", dn)
    if len(vg):
        np.save(OUT_DIR / f"{name}_visible_genuine.npy", vg)
    if len(va):
        np.save(OUT_DIR / f"{name}_visible_attacked.npy", va)

    summary = {"attack": name, "n_genuine": len(g), "n_impostor": len(imp)}
    print(f"  {name} done. Genuine={len(g)}  Impostor={len(imp)}")
    if len(imp):
        summary["genuine_cos"]   = {"mean": float(g.mean()),   "std": float(g.std())}
        summary["impostor_cos"]  = {"mean": float(imp.mean()), "std": float(imp.std())}
        summary["delta_cos"]     = float(g.mean() - imp.mean())
        print(f"    genuine cos:        {g.mean():.4f} +/- {g.std():.4f}")
        print(f"    impostor cos:       {imp.mean():.4f} +/- {imp.std():.4f}  (vs original identity)")
        print(f"    delta cos:          {g.mean()-imp.mean():.4f}")
    if len(dn):
        summary["donor_identity_cos"] = {"mean": float(dn.mean()), "std": float(dn.std()), "n": len(dn)}
        print(f"    donor-identity cos: {dn.mean():.4f} +/- {dn.std():.4f}  "
              f"(extracted payload vs donor's OWN clean-photo vector -- high = payload hijacked toward donor)")
    if len(vg):
        summary["visible_genuine_cos"] = {"mean": float(vg.mean()), "std": float(vg.std()), "n": len(vg)}
        print(f"    visible (genuine):  {vg.mean():.4f} +/- {vg.std():.4f}  "
              f"(sanity check -- should be ~high, payload matches the face actually shown)")
    if len(va):
        summary["visible_attacked_cos"] = {"mean": float(va.mean()), "std": float(va.std()), "n": len(va)}
        print(f"    visible (attacked): {va.mean():.4f} +/- {va.std():.4f}  "
              f"(THE key number -- low = watermark discriminates original vs. swapped identity; "
              f"high = it's just parroting whatever face is currently visible)")

    with open(OUT_DIR / f"{name}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary written -> {OUT_DIR / f'{name}_summary.json'}")


def _gdown_file(file_id: str, out_path: Path) -> bool:
    try:
        import gdown
        os.makedirs(out_path.parent, exist_ok=True)
        gdown.download(id=file_id, output=str(out_path), quiet=False)
        return out_path.exists()
    except Exception as e:
        print(f"  [warn] gdown failed for {out_path.name}: {e}")
        return False


# ---------------------------------------------------------------------------
# SimSwap (neuralchen/SimSwap) – shared baseline in LampMark and LIDMark
# ---------------------------------------------------------------------------

SIMSWAP_DIR = Path("./SimSwap")
# Public Google Drive folder linked from SimSwap's own docs/guidance/preparation.md
# (contains arcface_checkpoint.tar and checkpoints.zip). Individual file IDs
# inside a shared folder aren't visible from a page fetch, so we download the
# whole folder by URL instead of guessing per-file IDs.
SIMSWAP_DRIVE_FOLDER = "https://drive.google.com/drive/folders/1jV6_0FIMPC53FZ2HzZNJZGMe55bbu17R"


def setup_simswap() -> bool:
    \"\"\"Clone SimSwap and fetch its pretrained checkpoints.\"\"\"
    if not SIMSWAP_DIR.exists():
        print("[SimSwap] Cloning neuralchen/SimSwap ...")
        ret = subprocess.run(
            ["git", "clone", "--depth=1",
             "https://github.com/neuralchen/SimSwap.git", str(SIMSWAP_DIR)],
            capture_output=True, text=True,
        )
        if ret.returncode != 0:
            print(f"[SimSwap] git clone failed: {ret.stderr}")
            return False

    req = SIMSWAP_DIR / "requirements.txt"
    if req.exists():
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(req), "-q"])

    arcface_path = SIMSWAP_DIR / "arcface_model" / "arcface_checkpoint.tar"
    checkpoint   = SIMSWAP_DIR / "checkpoints" / "people" / "latest_net_G.pth"
    if not (arcface_path.exists() and checkpoint.exists()):
        print("[SimSwap] Downloading checkpoints from the shared Drive folder "
              "(this pulls both arcface_checkpoint.tar and checkpoints.zip) ...")
        dl_dir = SIMSWAP_DIR / "_drive_dl"
        try:
            import gdown
            gdown.download_folder(SIMSWAP_DRIVE_FOLDER, output=str(dl_dir), quiet=False, use_cookies=False)
        except Exception as e:
            print(f"  [warn] gdown folder download failed: {e}")

        found_arcface = next(dl_dir.rglob("arcface_checkpoint.tar"), None) if dl_dir.exists() else None
        if found_arcface:
            os.makedirs(arcface_path.parent, exist_ok=True)
            shutil.move(str(found_arcface), str(arcface_path))

        found_ckpt_zip = next(dl_dir.rglob("checkpoints.zip"), None) if dl_dir.exists() else None
        if found_ckpt_zip:
            # checkpoints.zip's internal paths are "people/..." with no
            # wrapping "checkpoints/" folder -- unpack one level deeper than
            # SIMSWAP_DIR so it lands at SimSwap/checkpoints/people/...
            shutil.unpack_archive(str(found_ckpt_zip), str(SIMSWAP_DIR / "checkpoints"))

        if not (arcface_path.exists() and checkpoint.exists()):
            # Keep dl_dir around and show what actually landed -- gdown's folder
            # scrape silently drops/mis-saves large files often enough that
            # "Download completed" does not mean the expected files exist.
            if dl_dir.exists():
                got = sorted(str(p.relative_to(dl_dir)) for p in dl_dir.rglob("*") if p.is_file())
                print(f"  [SimSwap] gdown actually produced ({len(got)} files): {got or '(nothing)'}")
            else:
                print("  [SimSwap] gdown produced no output directory at all.")
            print(f"  Manually download from {SIMSWAP_DRIVE_FOLDER} :")
            print(f"    arcface_checkpoint.tar -> {arcface_path}")
            print(f"    checkpoints.zip        -> unzip into {SIMSWAP_DIR}/")
            return False

        shutil.rmtree(dl_dir, ignore_errors=True)
    return True


def run_simswap(wm_meta, donor_map, donor_proj=None, visible_id_fn=None) -> None:
    \"\"\"
    Real SimSwap inference (models.models.create_model + netArc identity
    embedding), aligned via insightface's standard 5-point ArcFace template
    -- this sidesteps SimSwap's own insightface_func model pack, which is
    only distributed via a manual OneDrive link.
    \"\"\"
    if not setup_simswap():
        print("[SimSwap] Setup failed; skipping.")
        return

    sys.path.insert(0, str(SIMSWAP_DIR))
    try:
        from models.models import create_model
        from options.test_options import TestOptions
        from insightface.utils import face_align
    except ImportError as e:
        print(f"[SimSwap] Import failed after setup: {e}")
        return

    from torchvision import transforms

    original_argv = sys.argv
    sys.argv = [original_argv[0]]
    opt = TestOptions().parse()
    sys.argv = original_argv

    opt.Arc_path        = str(SIMSWAP_DIR / "arcface_model" / "arcface_checkpoint.tar")
    opt.checkpoints_dir = str(SIMSWAP_DIR / "checkpoints")
    opt.name            = "people"
    opt.isTrain         = False
    opt.crop_size       = 224
    opt.gpu_ids         = [0] if torch.cuda.is_available() else []

    model = create_model(opt)
    model.eval()

    arcface_norm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    crop_size = opt.crop_size

    def _aligned_bgr(img_rgb: Image.Image):
        bgr = cv2.cvtColor(np.array(img_rgb.convert("RGB")), cv2.COLOR_RGB2BGR)
        faces = get_face_app().get(bgr)
        if not faces:
            return None, None
        f = largest_face(faces)
        M = face_align.estimate_norm(f.kps, crop_size, mode="arcface")
        aligned = cv2.warpAffine(bgr, M, (crop_size, crop_size), borderValue=0.0)
        return aligned, M

    def swap_fn(img_wm: Image.Image, donor_img: Image.Image, meta):
        target_aligned, M = _aligned_bgr(img_wm)
        donor_aligned, _  = _aligned_bgr(donor_img)
        if target_aligned is None or donor_aligned is None:
            return None

        donor_pil = Image.fromarray(cv2.cvtColor(donor_aligned, cv2.COLOR_BGR2RGB))
        img_id = arcface_norm(donor_pil).unsqueeze(0).to(DEVICE)
        img_id_ds = F.interpolate(img_id, size=(112, 112))
        with torch.no_grad():
            latend_id = model.netArc(img_id_ds)
            latend_id = F.normalize(latend_id, p=2, dim=1)

            target_rgb = cv2.cvtColor(target_aligned, cv2.COLOR_BGR2RGB)
            target_t = torch.from_numpy(target_rgb).permute(2, 0, 1).float().div(255).unsqueeze(0).to(DEVICE)
            swapped = model(None, target_t, latend_id, None, True)[0]

        swapped_rgb = (swapped.detach().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
        Minv = cv2.invertAffineTransform(M)
        w, h = img_wm.size
        warped = cv2.warpAffine(swapped_rgb, Minv, (w, h), borderValue=0)

        mask = np.zeros((crop_size, crop_size), dtype=np.uint8)
        cv2.ellipse(mask, (crop_size // 2, crop_size // 2),
                    (crop_size * 9 // 20, crop_size * 9 // 20), 0, 0, 360, 255, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), crop_size * 0.03)
        mask_warp = cv2.warpAffine(mask, Minv, (w, h), borderValue=0).astype(np.float32) / 255.0
        mask_warp = mask_warp[..., None]

        orig = np.array(img_wm).astype(np.float32)
        blended = warped.astype(np.float32) * mask_warp + orig * (1 - mask_warp)
        return Image.fromarray(blended.clip(0, 255).astype(np.uint8))

    score_and_save("simswap", wm_meta, donor_map, swap_fn, "deepfakes_simswap", donor_proj, visible_id_fn)


# ---------------------------------------------------------------------------
# InfoSwap (GGGHSL/InfoSwap-master) – LIDMark's unseen test-time generator,
# also used by LampMark. Weights are GATED (email request), not auto-fetchable.
# ---------------------------------------------------------------------------

INFOSWAP_DIR = Path("./InfoSwap")
INFOSWAP_N   = 10   # number of information-bottleneck readout layers

REQUIRED_INFOSWAP_FILES = (
    ["modules/model_128_ir_se50.pth"]
    + [f"modules/weights128/readout_layer{i}.pth" for i in range(INFOSWAP_N + 1)]
    + ["checkpoints_512/w_kernel_smooth/ckpt_ks_G.pth",
       "checkpoints_512/w_kernel_smooth/ckpt_ks_E.pth",
       "checkpoints_512/w_kernel_smooth/ckpt_ks_I.pth"]
)


def setup_infoswap() -> bool:
    \"\"\"
    Clone InfoSwap and check for its pretrained weights. The authors do NOT
    publish these publicly: per InfoSwap-master/USAGE.md you must email
    grace.heseri@gmail.com with subject "APPLY FOR MODELS", from an
    institutional address, describing your intended use. This function
    cannot automate that -- it only verifies the files once you have them.
    \"\"\"
    if not INFOSWAP_DIR.exists():
        print("[InfoSwap] Cloning GGGHSL/InfoSwap-master ...")
        ret = subprocess.run(
            ["git", "clone", "--depth=1",
             "https://github.com/GGGHSL/InfoSwap-master.git", str(INFOSWAP_DIR)],
            capture_output=True, text=True,
        )
        if ret.returncode != 0:
            print(f"[InfoSwap] git clone failed: {ret.stderr}")
            return False

    missing = [f for f in REQUIRED_INFOSWAP_FILES if not (INFOSWAP_DIR / f).exists()]
    if missing:
        print("[InfoSwap] Missing pretrained weights (not publicly downloadable):")
        for f in missing:
            print(f"    {INFOSWAP_DIR / f}")
        print("  Request them: email grace.heseri@gmail.com, subject "
              "\\"APPLY FOR MODELS\\", from an institutional address, per "
              "InfoSwap-master/USAGE.md. Place the files at the paths above.")
        return False
    return True


def run_infoswap(wm_meta, donor_map, donor_proj=None, visible_id_fn=None) -> None:
    \"\"\"InfoSwap identity swap via its information-bottleneck disentanglement.\"\"\"
    if not setup_infoswap():
        print("[InfoSwap] Setup incomplete; skipping.")
        return

    # .resolve() to an absolute path: we chdir(INFOSWAP_DIR) below for the
    # import (see comment there), and Python re-resolves *relative* sys.path
    # entries against the CURRENT cwd at import time, not at insertion time
    # -- a plain relative "InfoSwap" would then resolve to the wrong,
    # doubly-nested "InfoSwap/InfoSwap/" once cwd has changed.
    infoswap_abs = INFOSWAP_DIR.resolve()
    sys.path.insert(0, str(infoswap_abs))
    # InfoSwap's own preprocess/mtcnn_pytorch/src/align_trans.py imports
    # "from mtcnn_pytorch.src..." (missing the "preprocess." prefix its
    # sibling mtcnn.py uses) -- a bug in their repo, not ours. Only resolves
    # if preprocess/ itself is also on sys.path.
    sys.path.insert(0, str(infoswap_abs / "preprocess"))
    # utils.py instantiates MTCNN() at import time (a module-level side
    # effect we never wanted -- we use our own face detection), and its
    # PNet/RNet/ONet weight loads are hardcoded relative paths
    # ("./preprocess/mtcnn_pytorch/src/weights/*.npy") that assume CWD is
    # InfoSwap's own repo root. chdir there just for the import, then back.
    _cwd = os.getcwd()
    os.chdir(INFOSWAP_DIR)
    try:
        from modules.encoder128 import Backbone128
        from modules.iib import IIB
        from modules.aii_generator import AII512
        from modules.decoder512 import UnetDecoder512
        # utils.py's own module-level "mtcnn = MTCNN()" (see comment below)
        # already ran successfully as a side effect of the aii_generator
        # import above, inside this same chdir'd block -- reuse that
        # instance rather than constructing a second one, which would run
        # its weight-loading AFTER chdir has been reverted below and hit the
        # identical relative-path FileNotFoundError all over again.
        from utils import mtcnn as mtcnn_aligner
    except ImportError as e:
        print(f"[InfoSwap] Import failed after setup: {e}")
        return
    finally:
        os.chdir(_cwd)

    # InfoSwap's encoder/generator were trained on MTCNN-aligned 512x512 faces
    # (see inference_demo.py) -- the encoder's hardcoded [:, :, 37:475, 37:475]
    # crop assumes that SPECIFIC canonical scale/position. A generic bbox crop
    # (what every other attack here uses fine) puts the face at a different
    # scale/position and the generator collapses to a flat/black region.
    # Use InfoSwap's own aligner (mtcnn_aligner, imported above) instead of
    # approximating with insightface's.

    from torchvision import transforms

    encoder = Backbone128(50, 0.6, "ir_se").eval().to(DEVICE)
    encoder.load_state_dict(
        torch.load(INFOSWAP_DIR / "modules" / "model_128_ir_se50.pth", map_location=DEVICE,
                   weights_only=False), strict=True)

    with torch.no_grad():
        _ = encoder(torch.rand(1, 3, 128, 128).to(DEVICE), cache_feats=True)
        readout_feats = encoder.features[:(INFOSWAP_N + 1)]
    in_c = sum(f.shape[-3] for f in readout_feats)
    out_c_list = [readout_feats[i].shape[-3] for i in range(INFOSWAP_N)]

    iib = IIB(in_c, out_c_list, DEVICE, smooth=True, kernel_size=1).eval()
    iib.load_state_dict(torch.load(
        INFOSWAP_DIR / "checkpoints_512" / "w_kernel_smooth" / "ckpt_ks_I.pth",
        map_location=DEVICE, weights_only=False))

    G = AII512().eval().to(DEVICE)
    G.load_state_dict(torch.load(
        INFOSWAP_DIR / "checkpoints_512" / "w_kernel_smooth" / "ckpt_ks_G.pth",
        map_location=DEVICE, weights_only=False), strict=True)
    decoder = UnetDecoder512().eval().to(DEVICE)
    decoder.load_state_dict(torch.load(
        INFOSWAP_DIR / "checkpoints_512" / "w_kernel_smooth" / "ckpt_ks_E.pth",
        map_location=DEVICE, weights_only=False), strict=True)

    param_dict = []
    min_std = torch.tensor(0.01, device=DEVICE)
    for i in range(INFOSWAP_N + 1):
        state = torch.load(INFOSWAP_DIR / "modules" / "weights128" / f"readout_layer{i}.pth",
                           map_location=DEVICE, weights_only=False)
        n_samples = state["n_samples"].float()
        std = torch.sqrt(state["s"] / (n_samples - 1)).to(DEVICE)
        active = (state["neuron_nonzero"].float() / n_samples) > 0.01
        param_dict.append([state["m"].to(DEVICE), std, active])

    to_512 = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    def _mtcnn_align(img: Image.Image, reverse: bool = False):
        \"\"\"Returns (aligned_512_crop, tfm_inv | None), or (None, None) if no face.\"\"\"
        out = mtcnn_aligner.align_multi(img, min_face_size=64., thresholds=[0.6, 0.7, 0.8],
                                        factor=0.707, crop_size=(512, 512), reverse=reverse)
        if out is None:
            return None, None
        if reverse:
            faces, tfm_invs, boxes = out
            return faces[0], tfm_invs[0]
        return out[0], None

    def swap_fn(img_wm: Image.Image, donor_img: Image.Image, meta):
        target_crop, tfm_inv = _mtcnn_align(img_wm, reverse=True)
        donor_crop, _        = _mtcnn_align(donor_img, reverse=False)
        if target_crop is None or donor_crop is None:
            return None

        Xt = to_512(target_crop).unsqueeze(0).to(DEVICE)
        Xs = to_512(donor_crop).unsqueeze(0).to(DEVICE)
        # InfoSwap's own inference_demo.py loads images via cv2.imread (BGR)
        # then wraps the raw array straight into PIL.Image.fromarray without
        # converting color order -- so the pretrained encoder/generator were
        # effectively trained on BGR-as-RGB tensors. Feed it true RGB (as we
        # do via PIL) and the generator sees out-of-distribution input and
        # collapses to a flat/black face. Replicate the swap (matches
        # LIDMark's own InfoSwapModel wrapper) on the way in...
        Xt = Xt[:, [2, 1, 0], :, :]
        Xs = Xs[:, [2, 1, 0], :, :]
        B = 1

        with torch.no_grad():
            inp = torch.cat((Xs, Xt), dim=0)
            inp_128 = F.interpolate(inp[:, :, 37:475, 37:475], size=[128, 128], mode="bilinear", align_corners=True)
            X_id = encoder(inp_128, cache_feats=True)
            readout = [(encoder.features[i] - param_dict[i][0]) / torch.max(param_dict[i][1], min_std)
                       for i in range(INFOSWAP_N + 1)]

            X_id_restrict = torch.zeros_like(X_id)
            Xt_feats, Xt_lambda = [], []
            for i in range(INFOSWAP_N):
                R = encoder.features[i]
                Z, lam, _ = getattr(iib, f"iba_{i}")(
                    R, readout, m_r=param_dict[i][0], std_r=param_dict[i][1], active_neurons=param_dict[i][2])
                X_id_restrict += encoder.restrict_forward(Z, i)

                Rt, lam_t = R[B:], lam[B:]
                Rs = R[:B]
                # NOT a typo: reference inference_demo.py uses torch.mean for
                # BOTH m_s and std_s here (not torch.std). With B=1 (a single
                # source image per call, same as here), genuine torch.std
                # along dim=0 has a single sample -- degrees of freedom <= 0,
                # unbiased variance divides by (n-1)=0 -> NaN -> poisons
                # eps_s -> Xt_feats -> decoder -> generator -> a NaN/black Y.
                # We "fixed" this once, thinking it was their typo; it isn't.
                m_s, std_s = torch.mean(Rs, dim=0), torch.mean(Rs, dim=0)
                eps_s = torch.randn(size=Rt.shape, device=Rt.device) * std_s + m_s
                Xt_feats.append(Rt * (1. - lam_t) + lam_t * eps_s)
                Xt_lambda.append(lam_t)

            X_id_restrict /= float(INFOSWAP_N)
            Xs_id = X_id_restrict[:B]
            Xt_feats[0] = Xt
            Xt_attr, Xt_attr_lamb = decoder(Xt_feats, lambs=Xt_lambda, use_lambda=True)
            Y = G(Xs_id, Xt_attr, Xt_attr_lamb)
            encoder.features = []

        Y = Y[:, [2, 1, 0], :, :]   # ...and back to true RGB on the way out
        Y_img = ((Y[0].detach().cpu().clamp(-1, 1).numpy().transpose(1, 2, 0) * 0.5 + 0.5) * 255).astype(np.uint8)

        # DEBUG: dump the raw 512x512 generator output + its aligned inputs,
        # BEFORE any warp-back/paste, for the first few images only. Lets us
        # tell whether a black result comes from the generator itself or
        # from the warp-back step -- two completely different bugs.
        debug_dir = OUT_DIR / "debug_infoswap_raw"
        if not hasattr(swap_fn, "_debug_count"):
            swap_fn._debug_count = 0
        if swap_fn._debug_count < 5:
            os.makedirs(debug_dir, exist_ok=True)
            n = swap_fn._debug_count
            Image.fromarray(Y_img).save(debug_dir / f"{n:02d}_raw_Y.png")
            target_crop.save(debug_dir / f"{n:02d}_aligned_target.png")
            donor_crop.save(debug_dir / f"{n:02d}_aligned_donor.png")
            swap_fn._debug_count += 1

        # Paste back using the REAL inverse alignment transform MTCNN gave us
        # (matches inference_demo.py's own un-warping), not a bbox guess.
        w, h = img_wm.size
        warped = cv2.warpAffine(Y_img, tfm_inv.astype(np.float32), (w, h), borderValue=0)
        mask = np.zeros((512, 512), dtype=np.uint8)
        cv2.ellipse(mask, (256, 256), (230, 230), 0, 0, 360, 255, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), 512 * 0.03)
        mask_warp = cv2.warpAffine(mask, tfm_inv.astype(np.float32), (w, h), borderValue=0).astype(np.float32) / 255.0
        mask_warp = mask_warp[..., None]
        orig = np.array(img_wm).astype(np.float32)
        blended = warped.astype(np.float32) * mask_warp + orig * (1 - mask_warp)
        return Image.fromarray(blended.clip(0, 255).astype(np.uint8))

    score_and_save("infoswap", wm_meta, donor_map, swap_fn, "deepfakes_infoswap", donor_proj, visible_id_fn)


# ---------------------------------------------------------------------------
# UniFace (xc-csc101/UniFace) – shared baseline in LampMark and LIDMark
# ---------------------------------------------------------------------------

UNIFACE_DIR      = Path("./UniFace")
UNIFACE_CKPT_ID  = "1H3DHfld_M5F940bZMuoT_bDkW3tJZvbq"   # "swap" checkpoint, from UniFace's README


def setup_uniface() -> bool:
    if not UNIFACE_DIR.exists():
        print("[UniFace] Cloning xc-csc101/UniFace ...")
        ret = subprocess.run(
            ["git", "clone", "--depth=1",
             "https://github.com/xc-csc101/UniFace.git", str(UNIFACE_DIR)],
            capture_output=True, text=True,
        )
        if ret.returncode != 0:
            print(f"[UniFace] git clone failed: {ret.stderr}")
            return False

    ckpt_path = UNIFACE_DIR / "session" / "swap" / "checkpoints" / "500000.pt"
    if not ckpt_path.exists():
        print("[UniFace] Downloading swap checkpoint ...")
        if not _gdown_file(UNIFACE_CKPT_ID, ckpt_path):
            print("  Manually download from "
                  "https://drive.google.com/file/d/1H3DHfld_M5F940bZMuoT_bDkW3tJZvbq/view "
                  f"and place at {ckpt_path}")
            return False
    return ckpt_path.exists()


def run_uniface(wm_meta, donor_map, donor_proj=None, visible_id_fn=None) -> None:
    \"\"\"
    UniFace swap. Its official generate_swap.Model reads network hyperparams
    off a module-level `args` global set inside generate_swap.py's own
    __main__ block; importing the module directly leaves that global unset,
    so we set generate_swap.args ourselves before instantiating Model (the
    same workaround LIDMark's own model/deepfakes.py wrapper uses).
    Requires CUDA -- the official inference path runs the nets in fp16.
    \"\"\"
    if not torch.cuda.is_available():
        print("[UniFace] Requires CUDA (fp16-only inference path); skipping.")
        return
    if not setup_uniface():
        print("[UniFace] Setup failed; skipping.")
        return

    sys.path.insert(0, str(UNIFACE_DIR))
    try:
        import generate_swap
    except ImportError as e:
        print(f"[UniFace] Import failed after setup: {e}")
        return

    from types import SimpleNamespace
    from torchvision import transforms

    ckpt_path = UNIFACE_DIR / "session" / "swap" / "checkpoints" / "500000.pt"
    # weights_only=False: this checkpoint bundles an argparse.Namespace (train_args),
    # which torch>=2.6's default weights_only=True unpickler rejects. Trusted source
    # (UniFace's own official Google Drive release, fetched by setup_uniface() above).
    ckpt = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=False)
    train_args = ckpt["train_args"]
    args = SimpleNamespace(mixing_type="examples", inter="pair", ckpt=str(ckpt_path),
                           test_path="examples/img/", test_txt_path="examples/pair_swap.txt",
                           batch=1, num_workers=1, save_image_dir="expr")
    for key in vars(train_args):
        if not hasattr(args, key):
            setattr(args, key, getattr(train_args, key))
    generate_swap.args = args

    model = generate_swap.Model().half().to(DEVICE)
    model.g_ema.load_state_dict(ckpt["g_ema"])
    model.e_ema.load_state_dict(ckpt["e_ema"])
    model.eval()

    to_256 = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    def swap_fn(img_wm: Image.Image, donor_img: Image.Image, meta):
        target_face = detect_face(img_wm)
        donor_face  = detect_face(donor_img)
        if target_face is None or donor_face is None:
            return None
        target_crop, crop_bbox = bbox_crop(img_wm, tuple(int(c) for c in target_face.bbox))
        donor_crop, _          = bbox_crop(donor_img, tuple(int(c) for c in donor_face.bbox))

        trg_t = to_256(target_crop).unsqueeze(0).half().to(DEVICE)
        src_t = to_256(donor_crop).unsqueeze(0).half().to(DEVICE)
        with torch.no_grad():
            _, _, fake = model([trg_t, src_t])

        fake_img = ((fake[0].float().detach().cpu().clamp(-1, 1).numpy().transpose(1, 2, 0) * 0.5 + 0.5) * 255)
        fake_img = Image.fromarray(fake_img.astype(np.uint8))
        return paste_back(img_wm, fake_img, crop_bbox)

    score_and_save("uniface", wm_meta, donor_map, swap_fn, "deepfakes_uniface", donor_proj, visible_id_fn)


# ---------------------------------------------------------------------------
# StarGAN-v2 (clovaai/stargan-v2) – shared baseline in LampMark and LIDMark.
# Reference-guided domain restyling, not a donor-identity swap like the
# others -- the only one of the four with fully public, direct-URL weights.
# ---------------------------------------------------------------------------

STARGAN_DIR = Path("./stargan-v2")
STARGAN_URLS = {
    "expr/checkpoints/celeba_hq/100000_nets_ema.ckpt":
        "https://www.dropbox.com/s/96fmei6c93o8b8t/100000_nets_ema.ckpt?dl=1",
    "expr/checkpoints/wing.ckpt":
        "https://www.dropbox.com/s/tjxpypwpt38926e/wing.ckpt?dl=1",
    "expr/checkpoints/celeba_lm_mean.npz":
        "https://www.dropbox.com/s/91fth49gyb7xksk/celeba_lm_mean.npz?dl=1",
}


def setup_stargan() -> bool:
    if not STARGAN_DIR.exists():
        print("[StarGAN-v2] Cloning clovaai/stargan-v2 ...")
        ret = subprocess.run(
            ["git", "clone", "--depth=1",
             "https://github.com/clovaai/stargan-v2.git", str(STARGAN_DIR)],
            capture_output=True, text=True,
        )
        if ret.returncode != 0:
            print(f"[StarGAN-v2] git clone failed: {ret.stderr}")
            return False

    import urllib.request
    for rel_path, url in STARGAN_URLS.items():
        path = STARGAN_DIR / rel_path
        if path.exists():
            continue
        os.makedirs(path.parent, exist_ok=True)
        print(f"[StarGAN-v2] Downloading {path.name} ...")
        try:
            urllib.request.urlretrieve(url, str(path))
        except Exception as e:
            print(f"  [warn] download failed for {path.name}: {e}")
            return False
    return all((STARGAN_DIR / p).exists() for p in STARGAN_URLS)


def run_stargan(wm_meta, donor_map, donor_proj=None, visible_id_fn=None) -> None:
    \"\"\"
    StarGAN-v2 reference-guided synthesis: the watermarked image supplies
    pose/structure (x_src), the donor supplies style (x_ref). Domain label
    is fixed (as in LIDMark's own wrapper) since we don't have per-identity
    gender labels for the CelebA-HQ two-domain checkpoint.
    \"\"\"
    if not setup_stargan():
        print("[StarGAN-v2] Setup failed; skipping.")
        return

    sys.path.insert(0, str(STARGAN_DIR))
    try:
        from core.solver import Solver
    except ImportError as e:
        print(f"[StarGAN-v2] Import failed after setup: {e}")
        return

    from argparse import Namespace

    args = Namespace(
        img_size=256, num_domains=2, latent_dim=16, hidden_dim=512, style_dim=64,
        lambda_reg=1, lambda_cyc=1, lambda_sty=1, lambda_ds=1, ds_iter=100000,
        w_hpf=1, resume_iter=100000, mode="sample", num_workers=4, seed=777,
        checkpoint_dir=str(STARGAN_DIR / "expr" / "checkpoints" / "celeba_hq"),
        wing_path=str(STARGAN_DIR / "expr" / "checkpoints" / "wing.ckpt"),
        lm_path=str(STARGAN_DIR / "expr" / "checkpoints" / "celeba_lm_mean.npz"),
    )
    torch.manual_seed(args.seed)
    solver = Solver(args)

    ckpt_path = Path(args.checkpoint_dir) / f"{args.resume_iter:06d}_nets_ema.ckpt"
    ckpt = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=False)
    solver.nets_ema.generator.module.load_state_dict(ckpt["generator"], strict=False)
    solver.nets_ema.mapping_network.module.load_state_dict(ckpt["mapping_network"])
    solver.nets_ema.style_encoder.module.load_state_dict(ckpt["style_encoder"])
    nets_ema = solver.nets_ema

    def _to_tensor(img: Image.Image):
        arr = np.array(img.convert("RGB").resize((args.img_size, args.img_size), Image.LANCZOS)).astype(np.float32)
        arr = arr / 127.5 - 1.0
        return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(DEVICE)

    def swap_fn(img_wm: Image.Image, donor_img: Image.Image, meta):
        target_face = detect_face(img_wm)
        donor_face  = detect_face(donor_img)
        if target_face is None or donor_face is None:
            return None
        target_crop, crop_bbox = bbox_crop(img_wm, tuple(int(c) for c in target_face.bbox))
        donor_crop, _          = bbox_crop(donor_img, tuple(int(c) for c in donor_face.bbox))

        x_src = _to_tensor(target_crop)
        x_ref = _to_tensor(donor_crop)
        y_ref = torch.ones(1, dtype=torch.long, device=DEVICE)

        with torch.no_grad():
            masks = nets_ema.fan.get_heatmap(x_src) if args.w_hpf > 0 else None
            s_ref = nets_ema.style_encoder(x_ref, y_ref)
            x_fake = nets_ema.generator(x_src, s_ref, masks=masks)

        fake_img = ((x_fake[0].detach().cpu().clamp(-1, 1).numpy().transpose(1, 2, 0) * 0.5 + 0.5) * 255)
        fake_img = Image.fromarray(fake_img.astype(np.uint8))
        return paste_back(img_wm, fake_img, crop_bbox)

    score_and_save("stargan", wm_meta, donor_map, swap_fn, "deepfakes_stargan", donor_proj, visible_id_fn)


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

    def attack(self, img_wm, bbox, size=512):
        ow, oh = img_wm.size
        img_up = img_wm.resize((size, size), Image.LANCZOS)
        sx, sy = size/ow, size/oh
        x1,y1,x2,y2 = bbox
        bx = (int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy))
        mask = Image.new("L", (size, size), 0)
        pad  = int((bx[2]-bx[0])*0.20)
        ex   = (max(0,bx[0]-pad), max(0,bx[1]-pad),
                min(size,bx[2]+pad), min(size,bx[3]+pad))
        ImageDraw.Draw(mask).ellipse(ex, fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(max(3,(ex[2]-ex[0])//8)))
        result = self.pipe(
            prompt=self.PROMPT, image=img_up, mask_image=mask,
            num_inference_steps=28, strength=0.99, guidance_scale=3.5,
            generator=torch.Generator("cuda").manual_seed(42),
        ).images[0]
        return result.resize((ow, oh), Image.LANCZOS)


def run_flux_server(wm_meta, use_4bit=False) -> None:
    atk     = FluxServerAttack(use_4bit=use_4bit)
    out_dir = OUT_DIR / "deepfakes_flux"
    os.makedirs(out_dir, exist_ok=True)
    import latseal as ls

    genuine_scores, impostor_scores = [], []

    pbar = tqdm(list(enumerate(wm_meta)), desc="flux", unit="img")
    for i, meta in pbar:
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
            pbar.write(f"  [warn] FLUX img {i}: {e}")

        if impostor_scores:
            pbar.set_postfix(genuine=f"{np.mean(genuine_scores):.3f}",
                              impostor=f"{np.mean(impostor_scores):.3f}")

    np.save(OUT_DIR / "flux_genuine.npy",  np.array(genuine_scores))
    np.save(OUT_DIR / "flux_impostor.npy", np.array(impostor_scores))
    g, imp = np.array(genuine_scores), np.array(impostor_scores)
    summary = {"attack": "flux", "n_genuine": len(g), "n_impostor": len(imp)}
    print(f"  FLUX done. Genuine={len(g)}  Impostor={len(imp)}")
    if len(imp):
        summary["genuine_cos"]  = {"mean": float(g.mean()),   "std": float(g.std())}
        summary["impostor_cos"] = {"mean": float(imp.mean()), "std": float(imp.std())}
        summary["delta_cos"]    = float(g.mean() - imp.mean())
        print(f"    genuine cos:  {g.mean():.4f} +/- {g.std():.4f}")
        print(f"    impostor cos: {imp.mean():.4f} +/- {imp.std():.4f}")
        print(f"    delta cos:    {g.mean()-imp.mean():.4f}")

    with open(OUT_DIR / "flux_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary written -> {OUT_DIR / 'flux_summary.json'}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--attack", choices=["simswap", "infoswap", "uniface", "stargan", "flux", "all"],
                   default="all")
    p.add_argument("--flux-4bit", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    wm_meta, gal_meta = load_meta()
    donor_map = build_donor_map(gal_meta)
    donor_proj = load_donor_proj()
    try:
        visible_id_fn = load_visible_id_fn()
    except Exception as e:
        print(f"[warn] could not load extractor/projection for the 'visible identity' "
              f"metric ({e}) -- attacks will run without it.")
        visible_id_fn = None
    print(f"Loaded {len(wm_meta)} watermarked images, {len(donor_map)} donors.")

    run_all = args.attack == "all"
    if run_all or args.attack == "simswap":
        run_simswap(wm_meta, donor_map, donor_proj, visible_id_fn)
    if run_all or args.attack == "infoswap":
        run_infoswap(wm_meta, donor_map, donor_proj, visible_id_fn)
    if run_all or args.attack == "uniface":
        run_uniface(wm_meta, donor_map, donor_proj, visible_id_fn)
    if run_all or args.attack == "stargan":
        run_stargan(wm_meta, donor_map, donor_proj, visible_id_fn)
    if run_all or args.attack == "flux":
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
gdown
munch
tqdm
scipy
diffusers>=0.30.0
transformers>=4.40.0
accelerate>=0.28.0
bitsandbytes>=0.43.0
latseal
scikit-learn
""")

RUN_SH = textwrap.dedent("""\
#!/usr/bin/env bash
# Run every baseline deepfake attack (SimSwap, InfoSwap, UniFace, StarGAN-v2,
# FLUX.1-dev) on the bundled watermarked images.
# Requires: GPU >= 24 GB VRAM (or use --flux-4bit for 16 GB)
# InfoSwap needs its gated pretrained weights placed manually first -- see
# server_attack.py's setup_infoswap() docstring; it is skipped otherwise.

set -e
pip install -r requirements_server.txt -q

# Log into HuggingFace to access FLUX.1-dev (accept license at hf.co first)
# huggingface-cli login

python server_attack.py --attack all
echo "Done. Results written to results/"
""")


def create_bundle() -> None:
    needed = [
        RESULTS_DIR / "wm_metadata.json",
        RESULTS_DIR / "gallery_meta.json",
        RESULTS_DIR / "gallery_proj.npy",
        RESULTS_DIR / "gallery_ids.npy",
        RESULTS_DIR / "projection.pkl",
        RESULTS_DIR / "run_config.json",
        RESULTS_DIR / "watermarked_images",
        RESULTS_DIR / "gallery_images",
        REPO_ROOT / "feature_extractors.py",
        REPO_ROOT / "projections.py",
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

        # Metadata / numpy / projection (needed to recompute "visible identity"
        # vectors on the server -- see load_visible_id_fn() in server_attack.py)
        for fname in ("wm_metadata.json", "gallery_meta.json",
                      "gallery_proj.npy", "gallery_ids.npy",
                      "projection.pkl", "run_config.json"):
            zf.write(RESULTS_DIR / fname, fname)

        # Repo modules needed to unpickle projection.pkl / re-run the extractor
        zf.write(REPO_ROOT / "feature_extractors.py", "feature_extractors.py")
        zf.write(REPO_ROOT / "projections.py",        "projections.py")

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
    print("  bash run.sh             # or: python server_attack.py --attack simswap")
    print()
    print("InfoSwap weights are gated: see server_attack.py's setup_infoswap()")
    print("docstring for the request-access instructions before it will run.")


if __name__ == "__main__":
    create_bundle()
