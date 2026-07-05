"""
experiments/channel_capacity.py
================================
Direction 1, steps 1-2 (see docs/research/direction1_channel_capacity.md):
treat LatentSeal embed->detect as a noisy channel on S^255 and measure

  1. the channel noise level sigma (from genuine cosine similarities),
  2. the implied AWGN-style capacity in bits vs. the log2(G) bits needed
     to distinguish the gallery identities,
  3. where re-ID accuracy is lost: projection stage vs. channel stage,
     via Rank-1 with z_stored queries (projection only) against
     z_extracted queries (projection + channel), swept over gallery size.

Reads only pipeline.py's on-disk artifacts — run `pipeline.py embed` and
`pipeline.py extract --image-dir results/watermarked_images` first.

Run:
    python experiments/channel_capacity.py
    python experiments/channel_capacity.py --attack proxy   # add attacked condition
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))   # repo root, for metrics import

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

RESULTS_DIR  = Path("./results")
VECTORS_DIR  = RESULTS_DIR / "vectors"
ANALYSIS_DIR = RESULTS_DIR / "analysis"


def load_vectors(path: Path) -> dict[str, np.ndarray]:
    with open(path) as f:
        d = json.load(f)
    return {k: np.array(v, dtype=np.float32) for k, v in d["vectors"].items()}


def unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


# ---------------------------------------------------------------------------
# 1. Channel noise + capacity
# ---------------------------------------------------------------------------

def channel_stats(cosines: np.ndarray, d: int) -> dict:
    """
    Estimate the isotropic-Gaussian channel parameters from genuine cosines.

    Model: z_ext = normalize(z + sigma*n), n ~ N(0, I_d)
           E[cos] ~= 1/sqrt(1 + sigma^2 d)   =>   sigma^2 = (1/E[cos]^2 - 1)/d
    Capacity of d parallel AWGN sub-channels with per-dim signal power 1/d:
           C = (d/2) log2(1 + 1/(sigma^2 d))
    """
    mean_cos = float(np.mean(cosines))
    angles = np.degrees(np.arccos(np.clip(cosines, -1, 1)))
    if mean_cos <= 0:
        # Channel destroyed (attacked condition): no meaningful sigma/capacity.
        return {
            "mean_cos": mean_cos, "std_cos": float(np.std(cosines)),
            "mean_angle_deg": float(np.mean(angles)),
            "sigma_hat": None, "capacity_bits": 0.0,
        }
    sigma2 = max((1.0 / mean_cos**2 - 1.0) / d, 1e-12)
    capacity = (d / 2.0) * math.log2(1.0 + 1.0 / (sigma2 * d))
    return {
        "mean_cos": mean_cos, "std_cos": float(np.std(cosines)),
        "mean_angle_deg": float(np.mean(angles)),
        "median_angle_deg": float(np.median(angles)),
        "sigma_hat": float(math.sqrt(sigma2)),
        "capacity_bits": float(capacity),
    }


def participation_ratio(x: np.ndarray) -> float:
    """Effective dimensionality of a point cloud: (sum λ)² / sum λ²."""
    xc = x - x.mean(axis=0, keepdims=True)
    lam = np.linalg.eigvalsh(np.cov(xc.T))
    lam = np.clip(lam, 0, None)
    return float(lam.sum() ** 2 / (np.sum(lam ** 2) + 1e-12))


# ---------------------------------------------------------------------------
# 2. Re-ID decomposition
# ---------------------------------------------------------------------------

def rank1(queries: np.ndarray, q_ids: list, gallery: np.ndarray, g_ids: list) -> float:
    sim = unit(queries) @ unit(gallery).T
    pred = np.argmax(sim, axis=1)
    g_arr = np.array(g_ids)
    return float(np.mean(g_arr[pred] == np.array(q_ids)))


def rank1_vs_gallery_size(
    queries: np.ndarray, q_ids: list,
    gallery: np.ndarray, g_ids: list,
    sizes: list[int], n_trials: int = 20, seed: int = 0,
) -> dict[int, float]:
    """Rank-1 averaged over random gallery subsets of each size (query's own
    identity always included, closed-set)."""
    rng = np.random.default_rng(seed)
    g_arr = np.array(g_ids)
    out = {}
    for G in sizes:
        accs = []
        for _ in range(n_trials):
            chosen = set(rng.choice(len(g_ids), size=G, replace=False).tolist())
            idx = sorted(chosen)
            sub_g, sub_ids = gallery[idx], g_arr[idx].tolist()
            keep = [i for i, qid in enumerate(q_ids) if qid in set(sub_ids)]
            if not keep:
                continue
            accs.append(rank1(queries[keep], [q_ids[i] for i in keep], sub_g, sub_ids))
        if accs:
            out[G] = float(np.mean(accs))
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="LatentSeal identity-channel analysis")
    p.add_argument("--attack", default="", help="also analyze results/vectors/deepfakes_<attack>.json")
    p.add_argument("--genuine-vectors", default=str(VECTORS_DIR / "watermarked_images.json"))
    args = p.parse_args()

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    with open(RESULTS_DIR / "wm_metadata.json") as f:
        meta = {m["filename"]: m for m in json.load(f)}
    stored = {f: unit(np.array(m["z_stored"], dtype=np.float32)) for f, m in meta.items()}
    d = len(next(iter(stored.values())))

    gallery = np.load(RESULTS_DIR / "gallery_proj.npy")
    g_ids = [str(i) for i in np.load(RESULTS_DIR / "gallery_ids.npy", allow_pickle=True).tolist()]

    genuine = load_vectors(Path(args.genuine_vectors))
    common = [f for f in genuine if f in stored]
    if not common:
        sys.exit("No overlap between genuine vectors and wm_metadata.json — "
                 "did you run extract on results/watermarked_images?")

    q_ids   = [meta[f]["identity"] for f in common]
    z_s     = np.stack([stored[f] for f in common])
    z_e     = unit(np.stack([genuine[f] for f in common]))
    cosines = np.sum(z_s * z_e, axis=1)

    report: dict = {"n_images": len(common), "d": d, "n_gallery_identities": len(g_ids)}

    # ── 1. Channel ───────────────────────────────────────────────────────────
    print(f"\n{'='*64}\n  CHANNEL MEASUREMENT  (n={len(common)}, d={d})\n{'='*64}")
    ch = channel_stats(cosines, d)
    report["channel_genuine"] = ch
    print(f"  genuine cos        {ch['mean_cos']:.4f} ± {ch['std_cos']:.4f}")
    print(f"  angular error      {ch['mean_angle_deg']:.2f}° mean")
    print(f"  sigma_hat          {ch['sigma_hat']:.5f}  (per-component noise std)")
    print(f"  capacity C         {ch['capacity_bits']:.1f} bits/image")
    bits_needed = math.log2(max(len(g_ids), 2))
    report["bits_needed_for_gallery"] = bits_needed
    print(f"  log2(G) needed     {bits_needed:.1f} bits for G={len(g_ids)} identities")
    verdict = ("capacity is NOT the bottleneck (C >> log2(G)); identity loss is structural"
               if ch["capacity_bits"] > 4 * bits_needed else
               "capacity is comparable to the identity requirement — channel-limited regime")
    print(f"  → {verdict}")
    report["verdict_capacity"] = verdict

    pr = participation_ratio(gallery)
    report["gallery_participation_ratio"] = pr
    print(f"\n  gallery effective dimensionality (participation ratio): {pr:.1f} / {d}")
    print(f"  (low PR = projected identities occupy a thin slice of S^{d-1};")
    print(f"   the codebook-capacity C above assumes they could use all of it)")

    if args.attack:
        atk_path = VECTORS_DIR / f"deepfakes_{args.attack}.json"
        atk = load_vectors(atk_path)
        common_a = [f for f in atk if f in stored]
        cos_a = np.sum(np.stack([stored[f] for f in common_a])
                       * unit(np.stack([atk[f] for f in common_a])), axis=1)
        ch_a = channel_stats(cos_a, d)
        report[f"channel_attacked_{args.attack}"] = ch_a
        print(f"\n  [{args.attack}] attacked cos {ch_a['mean_cos']:.4f} ± {ch_a['std_cos']:.4f}"
              f"  → capacity {ch_a['capacity_bits']:.1f} bits (≈0 confirms destruction)")

    # ── 2. Re-ID decomposition ───────────────────────────────────────────────
    print(f"\n{'='*64}\n  RE-ID LOSS DECOMPOSITION  (Rank-1 vs stored gallery)\n{'='*64}")
    r1_proj = rank1(z_s, q_ids, gallery, g_ids)
    r1_chan = rank1(z_e, q_ids, gallery, g_ids)
    report["rank1_projection_only"] = r1_proj
    report["rank1_projection_plus_channel"] = r1_chan
    print(f"  queries = z_stored     (projection loss only)      Rank-1 = {r1_proj:.4f}")
    print(f"  queries = z_extracted  (projection + channel)      Rank-1 = {r1_chan:.4f}")
    print(f"  channel-attributable drop:                         {r1_proj - r1_chan:+.4f}")

    G_total = len(g_ids)
    sizes = sorted({s for s in [2, 5, 10, 25, 50, 100, 250, G_total] if 2 <= s <= G_total})
    if len(sizes) > 1:
        sweep_p = rank1_vs_gallery_size(z_s, q_ids, gallery, g_ids, sizes)
        sweep_c = rank1_vs_gallery_size(z_e, q_ids, gallery, g_ids, sizes)
        report["rank1_vs_G_projection_only"] = sweep_p
        report["rank1_vs_G_with_channel"] = sweep_c
        print(f"\n  {'G':>6} {'proj-only':>10} {'+channel':>10}")
        for G in sizes:
            print(f"  {G:>6} {sweep_p.get(G, float('nan')):>10.4f} {sweep_c.get(G, float('nan')):>10.4f}")

    out = ANALYSIS_DIR / "channel_capacity.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
