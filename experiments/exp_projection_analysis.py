"""
experiments/exp_projection_analysis.py
========================================
Two questions about projections.py's S^511 -> S^255 dimensionality
reduction, raised while writing sec:binding-proj:

1. PCAProject.fit() mean-centers before SVD, so N fit samples give a
   non-degenerate 256-D basis only for N > 256 (see pipeline.py's fit-set
   guard). Is N just above that floor (e.g. the 400 used for Table
   lgw-proj) actually ENOUGH, or does the basis keep changing meaningfully
   as N grows? Sweeps fit-set size N and measures, on a FIXED held-out
   pair set: (a) detection performance (AUC/EER/TPR@FPR), (b) how far the
   N-sample basis's induced cosine similarities are from a
   large-reference-N basis's -- i.e. is N=400 already "converged"?

2. Table lgw-proj shows RandomOrthogonalProject (a FIXED, data-independent
   basis -- literally nothing fit to the data) scoring almost as well as
   PCA (AUC 0.9986 vs 0.9990). RandomOrthogonalProject's own docstring
   claims a JL-lemma variance bound, Var[<pi(u),pi(v)>] <= 2/d_out = 0.0078
   at d_out=256. This verifies that claim empirically on real ArcFace
   embeddings rather than trusting the docstring's algebra, and shows why
   a distortion of that size barely dents detection: ArcFace's own
   genuine/impostor cosine gap is large relative to it.

Uses LFW (people with >=2 photos) via sklearn, NOT CelebA -- CelebA's
one-image-per-identity flat layout used elsewhere in this repo can't
produce a genuine (same person, different photo) pair without a swap
attack, which is irrelevant here: this is purely about raw ArcFace
embedding geometry under each projection, no watermark involved.

Run:
    python experiments/exp_projection_analysis.py
    python experiments/exp_projection_analysis.py --min-faces 3 --max-ids 400
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ANALYSIS_DIR = Path("./results/analysis")
D_OUT = 256


def load_lfw_embeddings(min_faces: int, max_ids: int, seed: int):
    """Returns (embeddings (N,512) float32, identity_ids (N,) int) for LFW
    people with >= min_faces photos each, capped at max_ids identities."""
    from sklearn.datasets import fetch_lfw_people
    from feature_extractors import get_feature_extractor
    from tqdm import tqdm

    print(f"[*] Loading LFW (>= {min_faces} photos/person) ...")
    lfw = fetch_lfw_people(min_faces_per_person=min_faces, color=True, resize=1.0,
                            data_home=str(Path("./data")))
    imgs = (lfw.images * 255).clip(0, 255).astype(np.uint8)
    targets = lfw.target

    rng = np.random.default_rng(seed)
    ids = np.unique(targets)
    rng.shuffle(ids)
    ids = ids[:max_ids] if max_ids else ids
    keep = np.isin(targets, ids)
    imgs, targets = imgs[keep], targets[keep]

    extractor = get_feature_extractor("arcface")
    embs, id_list = [], []
    for img_arr, tgt in tqdm(list(zip(imgs, targets)), desc="[*] ArcFace extract", unit="img"):
        res = extractor.extract(Image.fromarray(img_arr))
        if res is None:
            continue
        embs.append(res[0])
        id_list.append(int(tgt))
    embs = np.stack(embs).astype(np.float32)
    ids_arr = np.array(id_list)
    n_ids = len(np.unique(ids_arr))
    print(f"[*] {len(embs)} embeddings, {n_ids} identities "
          f"(avg {len(embs) / n_ids:.1f} photos/identity)")
    return embs, ids_arr


def make_pairs(embs: np.ndarray, ids: np.ndarray, n_genuine: int, n_impostor: int, seed: int):
    """Returns (pairs_a, pairs_b, labels) with labels 1=genuine (same id), 0=impostor."""
    rng = np.random.default_rng(seed)
    by_id: dict[int, list[int]] = {}
    for i, gid in enumerate(ids):
        by_id.setdefault(gid, []).append(i)

    genuine = []
    multi_id = [gid for gid, idxs in by_id.items() if len(idxs) >= 2]
    for gid in multi_id:
        idxs = by_id[gid]
        for a, b in itertools.combinations(idxs, 2):
            genuine.append((a, b))
    rng.shuffle(genuine)
    genuine = genuine[:n_genuine]

    impostor = []
    all_idx = np.arange(len(ids))
    while len(impostor) < n_impostor:
        a, b = rng.choice(all_idx, size=2, replace=False)
        if ids[a] != ids[b]:
            impostor.append((int(a), int(b)))

    pa = np.array([a for a, _ in genuine] + [a for a, _ in impostor])
    pb = np.array([b for _, b in genuine] + [b for _, b in impostor])
    labels = np.array([1] * len(genuine) + [0] * len(impostor))
    return embs[pa], embs[pb], labels


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-12)
    return np.sum(a * b, axis=-1)


# ---------------------------------------------------------------------------
# Part 1: does the PCA fit set need more than the bare N > 256 floor?
# ---------------------------------------------------------------------------

def analyze_fit_size(fit_pool: np.ndarray, test_a: np.ndarray, test_b: np.ndarray,
                     labels: np.ndarray, sizes: list[int], seed: int) -> dict:
    from projections import PCAProject
    import metrics

    print(f"\n{'='*70}\n  PART 1: PCA fit-set size sensitivity (fit pool n={len(fit_pool)})\n{'='*70}")

    n_max = min(len(fit_pool), max(sizes))
    ref_proj = PCAProject(d_out=D_OUT, seed=seed).fit(torch.from_numpy(fit_pool[:n_max]))
    ref_cos = cosine(ref_proj(torch.from_numpy(test_a)).numpy(),
                     ref_proj(torch.from_numpy(test_b)).numpy())

    rng = np.random.default_rng(seed)
    report = {"reference_n": n_max, "sweep": []}
    hdr = f"  {'N':>6} {'AUC':>8} {'EER':>8} {'TPR@0.1%':>9} {'mean|dcos vs ref|':>18}"
    print(hdr + f"\n{'-'*len(hdr)}")
    for n in sizes:
        if n > len(fit_pool):
            continue
        idx = rng.choice(len(fit_pool), size=n, replace=False)
        proj = PCAProject(d_out=D_OUT, seed=seed).fit(torch.from_numpy(fit_pool[idx]))
        cos = cosine(proj(torch.from_numpy(test_a)).numpy(),
                     proj(torch.from_numpy(test_b)).numpy())
        auc = metrics.auc(cos, labels)
        eer = metrics.eer(cos, labels)
        tpr = metrics.tpr_at_fpr(cos, labels, target_fpr=0.001)
        drift = float(np.mean(np.abs(cos - ref_cos)))
        report["sweep"].append({"n": n, "auc": auc, "eer": eer,
                                "tpr_at_0.1pct": tpr, "mean_abs_dcos_vs_ref": drift})
        print(f"  {n:>6} {auc:>8.4f} {eer:>8.4f} {tpr:>9.4f} {drift:>18.4f}")
    print(f"  (reference = PCA fit on all {n_max} available fit-pool samples)")
    return report


# ---------------------------------------------------------------------------
# Part 2: why does a FIXED random basis score almost as well as PCA?
# ---------------------------------------------------------------------------

def analyze_random_projection(fit_pool: np.ndarray, test_a: np.ndarray, test_b: np.ndarray,
                              labels: np.ndarray, seed: int) -> dict:
    from projections import PCAProject, RandomOrthogonalProject
    import metrics

    print(f"\n{'='*70}\n  PART 2: why does RandomOrthogonalProject work at all?\n{'='*70}")

    orig_cos = cosine(test_a, test_b)
    pca = PCAProject(d_out=D_OUT, seed=seed).fit(torch.from_numpy(fit_pool))
    rand = RandomOrthogonalProject(d_out=D_OUT, seed=seed)   # no .fit() needed -- fixed basis

    pca_cos = cosine(pca(torch.from_numpy(test_a)).numpy(), pca(torch.from_numpy(test_b)).numpy())
    rand_cos = cosine(rand(torch.from_numpy(test_a)).numpy(), rand(torch.from_numpy(test_b)).numpy())

    g, i = labels == 1, labels == 0
    theoretical_var = 2.0 / D_OUT
    empirical_var_rand = float(np.var(rand_cos - orig_cos))
    empirical_var_pca = float(np.var(pca_cos - orig_cos))

    report = {
        "d_out": D_OUT,
        "theoretical_jl_variance_bound": theoretical_var,
        "empirical_var_dcos_random": empirical_var_rand,
        "empirical_var_dcos_pca": empirical_var_pca,
        "corr_orig_vs_random": float(np.corrcoef(orig_cos, rand_cos)[0, 1]),
        "corr_orig_vs_pca": float(np.corrcoef(orig_cos, pca_cos)[0, 1]),
        "genuine_mean": {"orig": float(orig_cos[g].mean()), "pca": float(pca_cos[g].mean()),
                         "random": float(rand_cos[g].mean())},
        "impostor_mean": {"orig": float(orig_cos[i].mean()), "pca": float(pca_cos[i].mean()),
                          "random": float(rand_cos[i].mean())},
        "auc": {"orig": metrics.auc(orig_cos, labels), "pca": metrics.auc(pca_cos, labels),
               "random": metrics.auc(rand_cos, labels)},
        "eer": {"orig": metrics.eer(orig_cos, labels), "pca": metrics.eer(pca_cos, labels),
               "random": metrics.eer(rand_cos, labels)},
    }

    print(f"  JL-lemma theoretical Var[cos_proj - cos_orig] bound: {theoretical_var:.4f}")
    print(f"  Empirical Var[cos_proj - cos_orig]  random: {empirical_var_rand:.4f}   "
          f"pca: {empirical_var_pca:.4f}")
    print(f"  Corr(orig, projected)               random: {report['corr_orig_vs_random']:.4f}   "
          f"pca: {report['corr_orig_vs_pca']:.4f}")
    print(f"\n  {'':>10} {'genuine mean':>13} {'impostor mean':>14} {'gap':>8} {'AUC':>8} {'EER':>8}")
    for name, key in (("original", "orig"), ("PCA", "pca"), ("random", "random")):
        gm, im = report["genuine_mean"][key], report["impostor_mean"][key]
        print(f"  {name:>10} {gm:>13.4f} {im:>14.4f} {gm - im:>8.4f} "
              f"{report['auc'][key]:>8.4f} {report['eer'][key]:>8.4f}")
    gap = report["genuine_mean"]["orig"] - report["impostor_mean"]["orig"]
    ratio = gap / (empirical_var_rand ** 0.5 + 1e-12)
    print(f"\n[*] Genuine/impostor gap in original space ({gap:.3f}) is "
          f"{ratio:.1f}x the random projection's distortion std "
          f"({empirical_var_rand ** 0.5:.3f}) -- the JL-style distortion is small "
          f"enough relative to ArcFace's own separation margin that AUC barely moves.")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    ap.add_argument("--min-faces", type=int, default=2, help="min photos/person for LFW filter")
    ap.add_argument("--max-ids", type=int, default=500)
    ap.add_argument("--n-genuine", type=int, default=2000)
    ap.add_argument("--n-impostor", type=int, default=2000)
    ap.add_argument("--fit-sizes", type=int, nargs="*",
                    default=[257, 300, 400, 600, 800, 1200, 1600, 2400])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    embs, ids = load_lfw_embeddings(args.min_faces, args.max_ids, args.seed)

    # split identities: fit pool vs. held-out test pool, so the pair set the
    # sweep is scored on never leaks into any fitted basis
    rng = np.random.default_rng(args.seed)
    uniq = np.unique(ids)
    rng.shuffle(uniq)
    split = len(uniq) // 2
    fit_ids, test_ids = set(uniq[:split]), set(uniq[split:])
    fit_mask = np.array([g in fit_ids for g in ids])
    test_mask = np.array([g in test_ids for g in ids])
    fit_pool = embs[fit_mask]
    print(f"[*] Fit pool: {len(fit_pool)} embeddings from {len(fit_ids)} identities; "
          f"held-out test pool: {test_mask.sum()} embeddings from {len(test_ids)} identities")

    test_a, test_b, labels = make_pairs(embs[test_mask], ids[test_mask],
                                        args.n_genuine, args.n_impostor, args.seed)
    print(f"[*] Held-out pairs: {int((labels == 1).sum())} genuine, "
          f"{int((labels == 0).sum())} impostor")

    report1 = analyze_fit_size(fit_pool, test_a, test_b, labels, args.fit_sizes, args.seed)
    report2 = analyze_random_projection(fit_pool, test_a, test_b, labels, args.seed)

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    out = ANALYSIS_DIR / "exp_projection_analysis.json"
    out.write_text(json.dumps({"fit_size_sweep": report1, "random_projection": report2}, indent=2))
    print(f"\n[*] Written {out}")


if __name__ == "__main__":
    main()
