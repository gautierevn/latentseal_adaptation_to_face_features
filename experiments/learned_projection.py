"""
experiments/learned_projection.py
==================================
Direction 1, step 3 (see docs/research/direction1_channel_capacity.md):
train a 512->256 projection head THROUGH a differentiable model of the
LatentSeal channel and compare its re-ID against the closed-form projections
under identical noise.

Channel model (matches experiments/channel_capacity.py's estimate):
    z_noisy = normalize(z + sigma * n),   n ~ N(0, I_256)
Pass the sigma_hat that channel_capacity.py measured via --sigma.

Training: cosine-softmax identity classification on noise-injected projected
vectors (the projection must place same-identity embeddings where the channel
noise cannot push them apart). Evaluation is OPEN-SET: train and test
identities are disjoint; gallery = one clean z_stored per test identity,
queries = remaining test images pushed through the noisy channel.

Run:
    python experiments/learned_projection.py --synthetic
    python experiments/learned_projection.py --synthetic --sigma 0.034 --epochs 30
    python experiments/learned_projection.py --embeddings embs.npy --labels labels.npy
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))   # repo root

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ANALYSIS_DIR = Path("./results/analysis")


# ---------------------------------------------------------------------------
# Channel + models
# ---------------------------------------------------------------------------

def channel(z: torch.Tensor, sigma: float) -> torch.Tensor:
    """Differentiable LatentSeal channel model: additive spherical noise."""
    return F.normalize(z + sigma * torch.randn_like(z), dim=-1)


class LinearHead(nn.Module):
    def __init__(self, d_in: int = 512, d_out: int = 256):
        super().__init__()
        self.fc = nn.Linear(d_in, d_out, bias=False)

    def forward(self, x):
        return F.normalize(self.fc(x), dim=-1)


class MLPHead(nn.Module):
    def __init__(self, d_in: int = 512, d_out: int = 256, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(),
            nn.Linear(hidden, d_out),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class CosineSoftmax(nn.Module):
    """Identity classifier on the sphere: logits = s * cos(z, w_c)."""
    def __init__(self, d: int, n_classes: int, scale: float = 16.0):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_classes, d) * 0.01)
        self.scale = scale

    def forward(self, z):
        return self.scale * (z @ F.normalize(self.w, dim=-1).T)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data(args) -> tuple[np.ndarray, np.ndarray]:
    if args.synthetic:
        from baseline import _simulate_arcface_gallery
        embs, labels = _simulate_arcface_gallery(
            n_ids=args.n_ids, imgs_per_id=args.imgs_per_id, d=512,
            intra_noise=0.10, seed=args.seed,
        )
        print(f"[data] synthetic ArcFace-like gallery: {args.n_ids} ids × {args.imgs_per_id} imgs")
        return embs, labels
    embs = np.load(args.embeddings).astype(np.float32)
    labels = np.load(args.labels)
    print(f"[data] loaded {len(embs)} real embeddings, {len(set(labels.tolist()))} identities")
    return embs, labels


def split_by_identity(labels: np.ndarray, test_frac: float, seed: int):
    rng = np.random.default_rng(seed)
    ids = np.unique(labels)
    rng.shuffle(ids)
    n_test = max(2, int(len(ids) * test_frac))
    test_ids = set(ids[:n_test].tolist())
    test_mask = np.isin(labels, list(test_ids))
    return ~test_mask, test_mask


# ---------------------------------------------------------------------------
# Evaluation (open-set Rank-1 under the channel)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_rank1(project, embs: np.ndarray, labels: np.ndarray,
               sigma: float, n_trials: int = 10, seed: int = 0) -> float:
    """Gallery = clean projection of 1 img/identity; queries = rest, through channel."""
    torch.manual_seed(seed)
    x = torch.from_numpy(embs)
    z = project(x)                       # (N, 256) clean projections
    ids = np.unique(labels)
    g_idx = np.array([np.where(labels == i)[0][0] for i in ids])
    q_idx = np.array([j for j in range(len(labels)) if j not in set(g_idx.tolist())])
    if len(q_idx) == 0:
        return float("nan")
    gallery, g_lab = z[g_idx], labels[g_idx]
    accs = []
    for _ in range(n_trials):
        q = channel(z[q_idx], sigma)     # queries suffer channel noise
        pred = (q @ gallery.T).argmax(dim=1).numpy()
        accs.append(float(np.mean(g_lab[pred] == labels[q_idx])))
    return float(np.mean(accs))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_head(head: nn.Module, embs, labels, sigma, epochs, lr, batch, seed) -> nn.Module:
    torch.manual_seed(seed)
    x = torch.from_numpy(embs)
    uniq = {v: i for i, v in enumerate(np.unique(labels))}
    y = torch.tensor([uniq[v] for v in labels])
    clf = CosineSoftmax(256, len(uniq))
    opt = torch.optim.Adam(list(head.parameters()) + list(clf.parameters()), lr=lr)
    n = len(x)
    pbar = tqdm(range(epochs), desc="[learned_projection] training", unit="epoch")
    for ep in pbar:
        perm = torch.randperm(n)
        total, correct, loss_sum = 0, 0, 0.0
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            z = channel(head(x[idx]), sigma)      # noise INSIDE the training loop
            logits = clf(z)
            loss = F.cross_entropy(logits, y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item() * len(idx)
            correct += int((logits.argmax(1) == y[idx]).sum())
            total += len(idx)
        pbar.set_postfix(loss=f"{loss_sum/total:.4f}", acc=f"{correct/total:.3f}")
    head.eval()
    return head


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Learned projection through the LatentSeal channel")
    p.add_argument("--synthetic",   action="store_true", help="use baseline.py's ArcFace simulator")
    p.add_argument("--embeddings",  default="", help="(N,512) .npy of real unit-norm embeddings")
    p.add_argument("--labels",      default="", help="(N,) .npy identity labels")
    p.add_argument("--sigma",       type=float, default=0.034,
                   help="channel noise std (take sigma_hat from channel_capacity.py)")
    p.add_argument("--n-ids",       type=int, default=200)
    p.add_argument("--imgs-per-id", type=int, default=20)
    p.add_argument("--test-frac",   type=float, default=0.3)
    p.add_argument("--epochs",      type=int, default=20)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--batch",       type=int, default=256)
    p.add_argument("--seed",        type=int, default=42)
    args = p.parse_args()
    if not args.synthetic and not args.embeddings:
        p.error("pass --synthetic or --embeddings/--labels")

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    embs, labels = load_data(args)
    train_mask, test_mask = split_by_identity(labels, args.test_frac, args.seed)
    tr_e, tr_l = embs[train_mask], labels[train_mask]
    te_e, te_l = embs[test_mask], labels[test_mask]
    print(f"[split] train: {train_mask.sum()} imgs / {len(np.unique(tr_l))} ids   "
          f"test: {test_mask.sum()} imgs / {len(np.unique(te_l))} ids (disjoint)")
    print(f"[channel] sigma = {args.sigma}")

    results = {}

    # Closed-form baselines, fit on TRAIN identities only (same protocol as learned)
    from projections import get_projection
    for name in ("pca", "random_orth", "dmsp"):
        proj = get_projection(name, d_in=512, d_out=256)
        proj.fit(torch.from_numpy(tr_e))
        r1 = eval_rank1(lambda t, pr=proj: pr(t), te_e, te_l, args.sigma, seed=args.seed)
        results[name] = r1
        print(f"  [{name:>12}]  open-set Rank-1 under channel = {r1:.4f}")

    for name, head in (("learned_linear", LinearHead()), ("learned_mlp", MLPHead())):
        print(f"  [{name}] training {args.epochs} epochs ...")
        head = train_head(head, tr_e, tr_l, args.sigma, args.epochs, args.lr, args.batch, args.seed)
        r1 = eval_rank1(head, te_e, te_l, args.sigma, seed=args.seed)
        results[name] = r1
        print(f"  [{name:>12}]  open-set Rank-1 under channel = {r1:.4f}")

    print(f"\n{'='*48}\n  {'method':<16} {'Rank-1':>8}\n{'-'*48}")
    for k, v in sorted(results.items(), key=lambda kv: -kv[1]):
        print(f"  {k:<16} {v:>8.4f}")
    print(f"{'='*48}")

    out = ANALYSIS_DIR / "learned_projection.json"
    with open(out, "w") as f:
        json.dump({"sigma": args.sigma, "synthetic": bool(args.synthetic),
                   "rank1": results}, f, indent=2)
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
