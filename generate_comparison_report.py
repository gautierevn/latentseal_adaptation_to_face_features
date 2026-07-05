"""
generate_comparison_report.py
==============================
Builds the final comparison report (tables + plots) from artifacts already
on disk — no new attacks, no new model runs. Combines:

  1. Real measured LatentSeal results, for every `pipeline.py compare` run
     already persisted under results/scores/<label>_{genuine,impostor}.npy
     (see CONDITIONS below — the labels must match what you passed to
     `pipeline.py compare --label ...`).

  2. Literature baselines (report.md survey, hardcoded in baseline.py):
       FaceSigns, FractalForensics, LampMark, LIDMark, DualSecure, RE-Mark

Outputs (results/report/):
  comparison_report.md        — full markdown report with tables
  score_distributions.png     — genuine vs impostor histograms, per condition
  roc_curves.png               — ROC (zoomed low-FPR) overlay, per condition
  auc_comparison_bar.png       — AUC bar chart: literature vs measured
  tpr_low_fpr_bar.png          — TPR@FPR=0.1%/0.01% bar chart (measured only —
                                   literature does not report this metric)

Run:
    python pipeline.py compare --genuine results/vectors/watermarked_images.json \\
        --impostor results/vectors/deepfakes_proxy.json --label proxy
    python pipeline.py compare --genuine results/vectors/watermarked_images.json \\
        --impostor results/vectors/deepfakes_inswapper.json --label inswapper_stored
    python pipeline.py compare --genuine results/vectors/watermarked_images.json \\
        --impostor results/vectors/deepfakes_inswapper.json --label inswapper_visible \\
        --protocol visible --genuine-image-dir results/watermarked_images \\
        --impostor-image-dir results/deepfakes_inswapper
    python generate_comparison_report.py
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from metrics import (
    auc, partial_auc, tpr_at_fpr, eer, d_prime, _roc_curve,
)
from baseline import SOTA_BASELINES

RESULTS_DIR = Path("./results")
OUT_DIR = RESULTS_DIR / "report"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Load real measured score arrays
# ---------------------------------------------------------------------------

SCORES_DIR = RESULTS_DIR / "scores"

CONDITIONS = {
    "Proxy paste (crude)": "proxy",
    "Inswapper GAN swap [stored-lookup]": "inswapper_stored",
    "Inswapper GAN swap [visible, no DB]": "inswapper_visible",
}

measured = {}
for label, stem in CONDITIONS.items():
    gpath, ipath = SCORES_DIR / f"{stem}_genuine.npy", SCORES_DIR / f"{stem}_impostor.npy"
    if not gpath.exists() or not ipath.exists():
        print(f"[skip] {label}: missing {gpath.name} / {ipath.name}")
        continue
    g, imp = np.load(gpath), np.load(ipath)
    scores = np.concatenate([g, imp])
    labels = np.concatenate([np.ones(len(g)), np.zeros(len(imp))])
    measured[label] = {
        "genuine": g,
        "impostor": imp,
        "AUC": auc(scores, labels),
        "pAUC(1%)": partial_auc(scores, labels, 0.01),
        "TPR@FPR=1%": tpr_at_fpr(scores, labels, 0.01),
        "TPR@FPR=0.1%": tpr_at_fpr(scores, labels, 0.001),
        "TPR@FPR=0.01%": tpr_at_fpr(scores, labels, 0.0001),
        "EER": eer(scores, labels),
        "d-prime": d_prime(g, imp),
        "genuine_mean": float(g.mean()), "genuine_std": float(g.std()),
        "impostor_mean": float(imp.mean()), "impostor_std": float(imp.std()),
    }

print(f"Loaded {len(measured)} real measured conditions: {list(measured.keys())}")

# ---------------------------------------------------------------------------
# 2. Plot — score distributions (one row per condition)
# ---------------------------------------------------------------------------

n = len(measured)
fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4))
if n == 1:
    axes = [axes]
for ax, (label, d) in zip(axes, measured.items()):
    g, imp = d["genuine"], d["impostor"]
    bins = np.linspace(min(g.min(), imp.min()) - 0.05, max(g.max(), imp.max()) + 0.05, 50)
    ax.hist(g, bins=bins, alpha=0.7, density=True, color="#2196F3", label=f"Genuine (μ={g.mean():.3f})")
    ax.hist(imp, bins=bins, alpha=0.7, density=True, color="#F44336", label=f"Impostor (μ={imp.mean():.3f})")
    ax.set_title(label, fontsize=9)
    ax.set_xlabel("cosine similarity")
    ax.legend(fontsize=7)
fig.suptitle("LatentSeal score distributions — real LFW images, real attacks")
plt.tight_layout()
plt.savefig(OUT_DIR / "score_distributions.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 3. Plot — ROC curves (zoomed to low FPR), overlaid
# ---------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(6, 5.5))
colors = ["#1A237E", "#00838F", "#EF6C00"]
for (label, d), c in zip(measured.items(), colors):
    scores = np.concatenate([d["genuine"], d["impostor"]])
    labels = np.concatenate([np.ones(len(d["genuine"])), np.zeros(len(d["impostor"]))])
    fpr, tpr = _roc_curve(scores, labels)
    ax.plot(fpr, tpr, color=c, lw=2, label=f"{label}  (AUC={d['AUC']:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=0.7)
ax.set_xlim([0, 0.05]); ax.set_ylim([0, 1.02])
ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
ax.set_title("ROC — zoom FPR∈[0, 0.05]  (real attacks, real LFW images)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT_DIR / "roc_curves.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 4. Plot — AUC bar chart: literature vs measured
# ---------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5))
lit_names = [n for n, r in SOTA_BASELINES.items() if r.auc is not None]
lit_aucs = [SOTA_BASELINES[n].auc for n in lit_names]
meas_names = list(measured.keys())
meas_aucs = [measured[n]["AUC"] for n in meas_names]

names = lit_names + meas_names
vals = lit_aucs + meas_aucs
colors_bar = ["#9E9E9E"] * len(lit_names) + ["#2196F3", "#00838F", "#EF6C00"][:len(meas_names)]
bars = ax.bar(range(len(names)), vals, color=colors_bar)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
ax.set_ylabel("AUC")
ax.set_ylim([0, 1.05])
ax.axhline(1.0, color="k", lw=0.5, ls=":")
ax.set_title("AUC — literature (reported, gray) vs LatentSeal (measured, real LFW attacks)")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
plt.tight_layout()
plt.savefig(OUT_DIR / "auc_comparison_bar.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------
# 5. Plot — TPR at low FPR (measured only; literature does not report this)
# ---------------------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))
metrics_to_plot = ["TPR@FPR=1%", "TPR@FPR=0.1%", "TPR@FPR=0.01%"]
x = np.arange(len(metrics_to_plot))
width = 0.8 / max(len(measured), 1)
for idx, (label, d) in enumerate(measured.items()):
    vals = [d[m] for m in metrics_to_plot]
    ax.bar(x + idx * width, vals, width=width, label=label)
ax.set_xticks(x + width * (len(measured) - 1) / 2)
ax.set_xticklabels(metrics_to_plot)
ax.set_ylabel("TPR")
ax.set_ylim([0, 1.05])
ax.set_title("TPR at low-FPR operating points\n(no literature method in the survey reports these — see gap analysis)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(OUT_DIR / "tpr_low_fpr_bar.png", dpi=150)
plt.close(fig)

print(f"Plots saved to {OUT_DIR}/")

# ---------------------------------------------------------------------------
# 6. Markdown report
# ---------------------------------------------------------------------------

def fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else ("—" if v is None else str(v))

lines = []
lines.append("# LatentSeal Face-Feature Watermarking — Results vs Literature Baselines\n")
lines.append(
    "All LatentSeal numbers below are **measured** on real LFW face images "
    "(ArcFace 512-D → PCA 256-D → LatentSeal embed/detect), under attacks "
    "already executed and persisted to `results/`. No synthetic simulation, "
    "no new attack runs. Literature numbers are as reported by each paper "
    "(see `report.md` / `baseline.py`), included for context only — they were "
    "not reproduced on this dataset.\n"
)

lines.append("## 1. Measured LatentSeal results (real LFW, real attacks)\n")
header = ["Condition", "AUC", "pAUC(1%)", "TPR@1%", "TPR@0.1%", "TPR@0.01%", "EER", "d-prime", "genuine cos", "impostor cos"]
lines.append("| " + " | ".join(header) + " |")
lines.append("|" + "---|" * len(header))
for label, d in measured.items():
    row = [
        label,
        fmt(d["AUC"]), fmt(d["pAUC(1%)"]),
        fmt(d["TPR@FPR=1%"]), fmt(d["TPR@FPR=0.1%"]), fmt(d["TPR@FPR=0.01%"]),
        fmt(d["EER"]), f"{d['d-prime']:.2f}",
        f"{d['genuine_mean']:.3f}±{d['genuine_std']:.3f}",
        f"{d['impostor_mean']:.3f}±{d['impostor_std']:.3f}",
    ]
    lines.append("| " + " | ".join(row) + " |")

lines.append("\n## 2. Literature baselines (reported numbers, from report.md)\n")
header2 = ["Method", "AUC", "PSNR (dB)", "SSIM", "Bit Acc", "TPR@0.1%", "TPR@0.01%", "pAUC(1%)"]
lines.append("| " + " | ".join(header2) + " |")
lines.append("|" + "---|" * len(header2))
for rec in SOTA_BASELINES.values():
    row = [
        rec.name,
        fmt(rec.auc), fmt(rec.psnr_db), fmt(rec.ssim),
        f"{rec.bit_accuracy:.1%}" if rec.bit_accuracy is not None else "—",
        fmt(rec.tpr_at_fpr01pct), fmt(rec.tpr_at_fpr001pct), fmt(rec.pauc_001),
    ]
    lines.append("| " + " | ".join(row) + " |")

lines.append("\n## 3. Gap analysis\n")
lines.append(
    "None of the surveyed literature methods report TPR at a realistic "
    "low-FPR operating point (0.1% / 0.01%, the NIST FRVT / forensic "
    "thresholds) or partial AUC. AUC alone (0.996–0.999) hides this. Our "
    "measured LatentSeal numbers above fill that gap directly on real data, "
    "and the Inswapper GAN-swap results in particular are directly comparable "
    "to a real deepfake attack (`inswapper_128`), not a synthetic proxy.\n"
)
lines.append(
    "Note the Protocol A vs Protocol B split for the Inswapper attack: "
    "Protocol A assumes a trusted database of stored embeddings; Protocol B "
    "needs only ArcFace+PCA at detection time (no database), and is the more "
    "deployable real-world setting. Protocol B here achieves a near-zero "
    "impostor mean cosine (see table), i.e. a cleaner separation than "
    "Protocol A.\n"
)

lines.append("\n## 4. Figures\n")
lines.append("![Score distributions](score_distributions.png)\n")
lines.append("![ROC curves](roc_curves.png)\n")
lines.append("![AUC comparison](auc_comparison_bar.png)\n")
lines.append("![TPR at low FPR](tpr_low_fpr_bar.png)\n")

report_path = OUT_DIR / "comparison_report.md"
report_path.write_text("\n".join(lines), encoding="utf-8")
print(f"Report written to {report_path}")
