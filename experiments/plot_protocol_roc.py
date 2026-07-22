"""
experiments/plot_protocol_roc.py
=================================
ROC curve of the fragile vs. binding protocol (the paper's core claim),
log-scale FPR down to 1e-3, built from protocol_b_benign.py's saved raw
per-image score arrays -- no re-scoring, this is a local/offline plot.

Genuine class = clean images pooled with every saved benign-perturbation
condition (the realistic deployment distribution, same framing as the
"realistic benign set" AUC already reported for the fragile protocol).
Impostor class = every generator's attacked scores pooled together (unless
--per-generator, which instead draws one curve per generator per protocol).

Prereq: experiments/protocol_b_benign.py has been run at least once, so
results/analysis/protocol_b_raw/*.npy exist (same prereq as
protocol_b_rethreshold.py).

Run:
    python experiments/plot_protocol_roc.py                       # pooled, default
    python experiments/plot_protocol_roc.py --per-generator
    python experiments/plot_protocol_roc.py --min-fpr 1e-4 --out figures/roc
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))   # repo root (metrics import)
import metrics   # noqa: E402

RESULTS_DIR  = Path("./results")
ANALYSIS_DIR = RESULTS_DIR / "analysis"
RAW_DIR      = ANALYSIS_DIR / "protocol_b_raw"

PROTO_LABEL = {"A": "Fragile", "B": "Binding"}


def load_raw() -> dict[str, dict[str, np.ndarray]]:
    if not RAW_DIR.is_dir():
        sys.exit(f"[!] {RAW_DIR} not found -- run experiments/protocol_b_benign.py first.")
    out: dict[str, dict[str, np.ndarray]] = {}
    for path in sorted(RAW_DIR.glob("*_A.npy")):
        tag = path.stem[: -len("_A")]
        b_path = RAW_DIR / f"{tag}_B.npy"
        if b_path.exists():
            out[tag] = {"A": np.load(path), "B": np.load(b_path)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    ap.add_argument("--min-fpr", type=float, default=1e-3,
                    help="left edge of the log-scale FPR axis (default 1e-3)")
    ap.add_argument("--per-generator", action="store_true",
                    help="one curve per generator per protocol instead of "
                         "pooling all attacks together")
    ap.add_argument("--out", type=str, default="figures/protocol_roc",
                    help="output path stem (writes <out>.pdf and <out>.png)")
    args = ap.parse_args()

    raw = load_raw()
    if "clean" not in raw:
        sys.exit("[!] No clean_A.npy/clean_B.npy in protocol_b_raw/.")
    clean = raw.pop("clean")
    conditions = {k[len("cond_"):]: v for k, v in raw.items() if k.startswith("cond_")}
    attacks    = {k[len("attacked_"):]: v for k, v in raw.items() if k.startswith("attacked_")}
    if not attacks:
        sys.exit("[!] No attacked_* arrays found -- nothing to plot against.")

    # genuine pool: clean + every benign condition (realistic deployment mix)
    genuine = {
        proto: np.concatenate([clean[proto]] + [c[proto] for c in conditions.values()])
        for proto in ("A", "B")
    }
    print(f"[*] Genuine pool: {len(genuine['A'])} scores (clean + {len(conditions)} "
          f"conditions), {len(attacks)} attack generators: {sorted(attacks)}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.0, 4.0))
    # protocol -> linestyle (shared across every curve); color instead carries
    # generator identity in --per-generator mode (protocol color otherwise)
    PROTO_STYLE = {"A": "--", "B": "-"}
    POOLED_COLOR = {"A": "#d62728", "B": "#1f77b4"}   # fragile=red, binding=blue
    report: dict = {"min_fpr": args.min_fpr, "per_generator": args.per_generator, "curves": {}}

    def draw(proto: str, impostor: np.ndarray, label: str, color: str, alpha: float):
        scores = np.concatenate([genuine[proto], impostor])
        labels = np.concatenate([np.ones_like(genuine[proto]), np.zeros_like(impostor)])
        fpr, tpr = metrics._roc_curve(scores, labels)
        fpr_plot = np.clip(fpr, args.min_fpr / 2, 1.0)   # keep FPR=0 point visible near the edge
        auc_full = metrics.auc(scores, labels)
        tpr_at_min = metrics.tpr_at_fpr(scores, labels, target_fpr=args.min_fpr)
        ax.plot(fpr_plot, tpr, color=color, linestyle=PROTO_STYLE[proto],
                alpha=alpha, linewidth=1.8)
        report["curves"][label] = {
            "protocol": proto, "auc": auc_full,
            f"tpr_at_fpr_{args.min_fpr:g}": tpr_at_min,
            "n_genuine": int(len(genuine[proto])), "n_impostor": int(len(impostor)),
        }
        print(f"    {label:<28} AUC={auc_full:.4f}  TPR@FPR={args.min_fpr:g} -> {tpr_at_min:.4f}")

    print("[*] Curves:")
    if args.per_generator:
        # distinct, well-separated colors per generator (tab10, first N)
        gen_names = sorted(attacks)
        gen_colors = {name: c for name, c in zip(gen_names, plt.cm.tab10.colors)}
        for proto in ("A", "B"):
            for name in gen_names:
                draw(proto, attacks[name][proto], f"{PROTO_LABEL[proto]} ({name})",
                     color=gen_colors[name], alpha=0.9)
        # two separate legends: color -> generator, linestyle -> protocol
        from matplotlib.lines import Line2D
        gen_handles = [Line2D([0], [0], color=gen_colors[n], linewidth=1.8, label=n)
                       for n in gen_names]
        proto_handles = [Line2D([0], [0], color="black", linestyle=PROTO_STYLE[p],
                                linewidth=1.8, label=PROTO_LABEL[p]) for p in ("A", "B")]
        leg1 = ax.legend(handles=gen_handles, fontsize=7, loc="lower right",
                         title="Generator", title_fontsize=7)
        ax.add_artist(leg1)
        ax.legend(handles=proto_handles, fontsize=7, loc="upper left",
                  title="Protocol", title_fontsize=7)
    else:
        for proto in ("A", "B"):
            pooled = np.concatenate([s[proto] for s in attacks.values()])
            draw(proto, pooled, f"{PROTO_LABEL[proto]} (pooled, {len(attacks)} generators)",
                 color=POOLED_COLOR[proto], alpha=0.95)
        from matplotlib.lines import Line2D
        handles = [Line2D([0], [0], color=POOLED_COLOR[p], linestyle=PROTO_STYLE[p],
                          linewidth=1.8, label=f"{PROTO_LABEL[p]} (pooled, {len(attacks)} gen.)")
                   for p in ("A", "B")]
        ax.legend(handles=handles, fontsize=7, loc="lower right")

    ax.set_xscale("log")
    ax.set_xlim(args.min_fpr / 2, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate (benign flagged as tampered)")
    ax.set_ylabel("True Positive Rate (swap detected)")
    ax.axvline(1e-2, color="gray", linewidth=0.7, linestyle=":", alpha=0.6)
    ax.grid(True, which="both", linewidth=0.4, alpha=0.4)
    fig.tight_layout()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path.with_suffix(".pdf"))
    fig.savefig(out_path.with_suffix(".png"), dpi=200)
    print(f"[*] Written {out_path}.pdf and {out_path}.png")

    report_path = ANALYSIS_DIR / "protocol_roc_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"[*] Written {report_path}")


if __name__ == "__main__":
    main()
