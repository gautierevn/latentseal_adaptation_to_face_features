"""
experiments/protocol_b_rethreshold.py
======================================
Recompute protocol_b_benign.py's threshold/FAR/miss-rate table -- and a
proper ROC-based analysis on top of it -- from the raw per-image score
arrays it saves (results/analysis/protocol_b_raw/*.npy), without re-running
the expensive scoring pass (2000 images x 13 conditions x N attacks took
~2.5h; this takes seconds).

Also reports TPR@FPR and EER via metrics.py's existing ROC machinery, which
protocol_b_benign.py itself doesn't compute -- it only checks one fixed
operating point (score < tau at --percentile). Those give you the full
picture instead of a single point on the curve.

By default tau is calibrated on CLEAN (pristine, unperturbed) images only --
which measures each perturbation's degradation relative to a threshold that
assumes ideal input, not realistic deployment where genuine images almost
always go through some benign processing first (JPEG re-save on upload
being the obvious one). --calibrate-on pools clean with named perturbation
conditions before taking the percentile, giving a threshold that already
expects that processing instead of treating it as an anomaly. Conditions
used for calibration are marked in-sample in the printed table -- their FAR
is no longer a fair held-out estimate, just a calibration diagnostic.

Prereqs: experiments/protocol_b_benign.py must have been run at least once
(with the save_raw() calls this script depends on) so results/analysis/
protocol_b_raw/*.npy exist.

Run:
    python experiments/protocol_b_rethreshold.py                    # default 1st percentile, clean-only calibration
    python experiments/protocol_b_rethreshold.py --percentile 0.1   # stricter operating point
    python experiments/protocol_b_rethreshold.py --percentile 5     # looser operating point
    python experiments/protocol_b_rethreshold.py --calibrate-on jpeg_q90 jpeg_q70 resize_075 blur_r1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))   # repo root (metrics import)

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

RESULTS_DIR  = Path("./results")
ANALYSIS_DIR = RESULTS_DIR / "analysis"
RAW_DIR      = ANALYSIS_DIR / "protocol_b_raw"


def load_raw() -> dict[str, dict[str, np.ndarray]]:
    """Returns {tag: {"A": arr, "B": arr}} for every saved condition/attack."""
    if not RAW_DIR.is_dir():
        sys.exit(f"[!] {RAW_DIR} not found -- run experiments/protocol_b_benign.py "
                 f"at least once first (it now saves raw arrays there).")
    out: dict[str, dict[str, np.ndarray]] = {}
    for path in sorted(RAW_DIR.glob("*_A.npy")):
        tag = path.stem[: -len("_A")]
        b_path = RAW_DIR / f"{tag}_B.npy"
        if not b_path.exists():
            continue
        out[tag] = {"A": np.load(path), "B": np.load(b_path)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    ap.add_argument("--percentile", type=float, default=1.0,
                    help="threshold = this percentile of the calibration pool (default 1.0)")
    ap.add_argument("--calibrate-on", nargs="*", default=[],
                    help="perturbation condition names (from the saved cond_* arrays) to "
                         "POOL WITH clean when computing tau, e.g. jpeg_q90 jpeg_q70 "
                         "resize_075 blur_r1 -- for a threshold that already expects that "
                         "processing instead of treating it as tampering. Default: clean only.")
    ap.add_argument("--out-tag", default="",
                    help="suffix for the output JSON (default: derived from --percentile)")
    args = ap.parse_args()

    raw = load_raw()
    if "clean" not in raw:
        sys.exit("[!] No clean_A.npy/clean_B.npy in protocol_b_raw/ -- "
                 "re-run protocol_b_benign.py first.")
    clean = raw.pop("clean")
    conditions = {k[len("cond_"):]: v for k, v in raw.items() if k.startswith("cond_")}
    attacks    = {k[len("attacked_"):]: v for k, v in raw.items() if k.startswith("attacked_")}

    unknown = set(args.calibrate_on) - set(conditions)
    if unknown:
        sys.exit(f"[!] --calibrate-on names not found among saved conditions: {sorted(unknown)}\n"
                 f"    available: {sorted(conditions)}")

    calib_sources = ["clean"] + list(args.calibrate_on)
    calib_pool = {
        proto: np.concatenate([clean[proto]] + [conditions[name][proto] for name in args.calibrate_on])
        for proto in ("A", "B")
    }
    tau = {proto: float(np.percentile(calib_pool[proto], args.percentile)) for proto in ("A", "B")}

    print(f"Loaded {len(clean['A'])} clean scores, {len(conditions)} perturbation conditions, "
          f"{len(attacks)} attacks from {RAW_DIR}")
    print(f"Calibrating on: {', '.join(calib_sources)}  "
          f"({len(calib_pool['A'])} pooled scores per protocol)")
    print(f"  clean A: {clean['A'].mean():.4f} ± {clean['A'].std():.4f}   "
          f"τ_A = {tau['A']:.4f}  ({args.percentile}th pct of pool)")
    print(f"  clean B: {clean['B'].mean():.4f} ± {clean['B'].std():.4f}   "
          f"τ_B = {tau['B']:.4f}")

    report = {"percentile": args.percentile, "calibrated_on": calib_sources,
              "thresholds": tau, "conditions": {}, "attacks": {}}

    if conditions:
        hdr = (f"  {'perturbation':<16} {'A mean':>8} {'A FAR':>7} "
               f"{'B mean':>8} {'B FAR':>7}")
        print(f"\n{'='*60}\n  BENIGN FALSE-ALARM RATES  (flag = score < τ)\n{'='*60}\n{hdr}\n{'-'*60}")
        for name, s in conditions.items():
            far_a = float(np.mean(s["A"] < tau["A"]))
            far_b = float(np.mean(s["B"] < tau["B"]))
            in_sample = name in args.calibrate_on
            report["conditions"][name] = {
                "A_mean": float(s["A"].mean()), "A_far": far_a,
                "B_mean": float(s["B"].mean()), "B_far": far_b,
                "used_in_calibration": in_sample,
            }
            marker = "  (in calibration pool -- not a held-out estimate)" if in_sample else ""
            print(f"  {name:<16} {s['A'].mean():>8.4f} {far_a:>7.2%} "
                  f"{s['B'].mean():>8.4f} {far_b:>7.2%}{marker}")

    if attacks:
        try:
            import metrics
            have_metrics = True
        except ImportError:
            have_metrics = False
            print("\n[warn] metrics.py not importable -- skipping TPR@FPR/EER, "
                  "fixed-threshold miss rates only.")

        hdr = (f"  {'attack':<12} {'A mean':>8} {'A miss':>7} {'B mean':>8} {'B miss':>7}"
               + ("   {:>10} {:>10} {:>7}".format("A TPR@1%FPR", "B TPR@1%FPR", "B EER") if have_metrics else ""))
        print(f"\n{'='*len(hdr)}\n  ATTACK MISS RATES  (flag = score < τ; miss = score >= τ)\n{'='*len(hdr)}\n{hdr}\n{'-'*len(hdr)}")
        for name, s in attacks.items():
            miss_a = float(np.mean(s["A"] >= tau["A"]))
            miss_b = float(np.mean(s["B"] >= tau["B"]))
            entry = {
                "A_mean": float(s["A"].mean()), "A_miss_rate": miss_a,
                "B_mean": float(s["B"].mean()), "B_miss_rate": miss_b,
            }
            line = f"  {name:<12} {s['A'].mean():>8.4f} {miss_a:>7.2%} {s['B'].mean():>8.4f} {miss_b:>7.2%}"
            if have_metrics:
                # labels: 1 = genuine, 0 = impostor (attacked) -- matches metrics.py's
                # documented convention (scores: higher = more genuine). "Genuine" here
                # is the SAME calibration pool tau came from (clean, or clean + whatever
                # --calibrate-on named), so the ROC numbers stay consistent with tau's
                # own definition of "genuine" instead of silently reverting to clean-only.
                scores_a = np.concatenate([calib_pool["A"], s["A"]])
                labels_a = np.concatenate([np.ones_like(calib_pool["A"]), np.zeros_like(s["A"])])
                scores_b = np.concatenate([calib_pool["B"], s["B"]])
                labels_b = np.concatenate([np.ones_like(calib_pool["B"]), np.zeros_like(s["B"])])
                tpr_a_1pct = metrics.tpr_at_fpr(scores_a, labels_a, target_fpr=0.01)
                tpr_b_1pct = metrics.tpr_at_fpr(scores_b, labels_b, target_fpr=0.01)
                eer_b = metrics.eer(scores_b, labels_b)
                entry.update({"A_tpr_at_1pct_fpr": tpr_a_1pct, "B_tpr_at_1pct_fpr": tpr_b_1pct, "B_eer": eer_b})
                line += f"   {tpr_a_1pct:>10.2%} {tpr_b_1pct:>10.2%} {eer_b:>6.2%}"
            print(line)
            report["attacks"][name] = entry

    if args.out_tag:
        tag = args.out_tag
    else:
        pct_tag = f"pct{args.percentile}".replace(".", "_")
        calib_tag = "clean" if not args.calibrate_on else "+".join(args.calibrate_on)
        tag = f"{pct_tag}_calib-{calib_tag}"
    out = ANALYSIS_DIR / f"protocol_b_rethreshold_{tag}.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
