"""
experiments/exp4_collect_ablation.py
=====================================
Experiment 4 aggregator — collect the metric JSONs that pipeline.py compare
wrote for each ablation run (archived under ./ablation_runs/<run>/scores/ by
server/run_experiments.sh, because pipeline.py embed wipes results/ between
runs) into one summary table.

Run:
    python experiments/exp4_collect_ablation.py            # reads ./ablation_runs
    python experiments/exp4_collect_ablation.py --runs-dir other_dir
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    ap.add_argument("--runs-dir", type=Path, default=Path("./ablation_runs"))
    args = ap.parse_args()

    rows: list[dict] = []
    for score_json in sorted(args.runs_dir.glob("*/scores/*.json")):
        run = score_json.parent.parent.name          # e.g. pca, dmsp, fullscope_coco
        with open(score_json) as f:
            metrics = json.load(f)
        row = {"run": run, "label": score_json.stem}
        row.update({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        rows.append(row)

    if not rows:
        sys.exit(f"[exp4] No score JSONs under {args.runs_dir}/*/scores/ — "
                 f"did the pipeline runs complete?")

    # dynamic columns: union of numeric metric keys, stable order
    cols = ["run", "label"] + sorted({k for r in rows for k in r} - {"run", "label"})
    widths = {c: max(len(c), *(len(_fmt(r.get(c))) for r in rows)) for c in cols}

    lines = [" | ".join(c.ljust(widths[c]) for c in cols),
             "-|-".join("-" * widths[c] for c in cols)]
    for r in rows:
        lines.append(" | ".join(_fmt(r.get(c)).ljust(widths[c]) for c in cols))
    table = "\n".join(lines)
    print(table)

    (args.runs_dir / "summary.json").write_text(json.dumps(rows, indent=2))
    (args.runs_dir / "summary.md").write_text(table + "\n")
    print(f"\n[exp4] Written {args.runs_dir}/summary.{{json,md}}")


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


if __name__ == "__main__":
    main()
