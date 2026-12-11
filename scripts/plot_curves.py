#!/usr/bin/env python
"""Plot columns of a CSV log (loss curves, accuracy vs. checkpoint step, ...).

Examples:
    python scripts/plot_curves.py --csv results/pretrain/log.csv --x step \\
        --y train_eval_loss val_loss --out results/pretrain/loss_curve.png --title "Pretraining loss"

    python scripts/plot_curves.py --csv results/sft/log.csv --x epoch \\
        --y train_loss sft_val_loss corpus_val_loss --out results/sft/loss_curve.png --title "Fine-tuning loss"

    python scripts/plot_curves.py --csv results/eval_snapshots/summary.csv --x step \\
        --y cloze_acc qa_acc --out results/eval_snapshots/recall_vs_step.png --title "Fact recall during pretraining"
"""

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from slm.common import resolve  # noqa: E402


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True, help="one or more CSV files (overlaid)")
    ap.add_argument("--labels", nargs="*", help="legend name per CSV (default: parent folder name)")
    ap.add_argument("--x", default="step")
    ap.add_argument("--y", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--ylabel", default="")
    ap.add_argument("--logy", action="store_true")
    args = ap.parse_args()
    labels = args.labels or [resolve(c).parent.name for c in args.csv]

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    for path, run_label in zip(args.csv, labels):
        with open(resolve(path), encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        rows.sort(key=lambda r: to_float(r.get(args.x)) or 0.0)
        for col in args.y:
            pts = [(to_float(r.get(args.x)), to_float(r.get(col))) for r in rows]
            pts = [(x, y) for x, y in pts if x is not None and y is not None]
            if not pts:
                print(f"warning: no numeric values for column {col!r} in {path}")
                continue
            name = f"{run_label}: {col}" if len(args.csv) > 1 else col
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", markersize=3, linewidth=1.6, label=name)
    ax.set_xlabel(args.x)
    ax.set_ylabel(args.ylabel or ", ".join(args.y))
    if args.logy:
        ax.set_yscale("log")
    if args.title:
        ax.set_title(args.title)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
