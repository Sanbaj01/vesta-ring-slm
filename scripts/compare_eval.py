#!/usr/bin/env python
"""Compare two evaluate.py output folders item by item (reproducibility check).

Re-run the evaluation into a new folder, then compare it with the submitted results:

    python scripts/evaluate.py --ckpt checkpoints/pretrain checkpoints/sft --out-dir results/repro_check
    python scripts/compare_eval.py results/eval results/repro_check

For every checkpoint it reports differences in summary.csv, and for the cloze and QA sets how
many generated answers differ in text or in score. Greedy decoding should give identical answers on
any machine; losses may differ in the 4th decimal between GPU (bfloat16) and CPU (float32).
Exit code 0 = every generated answer and score matches.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from slm.common import resolve, setup_stdout  # noqa: E402


def read_summary(d):
    with open(d / "summary.csv", encoding="utf-8") as f:
        return {r["label"]: r for r in csv.DictReader(f)}


def read_outputs(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    setup_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference", help="folder written by evaluate.py, e.g. results/eval")
    ap.add_argument("new", help="folder from the re-run")
    ap.add_argument("--loss-tol", type=float, default=1e-3, help="allowed absolute difference in losses")
    args = ap.parse_args()
    ref, new = resolve(args.reference), resolve(args.new)
    s_ref, s_new = read_summary(ref), read_summary(new)

    answers_match = True
    for label, a in s_ref.items():
        b = s_new.get(label)
        if b is None:
            print(f"[{label}] missing from {new}")
            answers_match = False
            continue
        diffs = []
        for k, va in a.items():
            if k == "checkpoint":
                continue
            vb = b.get(k, "")
            try:
                fa, fb = float(va), float(vb)
            except ValueError:
                if va != vb:
                    diffs.append(f"{k}: {va!r} -> {vb!r}")
                continue
            if fa != fb:
                within = "loss" in k or "ppl" in k or "nll" in k
                tol = args.loss_tol * (10 if "ppl" in k else 1)
                ok = within and abs(fb - fa) <= tol
                diffs.append(f"{k}: {va} -> {vb} ({fb - fa:+.4f}){'  within tolerance' if ok else ''}")
                answers_match &= ok
        print(f"[{label}] summary: {'identical' if not diffs else f'{len(diffs)} difference(s)'}")
        for d in diffs:
            print("    ", d)
        for task, field in (("cloze", "generated"), ("qa", "prediction")):
            pa, pb = ref / label / f"{task}_outputs.jsonl", new / label / f"{task}_outputs.jsonl"
            if not pa.exists() or not pb.exists():
                continue
            ra, rb = read_outputs(pa), read_outputs(pb)
            text_diff = [(x, y) for x, y in zip(ra, rb) if x[field] != y[field]]
            score_diff = [(x, y) for x, y in zip(ra, rb) if x["correct"] != y["correct"]]
            nll = max((abs(x["answer_nll"] - y["answer_nll"]) for x, y in zip(ra, rb)), default=0.0)
            answers_match &= not text_diff and not score_diff and len(ra) == len(rb)
            print(f"    {task}: {len(ra)} items, {len(text_diff)} with different text, "
                  f"{len(score_diff)} with a different score, max answer-NLL difference {nll:.1e}")
            for x, y in text_diff[:5]:
                print(f"      {x['id']}: reference [{int(bool(x['correct']))}] {x[field][:70]!r}")
                print(f"      {' ' * len(x['id'])}  new       [{int(bool(y['correct']))}] {y[field][:70]!r}")

    print("\nRESULT:", "every generated answer and score matches" if answers_match else "DIFFERENCES FOUND")
    sys.exit(0 if answers_match else 1)


if __name__ == "__main__":
    main()
