#!/usr/bin/env python
"""Evaluate one or more checkpoints on the same held-out material.

Tasks
-----
loss   exact cross-entropy and perplexity on data/processed/val.bin and test.bin
cloze  fact-completion probes (data/probes/cloze_probes.jsonl): does the greedy
       continuation contain the fact? plus the NLL of the reference completion
qa     held-out questions (data/qa/eval_questions.jsonl), asked in the same
       "Question: ...\\nAnswer:" format to every checkpoint: keyword accuracy,
       token F1 against the reference, NLL of the reference answer, split by
       phrasing ("standard" vs "novel")

Examples:
    # before vs after fine-tuning (same questions for both)
    python scripts/evaluate.py --ckpt checkpoints/pretrain checkpoints/sft

    # every pretraining snapshot, for "how does recall change during training?"
    python scripts/evaluate.py --ckpt "checkpoints/pretrain_snapshots/step_*" --tasks loss cloze qa \\
        --out-dir results/eval_snapshots

Outputs (in --out-dir, default results/eval):
    summary.csv / summary.json      one row per checkpoint
    <label>/cloze_outputs.jsonl     per-item outputs
    <label>/qa_outputs.jsonl
    qa_comparison.csv               side-by-side answers when 2-4 checkpoints are given
"""

import argparse
import csv
import glob
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from slm.common import format_qa_prompt, read_jsonl, resolve, save_json, setup_stdout, write_jsonl  # noqa: E402
from slm.data import evaluate_loss, load_token_file  # noqa: E402
from slm.inference import answer_question, continuation_nll, generate_text, make_generator  # noqa: E402
from slm.metrics import keyword_match, token_f1  # noqa: E402
from slm.tokenizer import BPETokenizer  # noqa: E402
from slm.torch_utils import autocast_context, get_device, load_checkpoint  # noqa: E402


def expand_checkpoints(patterns):
    dirs = []
    for pat in patterns:
        path = str(resolve(pat))
        matches = sorted(glob.glob(path)) if any(ch in pat for ch in "*?[") else [path]
        dirs += [Path(m) for m in matches if (Path(m) / "model.pt").exists()]
    if not dirs:
        sys.exit(f"No checkpoints (folders containing model.pt) matched: {patterns}")
    return dirs


def mean(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    setup_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True, help="checkpoint folders or glob patterns")
    ap.add_argument("--tasks", nargs="+", default=["loss", "cloze", "qa"], choices=["loss", "cloze", "qa"])
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--probes", default="data/probes/cloze_probes.jsonl")
    ap.add_argument("--questions", default="data/qa/eval_questions.jsonl")
    ap.add_argument("--out-dir", default="results/eval")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy (deterministic, recommended)")
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = get_device(args.device)
    out_dir = resolve(args.out_dir)
    data_dir = resolve(args.data_dir)
    probes = read_jsonl(resolve(args.probes)) if "cloze" in args.tasks and resolve(args.probes).exists() else []
    questions = read_jsonl(resolve(args.questions)) if "qa" in args.tasks and resolve(args.questions).exists() else []
    data_tok = BPETokenizer.load(data_dir / "tokenizer.json") if (data_dir / "tokenizer.json").exists() else None

    ckpts = expand_checkpoints(args.ckpt)
    labels = [d.name for d in ckpts]
    if len(set(labels)) < len(labels):
        labels = [f"{d.parent.name}_{d.name}" for d in ckpts]

    summary, qa_by_label = [], {}
    for ckpt, label in zip(ckpts, labels):
        model, tok, meta, _ = load_checkpoint(ckpt, device)
        shown = ckpt.relative_to(ROOT).as_posix() if ckpt.is_relative_to(ROOT) else str(ckpt)
        row = {"label": label, "checkpoint": shown, "stage": meta.get("stage", ""), "step": meta.get("step", "")}
        print(f"\n=== {label} (stage={row['stage']}, step={row['step']}) ===")
        top_k = args.top_k or None

        if "loss" in args.tasks:
            if data_tok is None or not data_tok.same_as(tok):
                print("  loss: skipped (checkpoint tokenizer differs from data/processed/tokenizer.json)")
            else:
                for split in ("val", "test"):
                    path = data_dir / f"{split}.bin"
                    if path.exists():
                        loss = evaluate_loss(model, load_token_file(path), model.cfg.block_size, args.batch_size,
                                             device, lambda: autocast_context(device))
                        row[f"{split}_loss"], row[f"{split}_ppl"] = round(loss, 4), round(math.exp(min(loss, 50)), 2)
                        print(f"  {split}: loss {loss:.4f}  ppl {row[f'{split}_ppl']}")

        if probes:
            outs = []
            for i, p in enumerate(probes):
                accept = p.get("accept") or [p["answer"]]
                n_new = len(tok.encode(" " + p["answer"])) + 8
                cont = generate_text(model, tok, p["prompt"], device, n_new, args.temperature, top_k,
                                     make_generator(device, args.seed + i))
                outs.append({**p, "generated": cont, "correct": keyword_match(cont, [accept]),
                             "answer_nll": continuation_nll(model, tok, p["prompt"], " " + p["answer"], device)})
            write_jsonl(out_dir / label / "cloze_outputs.jsonl", outs)
            row["cloze_acc"] = round(mean([float(o["correct"]) for o in outs]), 4)
            row["cloze_answer_nll"] = round(mean([o["answer_nll"] for o in outs]), 4)
            print(f"  cloze: accuracy {row['cloze_acc']:.3f}  answer NLL {row['cloze_answer_nll']:.3f}  (n={len(outs)})")

        if questions:
            outs = []
            for i, q in enumerate(questions):
                pred = answer_question(model, tok, q["question"], device, args.max_new_tokens, args.temperature,
                                       top_k, make_generator(device, args.seed + i))
                outs.append({**q, "prediction": pred,
                             "correct": keyword_match(pred, q.get("keywords", [])) if q.get("keywords") else None,
                             "f1": token_f1(pred, q["answer"]),
                             "answer_nll": continuation_nll(model, tok, format_qa_prompt(q["question"]),
                                                            " " + q["answer"], device)})
            write_jsonl(out_dir / label / "qa_outputs.jsonl", outs)
            qa_by_label[label] = outs
            row["qa_acc"] = round(mean([float(o["correct"]) for o in outs if o["correct"] is not None]), 4)
            row["qa_f1"] = round(mean([o["f1"] for o in outs]), 4)
            row["qa_answer_nll"] = round(mean([o["answer_nll"] for o in outs]), 4)
            for phr in sorted({o.get("phrasing", "unspecified") for o in outs}):
                sub = [o for o in outs if o.get("phrasing", "unspecified") == phr and o["correct"] is not None]
                row[f"qa_acc_{phr}"] = round(mean([float(o["correct"]) for o in sub]), 4)
            print(f"  qa: keyword accuracy {row['qa_acc']:.3f}  F1 {row['qa_f1']:.3f}  "
                  f"answer NLL {row['qa_answer_nll']:.3f}  (n={len(outs)})")
        summary.append(row)

    out_dir.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in summary for k in r))
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary)
    save_json(out_dir / "summary.json", summary)

    if 2 <= len(qa_by_label) <= 4:
        first = next(iter(qa_by_label.values()))
        with open(out_dir / "qa_comparison.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "fact_id", "phrasing", "question", "reference"]
                       + [h for lb in qa_by_label for h in (f"{lb}_answer", f"{lb}_correct")])
            for j, q in enumerate(first):
                w.writerow([q.get("id"), q.get("fact_id"), q.get("phrasing"), q["question"], q["answer"]]
                           + [v for lb in qa_by_label for v in (qa_by_label[lb][j]["prediction"],
                                                                qa_by_label[lb][j]["correct"])])
    print(f"\nWrote {out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
