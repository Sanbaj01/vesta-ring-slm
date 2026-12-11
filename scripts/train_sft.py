#!/usr/bin/env python
"""Stage 2 - supervised fine-tuning (SFT) for question answering.

Continues training the pretrained checkpoint on "Question: ...\\nAnswer: ..." examples.
Only answer tokens contribute to the loss.

Usage:
    python scripts/train_sft.py --config configs/sft.json
    python scripts/train_sft.py --config configs/sft.json --set epochs=5 --set lr=5e-5

Writes:
    <out_dir>/              best checkpoint by SFT validation loss (the "fine-tuned" deliverable)
    <log_dir>/log.csv       per-epoch train loss, SFT val loss, corpus val loss (forgetting check)
    <log_dir>/samples.md    answers to fixed questions after every epoch
"""

import argparse
import csv
import math
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from slm.common import Logger, apply_overrides, load_json, read_jsonl, resolve, save_json, setup_stdout  # noqa: E402
from slm.data import build_sft_examples, evaluate_loss, evaluate_sft_loss, load_token_file, sft_batches  # noqa: E402
from slm.inference import answer_question  # noqa: E402
from slm.tokenizer import BPETokenizer  # noqa: E402
from slm.torch_utils import (autocast_context, build_optimizer, get_device, load_checkpoint, lr_at,  # noqa: E402
                             save_checkpoint, set_lr, set_seed)

LOG_FIELDS = ["epoch", "step", "lr", "train_loss", "sft_val_loss", "corpus_val_loss", "elapsed_sec"]


def main():
    setup_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/sft.json")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    args = ap.parse_args()

    cfg = apply_overrides(load_json(resolve(args.config)), args.set)
    out_dir, log_dir = resolve(cfg["out_dir"]), resolve(cfg["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(log_dir / "train.log")
    save_json(log_dir / "config_used.json", cfg)

    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    amp = lambda: autocast_context(device)  # noqa: E731

    model, tokenizer, init_meta, device = load_checkpoint(resolve(cfg["init_from"]), device)
    if "dropout" in cfg:
        model.cfg.dropout = cfg["dropout"]
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.p = cfg["dropout"]
    model.train()
    block_size = model.cfg.block_size

    train_ex = build_sft_examples(read_jsonl(resolve(cfg["train_file"])), tokenizer, block_size)
    val_ex = build_sft_examples(read_jsonl(resolve(cfg["val_file"])), tokenizer, block_size)

    # Corpus validation loss tracks how much general domain text modelling is lost ("forgetting").
    corpus_val = None
    data_dir = resolve(cfg.get("data_dir", "data/processed"))
    if (data_dir / "val.bin").exists() and (data_dir / "tokenizer.json").exists():
        if BPETokenizer.load(data_dir / "tokenizer.json").same_as(tokenizer):
            corpus_val = load_token_file(data_dir / "val.bin")

    steps_per_epoch = math.ceil(len(train_ex) / cfg["batch_size"])
    total_steps = steps_per_epoch * cfg["epochs"]
    optimizer = build_optimizer(model, cfg["lr"], cfg["weight_decay"], cfg.get("betas", [0.9, 0.95]))
    gen = torch.Generator().manual_seed(cfg["seed"])

    log(f"=== SFT run started {datetime.now().isoformat(timespec='seconds')} ===")
    log(f"init from: {cfg['init_from']} (pretrain step {init_meta.get('step')}, val loss {init_meta.get('val_loss')})")
    log(f"device: {device} | train examples: {len(train_ex)} | val examples: {len(val_ex)} "
        f"| {steps_per_epoch} steps/epoch x {cfg['epochs']} epochs")

    csv_path = log_dir / "log.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=LOG_FIELDS).writeheader()
    samples_md = log_dir / "samples.md"
    samples_md.write_text("# Answers to fixed questions during fine-tuning\n", encoding="utf-8")

    t0 = time.time()
    step = 0
    best_val = float("inf")

    def evaluate(epoch, train_loss):
        nonlocal best_val
        sft_val = evaluate_sft_loss(model, val_ex, cfg["batch_size"], tokenizer.pad_id, device, amp)
        corpus_loss = (evaluate_loss(model, corpus_val, block_size, cfg["batch_size"], device, amp)
                       if corpus_val is not None else None)
        row = {"epoch": epoch, "step": step, "lr": f"{optimizer.param_groups[0]['lr']:.3e}",
               "train_loss": f"{train_loss:.4f}" if train_loss is not None else "",
               "sft_val_loss": f"{sft_val:.4f}",
               "corpus_val_loss": f"{corpus_loss:.4f}" if corpus_loss is not None else "",
               "elapsed_sec": f"{time.time() - t0:.1f}"}
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=LOG_FIELDS).writerow(row)
        log(f"epoch {epoch:>3} | train {row['train_loss'] or '-':>7} | sft val {sft_val:.4f} "
            f"| corpus val {row['corpus_val_loss'] or '-'} | {row['elapsed_sec']}s")
        with open(samples_md, "a", encoding="utf-8") as f:
            f.write(f"\n## epoch {epoch} (sft val loss {sft_val:.4f})\n\n")
            for q in cfg.get("sample_questions", []):
                a = answer_question(model, tokenizer, q, device)
                f.write(f"- **Q:** {q}\n  **A:** {a}\n")
        if epoch > 0 and sft_val < best_val:   # epoch 0 = untouched pretrained model (baseline only)
            best_val = sft_val
            save_checkpoint(out_dir, model, tokenizer, {
                "stage": "sft", "epoch": epoch, "step": step, "sft_val_loss": sft_val,
                "corpus_val_loss": corpus_loss, "init_from": cfg["init_from"], "init_meta_step": init_meta.get("step"),
                "created": datetime.now().isoformat(timespec="seconds"), "train_config": cfg})

    evaluate(0, None)
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        losses = []
        for X, Y in sft_batches(train_ex, cfg["batch_size"], tokenizer.pad_id, shuffle=True, generator=gen):
            set_lr(optimizer, lr_at(step, cfg["lr"], cfg["min_lr"], cfg["warmup_steps"], total_steps))
            X, Y = X.to(device), Y.to(device)
            with amp():
                _, loss = model(X, Y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            losses.append(loss.item())
            step += 1
        evaluate(epoch, sum(losses) / max(1, len(losses)))

    log(f"Done in {time.time() - t0:.1f}s. Best SFT val loss {best_val:.4f} -> {out_dir}")
    if device.type == "cuda":
        log(f"Peak GPU memory allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
