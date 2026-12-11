#!/usr/bin/env python
"""Stage 1 - pretraining: train the Transformer from random weights on next-token prediction.

Usage:
    python scripts/train_pretrain.py --config configs/pretrain.json
    python scripts/train_pretrain.py --config configs/pretrain.json --set max_steps=2000 --set model.n_layer=4

Writes:
    <out_dir>/                     best checkpoint by validation loss (the "pretrained" deliverable)
    <snapshot_dir>/step_XXXXXX/    periodic snapshots (incl. step 0) for the research question
    <log_dir>/log.csv              step, learning rate, train/val loss, perplexity
    <log_dir>/train.log            console output
    <log_dir>/samples.jsonl|.md    text generated from fixed prompts at every evaluation
    <log_dir>/config_used.json     exact configuration of this run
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

from slm.common import Logger, append_jsonl, apply_overrides, load_json, resolve, save_json, setup_stdout  # noqa: E402
from slm.data import PretrainBatcher, evaluate_loss, load_token_file  # noqa: E402
from slm.inference import generate_text, make_generator  # noqa: E402
from slm.model import GPT, GPTConfig  # noqa: E402
from slm.tokenizer import BPETokenizer  # noqa: E402
from slm.torch_utils import (autocast_context, build_optimizer, get_device, lr_at, save_checkpoint,  # noqa: E402
                             set_lr, set_seed)

LOG_FIELDS = ["step", "tokens_seen", "lr", "train_loss_running", "train_eval_loss", "val_loss", "val_ppl", "elapsed_sec"]


def main():
    setup_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/pretrain.json")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    args = ap.parse_args()

    cfg = apply_overrides(load_json(resolve(args.config)), args.set)
    data_dir, out_dir = resolve(cfg["data_dir"]), resolve(cfg["out_dir"])
    snapshot_dir, log_dir = resolve(cfg["snapshot_dir"]), resolve(cfg["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(log_dir / "train.log")
    save_json(log_dir / "config_used.json", cfg)

    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    amp = lambda: autocast_context(device)  # noqa: E731

    tokenizer = BPETokenizer.load(data_dir / "tokenizer.json")
    train_data = load_token_file(data_dir / "train.bin")
    val_data = load_token_file(data_dir / "val.bin")
    # Fixed slice of training data, scored exactly like validation (dropout off) to spot overfitting.
    train_eval_data = train_data[: max(len(val_data), 8 * cfg["model"]["block_size"])]

    model_cfg = GPTConfig(vocab_size=tokenizer.vocab_size, **cfg["model"])
    model = GPT(model_cfg).to(device)
    batcher = PretrainBatcher(train_data, model_cfg.block_size, cfg["batch_size"], seed=cfg["seed"])
    optimizer = build_optimizer(model, cfg["lr"], cfg["weight_decay"], cfg.get("betas", [0.9, 0.95]))

    log(f"=== Pretraining run started {datetime.now().isoformat(timespec='seconds')} ===")
    log(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    log(f"train tokens: {len(train_data):,} | val tokens: {len(val_data):,} | vocab size: {tokenizer.vocab_size}")
    log(f"model config: {model_cfg}")
    log("parameters:")
    for name, n in model.parameter_breakdown().items():
        log(f"  {name:<62} {n:>12,}")
    tokens_per_step = cfg["batch_size"] * batcher.T
    log(f"tokens per step: {tokens_per_step:,} | total steps: {cfg['max_steps']} "
        f"| ~{cfg['max_steps'] * tokens_per_step / max(1, len(train_data)):.1f} passes over the training data")

    csv_path = log_dir / "log.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=LOG_FIELDS).writeheader()
    samples_md = log_dir / "samples.md"
    samples_md.write_text("# Generated samples during pretraining\n", encoding="utf-8")
    (log_dir / "samples.jsonl").unlink(missing_ok=True)

    best_val, best_step = float("inf"), -1
    running_sum, running_n = 0.0, 0
    t0 = time.time()
    max_steps = cfg["max_steps"]

    for step in range(max_steps + 1):
        # ---------------------------------------------------------------- evaluation
        if step % cfg["eval_interval"] == 0 or step == max_steps:
            val_loss = evaluate_loss(model, val_data, model_cfg.block_size, cfg["batch_size"], device, amp)
            train_eval_loss = evaluate_loss(model, train_eval_data, model_cfg.block_size, cfg["batch_size"], device, amp)
            row = {
                "step": step,
                "tokens_seen": step * tokens_per_step,
                "lr": f"{lr_at(step, cfg['lr'], cfg['min_lr'], cfg['warmup_steps'], max_steps):.3e}",
                "train_loss_running": f"{running_sum / running_n:.4f}" if running_n else "",
                "train_eval_loss": f"{train_eval_loss:.4f}",
                "val_loss": f"{val_loss:.4f}",
                "val_ppl": f"{math.exp(min(val_loss, 50)):.2f}",
                "elapsed_sec": f"{time.time() - t0:.1f}",
            }
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=LOG_FIELDS).writerow(row)
            log(f"step {step:>6} | train(running) {row['train_loss_running'] or '-':>7} | train(eval) "
                f"{train_eval_loss:.4f} | val {val_loss:.4f} (ppl {row['val_ppl']}) | {row['elapsed_sec']}s")
            running_sum, running_n = 0.0, 0

            meta = {"stage": "pretrain", "step": step, "val_loss": val_loss, "train_eval_loss": train_eval_loss,
                    "tokens_seen": step * tokens_per_step, "created": datetime.now().isoformat(timespec="seconds"),
                    "train_config": cfg}
            if val_loss < best_val:
                best_val, best_step = val_loss, step
                save_checkpoint(out_dir, model, tokenizer, {**meta, "best": True})

            # Samples from fixed prompts, fixed seed -> comparable across checkpoints.
            with open(samples_md, "a", encoding="utf-8") as f:
                f.write(f"\n## step {step} (val loss {val_loss:.4f})\n")
                for i, prompt in enumerate(cfg.get("sample_prompts", [])):
                    text = generate_text(model, tokenizer, prompt, device, cfg["sample_max_new_tokens"],
                                         cfg["sample_temperature"], cfg.get("sample_top_k"),
                                         make_generator(device, cfg["seed"] + i))
                    append_jsonl(log_dir / "samples.jsonl", {"step": step, "prompt": prompt, "text": text,
                                                             "temperature": cfg["sample_temperature"]})
                    f.write(f"\n**Prompt:** `{prompt!r}`\n\n```\n{prompt}{text}\n```\n")

        if cfg.get("snapshot_interval") and (step % cfg["snapshot_interval"] == 0 or step == max_steps):
            save_checkpoint(snapshot_dir / f"step_{step:06d}", model, tokenizer,
                            {"stage": "pretrain_snapshot", "step": step,
                             "created": datetime.now().isoformat(timespec="seconds")})

        if step == max_steps:
            break

        # ---------------------------------------------------------------- one optimisation step
        set_lr(optimizer, lr_at(step, cfg["lr"], cfg["min_lr"], cfg["warmup_steps"], max_steps))
        x, y = batcher.get_batch(device)
        with amp():
            _, loss = model(x, y)               # cross-entropy on next-token prediction
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                         # backpropagation
        if cfg.get("grad_clip"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        optimizer.step()                        # AdamW update of every trainable parameter
        running_sum += loss.item()
        running_n += 1

    log(f"Done in {time.time() - t0:.1f}s. Best val loss {best_val:.4f} at step {best_step} -> {out_dir}")
    if device.type == "cuda":
        log(f"Peak GPU memory allocated: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
