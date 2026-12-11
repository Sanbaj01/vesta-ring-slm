"""PyTorch helpers: device, seeding, mixed precision, checkpoints, optimizer, LR schedule.

A checkpoint is a self-contained folder, so it can be loaded without retraining:
    model.pt        model weights (state_dict)
    config.json     GPTConfig used to build the model
    tokenizer.json  the tokenizer (merges + special tokens)
    meta.json       stage, step, losses, training config
"""

from __future__ import annotations

import contextlib
import math
import random
from dataclasses import asdict
from pathlib import Path

import torch

from .common import load_json, save_json
from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer


def get_device(preference: str = "auto") -> torch.device:
    if preference and preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast_context(device: torch.device):
    """bfloat16 mixed precision on GPUs that support it (RTX 30xx/40xx do); full fp32 otherwise."""
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def save_checkpoint(out_dir, model: GPT, tokenizer: BPETokenizer, meta: dict) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    save_json(out_dir / "config.json", asdict(model.cfg))
    tokenizer.save(out_dir / "tokenizer.json")
    save_json(out_dir / "meta.json", meta)


def load_checkpoint(ckpt_dir, device="auto"):
    """Returns (model in eval mode, tokenizer, meta dict, device)."""
    ckpt_dir = Path(ckpt_dir)
    if not (ckpt_dir / "model.pt").exists():
        raise FileNotFoundError(f"no model.pt in {ckpt_dir}")
    device = device if isinstance(device, torch.device) else get_device(device)
    cfg = GPTConfig(**load_json(ckpt_dir / "config.json"))
    model = GPT(cfg)
    state = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    tokenizer = BPETokenizer.load(ckpt_dir / "tokenizer.json")
    meta_path = ckpt_dir / "meta.json"
    meta = load_json(meta_path) if meta_path.exists() else {}
    return model, tokenizer, meta, device


def build_optimizer(model: torch.nn.Module, lr: float, weight_decay: float, betas=(0.9, 0.95)):
    """AdamW. Weight decay on matrices (>= 2-D) only, not on biases or LayerNorm parameters."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=tuple(betas))


def lr_at(step: int, base_lr: float, min_lr: float, warmup_steps: int, total_steps: int) -> float:
    """Linear warm-up followed by cosine decay from base_lr to min_lr."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
    return min_lr + coeff * (base_lr - min_lr)


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr
