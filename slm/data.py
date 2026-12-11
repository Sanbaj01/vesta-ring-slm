"""Datasets for pretraining (continuous token stream) and supervised fine-tuning (QA pairs)."""

from __future__ import annotations

import contextlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .common import format_qa_prompt
from .tokenizer import BPETokenizer

IGNORE_INDEX = -100


# ---------------------------------------------------------------------- pretraining

def load_token_file(path) -> torch.Tensor:
    """Load a .bin file of uint16 token ids written by scripts/prepare_data.py."""
    arr = np.fromfile(Path(path), dtype=np.uint16)
    return torch.from_numpy(arr.astype(np.int64))


class PretrainBatcher:
    """Samples random windows from the token stream: x = tokens[i:i+T], y = tokens[i+1:i+T+1]."""

    def __init__(self, data: torch.Tensor, block_size: int, batch_size: int, seed: int = 0):
        if len(data) < 2:
            raise ValueError("training data is too small")
        self.data = data
        self.T = min(block_size, len(data) - 1)
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)

    def get_batch(self, device):
        ix = torch.randint(len(self.data) - self.T, (self.batch_size,), generator=self.generator)
        x = torch.stack([self.data[i:i + self.T] for i in ix.tolist()])
        y = torch.stack([self.data[i + 1:i + 1 + self.T] for i in ix.tolist()])
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def evaluate_loss(model, data: torch.Tensor, block_size: int, batch_size: int, device, autocast_ctx=None) -> float:
    """Exact mean next-token cross-entropy over the whole token stream.

    The stream is cut into consecutive, non-overlapping windows so every token is
    predicted exactly once. Deterministic, so curves are comparable between steps.
    """
    was_training = model.training
    model.eval()
    n, T = len(data), block_size
    total_loss, total_tokens = 0.0, 0

    def run(xs, ys):
        nonlocal total_loss, total_tokens
        x = torch.stack(xs).to(device)
        y = torch.stack(ys).to(device)
        ctx = autocast_ctx() if autocast_ctx else contextlib.nullcontext()
        with ctx:
            logits, _ = model(x)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="sum")
        total_loss += loss.item()
        total_tokens += y.numel()

    full = [s for s in range(0, n - 1, T) if s + T + 1 <= n]
    for i in range(0, len(full), batch_size):
        starts = full[i:i + batch_size]
        run([data[s:s + T] for s in starts], [data[s + 1:s + T + 1] for s in starts])
    last = full[-1] + T if full else 0          # tokens not covered by a full window
    if last < n - 1:
        run([data[last:n - 1]], [data[last + 1:n]])

    model.train(was_training)
    return total_loss / max(1, total_tokens)


# ---------------------------------------------------------------------- fine-tuning

def build_sft_examples(records: list[dict], tokenizer: BPETokenizer, block_size: int):
    """Turn {"question", "answer"} records into (input_ids, target_ids) pairs.

    Text:    "Question: <q>\\nAnswer: <a><|endoftext|>"
    Targets: only the answer tokens (and the end token) are trained on; prompt
             positions get -100 so the loss ignores them.
    """
    examples = []
    for r in records:
        prompt_ids = tokenizer.encode(format_qa_prompt(r["question"]), allow_special=False)
        answer_ids = tokenizer.encode(" " + str(r["answer"]).strip(), allow_special=False) + [tokenizer.eot_id]
        ids = prompt_ids + answer_ids
        is_answer = [False] * len(prompt_ids) + [True] * len(answer_ids)
        if len(ids) > block_size + 1:          # keep the answer, drop the start of the prompt
            ids, is_answer = ids[-(block_size + 1):], is_answer[-(block_size + 1):]
        x = ids[:-1]
        y = [tok if keep else IGNORE_INDEX for tok, keep in zip(ids[1:], is_answer[1:])]
        examples.append((x, y))
    return examples


def sft_batches(examples, batch_size: int, pad_id: int, shuffle: bool, generator: torch.Generator | None = None):
    """Yield right-padded (X, Y) tensors. Padding is ignored by the loss (Y = -100)."""
    order = torch.randperm(len(examples), generator=generator).tolist() if shuffle else list(range(len(examples)))
    for i in range(0, len(order), batch_size):
        batch = [examples[j] for j in order[i:i + batch_size]]
        L = max(len(x) for x, _ in batch)
        X = torch.full((len(batch), L), pad_id, dtype=torch.long)
        Y = torch.full((len(batch), L), IGNORE_INDEX, dtype=torch.long)
        for k, (x, y) in enumerate(batch):
            X[k, :len(x)] = torch.tensor(x, dtype=torch.long)
            Y[k, :len(y)] = torch.tensor(y, dtype=torch.long)
        yield X, Y


@torch.no_grad()
def evaluate_sft_loss(model, examples, batch_size: int, pad_id: int, device, autocast_ctx=None) -> float:
    """Mean cross-entropy over answer tokens only."""
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for X, Y in sft_batches(examples, batch_size, pad_id, shuffle=False):
        X, Y = X.to(device), Y.to(device)
        ctx = autocast_ctx() if autocast_ctx else contextlib.nullcontext()
        with ctx:
            logits, _ = model(X)
        loss = F.cross_entropy(
            logits.float().view(-1, logits.size(-1)), Y.view(-1), ignore_index=IGNORE_INDEX, reduction="sum"
        )
        total += loss.item()
        count += int((Y != IGNORE_INDEX).sum().item())
    model.train(was_training)
    return total / max(1, count)
