"""Generation and scoring helpers shared by generate.py, evaluate.py and the training scripts."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .common import format_qa_prompt


def make_generator(device, seed: int | None):
    if seed is None:
        return None
    return torch.Generator(device=device).manual_seed(int(seed))


def generate_text(model, tokenizer, prompt: str, device, max_new_tokens: int = 80, temperature: float = 0.8,
                  top_k: int | None = 50, generator=None) -> str:
    """Return only the newly generated text (stops at <|endoftext|>)."""
    ids = tokenizer.encode(prompt, allow_special=True) or [tokenizer.eot_id]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k,
                         eos_id=tokenizer.eot_id, generator=generator)
    new_ids = out[0, len(ids):].tolist()
    if tokenizer.eot_id in new_ids:
        new_ids = new_ids[:new_ids.index(tokenizer.eot_id)]
    return tokenizer.decode(new_ids, skip_special=True)


def answer_question(model, tokenizer, question: str, device, max_new_tokens: int = 48,
                    temperature: float = 0.0, top_k: int | None = None, generator=None) -> str:
    """Ask a question in the fixed QA format; the answer is cut at the first newline."""
    text = generate_text(model, tokenizer, format_qa_prompt(question), device,
                         max_new_tokens, temperature, top_k, generator)
    return text.split("\n", 1)[0].strip()


@torch.no_grad()
def continuation_nll(model, tokenizer, prompt: str, continuation: str, device) -> float:
    """Mean negative log-likelihood (nats/token) of `continuation` given `prompt`.

    Lower = the model finds the reference answer more likely. Works for any
    checkpoint, even one that cannot yet generate the answer itself.
    """
    p_ids = tokenizer.encode(prompt, allow_special=False)
    c_ids = tokenizer.encode(continuation, allow_special=False)
    if not c_ids:
        return float("nan")
    ids = (p_ids + c_ids)[-(model.cfg.block_size + 1):]
    n_c = min(len(c_ids), len(ids) - 1)
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor(ids[1:], dtype=torch.long, device=device)
    was_training = model.training
    model.eval()
    logits, _ = model(x)
    model.train(was_training)
    logp = F.log_softmax(logits[0].float(), dim=-1)
    target_logp = logp[-n_c:].gather(1, y[-n_c:, None])
    return float(-target_logp.mean().item())
