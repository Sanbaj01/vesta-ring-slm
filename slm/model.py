"""Decoder-only Transformer (GPT-style) language model, written from scratch.

Shape notation used in the comments:
    B = batch size          T = sequence length (<= block_size)
    C = d_model             H = n_head          D = head_dim = C // H
    V = vocab_size

Data flow:
    token ids (B,T)
      -> token embedding (B,T,C) + position embedding (T,C)
      -> n_layer x DecoderBlock:
             x = x + MultiHeadCausalSelfAttention(LayerNorm(x))
             x = x + FeedForward(LayerNorm(x))
      -> final LayerNorm
      -> LM head: one logit per vocabulary token (B,T,V)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 2048     # V: set from the trained tokenizer
    block_size: int = 256      # context length: maximum number of tokens the model sees
    n_layer: int = 6           # number of decoder blocks
    n_head: int = 6            # attention heads per block
    d_model: int = 384         # embedding / residual-stream width
    d_ff: int = 1536           # hidden width of the feed-forward network (usually 4 * d_model)
    dropout: float = 0.1
    bias: bool = True          # bias terms in Linear layers
    tie_weights: bool = True   # LM head reuses the token-embedding matrix (saves V*C parameters)


class MultiHeadCausalSelfAttention(nn.Module):
    """softmax(Q K^T / sqrt(D) + causal mask) V, for H heads in parallel, then W_O."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.d_model % cfg.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head

        # Learned projection matrices. Each is C x C and serves all H heads at once:
        # head h uses output features h*D : (h+1)*D.
        self.W_q = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.W_k = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.W_v = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.W_o = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)

        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.resid_dropout = nn.Dropout(cfg.dropout)

        # Causal mask: position i may attend to positions 0..i only (lower-triangular).
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)

        # Set store_attention = True to keep the last attention weights (for analysis/plots).
        self.store_attention = False
        self.last_attention: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        H, D = self.n_head, self.head_dim

        # Project, then split the C features into H heads of size D: (B,T,C) -> (B,H,T,D)
        q = self.W_q(x).view(B, T, H, D).transpose(1, 2)
        k = self.W_k(x).view(B, T, H, D).transpose(1, 2)
        v = self.W_v(x).view(B, T, H, D).transpose(1, 2)

        # Scaled dot-product scores between every pair of positions: (B,H,T,T)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(D)
        # Future positions get -inf, so softmax gives them weight 0.
        scores = scores.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        weights = F.softmax(scores, dim=-1)
        if self.store_attention:
            self.last_attention = weights.detach()
        weights = self.attn_dropout(weights)

        out = weights @ v                                   # (B,H,T,D)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # concatenate heads -> (B,T,C)
        return self.resid_dropout(self.W_o(out))


class FeedForward(nn.Module):
    """Position-wise MLP: C -> d_ff -> C with GELU, applied to every token independently."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class DecoderBlock(nn.Module):
    """Pre-norm decoder block with residual connections around attention and the FFN."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadCausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))   # residual connection 1
        x = x + self.ffn(self.ln2(x))    # residual connection 2
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)   # V x C: one row per token id
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)   # learned absolute positions
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([DecoderBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)  # C -> V logits

        self.apply(self._init_weights)
        if cfg.tie_weights:
            # nn.Linear(C, V).weight has shape (V, C), the same as the embedding matrix.
            self.lm_head.weight = self.tok_emb.weight
        # GPT-2 style: shrink the output projections that write into the residual stream.
        for name, p in self.named_parameters():
            if name.endswith("attn.W_o.weight") or name.endswith("ffn.fc2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """idx: (B,T) token ids. targets: (B,T) next-token ids, -100 = ignore.

        Returns (logits of shape (B,T,V), mean cross-entropy loss or None).
        """
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]   # (B,T,C)
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                                # (B,T,V)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_id: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Autoregressive generation. temperature <= 0 means greedy decoding."""
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]          # crop to the context window
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :].float()                 # logits for the next token
            if temperature <= 0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    k = min(int(top_k), logits.size(-1))
                    kth = torch.topk(logits, k).values[:, [-1]]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1, generator=generator)
            idx = torch.cat([idx, next_id], dim=1)
            if eos_id is not None and bool((next_id == eos_id).all()):
                break
        self.train(was_training)
        return idx

    # ------------------------------------------------------------------ reporting
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())  # shared (tied) weights counted once

    def parameter_breakdown(self) -> dict[str, int]:
        c = self.cfg
        attn = sum(p.numel() for b in self.blocks for p in b.attn.parameters())
        ffn = sum(p.numel() for b in self.blocks for p in b.ffn.parameters())
        norms = sum(p.numel() for b in self.blocks for m in (b.ln1, b.ln2) for p in m.parameters())
        norms += sum(p.numel() for p in self.ln_f.parameters())
        head_label = "lm_head d_model->V (tied: shares token embedding)" if c.tie_weights else "lm_head d_model->V"
        return {
            f"token_embedding V x d_model = {c.vocab_size} x {c.d_model}": self.tok_emb.weight.numel(),
            f"position_embedding block_size x d_model = {c.block_size} x {c.d_model}": self.pos_emb.weight.numel(),
            f"attention W_q,W_k,W_v,W_o (x{c.n_layer} blocks)": attn,
            f"feed_forward (x{c.n_layer} blocks)": ffn,
            "layer_norms": norms,
            head_label: 0 if c.tie_weights else self.lm_head.weight.numel(),
            "total (unique parameters)": self.num_parameters(),
        }
