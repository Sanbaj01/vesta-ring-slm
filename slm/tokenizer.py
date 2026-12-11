"""Byte-level BPE tokenizer, implemented from scratch (no external libraries).

How it works
------------
1. Pre-tokenisation: text is first split into "words" with a regular expression
   (e.g. "Transit", " Permits", " are", " valid", " for", " 72", " hours", "."). Merges never
   cross these boundaries, so a token never spans two words.
2. Base vocabulary: the 256 possible byte values (ids 0-255). Every string can be
   encoded, even characters never seen in training, so no <unk> token is needed.
3. Training: count every adjacent pair of tokens in the training corpus, merge
   the most frequent pair into a new token, and repeat until the vocabulary
   reaches the requested size. Merge number i creates token id 256 + i.
4. Encoding: apply the learned merges to each word, lowest merge number first.
5. Decoding: map each id back to its bytes, join them and decode as UTF-8.

Special tokens (e.g. "<|endoftext|>") take the last ids and are never split.

Vocabulary size V fixes two shapes in the model:
  * token-embedding matrix  : V x d_model   (one learned row per token id)
  * LM head (output layer)  : d_model -> V  (one logit per token id)
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# GPT-2-style pre-tokeniser restricted to Python's built-in `re` module.
PRETOKENIZE_PATTERN = r"""'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?\d+| ?[^\sA-Za-z\d]+|\s+(?!\S)|\s+"""

DEFAULT_SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>"]


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of `pair` in `ids` with `new_id`."""
    a, b = pair
    out = []
    i, n = 0, len(ids)
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges, special_tokens=None, pattern: str = PRETOKENIZE_PATTERN):
        special_tokens = list(DEFAULT_SPECIAL_TOKENS if special_tokens is None else special_tokens)
        self.merges: list[tuple[int, int]] = [tuple(m) for m in merges]
        self.pattern = pattern
        self._pat = re.compile(pattern)
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}

        # id -> bytes for the 256 byte tokens and every merged token
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.vocab[256 + i] = self.vocab[a] + self.vocab[b]

        first_special = 256 + len(self.merges)
        self.special_tokens = {tok: first_special + i for i, tok in enumerate(special_tokens)}
        self.inverse_special = {i: tok for tok, i in self.special_tokens.items()}
        self._special_pat = (
            re.compile("(" + "|".join(re.escape(t) for t in special_tokens) + ")") if special_tokens else None
        )
        self._cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ properties
    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_tokens)

    @property
    def eot_id(self) -> int:
        return self.special_tokens["<|endoftext|>"]

    @property
    def pad_id(self) -> int:
        return self.special_tokens["<|pad|>"]

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, text: str, vocab_size: int, special_tokens=None, min_frequency: int = 2, verbose: bool = False):
        """Learn merges from `text` until the vocabulary has `vocab_size` entries.

        Stops early if no pair occurs at least `min_frequency` times, so a small
        corpus may produce a smaller vocabulary than requested.
        """
        special_tokens = list(DEFAULT_SPECIAL_TOKENS if special_tokens is None else special_tokens)
        num_merges = vocab_size - 256 - len(special_tokens)
        if num_merges < 0:
            raise ValueError(f"vocab_size must be at least {256 + len(special_tokens)}")

        if special_tokens:  # special tokens must never take part in merges
            text = re.sub("|".join(re.escape(t) for t in special_tokens), " ", text)

        pat = re.compile(PRETOKENIZE_PATTERN)
        word_counts = Counter(pat.findall(text))
        words = [list(w.encode("utf-8")) for w in word_counts]
        freqs = list(word_counts.values())

        # pair -> total count, and pair -> set of word indices containing it
        pair_counts: Counter = Counter()
        pair_to_words: defaultdict = defaultdict(set)
        for wi, syms in enumerate(words):
            f = freqs[wi]
            for pair in zip(syms, syms[1:]):
                pair_counts[pair] += f
                pair_to_words[pair].add(wi)

        merges: list[tuple[int, int]] = []
        for m in range(num_merges):
            if not pair_counts:
                break
            best = max(pair_counts, key=pair_counts.__getitem__)
            if pair_counts[best] < min_frequency:
                break
            new_id = 256 + m
            merges.append(best)
            # Only words that contain `best` change; update their pair counts incrementally.
            for wi in list(pair_to_words[best]):
                syms, f = words[wi], freqs[wi]
                for pair in zip(syms, syms[1:]):
                    pair_counts[pair] -= f
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                    pair_to_words[pair].discard(wi)
                syms = _merge(syms, best, new_id)
                words[wi] = syms
                for pair in zip(syms, syms[1:]):
                    pair_counts[pair] += f
                    pair_to_words[pair].add(wi)
            pair_to_words.pop(best, None)
            if verbose and (m + 1) % 250 == 0:
                print(f"  learned {m + 1}/{num_merges} merges")

        if verbose and len(merges) < num_merges:
            print(f"  stopped early after {len(merges)} merges (no pair seen >= {min_frequency} times)")
        return cls(merges, special_tokens)

    # ------------------------------------------------------------------ encoding
    def _encode_word(self, word: str) -> list[int]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        ids = list(word.encode("utf-8"))
        while len(ids) >= 2:
            # the pair that was learned earliest (lowest rank) is merged first
            pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, float("inf")))
            rank = self.ranks.get(pair)
            if rank is None:
                break
            ids = _merge(ids, pair, 256 + rank)
        self._cache[word] = ids
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Text -> list of token ids. Special-token strings map to their ids if allowed."""
        parts = self._special_pat.split(text) if (allow_special and self._special_pat) else [text]
        ids: list[int] = []
        for part in parts:
            if not part:
                continue
            if allow_special and part in self.special_tokens:
                ids.append(self.special_tokens[part])
                continue
            for word in self._pat.findall(part):
                ids.extend(self._encode_word(word))
        return ids

    def decode(self, ids, skip_special: bool = False) -> str:
        """List of token ids -> text."""
        pieces: list[str] = []
        buf = bytearray()
        for i in ids:
            i = int(i)
            if i in self.inverse_special:
                if buf:
                    pieces.append(buf.decode("utf-8", errors="replace"))
                    buf = bytearray()
                if not skip_special:
                    pieces.append(self.inverse_special[i])
            else:
                buf.extend(self.vocab[i])
        if buf:
            pieces.append(buf.decode("utf-8", errors="replace"))
        return "".join(pieces)

    def token_str(self, i: int) -> str:
        """Readable form of a single token, for inspecting the vocabulary."""
        if i in self.inverse_special:
            return self.inverse_special[i]
        return self.vocab[i].decode("utf-8", errors="backslashreplace")

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {
            "type": "byte_level_bpe",
            "version": 1,
            "pattern": self.pattern,
            "special_tokens": list(self.special_tokens),
            "vocab_size": self.vocab_size,
            "merges": [list(m) for m in self.merges],
        }

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)

    def save_vocab_txt(self, path) -> None:
        """Human-readable vocabulary listing: id <tab> token (repr)."""
        with open(path, "w", encoding="utf-8") as f:
            for i in range(self.vocab_size):
                f.write(f"{i}\t{self.token_str(i)!r}\n")

    @classmethod
    def load(cls, path) -> "BPETokenizer":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["merges"], d["special_tokens"], d.get("pattern", PRETOKENIZE_PATTERN))

    def same_as(self, other: "BPETokenizer") -> bool:
        return self.merges == other.merges and self.special_tokens == other.special_tokens and self.pattern == other.pattern
