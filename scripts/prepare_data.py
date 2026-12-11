#!/usr/bin/env python
"""Split the corpus by document, train the tokenizer, encode everything, report token counts.

Usage:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --vocab-size 3000 --val-frac 0.1 --test-frac 0.1

Outputs (in --out-dir, default data/processed):
    train.bin / val.bin / test.bin   uint16 token ids, documents separated by <|endoftext|>
    tokenizer.json, vocab.txt        the trained tokenizer and a readable vocabulary list
    splits.json                      which document went into which split
    stats.json                       corpus size in documents, characters and tokens
"""

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from slm.common import load_corpus_docs, read_jsonl, resolve, save_json, setup_stdout  # noqa: E402
from slm.common import format_qa_prompt  # noqa: E402
from slm.tokenizer import BPETokenizer  # noqa: E402


def split_documents(docs, val_frac: float, test_frac: float, seed: int):
    """Split whole documents (never chunks), stratified by document type.

    Splitting by document keeps every evaluation document unseen during training.
    The facts themselves are repeated across documents on purpose, so held-out
    documents measure how well the model handles new wording of known facts.
    """
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for d in docs:
        by_type[d.doc_type].append(d)
    splits = {"train": [], "val": [], "test": []}
    for doc_type in sorted(by_type):
        group = sorted(by_type[doc_type], key=lambda d: d.doc_id)
        rng.shuffle(group)
        n_test, n_val = int(len(group) * test_frac), int(len(group) * val_frac)
        splits["test"] += group[:n_test]
        splits["val"] += group[n_test:n_test + n_val]
        splits["train"] += group[n_test + n_val:]
    for name in ("val", "test"):          # tiny corpora: make sure val/test are not empty
        if not splits[name] and len(splits["train"]) > 1:
            splits[name].append(splits["train"].pop(rng.randrange(len(splits["train"]))))
    for name in splits:
        rng.shuffle(splits[name])          # mix document types in the token stream
    return splits


def main():
    setup_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus-dir", default="data/corpus")
    ap.add_argument("--qa-dir", default="data/qa", help="only used to report QA token counts")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--vocab-size", type=int, default=2048)
    ap.add_argument("--min-frequency", type=int, default=2)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    corpus_dir, out_dir = resolve(args.corpus_dir), resolve(args.out_dir)
    docs = load_corpus_docs(corpus_dir)
    if len(docs) < 3:
        sys.exit(f"Need at least 3 documents in {corpus_dir}, found {len(docs)}.")
    print(f"Loaded {len(docs)} documents from {corpus_dir}")

    splits = split_documents(docs, args.val_frac, args.test_frac, args.seed)

    print(f"Training tokenizer on the train split (target vocab size {args.vocab_size}) ...")
    train_text = "\n\n".join(d.text for d in splits["train"])
    tok = BPETokenizer.train(train_text, args.vocab_size, min_frequency=args.min_frequency, verbose=True)
    if tok.vocab_size > 65535:
        sys.exit("vocab_size must be < 65536 to store ids as uint16")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save(out_dir / "tokenizer.json")
    tok.save_vocab_txt(out_dir / "vocab.txt")

    stats = {
        "vocab_size": tok.vocab_size,
        "num_merges": len(tok.merges),
        "special_tokens": tok.special_tokens,
        "seed": args.seed,
        "splits": {},
    }
    for name, split_docs in splits.items():
        ids = []
        for d in split_docs:
            ids.extend(tok.encode(d.text, allow_special=False))
            ids.append(tok.eot_id)
        np.array(ids, dtype=np.uint16).tofile(out_dir / f"{name}.bin")
        n_chars = sum(len(d.text) for d in split_docs)
        stats["splits"][name] = {
            "documents": len(split_docs),
            "characters": n_chars,
            "words": sum(len(d.text.split()) for d in split_docs),
            "tokens": len(ids),
            "chars_per_token": round(n_chars / max(1, len(ids)), 3),
            "doc_types": dict(Counter(d.doc_type for d in split_docs)),
        }
    stats["total_tokens"] = sum(s["tokens"] for s in stats["splits"].values())

    qa_dir = resolve(args.qa_dir)
    if qa_dir.exists():
        stats["qa_files"] = {}
        for f in sorted(qa_dir.glob("*.jsonl")):
            rows = read_jsonl(f)
            n = sum(len(tok.encode(format_qa_prompt(r.get("question", "")) + " " + str(r.get("answer", ""))))
                    for r in rows)
            stats["qa_files"][f.name] = {"examples": len(rows), "tokens": n}

    save_json(out_dir / "splits.json", {k: [d.doc_id for d in v] for k, v in splits.items()})
    save_json(out_dir / "stats.json", stats)

    print(f"\nVocabulary size: {tok.vocab_size} (256 bytes + {len(tok.merges)} merges + {len(tok.special_tokens)} special)")
    print(f"{'split':<6} {'docs':>6} {'words':>9} {'tokens':>9} {'chars/tok':>9}")
    for name, s in stats["splits"].items():
        print(f"{name:<6} {s['documents']:>6} {s['words']:>9} {s['tokens']:>9} {s['chars_per_token']:>9}")
    print(f"total tokens: {stats['total_tokens']}")
    for fname, s in stats.get("qa_files", {}).items():
        print(f"QA file {fname}: {s['examples']} examples, {s['tokens']} tokens")
    print(f"\nWrote {out_dir}")


if __name__ == "__main__":
    main()
