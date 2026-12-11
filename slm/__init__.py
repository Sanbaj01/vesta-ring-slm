"""slm: a small decoder-only Transformer language model built from scratch.

Modules
-------
tokenizer    Byte-level BPE tokenizer (pure Python, no external libraries).
model        GPT-style decoder-only Transformer (PyTorch).
data         Token files, pretraining batches, SFT examples, loss evaluation.
torch_utils  Device selection, seeding, mixed precision, checkpoints, optimizer.
inference    Text generation and scoring helpers shared by the scripts.
metrics      Text normalisation, keyword matching, token F1 (pure Python).
common       Paths, JSON / JSONL helpers, corpus loading, QA prompt format.
"""
