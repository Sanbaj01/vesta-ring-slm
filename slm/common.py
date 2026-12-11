"""Torch-free helpers: project paths, JSON/JSONL I/O, corpus loading, logging."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The single prompt format used for question answering, before AND after fine-tuning,
# so that the pretrained and fine-tuned models are evaluated on identical inputs.
QA_TEMPLATE = "Question: {question}\nAnswer:"


def format_qa_prompt(question: str) -> str:
    return QA_TEMPLATE.format(question=question.strip())


def resolve(path) -> Path:
    """Resolve a path relative to the project root (so scripts work from any folder); ~ = home folder."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def setup_stdout() -> None:
    """Avoid UnicodeEncodeError on Windows consoles when printing generated text."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def load_json(path):
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def save_json(path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def read_jsonl(path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({e})") from e
    return rows


def write_jsonl(path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path, row) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def apply_overrides(cfg: dict, overrides) -> dict:
    """Apply --set key=value overrides; nested keys use dots (model.n_layer=4)."""
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value, got {item!r}")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        node = cfg
        parts = key.split(".")
        for k in parts[:-1]:
            node = node.setdefault(k, {})
        node[parts[-1]] = value
    return cfg


class Logger:
    """Print to the console and append the same line to a log file."""

    def __init__(self, path=None):
        self.file = None
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.file = open(path, "a", encoding="utf-8")

    def __call__(self, msg: str = "") -> None:
        print(msg, flush=True)
        if self.file:
            self.file.write(msg + "\n")
            self.file.flush()


@dataclass
class Document:
    doc_id: str
    doc_type: str
    text: str


def load_corpus_docs(corpus_dir) -> list[Document]:
    """Load the corpus.

    Two layouts are supported (they can be mixed):
      * corpus_dir/<doc_type>/<name>.txt         one document per file
      * corpus_dir/<anything>.jsonl              one {"doc_type": ..., "text": ...} per line
    """
    corpus_dir = Path(corpus_dir)
    docs: list[Document] = []
    for p in sorted(corpus_dir.rglob("*.txt")):
        rel = p.relative_to(corpus_dir)
        doc_type = rel.parts[0] if len(rel.parts) > 1 else "untyped"
        text = p.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip()
        if text:
            docs.append(Document(rel.as_posix(), doc_type, text))
    for p in sorted(corpus_dir.rglob("*.jsonl")):
        rel = p.relative_to(corpus_dir).as_posix()
        for i, row in enumerate(read_jsonl(p)):
            text = str(row.get("text", "")).replace("\r\n", "\n").strip()
            if text:
                docs.append(Document(f"{rel}#{i}", str(row.get("doc_type", "untyped")), text))
    return docs
