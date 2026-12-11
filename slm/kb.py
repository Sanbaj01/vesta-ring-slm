"""Knowledge-base helpers shared by the corpus checker and the corpus generator."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

NUMBER_RE = re.compile(r"\d+(?:[:.,]\d+)*")


def all_strings(node):
    """Every string (and stringified scalar) anywhere in a nested YAML structure."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield str(k)
            yield from all_strings(v)
    elif isinstance(node, (list, tuple)):
        for v in node:
            yield from all_strings(v)
    elif node is not None:
        yield str(node)


def extract_numbers(text: str) -> set[str]:
    return {n.rstrip(".,") for n in NUMBER_RE.findall(text)}


def load_kb(path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def kb_numbers(kb: dict) -> set[str]:
    """All numbers mentioned in the KB, also without thousands separators (1,200 -> 1200)."""
    nums = set()
    for s in all_strings(kb):
        for n in extract_numbers(s):
            nums.add(n)
            nums.add(n.replace(",", ""))
    return nums


def unknown_numbers(text: str, known: set[str]) -> list[str]:
    return sorted(extract_numbers(text) - known)
