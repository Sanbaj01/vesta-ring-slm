"""Text-matching metrics used for fact-recall and question-answering evaluation."""

from __future__ import annotations

import re
from collections import Counter


def normalize(text: str) -> str:
    """Lower-case, keep letters/digits/$/%, keep '.' and ':' only inside numbers (8:30, 2.5)."""
    t = text.lower()
    t = re.sub(r"[^a-z0-9$%:.\s]", " ", t)
    t = re.sub(r"(?<!\d)[.:]|[.:](?!\d)", " ", t)
    return " ".join(t.split())


def contains_phrase(text: str, phrase: str) -> bool:
    """Whole-word containment after normalisation ("7 days" does not match "17 days")."""
    p = normalize(phrase)
    return bool(p) and f" {p} " in f" {normalize(text)} "


def keyword_match(text: str, groups) -> bool:
    """True if every group matches. A group is a string or a list of alternative strings.

    Example: [["72 hours", "three days"], ["transit permit", "transit permits"]]
    """
    for group in groups:
        alternatives = [group] if isinstance(group, str) else list(group)
        if not any(contains_phrase(text, alt) for alt in alternatives):
            return False
    return True


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token-overlap F1 between two strings."""
    pred, ref = normalize(prediction).split(), normalize(reference).split()
    if not pred or not ref:
        return float(pred == ref)
    common = Counter(pred) & Counter(ref)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def jaccard(a: str, b: str) -> float:
    sa, sb = set(normalize(a).split()), set(normalize(b).split())
    return len(sa & sb) / len(sa | sb) if (sa or sb) else 1.0
