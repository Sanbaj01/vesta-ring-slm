#!/usr/bin/env python
"""Consistency checks between the knowledge base, the corpus and the QA files.

Run this every time you add generated documents. It reports:
  1. Fact coverage: how many documents (and document types) express each KB fact.
  2. Number drift:  numbers in the corpus that never appear in the KB. These are
                    often facts the AI tool invented; review each one.
  3. QA leakage:    evaluation questions that duplicate (or nearly duplicate)
                    fine-tuning questions, and probe/QA fact ids missing from the KB.

Usage:
    python scripts/check_corpus.py
    python scripts/check_corpus.py --min-docs 8 --min-types 3
"""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from slm.common import load_corpus_docs, read_jsonl, resolve, save_json, setup_stdout  # noqa: E402
from slm.kb import extract_numbers, kb_numbers as collect_kb_numbers, load_kb  # noqa: E402
from slm.metrics import jaccard, keyword_match, normalize  # noqa: E402


def main():
    setup_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kb", default="data/kb/knowledge_base.yaml")
    ap.add_argument("--corpus-dir", default="data/corpus")
    ap.add_argument("--qa-dir", default="data/qa")
    ap.add_argument("--probes", default="data/probes/cloze_probes.jsonl")
    ap.add_argument("--min-docs", type=int, default=5, help="warn if a fact appears in fewer documents")
    ap.add_argument("--min-types", type=int, default=3, help="warn if a fact appears in fewer document types")
    ap.add_argument("--out", default="results/corpus_check.json")
    args = ap.parse_args()

    kb = load_kb(resolve(args.kb))
    facts = kb.get("facts", [])
    fact_ids = {f["id"] for f in facts}
    docs = load_corpus_docs(resolve(args.corpus_dir))
    report = {"documents": len(docs), "doc_types": dict(Counter(d.doc_type for d in docs))}

    print(f"Corpus: {len(docs)} documents, {sum(len(d.text.split()) for d in docs)} words")
    for t, n in sorted(report["doc_types"].items()):
        print(f"  {t:<16} {n}")

    # 1. fact coverage ---------------------------------------------------------------
    print(f"\n[1] Fact coverage (warn if < {args.min_docs} docs or < {args.min_types} doc types)")
    coverage, warnings = [], 0
    for f in facts:
        hits = [d for d in docs if keyword_match(d.text, f.get("keywords", []))]
        types = sorted({d.doc_type for d in hits})
        ok = len(hits) >= args.min_docs and len(types) >= args.min_types
        warnings += not ok
        coverage.append({"id": f["id"], "docs": len(hits), "doc_types": types, "ok": ok})
        flag = "  " if ok else "!!"
        print(f" {flag} {f['id']:<5} docs={len(hits):<4} types={len(types):<2} {f.get('statement', '')[:70]}")
    report["coverage"] = coverage
    print(f"  -> {warnings} fact(s) below the target")

    # 2. number drift ----------------------------------------------------------------
    kb_numbers = collect_kb_numbers(kb)
    found = Counter()
    where = defaultdict(set)
    for d in docs:
        for num in extract_numbers(d.text):
            if num not in kb_numbers:
                found[num] += 1
                where[num].add(d.doc_id)
    print("\n[2] Numbers in the corpus that do not appear in the KB (check for invented facts)")
    if not found:
        print("  none")
    for num, count in found.most_common(40):
        examples = ", ".join(sorted(where[num])[:3])
        print(f"  {num:<10} x{count:<4} e.g. {examples}")
    print("  (spelled-out numbers such as 'seven' are not checked; review them by hand)")
    report["unknown_numbers"] = {n: {"count": c, "docs": sorted(where[n])} for n, c in found.items()}

    # 3. QA leakage --------------------------------------------------------------------
    qa_dir = resolve(args.qa_dir)
    print("\n[3] QA checks")
    leak = []
    eval_path = qa_dir / "eval_questions.jsonl"
    sft_paths = [qa_dir / "sft_train.jsonl", qa_dir / "sft_val.jsonl"]
    if eval_path.exists():
        eval_rows = read_jsonl(eval_path)
        sft_rows = [(p.name, r) for p in sft_paths if p.exists() for r in read_jsonl(p)]
        for e in eval_rows:
            for fname, s in sft_rows:
                sim = jaccard(e["question"], s["question"])
                if normalize(e["question"]) == normalize(s["question"]) or sim >= 0.8:
                    leak.append({"eval_id": e.get("id"), "file": fname, "eval": e["question"],
                                 "sft": s["question"], "jaccard": round(sim, 2)})
        for item in leak:
            print(f"  !! eval {item['eval_id']} ~ {item['file']}: {item['eval']!r} vs {item['sft']!r}")
        print(f"  -> {len(leak)} near-duplicate eval/fine-tuning question pair(s)")
    else:
        print(f"  no {eval_path.name} found")
    report["qa_leakage"] = leak

    missing = []
    for path in [eval_path, *sft_paths, resolve(args.probes)]:
        if path.exists():
            for r in read_jsonl(path):
                if r.get("fact_id") and r["fact_id"] not in fact_ids:
                    missing.append(f"{path.name}: {r.get('id', '?')} -> {r['fact_id']}")
    for m in missing:
        print(f"  !! unknown fact_id {m}")
    report["unknown_fact_ids"] = missing

    save_json(resolve(args.out), report)
    print(f"\nWrote {resolve(args.out)}")


if __name__ == "__main__":
    main()
