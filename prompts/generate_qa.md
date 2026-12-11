# Prompt template: generating question-answer pairs

Three QA files are used. Each one has a different job:

| File | Used for | Rule |
|---|---|---|
| `data/qa/sft_train.jsonl` | fine-tuning | several phrasings per fact |
| `data/qa/sft_val.jsonl` | choosing the best fine-tuning epoch | different questions from train |
| `data/qa/eval_questions.jsonl` | before/after comparison in the report | **never** used for training; include `"phrasing": "novel"` questions worded unlike anything in the fine-tuning files |

`eval_questions.jsonl` is already written and frozen (see `data/qa/README.md`).
Do **not** include it in the prompt below. Generate the fine-tuning questions,
then run `python scripts/check_corpus.py`. Its QA leakage check flags fine-tuning
questions that are near-duplicates of evaluation questions.

## Line formats

```json
{"id": "T01", "fact_id": "F04", "question": "How long can I keep a laptop?", "answer": "Laptops are lent for 7 days."}
{"id": "E05", "fact_id": "F04", "phrasing": "standard", "question": "...", "answer": "...", "keywords": [["7 days", "seven days", "one week"]]}
```

`keywords` decide whether a generated answer counts as correct. Every group must
match, and any alternative within a group is enough. Choose them so that a correct
answer in different words still passes.

## Prompt

```
Here is the knowledge base of a fictional organisation:
<paste knowledge_base.yaml>

For fact <F04> write <8> different questions a student or staff member might ask,
each with a short, correct answer (one sentence, at most 25 words) that uses only
facts from the knowledge base. Vary the question form: direct questions,
situations ("I need it for a week-long trip..."), yes/no questions, and polite
requests. Output JSON Lines with fields id, fact_id, question, answer.
```

Keep answers short and consistent. A small model learns a fixed answer style much
more easily than long, varied paragraphs.
