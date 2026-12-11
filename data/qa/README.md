# Evaluation sets (FROZEN)

These two files were written **before** any training data. Do not edit them after
training starts. If you must change one, re-run every evaluation so the
pretrained and fine-tuned models are still compared on identical items.

| File | Items | Used by |
|---|---|---|
| `eval_questions.jsonl` | 86 questions: every one of the 43 facts asked twice | `scripts/evaluate.py` (qa task) |
| `../probes/cloze_probes.jsonl` | 44 fill-in-the-blank prompts, at least one per fact | `scripts/evaluate.py` (cloze task) |

## Rules for the group

1. **Never** use these questions or probes as training data. That covers the
   corpus, `sft_train.jsonl` and `sft_val.jsonl`.
2. **Never** paste these files into an LLM prompt when generating the corpus or the
   fine-tuning questions. The LLM would copy their wording.
3. After writing `sft_train.jsonl` and `sft_val.jsonl`, run
   `python scripts/check_corpus.py`. Its QA leakage check must report 0 near-duplicates.

## How the questions are built

Each fact has two questions:

- **`standard`**: a direct question ("How much does a Transit Permit cost?").
  Fine-tuning questions will look broadly similar, but are never identical.
- **`novel`**: an indirect, situation-based wording that uses different words
  ("What's the fee to stay on the station while I wait between two ships?").
  Some novel questions deliberately test harder forms:
  - **Reversed relation:** given the colour, name the permit (`Q-F16-N`, `Q-F24-N`).
    The usual direction is permit to colour. Small models are often much worse at
    the reverse, which is a good finding for the report.
  - **Negation and "no" answers:** `Q-F11-N`, `Q-F42-N`, `Q-F43-S`.
  - **Name from role:** `Q-F05-N` and `Q-F06-N` ask "who decides on my appeal?"
    instead of naming the role.

`keywords` mark an answer as correct when every group matches, and any
alternative within a group is enough. Matching ignores case and punctuation, and
works on whole words, so `24` does not match `240`. All reference answers pass
their own keywords. No question or probe contains its own answer.

### Items with weak keywords

The yes/no items `Q-F04-S`, `Q-F11-N`, `Q-F35-S`, `Q-F42-N` and `Q-F43-S` count
any answer containing "no" or "not" (or "yes" for `Q-F35-S`) as correct. A wrong
answer can pass by luck. For these items, also report token F1 and answer NLL,
which `evaluate.py` computes for every question, or check them by hand in
`results/eval/qa_comparison.csv`.

## Fine-tuning files

| File | Items | Used for |
|---|---|---|
| `sft_train.jsonl` | 237 questions, 4-6 per fact | fine-tuning (`scripts/train_sft.py`) |
| `sft_val.jsonl` | 43 questions, 1 per fact | choosing the best fine-tuning epoch |

Line format (no `phrasing` or `keywords`):

```json
{"id": "T078", "fact_id": "F14", "question": "What is the price of a Transit Permit?", "answer": "A Transit Permit costs 90 credits."}
```

### Design

- **Answer style.** Each answer is one short sentence (10 words on average) that
  restates its subject. A consistent style is easy for a small model to learn,
  and it keeps the subject next to the fact.
- **Only knowledge-base numbers.** No question or answer contains a number that
  is missing from the knowledge base.
- **Contrast questions.** Some questions teach the model to tell similar facts
  apart, for example "Is a Transit Permit valid for 24 hours?" with the answer
  "No, ... 72 hours". Templates are reused across permit types for the same reason.
- **Forward direction only, on purpose.** Card colours and permit access are
  always asked from the permit's side ("What colour is the Work Permit card?"),
  never from the colour's or area's side. This keeps the reversed evaluation
  questions a genuine test of generalisation:
  - `Q-F16-N` (which card is yellow)
  - `Q-F24-N` (which card is green)
  - `Q-F15-N` (which permit fits someone passing through)
  - `Q-F20-N` (which permit opens the Research Ring)
  If you add training questions later, keep this rule, or the reversal result in
  the report becomes meaningless.

### Checks

These checks were run when the files were written:

- Every fact has training questions, and every question uses a valid `fact_id`.
- None of the 280 fine-tuning questions is identical to an evaluation question.
  `check_corpus.py` reports 0 near-duplicates at its 0.8 word-overlap threshold.
  The highest same-fact overlap is 0.62: standard-style pairs such as "Is the
  Work Permit card yellow?" and "What colour is the Work Permit card?".
- 36 answers state only one half of a two-part fact (for example only the
  opening time, not the closing time). Their knowledge-base keyword check
  therefore fails, but every answer is correct.
