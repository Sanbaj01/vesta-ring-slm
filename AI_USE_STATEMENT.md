# AI Use Statement

CS 5370 Introduction to Machine Learning, Fall 2026. Group: Sanbaj Ansari (team
lead), Manish Gautam, Suraj Pandey, Gaurav Rayamajhi.

We used AI tools substantially in this project: for code, data, experimental
design, analysis and writing. This statement lists every use. We take
responsibility for every claim, number and line of code in the submission.

## Tools

| Tool (and model) | What it did | How we checked it |
|---|---|---|
| Claude Code (Claude Opus 5.5) | **Code.** Wrote the tokenizer, the Transformer model, and the training, evaluation, generation and analysis scripts (`slm/`, `scripts/`). | Each member reviewed and tested the code for their part (see `CONTRIBUTIONS.md`). The smoke test runs the full pipeline on a small example dataset. The reproducibility checks (README section 7) re-ran the evaluation and retrained both models from scratch, and matched the submitted results exactly. |
| Claude Code (Claude Opus 5.5) | **Knowledge base and evaluation data.** Drafted the 43-fact knowledge base from the domain we chose. Wrote the 86 evaluation questions and 44 cloze probes before any training data existed, then the 237 training and 43 validation fine-tuning pairs. | The knowledge base was reviewed against our domain design. The evaluation files were frozen before training. Every reference answer passes its own keyword check. The leakage check (`scripts/check_corpus.py`) finds 0 near-duplicates between evaluation and fine-tuning questions. |
| Claude Sonnet subagents inside Claude Code | **Corpus.** Wrote the 1,000 corpus documents, one per planned task prompt. Every prompt, the system prompt and the manifest are in `data/generation/`. | Automatic checks on every document (invented numbers, facts covered, length); all 1,000 passed. `scripts/check_corpus.py` confirms every fact meets its coverage target and finds no number outside the knowledge base. A sample of each document type was also read by hand. |
| Claude Code (Claude Opus 5.5) | **Experiments, analysis and writing.** Ran the training runs and sweeps, the snapshot analysis for the research question, and drafted the report, slides and speaker notes. | Every number in the report and slides comes from a file in `results/` produced by our scripts. All four members reviewed the report and slides. |

## Decisions we changed after checking the output

- The first fine-tuning learning rate (10⁻³) damaged the language model: corpus
  validation loss rose from 2.12 to 4.72. We ran a sweep and used 3×10⁻⁵.
- A larger 11.5M-parameter model overfitted. We kept the 3.7M-parameter model.
- Example prompts left over from the placeholder dataset were removed from the
  script help text.

## What was not done with AI

No result was written or estimated by an AI tool. Every reported loss, accuracy
and correlation was computed by the scripts in this submission and can be
reproduced with the commands in the README.

All group members reviewed the code and can explain every part of it.
