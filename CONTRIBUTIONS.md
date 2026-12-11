# Member Contributions

CS 5370 Introduction to Machine Learning, Fall 2026. Term project: a small
Transformer language model for the Vesta Ring Station Visitor Permit Office.

All four members did their share, reviewed the whole project, and can explain
every part of it, not only their own. Code, data and drafts were produced with AI
assistance as described in `AI_USE_STATEMENT.md`. The work below is what each
member led, checked and is responsible for.

| Member | Role | Main contributions | Presents (slides) |
|---|---|---|---|
| **Sanbaj Ansari** | **Team lead** | Led and coordinated the project: set the plan, deadlines and division of work. Chose the domain and designed the knowledge base (43 facts). Directed the corpus generation pipeline and its consistency checks. Ran the experiments with Claude Code. Integrated and edited the report and slides, and prepared the final submission. | Introduction and dataset (1–6), demo and summary (23–24) |
| Manish Gautam | Tokenizer and model | Reviewed and tested the byte-level BPE tokenizer (vocabulary size 2,048) and the decoder-only Transformer: token and position embeddings, causal multi-head attention, masking, pre-norm blocks, parameter count. Wrote the report's model section. | Tokenizer, architecture, attention (7–9) |
| Suraj Pandey | Training and reproducibility | Ran and checked pretraining and fine-tuning, including the model-size comparison and the fine-tuning learning-rate sweep. Selected and saved the two checkpoints. Ran the reproducibility checks and tested the README instructions. | Pretraining, fine-tuning, results (10–14) |
| Gaurav Rayamajhi | Evaluation and research | Reviewed the frozen evaluation set (86 questions, 44 cloze probes) and the fine-tuning pairs for leakage. Led the research-question analysis over the 21 checkpoints, and wrote the findings and limitations. | Research question, method, findings, limitations (15–22) |

**Shared work.** Everyone reviewed the full report and the slide deck, rehearsed
the whole presentation so any member can answer questions on any part, and helped
choose the demo prompts. Sanbaj Ansari recorded the demo video with Suraj Pandey.
