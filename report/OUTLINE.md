# Report outline (5-7 pages)

1. **Introduction** (about 0.5 page): goal, fictional domain, research question.
2. **Dataset** (about 1 page)
   - The organisation and the narrow department; knowledge-base size (entities, facts).
   - Generation methodology: tools, prompts, document types, consistency checks
     (`results/corpus_check.json`).
   - Corpus size in tokens per split (`data/processed/stats.json`). Splitting by
     document, and why.
   - QA sets: fine-tuning train/val, held-out evaluation questions (standard vs novel).
3. **Tokenization** (about 0.5 page): byte-level BPE, vocabulary size, and how V
   sets the embedding matrix (V x d) and the LM-head output (V logits). Weight tying.
4. **Model architecture** (about 1 page): diagram; embeddings and positions; causal
   multi-head attention with W_Q, W_K, W_V, W_O and the mask; FFN; residuals;
   LayerNorm; LM head; parameter table (printed at the start of `train.log`).
5. **Training** (about 1 page)
   - Pretraining: objective, optimizer, LR schedule, batch and context, steps,
     hardware, time. Loss curves.
   - Fine-tuning: format, loss masking, epochs, LR. Loss curves, including corpus
     validation loss (forgetting).
6. **Evaluation** (about 1 page): validation/test perplexity; generated samples
   (good and bad); cloze recall; QA before vs after fine-tuning on identical
   questions (`qa_comparison.csv`).
7. **Research investigation** (about 1 page): method, plots, findings, explanations.
   Source: `results/eval_snapshots/README.md`. Use the figures `recall_vs_step.png` and
   `emergence_vs_frequency.png`, plus `cloze_heatmap.png` if there is room.
8. **Limitations and future work** (about 0.5 page)
9. **AI Use Statement and member contributions** (can be appendices)
