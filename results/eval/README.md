# Pretrained vs fine-tuned: evaluation on the frozen sets

Command: `python scripts/evaluate.py --ckpt checkpoints/pretrain checkpoints/sft --out-dir results/eval`

Both models were asked the same 86 questions and 44 cloze probes, in the same
`Question: ...\nAnswer:` format, with greedy decoding. Neither set was used in
training or for model selection.

| Metric | Pretrained | Fine-tuned |
|---|---|---|
| Corpus validation / test perplexity | 8.33 / 8.15 | 11.07 / 10.83 |
| Cloze fact completion (44) | 93.2% | 95.5% |
| QA keyword accuracy, all 86 | 43.0% | **63.9%** |
| standard wording (43) | 44.2% | **79.1%** |
| novel wording (43) | 41.9% | 48.8% |
| QA token F1 | 0.304 | 0.438 |
| QA reference-answer NLL | 2.117 | 2.178 |

Per question: 26 were fixed by fine-tuning, 8 were broken by it, 29 were right
for both models and 23 were wrong for both.

Files:

- `qa_comparison.csv`: side-by-side answers
- `pretrain/` and `sft/`: per-item outputs

## Observations

- **Fine-tuning mainly taught the answer format and retrieval for familiar
  wording.** Accuracy on standard questions rose by 35 points, on novel
  questions by only 7.
- **Typical novel-question failure: a fluent answer about the wrong fact.**
  For example, "How early in the morning can I walk into the permit office?"
  gets the answer "The Visitor Permit Office is in Room B-210...". The model
  latches onto surface words ("permit office") and retrieves a fact linked to
  them.
- **Reversed questions** were never trained in this direction:
  - Q-F16-N ("Which permit card is yellow?") was answered correctly: "The
    Transit Permit card is yellow."
  - Q-F24-N ("Which permit comes with a green card?") was also correct.
  - Q-F20-N (Research Ring) was correct.
  - Q-F15-N (passing through) was wrong: it answered with the Day Pass.

  The fine-tuned model can answer a reversed colour question by producing the
  forward statement with the right permit. With only four items this is
  anecdotal.
- **Forgetting.** Corpus perplexity rose from 8.3 to 11.1. This is the cost of
  fine-tuning even at the lowest learning rate (see `../sft_sweep/`).
- **Fact probes improved slightly** (93% to 95%) even though corpus perplexity
  got worse.

## Caveats

- **The pretrained baseline is a single, noisy checkpoint.** Across the last 10 pretraining
  snapshots, QA accuracy varies by about ±6 points while validation loss barely moves (see
  `../eval_snapshots/README.md`, finding 4).
  - Against the mean of those snapshots, fine-tuning gains +31 points on standard questions and
    +15 points on novel ones.
  - The +7 points on novel questions in the table above understates the gain, because the
    step-2000 checkpoint happened to be the best of those snapshots on novel questions.

- **Keyword scoring is lenient.** It can mark an answer correct when it merely
  names the right entity. For example, the pretrained model's "A Transit Permit
  is valid for 72 hours." passes Q-F16-N without stating the colour. Check
  `qa_comparison.csv` by hand for a sample, and report F1 alongside accuracy.
- **Yes/no items** (Q-F04-S, Q-F11-N, Q-F35-S, Q-F42-N, Q-F43-S) rely on weak
  keywords. For example, the fine-tuned model answered Q-F04-S with "Yes, the
  Visitor Permit Office is in Room B-210...", which is wrong and is correctly
  scored wrong.
- **Reference-answer NLL got slightly worse after fine-tuning.** The reference
  answers in the evaluation set are short ("24 hours."), while fine-tuning
  taught full-sentence answers ("A Day Pass is valid for 24 hours."), so the
  likelihood of the exact reference string is not a fair comparison here. Use
  accuracy and F1.
