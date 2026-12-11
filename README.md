# Small Transformer Language Model: CS 5370 Group Project

This project builds a decoder-only Transformer language model **from scratch** in
PyTorch. The model is pretrained with next-token prediction on a synthetic corpus
about a fictional organisation, then fine-tuned for question answering. The group
also investigates one research question using saved checkpoints.

> **Domain.** The Visitor Permit Office of *Vesta Ring Station*, a fictional
> orbital station. The knowledge base is `data/kb/knowledge_base.yaml` (43 facts),
> and the plan for generating the corpus is `data/kb/corpus_plan.md`.
> `examples/kvu_loan_desk/` holds a tiny placeholder dataset used only by the
> smoke test.

---

## 1. Quick start for graders (inference only, no retraining)

```bash
pip install -r requirements.txt            # plus PyTorch, see section 3
python scripts/generate.py --ckpt checkpoints/pretrain --prompt "A Day Pass costs"
python scripts/generate.py --ckpt checkpoints/sft --qa --prompt "How long is a Research Permit valid?"
python scripts/generate.py --ckpt checkpoints/sft --qa --interactive
```

Each checkpoint folder is self-contained:

| File | Contents |
|---|---|
| `model.pt` | weights (PyTorch `state_dict`) |
| `config.json` | architecture hyper-parameters |
| `tokenizer.json` | BPE merges and special tokens |
| `meta.json` | training stage, step and losses |

Inference runs on CPU in a few seconds per prompt, so no GPU is needed.

Useful generation flags:

| Flag | Effect |
|---|---|
| `--temperature 0` | greedy decoding |
| `--top-k 0` | disables top-k |
| `--num-samples 3` | several samples per prompt |
| `--seed -1` | non-deterministic sampling |
| `--device cpu` | force CPU |

---

## 2. Repository layout

```
configs/                 training configurations (JSON)
data/
  kb/knowledge_base.yaml the fictional knowledge base (single source of truth)
  kb/corpus_plan.md      document types, scenarios and coverage targets for generation
  corpus/<doc_type>/     generated documents, one .txt per document
  qa/                    sft_train / sft_val / eval_questions (.jsonl)
  probes/                cloze (fill-in-the-blank) fact probes
  processed/             created by prepare_data.py: token files, tokenizer, stats
  generation/            created by generate_corpus.py: prompts, plan, manifest, rejected drafts
prompts/                 LLM prompt templates used to generate the data (methodology)
examples/kvu_loan_desk/  tiny placeholder dataset for the smoke test
slm/                     the library
  tokenizer.py           byte-level BPE, written from scratch
  model.py               decoder-only Transformer (embeddings, causal MHA, FFN, LN, LM head)
  data.py                batching, exact loss evaluation, SFT examples with loss masking
  torch_utils.py         device, mixed precision, checkpoints, AdamW, LR schedule
  inference.py           generation and answer-likelihood scoring
  metrics.py             keyword accuracy, token F1
scripts/                 command-line entry points (see section 4)
checkpoints/             saved models (created by training)
results/                 logs, loss curves, samples, evaluation tables
report/                  report outline
```

---

## 3. Setup

Requirements:

- **Python** 3.10 or newer (developed on 3.13).
- **Training:** an NVIDIA GPU is recommended. On an RTX 4060 Laptop GPU (8 GB),
  the official config takes about 4.5 minutes, including evaluations, and peaks at
  0.85 GB of GPU memory. That is 3.7M parameters and 2,000 steps. Fine-tuning takes
  about a minute. CPU training is practical only for the smoke-test config.
- **Inference:** any CPU and about 1 GB of RAM.

Create a virtual environment. If this folder is synced by OneDrive or Dropbox,
put the environment **outside** it, because a CUDA PyTorch install is about 4 GB.

```bash
python -m venv .venv
.venv\Scripts\activate               # Windows   (macOS/Linux: source .venv/bin/activate)
```

Install PyTorch with CUDA support. Use the command shown by the selector at
<https://pytorch.org/get-started/locally/> (Stable, your OS, Pip, CUDA). The
project was tested with `torch 2.14.1+cu130`:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
```

The CUDA 12.6 build (`.../whl/cu126`) also works and suits older NVIDIA drivers.
For CPU-only inference, plain `pip install torch` is enough.

Then install the rest:

```bash
pip install -r requirements.txt
```

Check that the GPU is visible:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

---

## 4. Full pipeline

### 4.0 Smoke test (about a minute, uses the example data)

```bash
python scripts/prepare_data.py --corpus-dir examples/kvu_loan_desk/corpus --qa-dir examples/kvu_loan_desk/qa --out-dir examples/kvu_loan_desk/processed
python scripts/train_pretrain.py --config configs/smoke_pretrain.json
python scripts/train_sft.py --config configs/smoke_sft.json
python scripts/evaluate.py --ckpt checkpoints/smoke/pretrain checkpoints/smoke/sft --data-dir examples/kvu_loan_desk/processed --probes examples/kvu_loan_desk/probes/cloze_probes.jsonl --questions examples/kvu_loan_desk/qa/eval_questions.jsonl --out-dir results/smoke/eval
```

### 4.1 Build and check the dataset (brief section 2)

1. The knowledge base is `data/kb/knowledge_base.yaml`. The frozen evaluation
   questions and probes are in `data/qa/` and `data/probes/`.
2. Generate the corpus with the Claude API (`pip install anthropic`, then set
   `ANTHROPIC_API_KEY` or run `ant auth login`). The settings are in
   `configs/corpus_generation.yaml`: model, effort, number of documents,
   document types, voices and situations.

```bash
python scripts/generate_corpus.py --dry-run
python scripts/generate_corpus.py --limit 20
python scripts/generate_corpus.py --mode batch
```

   - `--dry-run` shows the plan, example prompts and a rough cost, with no API calls.
   - `--limit 20` runs a pilot. Read the documents it produces before continuing.
   - `--mode batch` generates the rest at half price, asynchronously. Use the plain
     command instead for live generation.

   Each draft is checked automatically and regenerated with feedback if it fails:

   - it must contain no numbers that are absent from the knowledge base
   - it must state the requested facts
   - it must be about the requested length

   Runs are resumable. `data/generation/` records the methodology: the exact
   system prompt, every user prompt, accepted and rejected drafts, and token usage.

   **Without an API key** (how this corpus was actually made), the same plan and
   checks run through Claude Code subagents:

   - `--export-tasks --limit N` writes task files to `data/generation/agent_tasks/`.
   - Each agent reads `system_prompt.txt` and one task file, then writes
     `<<<DOC id>>>` files into `data/generation/staging/`.
   - `--ingest` checks every document and accepts it into `data/corpus/` or
     records it as rejected.
   - Rejected documents go out again in the next export, with feedback.
3. Run the consistency checks:

```bash
python scripts/check_corpus.py
```

The checks report:

- **fact coverage:** documents and document types per fact
- **number drift:** numbers that are not in the knowledge base, which are often facts the AI tool invented
- **leakage:** evaluation questions that duplicate fine-tuning questions

### 4.2 Tokenize and split (brief sections 2 and 3)

```bash
python scripts/prepare_data.py --vocab-size 2048
```

This script:

- splits whole documents into train, validation and test sets (80/10/10, stratified by document type)
- trains the BPE tokenizer on the **train split only**
- writes the token files

It also prints and saves (`data/processed/stats.json`) the corpus size in tokens,
which the report needs. `data/processed/vocab.txt` lists every token.

### 4.3 Pretrain (brief section 5)

```bash
python scripts/train_pretrain.py --config configs/pretrain.json
python scripts/plot_curves.py --csv results/pretrain/log.csv --y train_eval_loss val_loss --out results/pretrain/loss_curve.png --title "Pretraining loss"
```

You can override any config value from the command line, for example
`--set max_steps=2000 --set model.n_layer=4`.

| Output | What it is |
|---|---|
| `checkpoints/pretrain/` | the best checkpoint by validation loss (**deliverable 1**) |
| `~/slm-runs/pretrain_snapshots/step_*/` | snapshots every 100 steps for the research question (kept outside OneDrive, about 300 MB; not needed to reproduce the results, see 4.6) |
| `results/pretrain/log.csv`, `train.log` | training logs |
| `results/pretrain/samples.md` | text generated at each evaluation |

### 4.4 Generate and evaluate (brief section 6)

```bash
python scripts/generate.py --ckpt checkpoints/pretrain --prompt "Dear applicant," --num-samples 3
python scripts/evaluate.py --ckpt checkpoints/pretrain --tasks loss cloze
```

### 4.5 Fine-tune for question answering (brief section 7)

```bash
python scripts/train_sft.py --config configs/sft.json
python scripts/plot_curves.py --csv results/sft/log.csv --x epoch --y train_loss sft_val_loss corpus_val_loss --out results/sft/loss_curve.png --title "Fine-tuning loss"
python scripts/evaluate.py --ckpt checkpoints/pretrain checkpoints/sft
```

`checkpoints/sft/` is **deliverable 2**.

`evaluate.py` asks both checkpoints the **same** held-out questions in the
**same** `Question: ...\nAnswer:` format. It reports:

- keyword accuracy, split by standard and novel phrasing
- token F1
- answer negative log-likelihood (lower is better)

It also writes a side-by-side table to `results/eval/qa_comparison.csv`.

### 4.6 Research question (brief section 8)

Question: *how does factual recall emerge during pretraining, and how does fine-tuning change it?*
Findings: [`results/eval_snapshots/README.md`](results/eval_snapshots/README.md).

```bash
python scripts/evaluate.py --ckpt "~/slm-runs/pretrain_snapshots/step_*" --out-dir results/eval_snapshots
python scripts/analyze_snapshots.py
python scripts/plot_curves.py --csv results/eval_snapshots/summary.csv --y cloze_answer_nll qa_answer_nll val_loss --out results/eval_snapshots/nll_vs_step.png --title "Answer NLL and validation loss vs. step"
```

The first command needs the snapshots, which `train_pretrain.py` writes to
`snapshot_dir` (`~/slm-runs/pretrain_snapshots`). Its per-snapshot outputs are
saved in `results/eval_snapshots/`, so `analyze_snapshots.py` re-creates the
figures and numbers without the snapshots.

Other questions the tools already support:

- **Sampling temperature:** run `generate.py` or `evaluate.py` with
  `--temperature 0.2 / 0.7 / 1.0 / 1.5` and fixed seeds.
- **How text changes during training:** read `results/pretrain/samples.md`.

---

## 5. Model and design notes

### Architecture (`slm/model.py`)

- token embedding (V x d_model) and learned position embedding (block_size x d_model)
- N pre-norm decoder blocks, each with:
  - LayerNorm, then multi-head causal self-attention (explicit W_Q, W_K, W_V, W_O and a lower-triangular mask), then a residual connection
  - LayerNorm, then a GELU feed-forward network, then a residual connection
- final LayerNorm
- LM head that maps d_model to V logits

### Vocabulary size and model shapes

The vocabulary size V sets:

- the embedding matrix, **V x d_model**
- the LM head output, **V logits per position**, through a d_model x V weight

By default the two matrices are **tied** (shared), which saves V x d_model
parameters. This is why the project trains its own small BPE vocabulary
(about 2k tokens) instead of GPT-2's 50,257. With d_model = 256, the GPT-2
vocabulary alone would need 12.9M embedding parameters, more than three times the
whole 3.7M-parameter model. With V = 2048 the embedding is 0.5M.

### Choosing the model size (`configs/pretrain.json`)

| Setting | Official config | Notes |
|---|---|---|
| vocab size | 2048 | 1k-4k suits a narrow domain |
| context (`block_size`) | 256 | longer means more memory, quadratic in attention |
| layers / heads / d_model / d_ff | 4 / 4 / 256 / 1024 | 3.7M parameters; beat 6 / 6 / 384 (11.5M), which overfitted (`results/sweep/`) |
| dropout | 0.2 | |
| batch size | 32 | lower it if you run out of GPU memory |
| steps | 2000 | a 3,000-step schedule overfitted earlier; the best checkpoint is kept automatically |

On a small corpus the model will eventually **overfit**: training loss keeps
falling while validation loss rises. The best-validation checkpoint is saved
separately, and the gap between the two curves is worth discussing in the report.

---

## 6. Deliverables checklist (brief section 9)

| Item | Where |
|---|---|
| a) Report, 5-7 pages | `report/report.pdf` and `report/report.docx`, 7 pages at 11 pt. Rebuild them from the shared doc's Word export with `report/format_report.ps1`; usage is in the script's header. |
| b) Synthetic dataset, knowledge base, methodology | `data/`, `prompts/` |
| c) Source code | `slm/`, `scripts/` |
| d) Two checkpoints with tokenizer and config | `checkpoints/pretrain/`, `checkpoints/sft/` |
| e) Loss curves, logs, samples, findings | `results/` |
| f) Demo video, 3-5 minutes | `ML-Demo-Video.mp4` at the top of the submission zip (4:33): `scripts/generate.py` with both checkpoints and new prompts |
| g) README and run instructions | this file |
| h) Slides | `report/Vesta_Ring_SLM_Slides.pdf` (24 slides, one section per presenter). Source in `report/slides/`; presentation script in `report/Presentation_Script.pdf`. |
| i) AI Use Statement | `AI_USE_STATEMENT.md` |
| j) Reproducibility | verified on the development machine (section 7); still run section 1 and the check below on a teammate's machine |
| k) Member contributions | `CONTRIBUTIONS.md` |

## 7. Reproducibility

### Check it yourself (no retraining, about a minute)

```bash
python scripts/evaluate.py --ckpt checkpoints/pretrain checkpoints/sft --out-dir results/repro_check
python scripts/compare_eval.py results/eval results/repro_check
```

`compare_eval.py` compares every generated answer and score with the submitted
results, and exits with code 0 when they all match.

### What was verified (2026-11-11)

All checks ran from a clean copy of the submission, outside the project folder, with
no snapshots and no sweep checkpoints:

| Check | Result |
|---|---|
| Re-run the evaluation on the GPU | identical: all 260 answers, scores and losses |
| Re-run the evaluation on the CPU only | all 260 answers and scores identical; losses differ in the 4th decimal |
| README quick start with the GPU hidden | works; about 5 s per command on the CPU |
| `prepare_data.py` from the raw corpus | tokenizer, `train/val/test.bin` and split files are byte-identical |
| Retrain `configs/pretrain.json` from scratch | weights bit-identical to `checkpoints/pretrain/` (4 min) |
| Retrain `configs/sft.json` from the retrained model | weights bit-identical to `checkpoints/sft/` (30 s) |
| `analyze_snapshots.py` without the snapshots | every research number identical |

Device notes:

- **CPU and GPU losses differ slightly.** The GPU evaluates in bfloat16 mixed precision and the
  CPU in float32. This changes losses only in the 4th decimal (val loss 2.1193 vs 2.1192).
- **Sampled text depends on the device.** With `--temperature > 0`, a seed gives the same text
  on every run on the same device type. CPU and GPU use different random number generators, so
  they give different text. Greedy decoding (`--temperature 0`, used for all evaluation) is
  identical on both.
- **Bit-identical retraining was confirmed on one machine:** RTX 4060 Laptop, torch
  2.14.1+cu130. A different GPU, driver or PyTorch version may give slightly different weights,
  but should give very close losses.
- **A fresh install on another machine has not been tested yet.** Do this before submitting:
  `pip install -r requirements.txt`, then section 1 and the check above.

## 8. Notes

- **OneDrive.** If the project folder is synced by OneDrive, each snapshot
  (about 15 MB, 21 per run) gets uploaded. The official config therefore writes
  them to `~/slm-runs/pretrain_snapshots`, outside OneDrive.
- **Reproducibility.** All randomness is seeded. Each run's exact config is saved
  as `results/<stage>/config_used.json` and inside each checkpoint's `meta.json`.
  See section 7.
