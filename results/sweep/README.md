# Model size comparison

The question: which model size suits the 1,000-document corpus (193,785 training
tokens)? This comparison chose the official pretraining config.

## Setup

Both runs used the same data, tokenizer (V = 2048) and seed, with:

- 2,000 steps, batch 32 x 256 tokens (8,192 tokens per step, about 85 passes over the training data)
- AdamW, learning rate 6e-4 with 100 warm-up steps and cosine decay to 6e-5
- weight decay 0.1, dropout 0.2
- tied embeddings
- an RTX 4060 Laptop GPU

| Run | Layers / heads / d_model / d_ff | Parameters | Best val loss (ppl) | At step | Val loss at step 2000 | Train-eval loss at best step | Time | Peak GPU memory |
|---|---|---|---|---|---|---|---|---|
| small | 4 / 4 / 256 / 1024 | 3,749,376 | **2.119 (8.33)** | 2000 | 2.119 | 1.036 | 254 s | 0.85 GiB |
| base | 6 / 6 / 384 / 1536 | 11,532,288 | 2.139 (8.49) | 800 | 2.500 | 1.129 | 571 s | 1.68 GiB |

Both start at a loss of 7.68, close to ln 2048 = 7.62, which is the loss of a
uniform guess over the vocabulary.

## Findings

- **Base overfits early.** It learns faster at first: val loss 3.13 against 3.40
  for small at step 200. Its validation loss bottoms out at step 800, then rises
  steadily to 2.50 while training loss falls to 0.22. It memorises the training
  documents.
- **Small is better and stable.** Its best validation loss is lower and still
  flat at step 2000, though the train/val gap (about 1.1 nats) shows it also fits
  the training documents closely.
- **A longer schedule was worse.** The small model was also run for 3,000 steps
  (`small_3000steps/`). The best validation loss was only 2.150 at step 1,300,
  rising to 2.269 by the end. Stretching the cosine schedule keeps the learning
  rate high for longer, so the model starts memorising before the rate decays.
  The 2,000-step schedule ends with a low rate at the point where validation
  loss has flattened.
- **Decision.** The official config (`configs/pretrain.json`) uses the small
  model for 2,000 steps, with snapshots every 100 steps for the checkpoint-based
  research question.

Plot: `model_size_comparison.png`. Logs: `small/`, `base/` and `small_3000steps/`.
