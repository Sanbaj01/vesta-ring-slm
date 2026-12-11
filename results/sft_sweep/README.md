# Fine-tuning learning-rate comparison

## Setup

Every run started from the same pretrained checkpoint (`checkpoints/pretrain`,
step 2000) and used the same settings:

- 237 training questions and 43 validation questions
- batch 16, AdamW with cosine decay, dropout 0.1
- loss on answer tokens only

The best epoch is chosen by the loss on the fine-tuning validation questions.
The frozen evaluation questions were not used here.

| Learning rate | Epochs | Best epoch | Best validation loss (answers) | Corpus validation loss at that epoch |
|---|---|---|---|---|
| 1e-3 | 20 | 3 | 1.030 | 4.718 |
| 3e-4 | 20 | 3 | 0.903 | 3.156 |
| 1e-4 | 20 | 7 | 0.832 | 2.627 |
| 5e-5 | 30 | 13 | 0.832 | 2.538 |
| **3e-5** | **30** | **15** | **0.831** | **2.405** |

Before fine-tuning (epoch 0) the answer loss is 1.985 and the corpus loss 2.119.

## Findings

- **High learning rates fit worse and forget badly.** At 1e-3 the corpus loss
  rises from 2.12 to 4.7 by epoch 3 and to 6.4 by epoch 20. The model stops
  being a model of the domain text.
- **Low learning rates all reach the same answer loss, about 0.831.** What
  separates them is forgetting: the lower the rate, the smaller the rise in
  corpus loss.
- **Decision.** The official fine-tune (`configs/sft.json`) uses 3e-5 for 30
  epochs, with the best checkpoint at epoch 15.

Plots: `sft_val_by_lr.png` and `forgetting_by_lr.png`.
