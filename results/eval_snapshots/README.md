# Research question: how does factual recall emerge during pretraining?

**Question.** When during pretraining does the model learn each knowledge-base fact? What decides
the order? How does the fine-tuned model compare with the pretrained snapshots?

## Method

- Pretraining (`configs/pretrain.json`, small model, 2,000 steps) saved a snapshot every 100
  steps: 21 snapshots, step 0 to step 2000.
- Every snapshot was scored on the same frozen sets as the main evaluation:
  - 44 cloze probes ("A Day Pass costs" → "40 credits")
  - 86 questions: 43 in standard wording, 43 in novel wording
  - greedy decoding and validation loss
- The step-2000 snapshot reproduces the official pretrained checkpoint exactly: cloze 93.2%,
  QA 43.0%, validation loss 2.1193.
- For every item, the **learned step** is the first snapshot from which the item stays correct
  to the end.
- Learned steps are compared with three corpus measures, all computed on the 810 training
  documents:
  - **Mention count:** training documents that mention the fact, using the KB keywords.
  - **Frame count:** how often the probe's last two words are followed by the answer.
  - **Frame precision:** frame count divided by all occurrences of those two words. It
    estimates how well the two words just before the answer predict it.

  Correlations are Spearman, with 10,000-shuffle permutation p-values.

```bash
python scripts/evaluate.py --ckpt "~/slm-runs/pretrain_snapshots/step_*" --out-dir results/eval_snapshots
python scripts/analyze_snapshots.py      # works from the saved outputs; the snapshots are not needed
```

Files:

| File | Contents |
|---|---|
| `summary.csv` | one row per snapshot |
| `step_*/` | per-item outputs |
| `emergence.csv` | one row per item: learned step, flips, trajectory, corpus measures |
| `emergence_summary.json` | every number quoted below |

## Findings

![Recall and loss against step](recall_vs_step.png)

### 1. Facts are stored early; the later loss gains are not new facts

- **Cloze accuracy rises quickly.** It goes from 0% to 66% by step 300 and 86% by step 400.
  From step 700 it stays flat at about 93%.
- **38 of the 44 probes are stable by step 400.** At that point validation loss is still 2.70.
  Between step 700 and step 2000 validation loss falls by another 0.22 nats, from 2.34 to 2.12,
  while cloze accuracy does not change.
- **So the remaining loss improvement is about something else,** such as style, document
  structure and fluency, not about these facts. `nll_vs_step.png` agrees: the reference answer's
  NLL on the cloze probes is about 0.2 nats per token from step 700 onwards.

### 2. Local predictability decides the order, not how often a fact is mentioned

![Learned step against corpus measures](emergence_vs_frequency.png)

**Mention count does not predict the learned step** (rho = 0.16, p = 0.29).

- The corpus generator balanced fact coverage on purpose, so 41 of the 43 facts appear in 64 to
  155 training documents. Only F07 (286) and F01 (457) are outside that range. This is a null
  result for this corpus, not a general claim.
- The clearest counter-example is F01 ("issued by the Visitor Permit Office"). It is the
  most-mentioned fact, with 457 documents and 546 uses of the name, yet it is learned late, at
  step 1100.

**Frame precision predicts the learned step strongly.**

- Across all 44 probes: rho = −0.66, p < 0.001.
- Across only the 41 probes that are learned: rho = −0.58, p < 0.001.
- Probes whose last two words nearly always lead to the answer are learned at steps 100–300.
  Examples: "...be reported within" → 12 hours; "...costs an extra" → 60 credits.
- **The permit-attribute probes come later.** These are the cost, validity, colour and access
  of the four permits, which share sentence templates. Their precision is 0.14–0.34, and 9 of
  them lock in together at step 400 (see `cloze_heatmap.png`).
  - After "...Permit costs", the next number could be 90, 350 or 1,200 credits.
  - To get it right, the model has to use the permit name further back in the sentence.
- **Interpretation:** the model first learns facts that the immediately preceding words
  predict. Facts that need longer-range context to tell apart parallel entities come later.
  This is consistent with models picking up short-range statistics before longer-range
  dependencies.

![Cloze heatmap](cloze_heatmap.png)

### 3. Facts are learned in the direction they are written

Three probes are never learned, and all three ask for the fact in the reverse of the order the
corpus uses.

| Probe | Corpus usually says | Probe asks | Corpus count, corpus order | Corpus count, probe order |
|---|---|---|---|---|
| F35 | "Station Security carries out random checks" | "Random permit checks are carried out by ___" | 98 | 1 |
| F42 | "80% of the fee is refunded" | "the office refunds ___" | 73 | 3 |
| F43 | "cash is not accepted" | "the office does not accept ___" | 124 | 3 |

- **The frame count separates the groups completely.** It is 0 for all three of these probes
  and at least 11 for every probe that is learned.
- **The model knows these facts in the forward direction.** Asked about refunds, the fine-tuned
  model answers "Fees are not refunded once a permit is issued, but 80% is refunded if an
  application is rejected." Asked whether a permit card must be carried, it answers "Station
  Security carries out random checks." Asked "Who might stop me and ask to see my permit?",
  it fails.
- **Interpretation:** this is a small-scale version of the "reversal curse". A causal language
  model learns to predict B after A, not A after B.
- **Link to the main evaluation.** The fine-tuned model got 3 of the 4 reversed questions right.
  It answered both colour questions by producing the forward sentence: "Which permit card is
  yellow?" got "The Transit Permit card is yellow." See `../eval/README.md`.

### 4. Being able to answer a question emerges later than storing the fact, and it is unstable

No fine-tuning is involved here: these are pretrained snapshots answering in the question format.

**Question answering comes later than cloze.**

- Standard-wording QA reaches half of its final accuracy at step 600; cloze does so at step 300.
- Only 19 of 43 standard questions and 18 of 43 novel questions are stable by the end.
- The median learned step is 1100 for standard questions and 1350 for novel ones.

**Many facts are stored but not reachable through a question.**

- For 22 facts, the cloze probe is stable while the standard question never is.
- For 17 facts, the cloze probe stabilises before the question does.
- For 1 fact, the question stabilises first.

**Question answering is unstable from one snapshot to the next.**

| | QA items | Cloze probes |
|---|---|---|
| Average number of right/wrong flips | 3.3 | 1.2 |
| Items that flip 3 or more times | 24 of 43 standard questions | 4 of 44 probes |

- Of the 33 standard questions that are correct at some snapshot, 14 are wrong at step 2000.
- The typical flip switches between two true facts about the same entity. For example, Q-F38-S
  ("Can a Research Permit be extended?") alternates between the extension rule and "A Research
  Permit is valid for 30 days."
- Greedy decoding turns small changes in the logits into different answers.

**Validation loss doesn't identify the best QA checkpoint.**

| Over the last 10 snapshots (steps 1100–2000) | Mean ± SD | Range |
|---|---|---|
| Validation loss | 2.134 ± 0.017 | |
| QA, standard wording | 47.7% ± 6.7 points | 34.9–55.8% |
| QA, novel wording | 33.7% ± 5.3 points | 23.3–41.9% |

Choosing the checkpoint by validation loss does not choose for QA. A single pretrained
checkpoint's QA score therefore carries noise of about ±6 points.

### 5. What fine-tuning changes

Compared with the spread of the pretrained snapshots, not just the step-2000 checkpoint:

| Wording | Fine-tuned | Pretrained plateau | Gain | Size of gain |
|---|---|---|---|---|
| Standard | 79.1% | 47.7 ± 6.7% | +31 points | about 4.7 SD |
| Novel | 48.8% | 33.7 ± 5.3% | +15 points | about 2.9 SD |

- The official step-2000 checkpoint happened to be the plateau's best snapshot on novel
  questions (41.9%). The +7 points for novel questions in the main comparison therefore
  understates the gain over a typical pretrained checkpoint.
- **Fine-tuning helps most where pretraining was already partly there:**

  | How the question behaved during pretraining | Questions | Fine-tuned accuracy |
  |---|---|---|
  | Stable by the end of pretraining | 37 | 78% |
  | Sometimes right, never stable | 28 | 61% |
  | Never right | 21 | 43% |

- **Interpretation:** fine-tuning mostly makes reliably reachable the facts that pretraining
  had already stored. It fixes the format and settles the competition between facts about the
  same entity, rather than adding new knowledge. Fine-tuning did see every fact once more, so
  it is not purely a retrieval effect.

## Caveats

- **One run and one seed, with snapshots every 100 steps.** Learned steps are only accurate to
  ±100 steps.
- **Small item counts:** 44 probes and 86 questions. A single item is 2.3 points of accuracy.
- **Lenient keyword scoring.** It counts some early "hits" that are word salad. For example, at
  step 300, Q-F41-S is marked correct for "...do not be appealed within 7 days." The early QA
  numbers are slightly inflated.
- **The frame measures are exploratory.** They were defined after seeing which probes failed.
  Three measures were tried, and all three are reported. They are a two-word approximation of
  "context", not a model of what the network attends to.
- **The reverse-order probes were not designed as an experiment.** They are three cloze probes
  that happened to be written in the reverse order. A proper test would write forward and
  reverse probes for every fact.
