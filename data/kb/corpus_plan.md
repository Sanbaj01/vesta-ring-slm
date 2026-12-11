# Corpus generation plan: Vesta Ring Station, Visitor Permit Office

> **Status (generated):** 1,000 documents, the first 1,000 of the 2,000-document
> plan. That is 172,889 words, or 238,648 tokens with the 2,048-token BPE
> vocabulary, split into train/val/test of 193,785 / 22,854 / 22,009 tokens.
>
> - Written by Claude Code subagents (Sonnet) through
>   `generate_corpus.py --export-tasks / --ingest`: one 20-document pilot, then
>   five waves of about 200.
> - All 1,000 drafts passed the automatic checks on the first attempt.
> - Every fact appears in 84 or more documents across 9-10 document types.
> - `check_corpus.py` finds no numbers that are missing from the knowledge base.
> - Raw agent output is kept in `data/generation/staging/ingested/`.

The knowledge base (`knowledge_base.yaml`) is fixed at **43 facts**. The corpus
restates those facts many times, in many voices and situations. It adds
**no new facts**.

## Targets

| What | Target | Why |
|---|---|---|
| Documents | 1,500-3,000, each 120-300 words | enough repetition for a small model |
| Corpus size | about 300k-800k tokens (`prepare_data.py` reports the exact count) | trains in minutes on an RTX 4060; report the number |
| Fact coverage | every fact in at least 40 documents, across at least 4 document types | checked with `python scripts/check_corpus.py --min-docs 40 --min-types 4` |
| Facts per document | 3-6 | keeps each document natural |

If the corpus ends up nearer 300k tokens, a smaller model (for example
`model.n_layer=4`, `model.d_model=256`) may generalise better than the default.
Comparing the two is a possible research angle.

## Document types (one folder each under `data/corpus/`)

| Folder | Voice | Good for facts |
|---|---|---|
| `regulation` | formal, numbered clauses ("Visitor Permit Regulations, Part 3") | permit types, validity, fees, documents, penalties |
| `arrival_notice` | short signs and PA announcements at Dock C | quarantine, kiosk, carrying the permit, Day Pass limit |
| `applicant_email` | office replies to applicants: approved, rejected, missing documents | processing times, express, appeals, refunds, sponsor letter, contract |
| `officer_email` | internal notes from Teodor Vance or Amara Osei to permit clerks | procedures, duty desk, appeals, renewals |
| `chat` | help-desk or kiosk transcripts between a visitor and a clerk | anything; very good for question-like phrasing |
| `faq` | FAQ page, often one per permit type | all permit details |
| `visitor_guide` | friendly first-timer's guide or travel-blog tone | office location and hours, Day Pass areas, card colours |
| `training_manual` | step-by-step instructions for new clerks | documents, checks, extensions, lost permits |
| `meeting_minutes` | VPO staff meeting notes | rules reminders, renewals, appeals |
| `forum_post` | visitors asking and answering each other on a station forum | informal paraphrases of every fact |

## Scenario seeds (rotate them so documents differ)

- **Arrivals and short stays**
  - A researcher arrives without the sponsor letter from their laboratory.
  - A transit passenger's connecting ship is delayed and their 72-hour Transit Permit is running out.
  - A family arrives on a Sunday and needs help outside opening hours.
  - A visitor wants to see the Research Ring on a Day Pass. Explain why they can't.
  - Day Passes have sold out for the day.
- **Lost permits and penalties**
  - A visitor loses their permit card in the Garden Deck.
  - Station Security finds a visitor without their card.
  - Someone overstays an expired permit and is fined.
- **Applications and extensions**
  - A contractor renews a Work Permit; the renewal window just opened.
  - A researcher asks for an extension too late, then on time.
  - An application is rejected, and the applicant appeals to Amara Osei.
  - An applicant pays for express processing.
  - An applicant tries to pay in cash.
- **New staff**
  - A new clerk learns which card colour belongs to which permit.

## Do not

- invent numbers, dates, years, prices, ages, names, places or permit types
  (the checker flags unknown numbers)
- describe station history, politics, ship timetables or medical details of quarantine
- contradict the KB, for example by letting a Day Pass open the Research Ring
- copy KB sentences word for word in every document; paraphrase
- paste `data/qa/eval_questions.jsonl` or `data/probes/cloze_probes.jsonl` into
  any generation prompt (they are frozen evaluation material; see `data/qa/README.md`)

## Suggested split for four members

| Member | Document types |
|---|---|
| 1 | `regulation`, `training_manual`, `meeting_minutes` |
| 2 | `applicant_email`, `officer_email` |
| 3 | `chat`, `forum_post` |
| 4 | `faq`, `visitor_guide`, `arrival_notice`, plus the evaluation questions and probes |

## Order of work

1. Freeze the KB.
2. ~~Write the evaluation questions and cloze probes~~ **Done:** 86 questions and
   44 probes, now frozen.
3. Generate documents with `scripts/generate_corpus.py`. It implements this plan:
   the document types, voices and situations live in
   `configs/corpus_generation.yaml`, and it records every prompt in
   `data/generation/`. Start with `--dry-run`, then `--limit 20`, and read the
   pilot documents before generating the rest.
4. After each run, run `python scripts/check_corpus.py`. Delete any document that
   drifts from the KB, then rerun the generator, which regenerates missing documents.
5. ~~Write `sft_train.jsonl` and `sft_val.jsonl`~~ **Done:** 237 training and 43
   validation questions. The leakage check is clean. See `data/qa/README.md`.
6. Run `python scripts/prepare_data.py` and record the token counts for the report.
