# Prompt template: generating corpus documents

> **Automated version.** `scripts/generate_corpus.py` uses this approach through
> the Claude API. Its exact system prompt is written to
> `data/generation/system_prompt.txt`, and every per-document prompt to
> `data/generation/plan.jsonl`. Use the manual template below only for documents
> you write in a chat interface.

Use this with ChatGPT, Claude, Gemini or another LLM. Keep every prompt you actually
used (and which tool and model) in `prompts/log/`. The report's "data-generation
methodology" section and the AI Use Statement both need them.

## Workflow

1. Finalise `data/kb/knowledge_base.yaml` first. Do not add facts while generating.
2. For each document type, run the prompt below several times. Change the
   `FACTS TO COVER`, the `STYLE` and the `SCENARIO` each time.
3. Save each document as `data/corpus/<doc_type>/<short_name>.txt`.
4. Run `python scripts/check_corpus.py` and fix or delete documents that:
   - contradict the knowledge base, or
   - contain numbers, names or policies that are not in it.
5. Repeat until every fact appears in many documents across at least 3 document types.

Suggested document types: `policy`, `email`, `notice`, `faq`, `report`, `chat`,
`training_manual`, `meeting_minutes`, `announcement`.

## Prompt

```
You are writing realistic internal and public documents for a FICTIONAL organisation.
Use ONLY the facts in the knowledge base below. Do not invent any new numbers,
names, places, prices, deadlines, products or policies. If a detail is not in the
knowledge base, leave it out or keep it vague.

KNOWLEDGE BASE:
<paste the full knowledge_base.yaml here>

TASK:
Write one <DOC TYPE, e.g. "internal email from the supervisor to student assistants">.
STYLE: <e.g. "informal and friendly" | "formal policy language with numbered clauses" |
        "short customer-facing notice" | "chat transcript between a student and an agent">
SCENARIO: <e.g. "a student asks whether they can keep a camera over the weekend">
FACTS TO COVER: <e.g. F05, F09, F11> - state each of these clearly at least once.
LENGTH: 120-250 words.

Vary the wording: do not copy sentences from the knowledge base word for word.
Use plain ASCII punctuation. Output only the document text, without commentary.
```

## Tips

- **Linguistic diversity beats more facts.** Express "laptops are lent for 7 days" as
  "seven-day loan", "one week", "must be returned within 7 days", "a 7-day laptop
  loan" and so on, across many contexts.
- **Use some formats more than once.** Rerun the prompt with different scenarios
  to get several FAQs, chats and emails.
- **Size.** Roughly 0.5-2M tokens is plenty for a 10-15M parameter model. Report
  the exact count printed by `scripts/prepare_data.py`.
- **Automate if you like.** A short script that calls an LLM API and saves the
  outputs is fine. Disclose it in the AI Use Statement.
