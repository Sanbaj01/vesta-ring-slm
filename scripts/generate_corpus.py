#!/usr/bin/env python
"""Generate the synthetic training corpus from the knowledge base with the Claude API.

Every document is planned in advance: a document type and voice, a situation, 3-5
knowledge-base facts to cover and a target length. Facts are spread so that each one
is covered about equally often. Each generated document is then checked automatically:
  * no numbers that are absent from the knowledge base (the usual sign of an invented fact)
  * at least half of the requested facts clearly stated (matched with the KB keywords)
  * roughly the requested length
A draft that fails is saved under <work_dir>/rejected/ and regenerated with the reason as
feedback, up to `max_attempts` times.

Usage
-----
  # 1. preview the plan, the prompts and a rough cost estimate (no API calls, no key needed)
  python scripts/generate_corpus.py --dry-run

  # 2. pilot: generate 20 documents, then read some and run the checker
  python scripts/generate_corpus.py --limit 20
  python scripts/check_corpus.py

  # 3. everything else, either live or through the Message Batches API (half price, asynchronous)
  python scripts/generate_corpus.py
  python scripts/generate_corpus.py --mode batch

Runs are resumable: documents already in data/corpus/ are skipped, so re-running the same
command continues where it stopped (and, in batch mode, collects a batch that is still running).

Authentication: set the ANTHROPIC_API_KEY environment variable, or log in once with `ant auth login`.

Files written to <work_dir> (default data/generation/) document the generation method for the report:
  system_prompt.txt   the exact system prompt sent with every request
  plan.jsonl          every planned document with its user prompt
  manifest.jsonl      one row per accepted document (facts detected, tokens used, model)
  rejections.jsonl    one row per rejected draft and why; the drafts are in rejected/
  generation.log      console output
  batch_state.json    the current batch (batch mode only)
"""

from __future__ import annotations

import argparse
import math
import random
import re
import statistics
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from slm.common import Logger, append_jsonl, load_json, read_jsonl, resolve, save_json, setup_stdout, write_jsonl  # noqa: E402
from slm.kb import kb_numbers, load_kb, unknown_numbers  # noqa: E402
from slm.metrics import keyword_match  # noqa: E402

# USD per million tokens: (input, output, cache read, 5-minute cache write). Rough estimates
# for the cost preview only; check Anthropic's current pricing before a large run.
# Batch mode halves every price. Thinking tokens are billed as output tokens.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": (2.00, 10.00, 0.20, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
}
# Very rough guess of thinking tokens per document, for the preview only.
THINKING_GUESS = {"low": 200, "medium": 600, "high": 1500, "xhigh": 2500, "max": 4000}

# Models that accept the server-side refusal fallback. If a safety classifier declines a
# request by mistake, the API re-runs it on Anthropic's recommended fallback model.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Separator line in files written by Claude Code agents: <<<DOC chat_00012>>>
DOC_RE = re.compile(r"^<<<DOC ([A-Za-z0-9_]+)>>>[ \t]*$", re.M)

SYSTEM_TEMPLATE = """You write documents for a synthetic training corpus about a fictional organisation. \
The corpus will be used to train a small language model, so every document must agree exactly with the \
knowledge base below.

<knowledge_base>
{kb}</knowledge_base>

Rules:
1. Use only facts from the knowledge base. Never invent numbers, prices, durations, times, dates, years, ages, \
room numbers, places, departments, permit types, procedures or rules.
2. Write a number in digits only if it appears in the knowledge base (for example 24 hours, 350 credits, 06:00, \
B-210). Do not number sections, clauses, steps or list items with digits; use letters or words instead. \
Do not write dates, years, reference numbers or ticket numbers.
3. The only named people are Teodor Vance and Amara Osei. Refer to everyone else by role, such as the visitor, \
the applicant, a clerk or a researcher.
4. State every fact listed under "Facts to cover" clearly and correctly at least once, in your own words. \
You may mention other facts from the knowledge base when it is natural, but never contradict any of them.
5. Paraphrase. Do not copy sentences from the knowledge base word for word, and vary vocabulary and sentence \
structure from document to document.
6. If the situation calls for a detail that the knowledge base does not give, keep that detail vague instead \
of inventing it.
7. Output only the document, as plain text: no preamble, no closing comment and no markdown symbols such as \
# or **. Line breaks and simple hyphen lists are fine."""


# ---------------------------------------------------------------------- planning

@dataclass
class Job:
    id: str
    doc_type: str
    voice: str
    scenario: str | None
    facts: list[str]
    words: int


def build_system_prompt(kb: dict) -> str:
    """The KB without the checker keywords, serialised deterministically (keeps the prompt cache valid)."""
    clean = {k: v for k, v in kb.items() if k != "facts"}
    clean["facts"] = [{"id": f["id"], "category": f["category"], "statement": " ".join(str(f["statement"]).split())}
                      for f in kb["facts"]]
    kb_text = yaml.safe_dump(clean, sort_keys=False, allow_unicode=True, width=110)
    return SYSTEM_TEMPLATE.format(kb=kb_text)


def build_plan(cfg: dict, facts: dict, n: int):
    """Deterministic plan: the same config and seed always give the same documents.

    Facts are chosen least-covered-first (random tie-break), so coverage stays balanced.
    Raising n later keeps the first n documents identical and only appends new ones.
    """
    rng = random.Random(cfg["seed"])
    types = cfg["doc_types"]
    names = sorted(types)
    weights = [float(types[t].get("weight", 1.0)) for t in names]
    all_ids = sorted(facts)
    by_category: dict[str, list[str]] = {}
    for fid in all_ids:
        by_category.setdefault(facts[fid]["category"], []).append(fid)

    def ids_for(categories):
        if categories in (None, "all"):
            return list(all_ids)
        return sorted({fid for c in categories for fid in by_category.get(c, [])})

    counts = {fid: 0 for fid in all_ids}
    jobs = []
    for i in range(n):
        doc_type = rng.choices(names, weights=weights)[0]
        spec = types[doc_type]
        lo, hi = spec.get("facts_per_doc", cfg["facts_per_doc"])
        k = rng.randint(lo, hi)
        chosen: list[str] = []

        def take(pool, m):
            pool = [f for f in pool if f not in chosen]
            rng.shuffle(pool)
            pool.sort(key=counts.__getitem__)   # stable sort: least covered first, random among ties
            chosen.extend(pool[:m])

        scenario = None
        if spec.get("use_scenario") and cfg.get("scenarios"):
            sc = rng.choice(cfg["scenarios"])
            scenario = sc["text"]
            take(ids_for(sc.get("categories")), min(2, k))
        type_pool = ids_for(spec.get("categories"))
        while len(chosen) < k:
            before = len(chosen)
            take(all_ids if rng.random() < cfg["cross_category_prob"] else type_pool, 1)
            if len(chosen) == before:
                take(all_ids, 1)
                if len(chosen) == before:
                    break
        for fid in chosen:
            counts[fid] += 1
        wlo, whi = spec["words"]
        jobs.append(Job(id=f"{doc_type}_{i:05d}", doc_type=doc_type, voice=rng.choice(spec["voices"]),
                        scenario=scenario, facts=sorted(chosen), words=int(round(rng.randint(wlo, whi), -1))))
    return jobs, counts


def user_prompt(job: Job, facts: dict, feedback: str | None = None) -> str:
    lines = [
        f"Document type: {job.voice}.",
        f"Situation: {job.scenario}" if job.scenario else "Situation: none; write a general document of this type.",
        "Facts to cover:",
        *[f"- {' '.join(str(facts[f]['statement']).split())}" for f in job.facts],
        f"Length: about {job.words} words.",
    ]
    if feedback:
        lines.append(f"A previous draft of this document was rejected because {feedback}. Avoid that this time.")
    return "\n".join(lines)


# ---------------------------------------------------------------------- checking

def clean_text(text: str) -> str:
    text = text.replace("**", "").replace("__", "")
    text = re.sub(r"(?m)^[ \t]{0,3}#{1,6}[ \t]*", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def check_document(text: str, job: Job, facts: dict, known_numbers: set[str]):
    """Returns (problems, facts_detected, unknown_numbers, word_count). No problems = accept."""
    problems = []
    unknown = unknown_numbers(text, known_numbers)
    if unknown:
        problems.append("it contains numbers that are not in the knowledge base (" + ", ".join(unknown[:10]) + ")")
    detected = [f for f in job.facts if keyword_match(text, facts[f].get("keywords", []))]
    if len(detected) < math.ceil(len(job.facts) / 2):
        problems.append(f"it clearly states only {len(detected)} of the {len(job.facts)} requested facts")
    n_words = len(text.split())
    if n_words < 0.4 * job.words:
        problems.append(f"it is much too short ({n_words} words)")
    elif n_words > 2.5 * job.words:
        problems.append(f"it is much too long ({n_words} words)")
    return problems, detected, unknown, n_words


# ---------------------------------------------------------------------- generation

class Usage:
    def __init__(self):
        self.lock = threading.Lock()
        self.tokens = Counter()

    def add(self, usage) -> dict:
        row = {
            "input": getattr(usage, "input_tokens", 0) or 0,
            "output": getattr(usage, "output_tokens", 0) or 0,
            "cache_read": getattr(usage, "cache_read_input_tokens", 0) or 0,
            "cache_write": getattr(usage, "cache_creation_input_tokens", 0) or 0,
        }
        with self.lock:
            self.tokens.update(row)
        return row

    def cost(self, model: str, batch: bool):
        p = PRICES.get(model)
        if p is None:
            return None
        t = self.tokens
        usd = (t["input"] * p[0] + t["output"] * p[1] + t["cache_read"] * p[2] + t["cache_write"] * p[3]) / 1e6
        return usd * (0.5 if batch else 1.0)


class CorpusGenerator:
    def __init__(self, cfg: dict, client=None, log=print):
        self.cfg = cfg
        self.client = client
        self.log = log
        self.kb = load_kb(resolve(cfg["kb"]))
        self.facts = {f["id"]: f for f in self.kb["facts"]}
        self.known_numbers = kb_numbers(self.kb)
        self.system_text = build_system_prompt(self.kb)
        # One cached system block shared by every request (prompt caching: identical prefix).
        self.system_blocks = [{"type": "text", "text": self.system_text, "cache_control": {"type": "ephemeral"}}]
        self.out_dir = resolve(cfg["out_dir"])
        self.work_dir = resolve(cfg["work_dir"])
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.jobs, self.planned_counts = build_plan(cfg, self.facts, cfg["n_documents"])
        self.lock = threading.Lock()
        self.usage = Usage()
        self.results = Counter()
        self.attempts = self._load_attempts()
        self.use_fallback = cfg["model"] in FALLBACK_MODELS and not cfg.get("no_fallback")

        (self.work_dir / "system_prompt.txt").write_text(self.system_text, encoding="utf-8")
        write_jsonl(self.work_dir / "plan.jsonl",
                    [{**asdict(j), "user_prompt": user_prompt(j, self.facts)} for j in self.jobs])

    # ------------------------------------------------------------ bookkeeping
    def doc_path(self, job: Job) -> Path:
        return self.out_dir / job.doc_type / f"{job.id}.txt"

    def _load_attempts(self) -> dict:
        attempts = {}
        path = self.work_dir / "rejections.jsonl"
        if path.exists():
            for row in read_jsonl(path):
                count, _ = attempts.get(row["id"], (0, None))
                attempts[row["id"]] = (count + 1, row["reason"])
        return attempts

    def pending(self) -> list[Job]:
        return [j for j in self.jobs
                if not self.doc_path(j).exists() and self.attempts.get(j.id, (0, None))[0] < self.cfg["max_attempts"]]

    def request_params(self, job: Job) -> dict:
        feedback = self.attempts.get(job.id, (0, None))[1]
        params = {
            "model": self.cfg["model"],
            "max_tokens": self.cfg["max_tokens"],
            "system": self.system_blocks,
            "messages": [{"role": "user", "content": user_prompt(job, self.facts, feedback)}],
        }
        if self.cfg.get("effort"):
            params["output_config"] = {"effort": self.cfg["effort"]}
        return params

    def handle_message(self, job: Job, message, prompt: str, mode: str) -> bool:
        """Check one API response; save it (accepted) or record the rejection. Returns True if accepted."""
        usage = self.usage.add(message.usage)
        text = clean_text("".join(b.text for b in message.content if getattr(b, "type", "") == "text"))
        if message.stop_reason == "refusal":
            problems, detected, unknown, n_words = ["the request was declined"], [], [], 0
        elif message.stop_reason == "max_tokens":
            problems, detected, unknown, n_words = ["the response was cut off at max_tokens"], [], [], 0
        else:
            problems, detected, unknown, n_words = check_document(text, job, self.facts, self.known_numbers)
        return self._store(job, text, problems, detected, unknown, n_words, prompt, mode, message.model, usage)

    def _store(self, job: Job, text: str, problems, detected, unknown, n_words, prompt: str, mode: str,
               model: str, usage: dict | None = None) -> bool:
        with self.lock:
            attempt = self.attempts.get(job.id, (0, None))[0] + 1
            if problems:
                reason = "; ".join(problems)
                self.attempts[job.id] = (attempt, reason)
                draft = self.work_dir / "rejected" / f"{job.id}_try{attempt}.txt"
                draft.parent.mkdir(parents=True, exist_ok=True)
                draft.write_text(text, encoding="utf-8")
                append_jsonl(self.work_dir / "rejections.jsonl", {
                    "id": job.id, "attempt": attempt, "reason": reason, "unknown_numbers": unknown,
                    "draft": draft.relative_to(self.work_dir).as_posix(), "model": model, "mode": mode})
                self.results["rejected"] += 1
                return False
            path = self.doc_path(job)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text + "\n", encoding="utf-8")
            append_jsonl(self.work_dir / "manifest.jsonl", {
                "id": job.id, "doc_type": job.doc_type, "path": path.relative_to(self.out_dir).as_posix(),
                "voice": job.voice, "scenario": job.scenario, "facts_requested": job.facts,
                "facts_detected": detected, "words": n_words, "target_words": job.words, "attempt": attempt,
                "model": model, "mode": mode, "usage": usage, "user_prompt": prompt,
                "created": datetime.now().isoformat(timespec="seconds")})
            self.results["accepted"] += 1
            return True

    # ------------------------------------------------------------ live (synchronous) mode
    def _create(self, params: dict):
        if self.use_fallback:
            return self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **params)
        return self.client.messages.create(**params)

    def run_sync(self, jobs: list[Job]) -> None:
        import anthropic

        stop = threading.Event()
        fatal: list[Exception] = []

        def work(job: Job) -> str:
            while not stop.is_set():
                if self.attempts.get(job.id, (0, None))[0] >= self.cfg["max_attempts"]:
                    return "gave up"
                params = self.request_params(job)
                try:
                    message = self._create(params)
                except (anthropic.BadRequestError, anthropic.AuthenticationError,
                        anthropic.PermissionDeniedError, anthropic.NotFoundError) as e:
                    stop.set()           # these affect every request: stop the whole run
                    fatal.append(e)
                    return "fatal"
                except (anthropic.RateLimitError, anthropic.APIStatusError, anthropic.APIConnectionError) as e:
                    self.log(f"  {job.id}: {type(e).__name__} after retries; it stays pending for the next run")
                    self.results["api_errors"] += 1
                    return "api error"
                if self.handle_message(job, message, params["messages"][0]["content"], "sync"):
                    return "accepted"
            return "stopped"

        t0 = time.time()
        with ThreadPoolExecutor(max_workers=self.cfg["concurrency"]) as pool:
            futures = [pool.submit(work, j) for j in jobs]
            for done, fut in enumerate(as_completed(futures), 1):
                fut.result()
                if done % 10 == 0 or done == len(jobs):
                    cost = self.usage.cost(self.cfg["model"], batch=False)
                    self.log(f"  {done}/{len(jobs)} done | accepted {self.results['accepted']} | rejected drafts "
                             f"{self.results['rejected']} | {time.time() - t0:.0f}s"
                             + (f" | ~${cost:.2f} so far" if cost is not None else ""))
        if fatal:
            e = fatal[0]
            raise SystemExit(f"Stopped: {type(e).__name__}: {getattr(e, 'message', e)}")

    # ------------------------------------------------------------ batch mode
    def run_batch(self, jobs: list[Job], poll_seconds: int = 30) -> None:
        from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
        from anthropic.types.messages.batch_create_params import Request

        state_path = self.work_dir / "batch_state.json"
        state = load_json(state_path) if state_path.exists() else None
        if state and state.get("status") == "submitted":
            self.log(f"Resuming batch {state['batch_id']} ({len(state['prompts'])} requests)")
        else:
            if not jobs:
                return
            requests, prompts = [], {}
            for job in jobs:
                params = self.request_params(job)   # no `fallbacks` here: the Batches API rejects it
                prompts[job.id] = params["messages"][0]["content"]
                requests.append(Request(custom_id=job.id, params=MessageCreateParamsNonStreaming(**params)))
            batch = self.client.messages.batches.create(requests=requests)
            state = {"batch_id": batch.id, "status": "submitted", "model": self.cfg["model"],
                     "created": datetime.now().isoformat(timespec="seconds"), "prompts": prompts}
            save_json(state_path, state)
            self.log(f"Submitted batch {batch.id} with {len(requests)} requests. Most batches finish within an "
                     f"hour. You can stop this script and run the same command later to collect the results.")

        batch_id = state["batch_id"]
        while True:
            batch = self.client.messages.batches.retrieve(batch_id)
            if batch.processing_status == "ended":
                break
            c = batch.request_counts
            self.log(f"  {datetime.now():%H:%M:%S} {batch.processing_status}: {c.processing} processing, "
                     f"{c.succeeded} succeeded, {c.errored} errored")
            time.sleep(poll_seconds)

        jobs_by_id = {j.id: j for j in self.jobs}
        for result in self.client.messages.batches.results(batch_id):   # any order: key by custom_id
            job = jobs_by_id.get(result.custom_id)
            if job is None or self.doc_path(job).exists():
                continue
            if result.result.type == "succeeded":
                self.handle_message(job, result.result.message, state["prompts"].get(job.id, ""), "batch")
            else:
                self.results["api_errors"] += 1
                self.log(f"  {job.id}: batch request {result.result.type}; it stays pending for the next run")
        state["status"] = "collected"
        save_json(state_path, state)

    # ------------------------------------------------------------ Claude Code agent mode (no API key)
    # The same plan and checks, but the documents are written by Claude Code subagents instead
    # of API calls: --export-tasks writes task files, the agents write <<<DOC id>>> files into
    # the staging folder, and --ingest checks them exactly like API responses.
    def _claims_path(self) -> Path:
        return self.work_dir / "agent_tasks" / "claimed.json"

    def _load_claims(self) -> dict:
        path = self._claims_path()
        return load_json(path) if path.exists() else {}

    def export_tasks(self, jobs: list[Job], batch_size: int, reclaim: bool = False) -> list[Path]:
        task_dir = self.work_dir / "agent_tasks"
        task_dir.mkdir(parents=True, exist_ok=True)
        claims = {} if reclaim else self._load_claims()
        jobs = [j for j in jobs if j.id not in claims]
        start = len(list(task_dir.glob("batch_*.txt")))
        written = []
        for b, i in enumerate(range(0, len(jobs), batch_size), start):
            chunk = jobs[i:i + batch_size]
            path = task_dir / f"batch_{b:03d}.txt"
            blocks = [f"TASK {j.id}\n{user_prompt(j, self.facts, self.attempts.get(j.id, (0, None))[1])}"
                      for j in chunk]
            path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
            for j in chunk:
                claims[j.id] = path.name
            written.append(path)
        save_json(self._claims_path(), claims)
        return written

    def ingest(self, staging_dir: Path, source_label: str) -> None:
        jobs_by_id = {j.id: j for j in self.jobs}
        claims = self._load_claims()
        done_dir = staging_dir / "ingested"
        reasons = Counter()
        for f in sorted(staging_dir.glob("*.txt")):
            raw = f.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
            parts = DOC_RE.split(raw)
            for doc_id, body in zip(parts[1::2], parts[2::2]):
                job = jobs_by_id.get(doc_id)
                if job is None:
                    self.log(f"  {f.name}: unknown document id {doc_id!r} (skipped)")
                    self.results["unknown_id"] += 1
                    continue
                if self.doc_path(job).exists():
                    self.results["duplicate"] += 1
                    continue
                text = clean_text(body)
                prompt = user_prompt(job, self.facts, self.attempts.get(job.id, (0, None))[1])
                problems, detected, unknown, n_words = check_document(text, job, self.facts, self.known_numbers)
                for p in problems:
                    reasons[p.split(" (")[0]] += 1
                self._store(job, text, problems, detected, unknown, n_words, prompt, "claude-code", source_label)
                claims.pop(doc_id, None)
            done_dir.mkdir(parents=True, exist_ok=True)
            f.replace(done_dir / f.name)
        save_json(self._claims_path(), claims)
        for reason, n in reasons.most_common():
            self.log(f"  rejected because {reason}: {n}")

    # ------------------------------------------------------------ preview
    def preview(self, todo: list[Job], mode: str, show: int = 2) -> float | None:
        type_counts = Counter(j.doc_type for j in self.jobs)
        cover = sorted(self.planned_counts.values())
        self.log(f"Plan: {len(self.jobs)} documents ({len(todo)} still to generate) from "
                 f"{len(self.facts)} facts; plan saved to {self.work_dir / 'plan.jsonl'}")
        for t, n in sorted(type_counts.items()):
            self.log(f"  {t:<16} {n:>5}")
        self.log(f"Planned mentions per fact: min {cover[0]}, median {statistics.median(cover):.0f}, max {cover[-1]}")
        for job in todo[:show]:
            self.log(f"\n--- example user prompt ({job.id}) ---\n{user_prompt(job, self.facts)}")
        if not todo:
            return 0.0
        sys_tok = len(self.system_text) / 4
        user_tok = statistics.mean(len(user_prompt(j, self.facts)) / 4 for j in todo)
        out_tok = statistics.mean(j.words * 1.4 for j in todo) + THINKING_GUESS.get(self.cfg.get("effort") or "", 600)
        self.log(f"\nSystem prompt ~{sys_tok:.0f} tokens (cached), user prompt ~{user_tok:.0f}, output ~{out_tok:.0f} "
                 f"per document including a rough thinking allowance.")
        self.log("Rough cost for the documents still to generate (estimate only; measure with --limit first):")
        estimate = None
        for model, p in PRICES.items():
            usd = len(todo) * (sys_tok * p[2] + user_tok * p[0] + out_tok * p[1]) / 1e6 + sys_tok * p[3] / 1e6
            marker = "  <- selected" if model == self.cfg["model"] else ""
            self.log(f"  {model:<18} live ~${usd:,.2f}   batch ~${usd / 2:,.2f}{marker}")
            if model == self.cfg["model"]:
                estimate = usd / 2 if mode == "batch" else usd
        return estimate


# ---------------------------------------------------------------------- main

def make_client(cfg: dict):
    try:
        import anthropic
    except ImportError:
        raise SystemExit("The anthropic package is missing: pip install anthropic")
    client = anthropic.Anthropic(max_retries=cfg["max_retries"])
    try:   # cheap pre-flight call: catches missing credentials or a wrong model id before any spending
        client.models.retrieve(cfg["model"])
    except anthropic.AuthenticationError:
        raise SystemExit("Authentication failed. Set ANTHROPIC_API_KEY or run `ant auth login`.")
    except anthropic.PermissionDeniedError:
        raise SystemExit("This API key is not allowed to use the API (permission denied).")
    except anthropic.NotFoundError:
        raise SystemExit(f"Model {cfg['model']!r} was not found for this account.")
    except anthropic.APIConnectionError:
        raise SystemExit("Could not reach the Anthropic API. Check the network connection.")
    except TypeError as e:   # raised by the SDK when no credentials can be found at all
        raise SystemExit(f"No Anthropic credentials found ({e}). Set ANTHROPIC_API_KEY or run `ant auth login`.")
    return client


def main(argv=None, client=None):
    setup_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/corpus_generation.yaml")
    ap.add_argument("--dry-run", action="store_true", help="show the plan, prompts and cost estimate; no API calls")
    ap.add_argument("--limit", type=int, help="generate at most this many documents in this run")
    ap.add_argument("--mode", choices=["sync", "batch"], default="sync",
                    help="sync: live requests in parallel; batch: Message Batches API, half price, asynchronous")
    ap.add_argument("--model")
    ap.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--n-documents", type=int)
    ap.add_argument("--max-attempts", type=int)
    ap.add_argument("--out-dir")
    ap.add_argument("--work-dir")
    ap.add_argument("--no-fallback", action="store_true", help="do not send the server-side refusal fallback")
    ap.add_argument("--poll-seconds", type=int, default=30)
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation before large runs")
    agent = ap.add_argument_group("Claude Code agent mode (documents written by Claude Code subagents, no API key)")
    agent.add_argument("--export-tasks", action="store_true",
                       help="write pending documents as task files to <work_dir>/agent_tasks/ (use --limit)")
    agent.add_argument("--batch-size", type=int, default=40, help="documents per task file")
    agent.add_argument("--reclaim", action="store_true", help="also export documents already handed out")
    agent.add_argument("--ingest", action="store_true",
                       help="check the agents' files in <work_dir>/staging/ and accept or reject each document")
    agent.add_argument("--source-label", default="claude-code-subagent (sonnet)",
                       help="model label recorded in the manifest for ingested documents")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(resolve(args.config).read_text(encoding="utf-8"))
    for key in ("model", "effort", "concurrency", "n_documents", "max_attempts", "out_dir", "work_dir"):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value
    cfg["no_fallback"] = args.no_fallback

    work_dir = resolve(cfg["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)
    log = Logger(work_dir / "generation.log") if not args.dry_run else print
    gen = CorpusGenerator(cfg, client=client, log=log)
    todo = gen.pending()
    if args.limit is not None:
        todo = todo[:args.limit]

    batch_in_flight = (work_dir / "batch_state.json").exists() and \
        load_json(work_dir / "batch_state.json").get("status") == "submitted"

    if args.export_tasks or args.ingest:
        log(f"=== generate_corpus {datetime.now().isoformat(timespec='seconds')} | Claude Code agent mode ===")
        if args.ingest:
            gen.ingest(work_dir / "staging", args.source_label)
            log(f"Ingested: {gen.results['accepted']} accepted, {gen.results['rejected']} rejected, "
                f"{gen.results['duplicate']} duplicates, {gen.results['unknown_id']} unknown ids")
        else:
            files = gen.export_tasks(todo, args.batch_size, args.reclaim)
            n = sum(1 for p in files for ln in p.read_text(encoding="utf-8").splitlines() if ln.startswith("TASK "))
            log(f"Exported {n} tasks in {len(files)} file(s): " + ", ".join(p.name for p in files))
        in_corpus = sum(1 for j in gen.jobs if gen.doc_path(j).exists())
        log(f"Corpus: {in_corpus}/{len(gen.jobs)} planned documents exist; {len(gen.pending())} still pending.")
        return

    log(f"=== generate_corpus {datetime.now().isoformat(timespec='seconds')} | model {cfg['model']} | "
        f"effort {cfg.get('effort')} | mode {args.mode} ===")
    estimate = gen.preview(todo, args.mode, show=2 if args.dry_run else 0)
    if args.dry_run:
        return
    if not todo and not (args.mode == "batch" and batch_in_flight):
        log("Nothing to generate: every planned document exists (or reached max_attempts).")
        return
    if not args.yes and len(todo) > 25 and not (args.mode == "batch" and batch_in_flight):
        cost_text = f", roughly ${estimate:,.2f}" if estimate is not None else ""
        try:
            answer = input(f"Generate {len(todo)} documents with {cfg['model']} ({args.mode} mode{cost_text})? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            log("Cancelled.")
            return

    gen.client = client or make_client(cfg)
    if gen.use_fallback and args.mode == "sync":
        log(f"Refusal fallback enabled (fallbacks='default', beta {FALLBACK_BETA}); disable with --no-fallback.")
    t0 = time.time()
    if args.mode == "sync":
        gen.run_sync(todo)
    else:
        gen.run_batch(todo, poll_seconds=args.poll_seconds)

    t = gen.usage.tokens
    cost = gen.usage.cost(cfg["model"], batch=args.mode == "batch")
    remaining = len(gen.pending())
    in_corpus = sum(1 for j in gen.jobs if gen.doc_path(j).exists())
    log(f"\nThis run: {gen.results['accepted']} accepted, {gen.results['rejected']} rejected drafts, "
        f"{gen.results['api_errors']} API errors, {time.time() - t0:.0f}s")
    log(f"Tokens: input {t['input']:,} | cache read {t['cache_read']:,} | cache write {t['cache_write']:,} | "
        f"output (incl. thinking) {t['output']:,}" + (f" | ~${cost:,.3f} (estimate)" if cost is not None else ""))
    log(f"Corpus: {in_corpus}/{len(gen.jobs)} planned documents exist; {remaining} still pending.")
    if remaining:
        log("Run the same command again to continue (rejected drafts are regenerated with feedback).")
    log("Next: python scripts/check_corpus.py")


if __name__ == "__main__":
    main()
