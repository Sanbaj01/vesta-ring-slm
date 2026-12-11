#!/usr/bin/env python
"""Research question: how does factual recall emerge during pretraining?

First evaluate every saved snapshot:

    python scripts/evaluate.py --ckpt "~/slm-runs/pretrain_snapshots/step_*" --out-dir results/eval_snapshots

then run this script. It reads those per-snapshot outputs (it does not need the
snapshots themselves) and writes, into the same folder:

    emergence.csv               one row per cloze probe / question: when it was learned, how often it flipped
    emergence_summary.json      the numbers quoted in the report
    recall_vs_step.png          cloze and QA accuracy (top) and validation loss (bottom) against step
    recall_by_frequency.png     cloze accuracy for rare, medium and frequent facts against step
    cloze_heatmap.png           right/wrong for every cloze probe at every snapshot
    emergence_vs_frequency.png  step at which each cloze fact is learned against its training-document count

"Learned step" = the first snapshot from which an item stays correct up to the last snapshot.
"Training documents" for a fact = training-split documents that match the fact's KB keywords
(the same test check_corpus.py uses for coverage).
"Frame count" for a cloze probe = how often the last two words of the probe prompt are followed,
within 15 characters, by an accepted answer in the training text. It asks whether the corpus ever
states the fact in the same word order as the probe.
"Frame precision" = frame count / all occurrences of those two words: roughly P(answer | the two
words just before it). It is low when the same words introduce several different facts
("... Permit costs" is followed by three different prices).

Note: the frame measures were defined after looking at which probes failed, so treat their
correlations as exploratory, not as a pre-registered test.
"""

import argparse
import csv
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
import matplotlib.ticker  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from slm.common import load_corpus_docs, load_json, read_jsonl, resolve, save_json, setup_stdout  # noqa: E402
from slm.kb import load_kb  # noqa: E402
from slm.metrics import keyword_match  # noqa: E402

# Reference chart palette (light mode): categorical slots 1-3, an ordinal blue ramp, and chart ink.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RAMP = ["#86b6ef", "#2a78d6", "#104281"]  # rare -> frequent
SURFACE, INK, INK2, MUTED, GRID, EMPTY = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#e9e8e3"


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold", "legend.frameon": False,
    })


def learned_step(vec, steps):
    for k in range(len(vec)):
        if all(vec[k:]):
            return steps[k]
    return None


def first_correct(vec, steps):
    return next((s for v, s in zip(vec, steps) if v), None)


def rankdata(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x, y, n_perm=10000, seed=0):
    """Spearman rank correlation with a two-sided permutation p-value."""
    rx, ry = np.array(rankdata(x)), np.array(rankdata(y))
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    null = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_perm)])
    p = float((np.sum(np.abs(null) >= abs(rho)) + 1) / (n_perm + 1))
    return rho, p


def median_or_none(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def first_step_reaching(steps, values, threshold):
    return next((s for s, v in zip(steps, values) if v >= threshold), None)


def frame_stats(prompt, accept, text, n_words=2, gap=15):
    """(hits, total): occurrences of the prompt's last n_words followed (within `gap` chars, same line)
    by an accepted answer, and all occurrences of those words."""
    words = re.findall(r"\S+", prompt)[-n_words:]
    frame = r"\s+".join(re.escape(w) for w in words)
    answers = "|".join(re.escape(a) for a in accept)
    hits = len(re.findall(frame + r"[^\n]{0,%d}?(?:%s)" % (gap, answers), text, flags=re.I))
    return hits, len(re.findall(frame, text, flags=re.I))


def main():
    setup_stdout()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snap-dir", default="results/eval_snapshots")
    ap.add_argument("--sft-summary", default="results/eval/summary.json",
                    help="evaluate.py summary that contains the fine-tuned checkpoint (label 'sft')")
    ap.add_argument("--kb", default="data/kb/knowledge_base.yaml")
    ap.add_argument("--corpus-dir", default="data/corpus")
    ap.add_argument("--splits", default="data/processed/splits.json")
    args = ap.parse_args()
    style()

    snap_dir = resolve(args.snap_dir)
    rows = sorted(load_json(snap_dir / "summary.json"), key=lambda r: int(r["step"]))
    steps = [int(r["step"]) for r in rows]
    cloze = {r["label"]: read_jsonl(snap_dir / r["label"] / "cloze_outputs.jsonl") for r in rows}
    qa = {r["label"]: read_jsonl(snap_dir / r["label"] / "qa_outputs.jsonl") for r in rows}
    labels = [r["label"] for r in rows]
    print(f"{len(steps)} snapshots, steps {steps[0]}..{steps[-1]}")

    # Training-document count per fact ---------------------------------------------------
    kb = load_kb(resolve(args.kb))
    train_ids = set(load_json(resolve(args.splits))["train"])
    train_docs = [d for d in load_corpus_docs(resolve(args.corpus_dir)) if d.doc_id in train_ids]
    freq = {f["id"]: sum(keyword_match(d.text, f.get("keywords", [])) for d in train_docs) for f in kb["facts"]}
    statement = {f["id"]: f.get("statement", "") for f in kb["facts"]}
    print(f"{len(train_docs)} training documents; fact frequency {min(freq.values())}..{max(freq.values())} docs")
    train_text = "\n".join(d.text for d in train_docs)

    # Per-item trajectories ----------------------------------------------------------------
    items = []
    for task, outs in (("cloze", cloze), ("qa", qa)):
        first = outs[labels[0]]
        for j, it in enumerate(first):
            vec = [bool(outs[lb][j]["correct"]) for lb in labels]
            hits, total = (frame_stats(it["prompt"], it.get("accept") or [it["answer"]], train_text)
                           if task == "cloze" else ("", ""))
            items.append({
                "task": task, "id": it["id"], "fact_id": it["fact_id"],
                "phrasing": it.get("phrasing", "") if task == "qa" else "",
                "train_docs": freq.get(it["fact_id"], 0),
                "frame_count": hits,
                "frame_total": total,
                "frame_precision": (round(hits / total, 3) if total else 0.0) if task == "cloze" else "",
                "first_correct_step": first_correct(vec, steps),
                "learned_step": learned_step(vec, steps),
                "flips": sum(vec[k] != vec[k - 1] for k in range(1, len(vec))),
                "final_correct": vec[-1],
                "trajectory": "".join("1" if v else "0" for v in vec),
            })
    with open(snap_dir / "emergence.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)

    def subset(task, phrasing=None):
        return [i for i in items if i["task"] == task and (phrasing is None or i["phrasing"] == phrasing)]

    groups = {"cloze": subset("cloze"), "qa_standard": subset("qa", "standard"), "qa_novel": subset("qa", "novel")}
    report = {"steps": steps, "train_documents": len(train_docs), "groups": {}}
    for name, its in groups.items():
        ever = [i for i in its if i["first_correct_step"] is not None]
        report["groups"][name] = {
            "n": len(its),
            "learned_by_end": sum(i["learned_step"] is not None for i in its),
            "median_learned_step": median_or_none([i["learned_step"] for i in its]),
            "ever_correct": len(ever),
            "correct_then_wrong_at_end": sum(not i["final_correct"] for i in ever),
            "mean_flips": round(statistics.mean(i["flips"] for i in its), 2),
            "items_with_3plus_flips": sum(i["flips"] >= 3 for i in its),
        }

    metric_cols = ["cloze_acc", "qa_acc", "qa_acc_standard", "qa_acc_novel", "qa_f1", "val_loss"]
    curves = {c: [float(r[c]) for r in rows] for c in metric_cols if c in rows[0]}
    report["curves"] = curves
    final = {c: v[-1] for c, v in curves.items()}
    # Checkpoint-to-checkpoint spread once validation loss has flattened (last 10 snapshots)
    tail = slice(max(0, len(steps) - 10), len(steps))
    report["plateau"] = {"steps": steps[tail]}
    for c in ("cloze_acc", "qa_acc", "qa_acc_standard", "qa_acc_novel", "val_loss"):
        v = curves[c][tail]
        report["plateau"][c] = {"mean": round(statistics.mean(v), 4), "sd": round(statistics.stdev(v), 4),
                                "min": min(v), "max": max(v)}
    report["emergence_points"] = {
        c: {"half_of_final": first_step_reaching(steps, curves[c], 0.5 * final[c]),
            "90pct_of_final": first_step_reaching(steps, curves[c], 0.9 * final[c])}
        for c in ("cloze_acc", "qa_acc_standard", "qa_acc_novel")
    }

    # Frequency vs. learning step (cloze: one probe per fact; C-F37b shares F37) --------------
    cz = groups["cloze"]
    big = 10 ** 9
    x = [i["train_docs"] for i in cz]
    y = [i["learned_step"] if i["learned_step"] is not None else big for i in cz]
    rho, p = spearman(x, y)
    report["frequency_vs_learned_step"] = {"spearman_rho": round(rho, 3), "permutation_p": round(p, 4),
                                           "n": len(cz), "not_learned_treated_as": "later than every snapshot"}
    fx = [i["frame_count"] for i in cz]
    rho_f, p_f = spearman(fx, y)
    learned = [i for i in cz if i["learned_step"] is not None]
    never = [i for i in cz if i["learned_step"] is None]
    report["frame_count_vs_learned_step"] = {
        "spearman_rho": round(rho_f, 3), "permutation_p": round(p_f, 4),
        "never_learned": {i["id"]: i["frame_count"] for i in never},
        "learned_min_frame_count": min(i["frame_count"] for i in learned) if learned else None,
        "probes_with_zero_frame_count": sum(i["frame_count"] == 0 for i in cz),
        "zero_frame_count_and_learned": sum(i["frame_count"] == 0 and i["learned_step"] is not None for i in cz),
    }
    px = [i["frame_precision"] for i in cz]
    rho_p, p_p = spearman(px, y)
    rho_pl, p_pl = spearman([i["frame_precision"] for i in learned], [i["learned_step"] for i in learned])
    report["frame_precision_vs_learned_step"] = {
        "all_probes": {"spearman_rho": round(rho_p, 3), "permutation_p": round(p_p, 4), "n": len(cz)},
        "learned_probes_only": {"spearman_rho": round(rho_pl, 3), "permutation_p": round(p_pl, 4),
                                "n": len(learned)},
    }
    for name in ("qa_standard", "qa_novel"):
        its = groups[name]
        r2, p2 = spearman([i["train_docs"] for i in its],
                          [i["learned_step"] if i["learned_step"] is not None else big for i in its])
        report["frequency_vs_learned_step_" + name] = {"spearman_rho": round(r2, 3), "permutation_p": round(p2, 4)}

    # Frequency terciles (by fact)
    fact_ids = sorted({i["fact_id"] for i in cz}, key=lambda f: freq[f])
    thirds = [fact_ids[: len(fact_ids) // 3], fact_ids[len(fact_ids) // 3: 2 * len(fact_ids) // 3],
              fact_ids[2 * len(fact_ids) // 3:]]
    tercile_info = []
    for name, fids in zip(("rare", "medium", "frequent"), thirds):
        its = [i for i in cz if i["fact_id"] in fids]
        acc = [statistics.mean(int(i["trajectory"][k]) for i in its) for k in range(len(steps))]
        tercile_info.append({
            "name": name, "facts": len(fids), "probes": len(its),
            "docs_min": min(freq[f] for f in fids), "docs_max": max(freq[f] for f in fids),
            "median_learned_step": median_or_none([i["learned_step"] for i in its]),
            "not_learned": sum(i["learned_step"] is None for i in its),
            "acc_by_step": [round(a, 3) for a in acc],
            "qa_standard_final_acc": round(statistics.mean(
                i["final_correct"] for i in groups["qa_standard"] if i["fact_id"] in fids), 3),
            "qa_novel_final_acc": round(statistics.mean(
                i["final_correct"] for i in groups["qa_novel"] if i["fact_id"] in fids), 3),
        })
    report["frequency_terciles"] = tercile_info

    # Cloze vs. QA (standard wording) per fact
    cl_by_fact = {}
    for i in cz:
        cl_by_fact.setdefault(i["fact_id"], i["learned_step"])
    lag = {"cloze_first": 0, "same_step": 0, "qa_first": 0, "qa_never": 0, "neither": 0, "cloze_never_qa_yes": 0}
    for i in groups["qa_standard"]:
        c, q = cl_by_fact.get(i["fact_id"]), i["learned_step"]
        if c is None and q is None:
            lag["neither"] += 1
        elif q is None:
            lag["qa_never"] += 1
        elif c is None:
            lag["cloze_never_qa_yes"] += 1
        elif c < q:
            lag["cloze_first"] += 1
        elif c == q:
            lag["same_step"] += 1
        else:
            lag["qa_first"] += 1
    report["cloze_vs_qa_standard_by_fact"] = lag

    # Fine-tuned endpoint (optional)
    sft_path = resolve(args.sft_summary)
    sft = None
    if sft_path.exists():
        sft = next((r for r in load_json(sft_path) if r.get("stage") == "sft" or r["label"] == "sft"), None)
        report["sft_endpoint"] = {c: sft.get(c) for c in metric_cols} if sft else None
        sft_qa_path = sft_path.parent / sft["label"] / "qa_outputs.jsonl" if sft else None
        if sft_qa_path and sft_qa_path.exists():
            sft_ok = {o["id"]: bool(o["correct"]) for o in read_jsonl(sft_qa_path)}
            qa_items = [i for i in items if i["task"] == "qa" and i["id"] in sft_ok]
            cats = {"stable_by_end_of_pretraining": lambda i: i["learned_step"] is not None,
                    "sometimes_correct_not_stable": lambda i: i["learned_step"] is None and "1" in i["trajectory"],
                    "never_correct_in_pretraining": lambda i: "1" not in i["trajectory"]}
            by_traj = {}
            for name, pred in cats.items():
                its = [i for i in qa_items if pred(i)]
                by_traj[name] = {"n": len(its), "sft_acc": round(statistics.mean(sft_ok[i["id"]] for i in its), 3)
                                 if its else None}
            report["sft_acc_by_pretraining_trajectory"] = by_traj
    save_json(snap_dir / "emergence_summary.json", report)

    # ---------------------------------------------------------------- figures
    # 1. recall and loss against step (two panels, one y-scale each)
    fig, (ax, axl) = plt.subplots(2, 1, figsize=(7, 5.4), dpi=200, sharex=True,
                                  gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12})
    series = [("cloze_acc", "Cloze fact probes", BLUE, "o"),
              ("qa_acc_standard", "QA, standard wording", ORANGE, "s"),
              ("qa_acc_novel", "QA, novel wording", AQUA, "D")]
    x_sft = steps[-1] + 230
    ends = {col: 100 * curves[col][-1] for col, *_ in series}
    for col, name, color, mk in series:
        vals = [100 * v for v in curves[col]]
        ax.plot(steps, vals, color=color, linewidth=2, marker=mk, markersize=4.5,
                markeredgecolor=SURFACE, markeredgewidth=0.8, label=name, zorder=3)
        # nudge end labels apart when two series finish close together
        others = [v for c, v in ends.items() if c != col and abs(v - vals[-1]) < 5]
        dy = 0 if not others else (5 if vals[-1] >= max(others) else -5)
        ax.annotate(f"{vals[-1]:.0f}%", (steps[-1], vals[-1]), xytext=(5, dy), textcoords="offset points",
                    va="center", fontsize=8, color=INK2)
        if sft and sft.get(col) is not None:
            v = 100 * float(sft[col])
            ax.plot([x_sft], [v], marker=mk, markersize=8, color=color, markeredgecolor=SURFACE,
                    markeredgewidth=1, zorder=4)
            ax.annotate(f"{v:.0f}%", (x_sft, v), xytext=(7, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK2)
    if sft:
        for a in (ax, axl):
            a.axvspan(steps[-1] + 110, x_sft + 160, color=EMPTY, zorder=0, linewidth=0)
        ax.text(x_sft + 25, 3, "after\nfine-tuning", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Fact recall during pretraining (greedy decoding, frozen sets)", loc="left")
    ax.grid(axis="y")
    ax.legend(loc="lower right", bbox_to_anchor=(0.86, 0.02), fontsize=8, facecolor=SURFACE, frameon=True,
              edgecolor=SURFACE, framealpha=1)
    loss = curves["val_loss"]
    axl.plot(steps, loss, color=INK2, linewidth=2, marker="o", markersize=3.5, markeredgecolor=SURFACE, zorder=3)
    if sft and sft.get("val_loss") is not None:
        axl.plot([x_sft], [float(sft["val_loss"])], marker="o", markersize=7, color=INK2, markeredgecolor=SURFACE)
        axl.annotate(f"{float(sft['val_loss']):.2f}", (x_sft, float(sft["val_loss"])), xytext=(7, 0),
                     textcoords="offset points", va="center", fontsize=8, color=INK2)
    axl.annotate(f"{loss[-1]:.2f}", (steps[-1], loss[-1]), xytext=(5, 4), textcoords="offset points",
                 fontsize=8, color=INK2)
    axl.set_ylabel("Val loss")
    axl.set_xlabel("Pretraining step")
    axl.grid(axis="y")
    axl.set_xlim(-60, x_sft + 160)
    axl.set_xticks([s for s in steps if s % 400 == 0])
    fig.savefig(snap_dir / "recall_vs_step.png", bbox_inches="tight")
    plt.close(fig)

    # 2. cloze accuracy by fact-frequency tercile
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
    for t, color, mk in zip(tercile_info, RAMP, ("o", "s", "D")):
        name = f"{t['name']} facts ({t['docs_min']}-{t['docs_max']} training docs)"
        vals = [100 * a for a in t["acc_by_step"]]
        ax.plot(steps, vals, color=color, linewidth=2, marker=mk, markersize=4.5,
                markeredgecolor=SURFACE, markeredgewidth=0.8, label=name, zorder=3)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Pretraining step")
    ax.set_ylabel("Cloze accuracy (%)")
    ax.set_title("Cloze recall by how often a fact appears in the training documents", loc="left")
    ax.grid(axis="y")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(snap_dir / "recall_by_frequency.png", bbox_inches="tight")
    plt.close(fig)

    # 3. heatmap: probes x snapshots, sorted by learned step
    order = sorted(cz, key=lambda i: (i["learned_step"] if i["learned_step"] is not None else big,
                                      i["first_correct_step"] if i["first_correct_step"] is not None else big))
    mat = np.array([[int(c) for c in i["trajectory"]] for i in order])
    fig, ax = plt.subplots(figsize=(7, 7.6), dpi=200)
    ax.imshow(mat, aspect="auto", cmap=ListedColormap([EMPTY, BLUE]), vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(np.arange(-0.5, len(steps)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(0, len(steps), 2), [str(steps[k]) for k in range(0, len(steps), 2)], fontsize=7)
    ax.set_yticks(range(len(order)),
                  [f"{i['id'][2:]}  {statement[i['fact_id']][:46]}" for i in order], fontsize=6)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel("Pretraining step")
    ax.set_title("Cloze probes: correct (blue) or wrong (grey) at each snapshot", loc="left")
    fig.savefig(snap_dir / "cloze_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # 4. learned step against (a) documents mentioning the fact, (b) frame count
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), dpi=200, sharey=True, gridspec_kw={"wspace": 0.08})
    never_y = steps[-1] + 250
    ys = [i["learned_step"] if i["learned_step"] is not None else never_y for i in cz]
    panels = [(axes[0], [i["train_docs"] for i in cz], "Training documents that mention the fact",
               rho, p, "log"),
              (axes[1], [i["frame_precision"] for i in cz], "Share of the probe's last two words in the\n"
               "training text that are followed by the answer", rho_p, p_p, "linear")]
    for ax, xs, xlabel, r_, p_, scale in panels:
        ax.scatter(xs, ys, s=42, color=BLUE, edgecolor=SURFACE, linewidth=1, zorder=3)
        # label late / never-learned probes; probes that share a point get one combined label
        spots = {}
        for i, xv, yv in zip(cz, xs, ys):
            if i["learned_step"] is None or i["learned_step"] >= 1000:
                spots.setdefault((xv, yv), []).append(i["id"][2:])
        for (xv, yv), names in spots.items():
            ax.annotate(", ".join(names), (xv, yv), xytext=(6, 4), textcoords="offset points",
                        fontsize=7, color=INK2)
        ax.axhline(steps[-1] + 125, color=GRID, linewidth=1)
        if scale == "linear":
            ax.set_xlim(-0.05, 1.12)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        else:
            ax.set_xscale("log")
            ax.set_xticks([50, 100, 200, 400], ["50", "100", "200", "400"])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel(xlabel)
        p_txt = "p < 0.001" if p_ < 0.001 else f"p = {p_:.3f}"
        ax.set_title(f"Spearman rho = {r_:.2f}, permutation {p_txt}", loc="left", fontsize=9,
                     fontweight="normal", color=INK2)
        ax.grid(alpha=1)
    axes[0].set_yticks([s for s in steps if s % 400 == 0] + [never_y],
                       [str(s) for s in steps if s % 400 == 0] + ["not learned"])
    axes[0].set_ylabel("Step from which the probe stays correct")
    fig.suptitle("When is a cloze fact learned? Local predictability matters, mention count does not",
                 x=0.125, ha="left", fontsize=10.5, fontweight="bold", color=INK, y=1.02)
    fig.savefig(snap_dir / "emergence_vs_frequency.png", bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- console summary
    print("\nAccuracy by step:")
    print("  step  cloze  qa_std  qa_nov  val_loss")
    for k, s in enumerate(steps):
        print(f"  {s:>4}  {curves['cloze_acc'][k]:.3f}  {curves['qa_acc_standard'][k]:.3f}   "
              f"{curves['qa_acc_novel'][k]:.3f}   {curves['val_loss'][k]:.3f}")
    for name, g in report["groups"].items():
        print(f"{name}: {g}")
    print("emergence points:", report["emergence_points"])
    print(f"frequency vs learned step (cloze): rho {rho:.3f}, p {p:.4f}")
    print("frame count vs learned step (cloze):", report["frame_count_vs_learned_step"])
    print("frame precision vs learned step (cloze):", report["frame_precision_vs_learned_step"])
    print("plateau (last 10 snapshots):", report["plateau"])
    for name in ("qa_standard", "qa_novel"):
        print(f"frequency vs learned step ({name}):", report["frequency_vs_learned_step_" + name])
    for t in tercile_info:
        print(f"tercile {t['name']}: docs {t['docs_min']}-{t['docs_max']}, median learned {t['median_learned_step']}, "
              f"not learned {t['not_learned']}, final cloze {t['acc_by_step'][-1]}, "
              f"QA std {t['qa_standard_final_acc']}, QA novel {t['qa_novel_final_acc']}")
    print("cloze vs QA standard per fact:", lag)
    print(f"\nWrote {snap_dir / 'emergence.csv'}, emergence_summary.json and 4 figures")


if __name__ == "__main__":
    main()
