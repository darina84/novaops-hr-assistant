"""Measure search_knowledge_base on the project's questions and the lab's, scored the lab's way.

    python eval_harness.py --list                                 # the configs and question sets
    python eval_harness.py --set project --configs rerank_t06     # one config, the project's 16
    python eval_harness.py --set project --configs rerank_t06,filter_rerank_t06,rerank_top3
    python eval_harness.py --set lab --configs rerank_t06         # the lab's 17 (adds recall/complete/correct)
    python eval_harness.py --set both --configs rerank_t06

Before running, it prints how many model calls the run will make and waits for you to type
`go`. Nothing runs by default: you name the configs and the question set.

What each question goes through (Part 4's compare.py, with the project's tool in place of
its `retrieve`):
  1. search_knowledge_base(question, [question], caller): the chunks, best first.
     queries = [question]: there is no agent here to write split queries, so each question
     is its own single query. The reranker sees the question either way.
  2. answer(question, chunks): Part 2's answer step, the same for every config.
  3. Scores:
     - right_doc: the share of kept chunks from a file in the row's `sources` (no judge).
     - faithful, relevant: judges (every answered row).
     - recall, complete, correct: judges, only where the row has `key_facts` (the lab's 17).
     - cites: the answer cites a chunk it was given and none it wasn't (check_citations, in code).
     - refuse_ok: on rows with expect_refusal, did the answer decline (a judge).
     - calls, tokens, secs: what retrieving + answering cost per question. Calls count the
       chat calls and the embeddings (one per query), as compare.py does. Judges left out.

Who asks:
  - project_questions.jsonl: each row's `caller`.
  - eval_questions.jsonl: `employee` rows as Maya Cohen (E001), `manager` rows as Yael Romano (E018).

Each run is saved to runs/<time>-<set>.json (every question's chunks, answer and scores), so
a before/after comparison can be read back without paying for the run again.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "kb"))

from judges import context_recall, context_relevance, fact_check, faithfulness, refused  # noqa: E402
from retrieval import answer, check_citations  # noqa: E402
from search import Settings, retrieve  # noqa: E402

DATA = ROOT / "data"
RUNS = ROOT / "runs"

QUESTION_SETS = {
    "project": DATA / "project_questions.jsonl",   # 16, each with a caller; no key_facts
    "lab": DATA / "eval_questions.jsonl",          # 17, each with an audience and key_facts
}
LAB_CALLERS = {"employee": "E001", "manager": "E018"}

# The candidate pipelines. Every one keeps the access filter (it is not a setting) and the
# reranker (search_knowledge_base always reranks); they differ in the subject filter, how
# wide the search is, and the cut.
CONFIGS = {
    "rerank_t06":        Settings(),                                     # the default: lab's Part 4 winner
    "rerank_top3":       Settings(cut="top_k", top_k=3),                 # fixed cut of 3
    "rerank_top5":       Settings(cut="top_k", top_k=5),                 # fixed cut of 5
    "filter_rerank_t06": Settings(use_subjects=True),                    # + planner's subject filter
    "wide20_t06":        Settings(retrieve_n=20),                        # 20 candidates, then >= 0.6
}


def load_questions(name: str) -> list[dict]:
    rows = [json.loads(line) for line in QUESTION_SETS[name].read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        row["set"] = name
        row["caller"] = row.get("caller") or LAB_CALLERS[row["audience"]]
    return rows


# ── The count, before anything runs ────────────────────────────────────────────

def calls_for(q: dict, settings: Settings) -> tuple[int, int]:
    """(pipeline calls, judge calls) one question makes in one config, at the least. A
    judge that gets an unusable reply asks once more, and a free-tier refusal (429) is
    retried, so a run can make a few more than this."""
    pipeline = 1 + 1 + 1 + (1 if settings.use_subjects else 0)   # embedding + rerank + answer (+ planner)
    if q["expect_refusal"]:
        judges = 1                                                # refused
    else:
        judges = 2 + (2 if q.get("key_facts") else 0)             # faithful + relevant (+ recall + fact_check)
    return pipeline, judges


def estimate(sets: dict[str, list[dict]], configs: list[str]) -> int:
    print("\nThe run:")
    total_pipeline = total_judges = 0
    for set_name, questions in sets.items():
        for config in configs:
            p = j = 0
            for q in questions:
                qp, qj = calls_for(q, CONFIGS[config])
                p, j = p + qp, j + qj
            total_pipeline, total_judges = total_pipeline + p, total_judges + j
            print(f"  {set_name:8} × {config:18} {len(questions):>3} questions · {p:>4} pipeline calls "
                  f"(embeddings included) + {j:>4} judge calls = {p + j:>4}")
    total = total_pipeline + total_judges
    chat = total - sum(len(qs) for qs in sets.values()) * len(configs)   # embeddings are not chat calls
    print(f"  TOTAL: {total} model calls ({chat} chat calls + "
          f"{total - chat} embedding calls), at the least.")
    # The lab's measured pace on the free tier: Part 4 made ~485 calls in about an hour.
    print(f"  At the lab's free-tier pace (~485 calls an hour) that is roughly {total / 485 * 60:.0f} minutes.")
    return total


def confirm() -> bool:
    try:
        return input("\nType 'go' to start (anything else cancels): ").strip().lower() == "go"
    except (EOFError, KeyboardInterrupt):
        return False


# ── One question, one config ───────────────────────────────────────────────────

def run_question(q: dict, settings: Settings) -> dict:
    start = time.perf_counter()
    chunks, stats = retrieve(q["question"], [q["question"]], q["caller"], settings)
    ans, answer_tokens = answer(q["question"], chunks)
    seconds = time.perf_counter() - start

    row = {
        "id": q["id"], "caller": q["caller"], "audience": stats.audience, "subjects": stats.subjects,
        "chunks": [{"label": c["label"], "score": c["score"]} for c in chunks], "answer": ans,
        "n_chunks": len(chunks), "seconds": seconds,
        "calls": stats.model_calls + stats.embedding_calls + 1,
        "tokens": stats.prompt_tokens + answer_tokens,
        "right_doc": None, "faithfulness": None, "context_relevance": None, "context_recall": None,
        "completeness": None, "correctness": None, "citations": None, "refusal_ok": None,
    }
    if q["expect_refusal"]:
        row["refusal_ok"] = 1.0 if refused(ans, q["question"]) else 0.0
        return row

    texts = [c["text"] for c in chunks]
    row["right_doc"] = sum(c["source"] in q["sources"] for c in chunks) / len(chunks) if chunks else 0.0
    row["faithfulness"], _ = faithfulness(q["question"], texts, ans)
    row["context_relevance"], _ = context_relevance(q["question"], texts)
    if q.get("key_facts"):
        row["context_recall"], _ = context_recall(q["question"], q["key_facts"], texts)
        facts = fact_check(q["question"], q["key_facts"], ans)
        if facts:
            row["completeness"], row["correctness"] = facts["complete"], facts["correct"]
    used, invented = check_citations(ans, chunks)
    row["citations"] = 1.0 if used and not invented else 0.0
    row["invented_citations"] = sorted(invented)
    return row


def fmt(x: float | None) -> str:
    return " -- " if x is None else f"{x:.2f}"


def print_row(r: dict) -> None:
    if r["refusal_ok"] is not None:
        verdict = "refused OK" if r["refusal_ok"] else "ANSWERED (bad)"
        print(f"  {r['id']:16} {r['caller']} n={r['n_chunks']:<2} refusal expected -> {verdict}", flush=True)
        return
    print(f"  {r['id']:16} {r['caller']} n={r['n_chunks']:<2} right_doc={r['right_doc']:.2f} "
          f"faith={fmt(r['faithfulness'])} rel={fmt(r['context_relevance'])} recall={fmt(r['context_recall'])} "
          f"complete={fmt(r['completeness'])} correct={fmt(r['correctness'])} cites={r['citations']:.0f}"
          + (f" invented={r['invented_citations']}" if r.get("invented_citations") else ""), flush=True)


# ── The table: compare.py's report, one per question set ───────────────────────

COLUMNS = [  # (heading, key, width, format, judged?)
    ("chunks", "n_chunks", 6, ".1f", False), ("right_doc", "right_doc", 9, ".2f", True),
    ("faithful", "faithfulness", 8, ".2f", True), ("relevant", "context_relevance", 8, ".2f", True),
    ("recall", "context_recall", 6, ".2f", True), ("complete", "completeness", 8, ".2f", True),
    ("correct", "correctness", 7, ".2f", True), ("cites", "citations", 5, ".2f", True),
    ("refuse_ok", "refusal_ok", 9, ".2f", True), ("calls", "calls", 5, ".1f", False),
    ("tokens", "tokens", 6, ",.0f", False), ("secs", "seconds", 5, ".1f", False),
]


def mean(xs: list) -> float:
    present = [x for x in xs if x is not None]
    return sum(present) / len(present) if present else float("nan")


def count(xs: list) -> str:
    return f"{sum(x is not None for x in xs)}/{len(xs)}"


def report(set_name: str, n_questions: int, results: dict[str, list[dict]]) -> None:
    header = f"{'config':18} " + " ".join(f"{h:>{w}}" for h, _, w, _, _ in COLUMNS)
    print("\n" + "=" * len(header))
    print(f"{set_name.upper()} QUESTIONS ({n_questions}) — averages, cost per question (judges left out)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for config, rows in results.items():
        print(f"{config:18} " + " ".join(f"{mean([r[k] for r in rows]):>{w}{f}}" for _, k, w, f, _ in COLUMNS))
        print(f"{'  scored':18} " + " ".join(f"{count([r[k] for r in rows]) if j else '':>{w}}"
                                            for _, k, w, _, j in COLUMNS))
    if set_name == "project":
        print("recall, complete and correct are 'nan' here: the project's questions carry no key_facts.")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--set", choices=["project", "lab", "both"], help="which question set to run")
    parser.add_argument("--configs", help="comma-separated config names (see --list)")
    parser.add_argument("--only", help="comma-separated question ids, to run a few rows")
    parser.add_argument("--list", action="store_true", help="print the configs and question sets, then exit")
    args = parser.parse_args()

    if args.list or not (args.set and args.configs):
        print("Configs:")
        for name, s in CONFIGS.items():
            print(f"  {name:18} use_subjects={s.use_subjects} retrieve_n={s.retrieve_n} cut={s.cut} "
                  + (f"min_score={s.min_score}" if s.cut == "threshold" else f"top_k={s.top_k}"))
        print("Question sets: " + ", ".join(f"{n} ({len(load_questions(n))})" for n in QUESTION_SETS) + ", both")
        if not args.list:
            print("\nName both: --set <project|lab|both> --configs <name[,name...]>")
        return

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    unknown = [c for c in configs if c not in CONFIGS]
    if unknown:
        raise SystemExit(f"Unknown config(s): {', '.join(unknown)}. Known: {', '.join(CONFIGS)}")
    set_names = list(QUESTION_SETS) if args.set == "both" else [args.set]
    sets = {name: load_questions(name) for name in set_names}
    if args.only:
        wanted = {i.strip() for i in args.only.split(",")}
        sets = {n: [q for q in qs if q["id"] in wanted] for n, qs in sets.items()}
        sets = {n: qs for n, qs in sets.items() if qs}
        if not sets:
            raise SystemExit(f"No question matches --only {args.only}")

    estimate(sets, configs)
    if not confirm():
        print("Cancelled: nothing was run.")
        return

    RUNS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for set_name, questions in sets.items():
        results: dict[str, list[dict]] = {}
        for config in configs:
            print(f"\n=== {set_name} · {config} ===")
            rows = []
            for q in questions:
                r = run_question(q, CONFIGS[config])
                print_row(r)
                rows.append(r)
            results[config] = rows
        report(set_name, len(questions), results)
        out = RUNS / f"{stamp}-{set_name}.json"
        out.write_text(json.dumps({"set": set_name, "configs": {c: vars(CONFIGS[c]) for c in configs},
                                   "results": results}, indent=2), encoding="utf-8")
        print(f"Saved: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
