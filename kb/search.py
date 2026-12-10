"""search_knowledge_base: the HR-Onboarding assistant's retrieval tool.

A question in, the chunks that answer it out: only those the caller may read, best
first, each with its [corpus/file #n] label ready to cite. No model answer inside: the
agent that calls this answers from the chunks.

Built from the Lesson 7 lab, not from scratch. The shape is Part 4's `retrieve`
(code/04-compare/compare.py), with two things added: a caller and a list of queries.

    1. Who is asking   audience_for(caller_id)        people.py   (Part 2, always on)
    2. Plan            plan_subjects(question)        planner.py  (Part 2, a setting)
    3. Search          knn_search per query           retrieval.py (Part 2: filtered k-NN)
    4. Merge           each chunk once                Lesson 6's split search
    5. Rerank          rerank_all(question, pool)     reranker.py (Part 3)
    6. Cut             >= 0.6 (at least one), or top k            (Part 3, a setting)

The access filter always runs INSIDE the vector search: an employee's k-NN never
visits a manager-only chunk, so no setting can leak one.

    python kb/search.py                     # the demo: an employee and a manager ask about an offer letter
"""
from dataclasses import dataclass, field

from client import opensearch_client
from people import audience_for
from planner import plan_subjects
from reranker import rerank_all
from retrieval import knn_search, label


@dataclass(frozen=True)
class Settings:
    """What can be switched per call. The defaults are the lab's measured winner
    (Part 4): no subject filter, rerank, keep every chunk scoring >= 0.6."""
    use_subjects: bool = False   # the planner's subject filter (one extra model call)
    retrieve_n: int = 10         # candidates per query, before reranking
    cut: str = "threshold"       # "threshold" (>= min_score, at least one) or "top_k"
    min_score: float = 0.6
    top_k: int = 3               # used when cut == "top_k"


DEFAULT_SETTINGS = Settings()


@dataclass
class Stats:
    """What one call cost and did: for the evaluation's cost-per-question table."""
    audience: str = ""
    subjects: list[str] | None = None
    queries: list[str] = field(default_factory=list)
    pool: int = 0                # unique chunks the reranker scored
    model_calls: int = 0         # chat calls (planner, reranker); embeddings are counted apart
    embedding_calls: int = 0
    prompt_tokens: int = 0       # the chat calls' prompt tokens


_client = None


def _opensearch():
    """One client per process: resolving the endpoint is a control-plane call."""
    global _client
    if _client is None:
        _client = opensearch_client()
    return _client


def retrieve(question: str, queries: list[str] | None, caller_id: str,
             settings: Settings = DEFAULT_SETTINGS) -> tuple[list[dict], Stats]:
    """The full pipeline, returning the kept chunks AND what it cost (Stats).
    search_knowledge_base is this without the Stats."""
    # Lesson 6's split search: the agent writes one query per topic. No queries (or only
    # blank ones) falls back to the question itself, so the function never searches nothing.
    queries = list(dict.fromkeys(q.strip() for q in (queries or []) if q and q.strip())) or [question]
    stats = Stats(queries=queries)

    # 1. Who is asking: from the records, never from the question. Unknown ids fail closed.
    stats.audience = audience_for(caller_id)

    # 2. Plan: which subjects to search. Fails open: an empty plan means no subject filter.
    subjects = None
    if settings.use_subjects:
        planned, plan_tokens = plan_subjects(question)
        subjects = planned or None
        stats.subjects = planned
        stats.model_calls += 1
        stats.prompt_tokens += plan_tokens

    # 3 + 4. One filtered k-NN per query; merge, each chunk once (two queries can find
    # the same chunk). The label is the chunk's identity: corpus/file #n is unique.
    pool, seen = [], set()
    for query in queries:
        hits = knn_search(_opensearch(), query, stats.audience, subjects, settings.retrieve_n)
        stats.embedding_calls += 1
        for hit in hits:
            chunk = hit["_source"]
            key = label(chunk)
            if key not in seen:
                seen.add(key)
                pool.append(chunk)
    stats.pool = len(pool)
    if not pool:
        return [], stats

    # 5. Rerank the merged pool against the user's ORIGINAL question, not the queries: a
    # rewritten query can lose the words that found the right chunk.
    ranked, rerank_tokens = rerank_all(question, pool)
    stats.model_calls += 1
    stats.prompt_tokens += rerank_tokens

    # 6. Cut: every chunk scoring >= min_score (at least one: never an empty context when
    # the search found something), or a fixed top k.
    if settings.cut == "top_k":
        kept = ranked[:settings.top_k]
    elif settings.cut == "threshold":
        kept = [(c, s) for c, s in ranked if s >= settings.min_score] or ranked[:1]
    else:
        raise ValueError(f"unknown cut {settings.cut!r}: use 'threshold' or 'top_k'")

    return [
        {
            "label": label(chunk),
            "text": chunk["text"],
            "score": round(score, 3),
            "corpus": chunk["corpus"],
            "source": chunk["source"],
            "chunk": chunk.get("chunk"),
            "audience": chunk.get("audience"),
            "subjects": chunk.get("subjects", []),
        }
        for chunk, score in kept
    ], stats


def search_knowledge_base(question: str, queries: list[str] | None, caller_id: str,
                          settings: Settings = DEFAULT_SETTINGS) -> list[dict]:
    """The tool. `question` is the user's message and `caller_id` the signed-in employee:
    both set by code, never by the model. `queries` is the only thing the model writes,
    one search per topic. Returns the kept chunks, best first, each with its `label`
    ("corpus/file.md #n"), `text` and reranker `score`."""
    return retrieve(question, queries, caller_id, settings)[0]


def format_context(chunks: list[dict]) -> str:
    """The chunks as an agent's tool result: each under the label it must cite."""
    return "\n\n".join(f"[{c['label']}]\n{c['text']}" for c in chunks) or "(no documents found)"


def _show(question: str, queries: list[str], caller_id: str) -> None:
    from people import describe
    chunks, stats = retrieve(question, queries, caller_id)
    print(f"\nCaller:   {describe(caller_id)} -> audience '{stats.audience}'")
    print(f"Question: {question}")
    print(f"Queries:  {stats.queries}")
    print(f"Pool:     {stats.pool} unique chunks reranked · kept {len(chunks)} · "
          f"{stats.model_calls} model call(s), {stats.prompt_tokens} prompt tokens, "
          f"{stats.embedding_calls} embedding call(s)")
    for c in chunks:
        preview = " ".join(c["text"].split())[:110]
        print(f"  {c['score']:.2f}  [{c['label']}]  ({c['audience']})  {preview}...")
    offer = [c for c in chunks if "offer_letter" in c["source"]]
    print(f"  -> offer-letter chunks returned: {len(offer)}")


if __name__ == "__main__":
    # The same question about Maya Cohen's offer letter (manager-only), asked twice:
    # by Maya herself, an employee (E001), and by Yael Romano, her director (E018).
    question = "What equipment and systems does Maya Cohen's offer letter include?"
    queries = ["Maya Cohen offer letter equipment entitlement", "Maya Cohen offer letter required systems"]
    _show(question, queries, "E001")
    _show(question, queries, "E018")
