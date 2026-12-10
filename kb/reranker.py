"""Rerank retrieved candidates with an LLM — a second, more careful relevance pass.

Vector similarity is cheap and approximate: it returns a good top-N, but the BEST
chunk is not always ranked #1 — cosine over an embedding is a coarse signal. A
reranker re-scores each candidate against the query with a stronger one. Here the
"cross-encoder" is the chat model itself: we hand it the query + all N candidates
in ONE call and ask for a relevance score per candidate (a forced tool call, so the
scores come back structured), then cut the list — a fixed top_k, or every
candidate above a score threshold (eval.py benchmarks both).

Key idea from Lesson 6 (discussion #1): a reranker score is YET ANOTHER
distribution. Don't compare it to the cosine score — judge it by whether the
right chunk rises to the top.

The retrieve-wide-then-rerank-narrow pattern is why you can afford a small final
top_k: you pick the best 3 out of 20, not the best 3 out of 5.
"""
import json

from llm import PRIMARY_MODEL_WITH_FALLBACK, call_llm

_RERANK_TOOL = {
    "type": "function",
    "function": {
        "name": "rank",
        "description": "Score every candidate passage for relevance to the query.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["scores"],
            "properties": {"scores": {
                "type": "array",
                "description": "One entry per candidate, referenced by the [index] shown.",
                "items": {
                    "type": "object", "additionalProperties": False, "required": ["index", "score"],
                    "properties": {
                        "index": {"type": "integer", "description": "The candidate's [index]."},
                        "score": {"type": "number", "description": "Relevance from 0.0 to 1.0."},
                    },
                },
            }},
        },
    },
}


def rerank_all(query: str, candidates: list[dict]) -> tuple[list[tuple[dict, float]], int]:
    """Score EVERY candidate (dicts with a 'text') against the query in ONE model call
    and return them as (candidate, score) pairs, best first, with the call's prompt
    tokens (the reranker reads every candidate whole: rerank_demo.py prints the cost).
    Callers decide how to CUT the list: a fixed top_k (rerank, below) or a score
    threshold (eval.py's dynamic cut).

    The WHOLE chunk goes to the reranker — chunks are small (CHUNK_WORDS=250), and
    scoring a truncated fragment would rank on evidence the answer and the judge never
    see, so the reranker's order (and any threshold on its scores) would be built on a
    different text than everything downstream."""
    listing = "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(candidates))
    response = call_llm(
        model=PRIMARY_MODEL_WITH_FALLBACK,
        reasoning="off",
        messages=[{"role": "user", "content":
            f"Query: {query}\n\nScore each candidate passage from 0.0 to 1.0 for how well it "
            f"helps answer the query. Use the exact [index] shown for each.\n\n{listing}"}],
        tools=[_RERANK_TOOL],
        tool_choice="rank",
        # ~20 tokens per candidate; the headroom covers a 20-candidate pool.
        max_tokens=2000,
        stream=False,
    )
    llm_output = response.choices[0]
    scores: dict[int, float] = {}
    # A call cut off mid-JSON (finish_reason "length") scores nothing: every candidate
    # then ties at 0.0 and keeps its vector order.
    if llm_output.finish_reason != "length" and llm_output.message.tool_calls:
        for entry in json.loads(llm_output.message.tool_calls[0].function.arguments).get("scores", []):
            # NVIDIA's model now and then sends an entry as a JSON string, not an object:
            # read it as JSON, and skip one that still isn't an object.
            if isinstance(entry, str):
                try:
                    entry = json.loads(entry)
                except json.JSONDecodeError:
                    continue
            if not isinstance(entry, dict):
                continue
            i = entry.get("index")
            if isinstance(i, int) and 0 <= i < len(candidates):
                scores[i] = max(0.0, min(1.0, float(entry.get("score", 0.0))))
    order = sorted(range(len(candidates)), key=lambda i: scores.get(i, 0.0), reverse=True)
    return [(candidates[i], scores.get(i, 0.0)) for i in order], response.usage.prompt_tokens


def rerank(query: str, candidates: list[dict], top_k: int) -> tuple[list[tuple[dict, float]], int]:
    """Fixed-count cut: the top_k most relevant candidates, best first, and the tokens."""
    ranked, prompt_tokens = rerank_all(query, candidates)
    return ranked[:top_k], prompt_tokens
