"""Filtered retrieval + answer generation. Used by search.py (search_knowledge_base).

Copied unchanged from the Lesson 7 lab (code/02-filtering/retrieval.py). answer() is
not used by search_knowledge_base (the agent answers); it is kept for the evaluation.

THREE filters live here, and they differ by where the filter VALUE comes from:
  - ACCESS (audience) — ROLE-forced, hard security. The value comes from WHO the
    user is: an employee may only see audience='all'; a manager sees everything.
    Always applied.
  - SUBJECT (subjects) — LLM-smart, soft. The value comes from the QUESTION: the
    planner picks subjects, and we narrow the pool to chunks carrying them.
  - RECENCY (last_updated) — USER-flexible, soft. The value comes from the USER:
    an explicit "only documents updated since <date>" cutoff.

All three are just `term` / `terms` / `range` clauses on the metadata fields,
combined into the k-NN query's `filter` (the faiss engine applies it DURING the
vector search).
"""
import re

from client import INDEX_NAME, TOP_K, embed_query
from llm import PRIMARY_MODEL_WITH_FALLBACK, call_llm

# The last two sentences shape the answer. Without them some models (NVIDIA's
# Nemotron among them) reply with the bare bottom line — "10 weeks of regular base
# pay." — and the completeness judge rightly marks the formula and the cap as
# missing; asked only for detail, the same model sometimes pastes most of the
# context back. "Keep it focused" holds both ends.
SYSTEM_PROMPT = (
    "You are the NovaOps assistant. Answer the question using ONLY the provided "
    "context chunks. If the context does not contain the answer, say so plainly — "
    "do not use outside knowledge or guess. Give the direct answer first, then the "
    "rules and conditions from the context that it depends on (how an amount is "
    "calculated, limits and caps, deadlines, exceptions). Keep it focused: a short "
    "paragraph, or a short list for steps. After each claim, cite the chunk it came "
    "from in square brackets, exactly as the chunk is labelled, e.g. "
    "[handbook/severance.md #2]."
)


def access_filter(audience: str) -> list:
    # employee -> only company-wide chunks; manager -> no restriction (sees all).
    return [{"term": {"audience": "all"}}] if audience == "employee" else []


def subject_terms(subjects: list | None) -> list:
    # `terms` matches a chunk if ITS subjects array contains ANY listed subject.
    return [{"terms": {"subjects": subjects}}] if subjects else []


def recency_range(updated_after: str | None) -> list:
    # a `range` on the date field: keep chunks whose doc was updated on/after the
    # user's cutoff (ISO 'yyyy-MM-dd').
    return [{"range": {"last_updated": {"gte": updated_after}}}] if updated_after else []


def build_filter(audience: str, subjects: list | None = None, updated_after: str | None = None) -> dict | None:
    # Compose the active clauses into ONE bool/must: `must` means AND, so a chunk has to
    # satisfy EVERY active clause (access AND subject AND recency) to pass the filter. A
    # clause that's off contributes [] and simply drops out of the AND.
    must = access_filter(audience) + subject_terms(subjects) + recency_range(updated_after)
    # Return None (not an empty {"bool": {"must": []}}) when nothing is active, so
    # knn_search runs UNfiltered rather than with a filter that matches everything.
    return {"bool": {"must": must}} if must else None


def knn_search(client, query: str, audience: str, subjects: list | None = None,
               top_k: int = TOP_K, updated_after: str | None = None) -> list[dict]:
    knn = {"vector": embed_query(query), "k": top_k}
    filt = build_filter(audience, subjects, updated_after)
    if filt:
        # PRE-filtering: the filter sits INSIDE the knn block, so the engine applies it
        # DURING the HNSW graph walk — the search only ever visits chunks that pass the
        # filter and returns k FROM that subset. Contrast POST-filtering (run a plain
        # k-NN, then discard hits that fail the filter): that ranks against the whole
        # corpus and can hand back far fewer than k once the misses are dropped. Filtered
        # k-NN is why the candidate pool shrinks BEFORE ranking, not after.
        knn["filter"] = filt
    body = {
        "size": top_k,
        "query": {"knn": {"vector": knn}},
        "_source": ["text", "source", "corpus", "chunk", "audience", "subjects", "last_updated"],
    }
    return client.search(index=INDEX_NAME, body=body)["hits"]["hits"]


def count_candidates(client, audience: str, subjects: list | None = None,
                     updated_after: str | None = None) -> int:
    """How many chunks the given filter admits — the 'candidate pool' size. This
    is what shrinks when a soft filter (subject or recency) kicks in."""
    filt = build_filter(audience, subjects, updated_after) or {"match_all": {}}
    return client.count(index=INDEX_NAME, body={"query": filt})["count"]


def retrieve(client, query: str, audience: str, subjects: list | None = None,
             top_k: int = TOP_K, updated_after: str | None = None) -> list[dict]:
    """The chunks for stuffing into a prompt: text, source file and corpus each."""
    return [hit["_source"] for hit in knn_search(client, query, audience, subjects, top_k, updated_after)]


def label(chunk: dict) -> str:
    # What the answer cites, as in Lesson 6: the file and the chunk's number in it,
    # "handbook/severance.md #2". An index built without chunk numbers (your own ingest,
    # say) gets the file alone.
    number = chunk.get("chunk")
    return f"{chunk['corpus']}/{chunk['source']}" + (f" #{number}" if number is not None else "")


# A citation as the prompt asks for it: [corpus/file.md #n] (or the file alone).
CITATION = re.compile(r"\[([\w-]+/[\w.-]+\.md(?: #\d+)?)\]")


def check_citations(answer_text: str, chunks: list[dict]) -> tuple[set[str], set[str]]:
    """Lesson 6's check, in code, with no model call: which of the chunks the answer was
    given did it cite, and did it cite any it was NOT given (those it made up)?
    Returns (cited labels that were given, cited labels that were not)."""
    cited = set(CITATION.findall(answer_text))
    given = {label(c) for c in chunks}
    return cited & given, cited - given


def answer(question: str, chunks: list[dict]) -> tuple[str, int]:
    """The answer from the chunks, and the call's prompt tokens (what the chunks cost)."""
    ctx = "\n\n".join(f"[{label(c)}]\n{c['text']}" for c in chunks)
    prompt = f"Context:\n{ctx}\n\nQuestion: {question}\n\nAnswer using only the context above."
    response = call_llm(
        model=PRIMARY_MODEL_WITH_FALLBACK,
        reasoning="off",
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        # max_tokens caps the ANSWER, not the context. The multi-step manager questions
        # in eval_questions.jsonl need ~450-570 tokens; a 400 cap cut them off
        # mid-sentence (and the judges scored the cut-off answers as incomplete).
        max_tokens=1000,
        temperature=0.2,
        stream=False,
    )
    llm_output = response.choices[0]
    if llm_output.finish_reason == "length":
        # Cut off at max_tokens. Reasoning is off (providers.py), so this is a real
        # but unfinished answer — keep it, and let the judges score it as such.
        print("  [answer] cut off at max_tokens — the answer is incomplete", flush=True)
    return llm_output.message.content or "", response.usage.prompt_tokens
