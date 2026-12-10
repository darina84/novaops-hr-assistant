"""Map a user question to the subjects worth searching — the planning-filter.

Instead of vector-searching the whole corpus, first ask the model which SUBJECTS the
question touches (a forced tool call over the SAME enum as the tagger), then
search ONLY chunks tagged with those subjects. That shrinks the candidate pool
before k-NN even runs.

The subject filter is a QUALITY filter, not a security one — so it must FAIL
OPEN. The access filter (Part 2's `audience`) fails CLOSED: when in doubt, deny.
This one is the opposite: when in doubt, DON'T filter. Two ways we hold that line:

  1. A narrow pick, made with the meanings in view — the one or two subjects the
     answer is most likely in, chosen from the vocabulary WITH what each subject
     covers. Narrow is what makes the filter bite (a wide plan barely shrinks the
     pool); the meanings are what make narrow safe. Measured on 22 questions, twice:
     the narrow pick from bare labels sent "What is a daily update supposed to
     include?" to performance_and_feedback and lost all 5 right chunks; with the
     meanings, no question lost a right chunk.
  2. Empty plan -> no filter — if the question is broad or the planner can't map
     it confidently, it returns an empty list and we search everything. Better a
     bigger pool than a filtered-out answer.

Even so it's a trick, not a guarantee, which is why the eval MEASURES it (watch
completeness — that's what catches a filter that dropped a needed fact).
"""
import json

from llm import PRIMARY_MODEL_WITH_FALLBACK, call_llm
from subjects import SUBJECTS

_PLAN_TOOL = {
    "type": "function",
    "function": {
        "name": "pick_subjects",
        "description": "Pick the subjects worth searching to answer the user's question.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["subjects"],
            "properties": {"subjects": {
                "type": "array",
                "description": "The subjects to search. What each one covers:\n" + "\n".join(
                    f"- {name}: {meaning}" for name, meaning in SUBJECTS.items()),
                "items": {"type": "string", "enum": list(SUBJECTS)},
            }},
        },
    },
}


def plan_subjects(question: str) -> tuple[list[str], int]:
    """Return the subjects the model thinks the question needs (subset of SUBJECTS),
    or an empty list to mean 'don't filter' (fail open — see the module docstring),
    and the call's prompt tokens (what the plan costs: eval.py adds it up)."""
    response = call_llm(
        model=PRIMARY_MODEL_WITH_FALLBACK,
        reasoning="off",
        messages=[{"role": "user", "content":
            "Which one or two subjects is the answer to this question most likely in? Pick "
            "at most two; return an empty list if the question is broad or you can't tell."
            f"\n\nQuestion: {question}"}],
        tools=[_PLAN_TOOL],
        tool_choice="pick_subjects",
        max_tokens=300,
        stream=False,
    )
    llm_output = response.choices[0]
    # No usable plan (cut off mid-JSON, or no tool call) fails OPEN too: no filter.
    if llm_output.finish_reason == "length" or not llm_output.message.tool_calls:
        return [], response.usage.prompt_tokens
    picked = json.loads(llm_output.message.tool_calls[0].function.arguments).get("subjects", [])
    return list(dict.fromkeys(s for s in picked if s in SUBJECTS)), response.usage.prompt_tokens


if __name__ == "__main__":
    # Quick manual check: python kb/planner.py "how much parental leave do I get?"
    # Prints the plan, then what it does to the search: the pool and the top 4, without and
    # with the planned subjects (asked as a manager, so no access filter gets in the way).
    import sys
    from client import opensearch_client
    from retrieval import count_candidates, knn_search
    q = " ".join(sys.argv[1:]) or "how much parental leave do I get?"
    planned = plan_subjects(q)[0]
    print(f"Q: {q}\nplanned subjects: {planned}")
    client = opensearch_client()
    for name, subjects in (("WITHOUT the subject filter", None), ("WITH the planned subjects", planned or None)):
        pool = count_candidates(client, "manager", subjects)
        print(f"\n  {name}: {pool} chunks to search, top 4:")
        for hit in knn_search(client, q, audience="manager", subjects=subjects, top_k=4):
            src = hit["_source"]
            print(f"    [{src['corpus']}/{src['source']} #{src['chunk']}]  subjects={src['subjects']}")
    if not planned:
        print("\n  Empty plan: no subject filter, so both searches are the same.")
