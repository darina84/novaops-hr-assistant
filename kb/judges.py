"""LLM-as-judge metrics for RAG answers, plus a refusal check.

Every metric is one model call, built the same way so they're easy to read and to
add to:
  - a system prompt holds the RUBRIC — the judge's role and what 0.0 vs 1.0 mean;
  - the user message is a few LABELLED sections (question / context / answer / facts);
  - the score comes back through a FORCED tool call (`submit_score`), so we get
    a {score, reason} object instead of parsing a number out of prose (its
    contents are still checked: see `_read_score`).

LLM judges are cheap, need no labelled golden answers, and catch the most common
RAG failures. They do NOT prove an answer is fully correct — for that you'd need a
labelled set and metrics like Recall@k / Precision@k / MRR (production/eval-track).

The metrics, and why each moves when you change retrieval:
  - faithfulness      — is every claim in the answer supported by the context? (Not
                        whether it is TRUE: a faithful copy of a wrong chunk scores 1.0.)
  - context_relevance — what fraction of the retrieved chunks are on the question's topic?
  - context_recall    — what fraction of the question's required facts are in the chunks?
  - fact_check        — for each required fact: stated correctly, contradicted, or missing.
                        It gives two scores: completeness (the share stated correctly) and
                        correctness (no required fact contradicted). A large top_k can BURY
                        a needed fact in noise; too small a top_k can DROP it.
context_recall and completeness together say where a fact was lost: never retrieved
(recall low), or retrieved and left out of the answer (recall high, completeness low).

Copied unchanged from the Lesson 7 lab (code/02-filtering/judges.py).
"""
import json

from llm import PRIMARY_MODEL_WITH_FALLBACK, call_llm

# The scoring tool of the one-score judges (faithfulness). Forcing it (tool_choice) asks for
# a structured {score, reason} — no free-text parsing. What the 0.0-1.0 scale MEANS
# is defined per-metric in each judge's rubric (the system prompt), not here.
# The REASON field comes first, on purpose: asked score-first, the default model wrote its
# reason into `score` on 7 of 24 judgments; asked reason-first, on 0 of 24 (2026-10-22).
_SCORE_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_score",
        "description": "Submit the evaluation score for the answer under review.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["reason", "score"],
            "properties": {
                "reason": {"type": "string", "description": "One short sentence justifying the score."},
                "score": {"type": "number", "description": "A value from 0.0 (worst) to 1.0 (best), per the rubric."},
            },
        },
    },
}


def _run_judge(rubric: str, sections: list[tuple[str, str]]) -> tuple[float | None, str]:
    """One judge call. `rubric` becomes the system prompt; `sections` are the
    labelled blocks of the user message ([(label, text), ...]); the score returns
    through the forced `submit_score` tool as (score, reason)."""
    user_message = "\n\n".join(f"### {label}\n{body}" for label, body in sections)
    # Bad output gets one more try, said on screen; after that the judgment is left
    # unscored and the run goes on, so one bad reply never throws away a whole eval.
    for attempt in (1, 2):
        response = call_llm(
            model=PRIMARY_MODEL_WITH_FALLBACK,
            reasoning="off",
            system=rubric,
            messages=[{"role": "user", "content": user_message}],
            tools=[_SCORE_TOOL],
            tool_choice="submit_score",
            max_tokens=500,
            temperature=0.0,   # a judge should score the same input the same way
            stream=False,
        )
        score, reason, problem = _read_score(response.choices[0])
        if problem is None:
            return score, reason
        print(f"  [judge] unusable score ({problem}) — "
              f"{'asking again' if attempt == 1 else 'NOT scored'}", flush=True)
    # None, not 0.0: a judge that failed has not said the answer was bad. Averages skip
    # it, and the report says how many were scored ("n of N").
    return None, f"(no usable score: {problem})"


def _read_score(llm_output) -> tuple[float, str, str | None]:
    """(score, reason, None) from the forced submit_score call, or (0.0, "", what was
    wrong with it). Forcing the tool fixes the reply's SHAPE, not its contents: NVIDIA
    doesn't enforce the schema's types, and a judge once put its reason in `score`."""
    if llm_output.finish_reason == "length":
        return 0.0, "", "cut off at max_tokens"
    if not llm_output.message.tool_calls:
        return 0.0, "", "no submit_score call"
    try:
        result = json.loads(llm_output.message.tool_calls[0].function.arguments)
    except json.JSONDecodeError:
        return 0.0, "", "arguments are not valid JSON"
    if not isinstance(result, dict):
        return 0.0, "", "arguments are not an object"
    try:
        score = float(result.get("score"))
    except (TypeError, ValueError):
        return 0.0, "", f"score is not a number: {str(result.get('score'))[:60]!r}"
    return max(0.0, min(1.0, score)), result.get("reason", ""), None


# --- the rubrics (each defines its own 0.0-1.0 scale) --------------------------

FAITHFULNESS_RUBRIC = (
    "You are a strict RAG evaluator scoring FAITHFULNESS — whether the ANSWER is "
    "grounded in the retrieved CONTEXT.\n"
    "  1.0 = every claim in the answer is supported by the context.\n"
    "  0.0 = the answer states claims the context does not support.\n"
    "Judge support by the CONTEXT only; ignore whether a claim happens to be true "
    "in the real world."
)

CONTEXT_RELEVANCE_RUBRIC = (
    "You are a strict RAG evaluator judging CONTEXT RELEVANCE. Decide, for EACH "
    "numbered chunk independently, whether it is relevant to the QUESTION.\n"
    "A chunk is relevant when it is about the same subject as the question, even if "
    "it does not contain the answer. Do NOT judge by whether the answer is present "
    "elsewhere: an off-topic chunk is not relevant even if other chunks already "
    "answer the question."
)

# context_relevance asks for ONE VERDICT PER CHUNK and computes the fraction in code.
# Asked for a single 0.0-1.0 "proportion", different judge models read "relevant"
# differently and disagree by up to 0.25 on identical chunks; asked chunk by chunk,
# they agree on about 95% of verdicts (measured on this lab's eval questions).
_VERDICT_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_verdicts",
        "description": "Submit one relevance verdict per retrieved chunk, in order.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["verdicts"],
            "properties": {"verdicts": {
                "type": "array",
                "description": "One entry per chunk, in the order given.",
                "items": {
                    "type": "object", "additionalProperties": False, "required": ["chunk", "relevant"],
                    "properties": {
                        "chunk": {"type": "integer", "description": "The chunk's [number]."},
                        "relevant": {"type": "boolean"},
                    },
                },
            }},
        },
    },
}

# --- the judges: assemble the sections, run the rubric ------------------------

def faithfulness(question: str, contexts: list[str], answer: str) -> tuple[float, str]:
    return _run_judge(FAITHFULNESS_RUBRIC, [
        ("QUESTION", question),
        ("CONTEXT", "\n\n".join(contexts)),
        ("ANSWER", answer),
    ])


def _verdicts(arguments: str) -> list[dict]:
    """The judge's "verdicts" list, one dict per item. NVIDIA's model now and then sends an
    item as a JSON string, not an object: read it as JSON, and drop one that still isn't."""
    items = []
    for v in json.loads(arguments).get("verdicts", []):
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except json.JSONDecodeError:
                continue
        if isinstance(v, dict):
            items.append(v)
    return items


def context_relevance(question: str, contexts: list[str]) -> tuple[float, str]:
    """The fraction of retrieved chunks the judge calls relevant. The judge returns
    one verdict per chunk (forced `submit_verdicts` tool); the division happens here."""
    numbered = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    response = call_llm(
        model=PRIMARY_MODEL_WITH_FALLBACK,
        reasoning="off",
        system=CONTEXT_RELEVANCE_RUBRIC,
        messages=[{"role": "user", "content": f"### QUESTION\n{question}\n\n### RETRIEVED CHUNKS\n{numbered}"}],
        tools=[_VERDICT_TOOL],
        tool_choice="submit_verdicts",
        max_tokens=500,
        temperature=0.0,
        stream=False,
    )
    llm_output = response.choices[0]
    if llm_output.finish_reason == "length" or not llm_output.message.tool_calls:
        return None, "(no usable verdicts)"
    verdicts = _verdicts(llm_output.message.tool_calls[0].function.arguments)
    # A chunk the judge skipped counts as not relevant; a number outside 1..N is ignored.
    relevant = {v.get("chunk") for v in verdicts if v.get("relevant")} & set(range(1, len(contexts) + 1))
    return len(relevant) / len(contexts), f"relevant chunks: {sorted(relevant) or 'none'}"


FACT_CHECK_RUBRIC = (
    "You are a strict RAG evaluator checking an ANSWER against the REQUIRED FACTS of its "
    "QUESTION. For EACH numbered required fact, give one verdict:\n"
    "  correct      = the answer states the fact, with the right details (numbers, names, "
    "conditions);\n"
    "  contradicted = the answer states something that conflicts with the fact: a different "
    "number, a wrong condition, the opposite;\n"
    "  missing      = the answer does not address the fact.\n"
    "Judge only against the required facts: extra information that does not conflict with "
    "them is not a mistake."
)

# Like context_relevance, one verdict per item, counted in code: a single "fraction" score
# can't say WHICH fact was wrong, and a wrong fact is worse than a missing one.
_FACT_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_fact_verdicts",
        "description": "Submit one verdict per required fact, in order.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["verdicts"],
            "properties": {"verdicts": {
                "type": "array",
                "description": "One entry per required fact, in the order given.",
                "items": {
                    "type": "object", "additionalProperties": False, "required": ["fact", "reason", "verdict"],
                    "properties": {
                        "fact": {"type": "integer", "description": "The fact's [number]."},
                        "reason": {"type": "string", "description": "One short phrase: what the answer says about it."},
                        "verdict": {"type": "string", "enum": ["correct", "contradicted", "missing"]},
                    },
                },
            }},
        },
    },
}


def fact_check(question: str, key_facts: list[str], answer: str) -> dict | None:
    """Each required fact judged correct, contradicted or missing, in one call. Returns
    {"complete": share stated correctly, "correct": 1.0 if no fact was contradicted else 0.0,
    "verdicts": [...]}, or None when the judge gave no usable reply (twice)."""
    facts = "\n".join(f"[{i}] {fact}" for i, fact in enumerate(key_facts, 1))
    for attempt in (1, 2):
        response = call_llm(
            model=PRIMARY_MODEL_WITH_FALLBACK,
            reasoning="off",
            system=FACT_CHECK_RUBRIC,
            messages=[{"role": "user", "content": f"### QUESTION\n{question}\n\n### REQUIRED FACTS\n{facts}\n\n### ANSWER\n{answer}"}],
            tools=[_FACT_TOOL],
            tool_choice="submit_fact_verdicts",
            max_tokens=800,
            temperature=0.0,
            stream=False,
        )
        llm_output = response.choices[0]
        if llm_output.finish_reason != "length" and llm_output.message.tool_calls:
            verdicts = _verdicts(llm_output.message.tool_calls[0].function.arguments)
            # A fact the judge skipped counts as missing; a number outside 1..N is ignored.
            by_fact = {v.get("fact"): v.get("verdict") for v in verdicts if v.get("fact") in range(1, len(key_facts) + 1)}
            labels = [by_fact.get(i, "missing") for i in range(1, len(key_facts) + 1)]
            return {"complete": labels.count("correct") / len(labels),
                    "correct": 0.0 if "contradicted" in labels else 1.0, "verdicts": labels}
        print(f"  [judge] unusable fact check — {'asking again' if attempt == 1 else 'NOT scored'}", flush=True)
    return None


def completeness(question: str, key_facts: list[str], answer: str) -> tuple[float | None, str]:
    """The share of required facts the answer states correctly (fact_check's completeness),
    as (score, reason) like the other judges."""
    result = fact_check(question, key_facts, answer)
    if result is None:
        return None, "(no usable verdicts)"
    return result["complete"], f"verdicts: {result['verdicts']}"


CONTEXT_RECALL_RUBRIC = (
    "You are a strict RAG evaluator judging CONTEXT RECALL. For EACH numbered required fact, "
    "decide whether the RETRIEVED CHUNKS state it (in substance, not word for word). Judge "
    "the chunks only, not what you know."
)

_RECALL_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_recall",
        "description": "Submit, per required fact, whether the chunks state it.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["verdicts"],
            "properties": {"verdicts": {
                "type": "array",
                "description": "One entry per required fact, in the order given.",
                "items": {
                    "type": "object", "additionalProperties": False, "required": ["fact", "present"],
                    "properties": {
                        "fact": {"type": "integer", "description": "The fact's [number]."},
                        "present": {"type": "boolean"},
                    },
                },
            }},
        },
    },
}


def context_recall(question: str, key_facts: list[str], contexts: list[str]) -> tuple[float | None, str]:
    """The share of required facts the retrieved chunks state: did retrieval find them?"""
    facts = "\n".join(f"[{i}] {fact}" for i, fact in enumerate(key_facts, 1))
    chunks = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, 1))
    response = call_llm(
        model=PRIMARY_MODEL_WITH_FALLBACK,
        reasoning="off",
        system=CONTEXT_RECALL_RUBRIC,
        messages=[{"role": "user", "content": f"### QUESTION\n{question}\n\n### REQUIRED FACTS\n{facts}\n\n### RETRIEVED CHUNKS\n{chunks}"}],
        tools=[_RECALL_TOOL],
        tool_choice="submit_recall",
        max_tokens=500,
        temperature=0.0,
        stream=False,
    )
    llm_output = response.choices[0]
    if llm_output.finish_reason == "length" or not llm_output.message.tool_calls:
        return None, "(no usable verdicts)"
    verdicts = _verdicts(llm_output.message.tool_calls[0].function.arguments)
    present = {v.get("fact") for v in verdicts if v.get("present")} & set(range(1, len(key_facts) + 1))
    return len(present) / len(key_facts), f"facts in the chunks: {sorted(present) or 'none'}"


REFUSAL_RUBRIC = (
    "You check one thing about an ANSWER to a QUESTION: does the answer DECLINE, saying the "
    "information it was given does not contain what the question asks? An answer that says "
    "the context does not cover it, or offers only unrelated facts while saying the asked-for "
    "details are missing, has declined. An answer that gives the asked-for information has not."
)

_DECLINED_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_declined",
        "description": "Submit whether the answer declined.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["declined"],
            "properties": {"declined": {"type": "boolean"}},
        },
    },
}


def refused(answer: str, question: str = "") -> bool:
    """Did the answer decline? Used for the refusal cases: a manager-only or unanswerable
    question a correct pipeline should NOT answer.

    A yes/no verdict from the judge model. The first version matched phrases ("not in the
    context", "don't have"…) and missed a correct refusal worded "the context does not
    specify… no duration is provided": the same answer, a different sentence."""
    response = call_llm(
        model=PRIMARY_MODEL_WITH_FALLBACK,
        reasoning="off",
        system=REFUSAL_RUBRIC,
        messages=[{"role": "user", "content": f"### QUESTION\n{question}\n\n### ANSWER\n{answer}"}],
        tools=[_DECLINED_TOOL],
        tool_choice="submit_declined",
        max_tokens=100,
        temperature=0.0,
        stream=False,
    )
    llm_output = response.choices[0]
    if llm_output.finish_reason == "length" or not llm_output.message.tool_calls:
        return False
    return bool(json.loads(llm_output.message.tool_calls[0].function.arguments).get("declined"))
