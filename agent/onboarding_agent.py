"""The HR onboarding agent: Lesson 4's records tools + the knowledge-base tool.

Lesson 4's 03-onboarding-agent.py, with one more tool: search_knowledge_base (kb/search.py).
Records and documents in one agent is what HR-Onboarding is.

Adding the tool is Lesson 4's three things:
  1. A definition the model reads: SEARCH_KNOWLEDGE_BASE_TOOL. Its ONLY argument is
     `queries`, a list, one search per topic (Lesson 6's split search).
  2. The function: search_knowledge_base(question, queries, caller_id).
  3. A registry entry the loop dispatches through. It fills in `question` (the user's
     message) and `caller_id` (the signed-in user) from the code. The model never sees
     them as arguments, so it cannot name a caller: a caller the model could name is a
     caller anyone could claim to be.

The loop is Lesson 4's and does not change: it runs whatever the model asks for.

    python agent/onboarding_agent.py                    # the playbook question as E001, then E018
    python agent/onboarding_agent.py E018 "your question"
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "kb")]

from llm import PRIMARY_MODEL_WITH_FALLBACK, call_llm, served_by  # noqa: E402
from people import describe  # noqa: E402
from records import db  # noqa: E402
from retrieval import check_citations  # noqa: E402
from search import format_context, search_knowledge_base  # noqa: E402

MAX_TURNS = 8
# Knowledge-base searches per user message. Search always returns its best matches, even
# when none answers the question (the >= 0.6 cut keeps at least one), so a model looking for
# a document the caller may not read rewords the search until MAX_TURNS runs out (measured:
# E001 on a playbook question searched 8 times, twice, with or without a prompt rule).
# A budget in code ends it. A multi-topic question is one call with several queries, so
# it is not what this limits.
MAX_KB_SEARCHES = 3
SEARCH_LIMIT_NOTE = (
    "(search limit reached for this question: no more searches. Answer from the results "
    "above if they contain the answer; otherwise tell the user you couldn't find it in "
    "the documents available to them.)"
)


def system_prompt(caller_id: str) -> str:
    # Who is signed in is set by code, so "my report" can be resolved. It is context for the
    # model, NOT the access control: that runs inside search_knowledge_base on caller_id.
    return (
        "You are the NovaOps HR onboarding assistant. "
        f"The signed-in user is {describe(caller_id)}. "
        "Use your tools to look things up rather than guessing. "
        "For records, name the record a fact came from (a task id, an asset id). "
        "For policies, procedures, contracts and documents, use search_knowledge_base and "
        "answer ONLY from what it returns. After each claim from a document, cite the chunk "
        "it came from in square brackets, exactly as the result labels it, e.g. "
        "[manager_playbook/coaching.md #3]. Search returns the best matches it has even when "
        "none of them is about the question, so read what comes back: if a search, or one "
        "rephrased retry, doesn't contain the answer, stop searching and say you couldn't "
        "find it in the documents available to this user. Rewording the same search again "
        "will not reach documents this user may not read. Never answer from general "
        "knowledge. Answer in a few short sentences or a short list."
    )


# The locations the inventory holds, read from the database, so the list in the tool
# definition below cannot drift from what a search can find.
LOCATIONS = sorted({asset["location"] for asset in db.check_asset_inventory()})


def tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """One tool definition, in the shape every provider accepts through LiteLLM."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "required": required,
                "properties": properties,
            },
        },
    }


# The new tool, written like Lesson 6's SEARCH_HANDBOOK_TOOL: `queries` is its only argument.
SEARCH_KNOWLEDGE_BASE_TOOL = tool(
    "search_knowledge_base",
    "Search NovaOps' documents: the employee handbook, the manager playbook, IT knowledge-base "
    "articles, company policies, vendor contracts, internal memos and employment records "
    "(offer letters, access profiles). Results include only documents the signed-in user may read.",
    {
        "queries": {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "description": (
                "What to look up: one search for each different topic the question asks about, "
                "e.g. ['Webex seat limit', 'access request approval']. Never two wordings of the "
                "same topic: a question about one thing gets exactly one search. Write each "
                "query so it stands on its own."
            ),
        },
    },
    ["queries"],
)

TOOLS = [
    tool(
        "get_employee",
        "Look up NovaOps employees by employee id, email, or (partial) name.",
        {"query": {"type": "string", "description": "An employee id (e.g. 'E001'), an email, or a name to match."}},
        ["query"],
    ),
    tool(
        "list_onboarding_tasks",
        "List an employee's onboarding checklist tasks and their statuses. The checklist is the "
        "system of record for onboarding: use it to answer what is left and what is blocked.",
        {"employee_id": {"type": "string", "description": "The employee id, e.g. 'E001'."}},
        ["employee_id"],
    ),
    tool(
        "check_asset_inventory",
        "Check hardware inventory: what equipment is on hand, where, and whether it is available. "
        "Use it for equipment questions (laptops, monitors).",
        {
            "asset_type": {"type": "string", "description": "e.g. 'Laptop' or 'Monitor'. Leave out for all types."},
            "location": {"type": "string", "enum": LOCATIONS,
                         "description": "e.g. 'Israel'. Leave out for all locations."},
        },
        [],
    ),
    tool(
        "check_software_subscription",
        "Check a software subscription's seat usage: is it at or over its seat limit? Use it "
        "when access to a product is blocked or cannot be granted.",
        {"software": {"type": "string", "description": "The software or vendor name, e.g. 'Webex'."}},
        ["software"],
    ),
    SEARCH_KNOWLEDGE_BASE_TOOL,
]


def make_registry(question: str, caller_id: str, retrieved: list[dict]) -> dict:
    """name -> function, for ONE user message. The loop looks the tool up here, so it never
    names one. The knowledge-base entry closes over `question` and `caller_id`: the model's
    arguments supply only `queries`, and anything else it sends (a caller_id, say) is
    dropped, never passed on. `retrieved` collects every chunk returned, for the citation check."""

    searches = [0]

    def knowledge_base(queries: list[str], **ignored) -> str:
        searches[0] += 1
        if searches[0] > MAX_KB_SEARCHES:
            print(f"       limit: {MAX_KB_SEARCHES} searches done, not searching again")
            return SEARCH_LIMIT_NOTE
        chunks = search_knowledge_base(question=question, queries=queries, caller_id=caller_id)
        retrieved.extend(chunks)
        print(f"       kept: {', '.join(f'[{c['label']}] {c['score']:.2f}' for c in chunks) or '(none)'}")
        return format_context(chunks)

    return {
        "get_employee": db.get_employee,
        "list_onboarding_tasks": db.list_onboarding_tasks,
        "check_asset_inventory": db.check_asset_inventory,
        "check_software_subscription": db.check_software_subscription,
        "search_knowledge_base": knowledge_base,
    }


def run(question: str, caller_id: str) -> tuple[str, list[dict]]:
    """Answer one question for the signed-in caller: it streams to the screen. Returns the
    answer and the conversation."""
    retrieved: list[dict] = []
    registry = make_registry(question, caller_id, retrieved)
    conversation = [{"role": "user", "content": question}]
    model_calls = input_tokens = output_tokens = 0

    for _ in range(MAX_TURNS):
        response = call_llm(
            model=PRIMARY_MODEL_WITH_FALLBACK,
            reasoning="off",
            system=system_prompt(caller_id),
            messages=conversation,
            tools=TOOLS,
            tool_choice="auto",
            max_tokens=1000,
            temperature=0,
            stream=True,
        )
        model_calls += 1
        input_tokens += response.usage.prompt_tokens
        output_tokens += response.usage.completion_tokens
        llm_output = response.choices[0]
        message = llm_output.message
        conversation.append(message.model_dump(exclude_none=True))

        if not message.tool_calls:
            print()
            print(f"  turn {model_calls}: {response.usage.prompt_tokens} tokens in · no tool call: the answer above")
            print(f"  ({model_calls} agent calls · {input_tokens} tokens in · {output_tokens} out · {served_by(response)})")
            if llm_output.finish_reason == "length":
                print("⚠ cut off at max_tokens — this answer is incomplete")
            answer_text = message.content or ""
            if retrieved:
                used, invented = check_citations(answer_text, retrieved)
                print(f"  citations: {len(used)} to chunks it was given"
                      + (f" · {len(invented)} NOT given (made up): {sorted(invented)}" if invented else " · none made up"))
            return answer_text, conversation

        print(f"  turn {model_calls}: {response.usage.prompt_tokens} tokens in · "
              f"{len(message.tool_calls)} tool call(s)")
        for call in message.tool_calls:
            arguments = json.loads(call.function.arguments)
            print(f"    -> {call.function.name}({arguments})")
            result = registry[call.function.name](**arguments)  # dispatch by name
            # The knowledge base returns labelled text, ready to cite; the records tools return rows.
            content = result if isinstance(result, str) else json.dumps(result)
            if not isinstance(result, str):
                print(f"       <- {len(result)} row(s), {len(content):,} characters")
            conversation.append({"role": "tool", "tool_call_id": call.id, "content": content})

    print(f"(stopped: no final answer after {MAX_TURNS} turns)")
    return "", conversation


if __name__ == "__main__":
    if len(sys.argv) > 2:
        callers, question = [sys.argv[1]], " ".join(sys.argv[2:])
    else:
        # Only the manager playbook answers this. Maya Cohen (E001) is an employee, so the
        # playbook is out of her reach; Yael Romano (E018) manages a team, so it is in hers.
        callers = ["E001", "E018"]
        question = "How long should a correction plan for my underperforming report run, and what must it include?"
    for caller_id in callers:
        print(f"\n{'=' * 78}\nSigned in: {describe(caller_id)}\nUser: {question}\n")
        run(question, caller_id)
