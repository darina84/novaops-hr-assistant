"""Subject taxonomy + an LLM tagger that labels each article with subjects.

Part 2's planning-filter needs every chunk to carry topic labels. We assign them
per ARTICLE (file) with one forced tool call each, then cache the result to
subjects.json so re-ingesting doesn't re-pay for tagging.
The planner (planner.py) maps a user question to the SAME enum, and the
intersection of {question's subjects} and {chunk's subjects} becomes an
OpenSearch filter.
"""
import json
from pathlib import Path

from llm import PRIMARY_MODEL_WITH_FALLBACK, call_llm

CACHE_FILE = Path(__file__).resolve().parent / "subjects.json"

# One fixed, shared vocabulary. The tagger picks from it, the planner picks from
# it, the filter matches on it — so all three speak the same language. It spans
# BOTH corpora (handbook topics + manager-playbook topics).
#
# Deliberately BROAD (~9 buckets, not 30 fine-grained ones). A soft filter only
# helps if the tagger and the planner land on the SAME label — and broad buckets
# agree far more often than narrow ones. Fine-grained subjects shrink the pool
# more, but each extra subject is another chance for the two ends to disagree and
# filter out the chunk that had the answer. Chunks are multi-labelled, so a doc
# that spans two buckets carries both.
# Each subject with what it covers: the planner is shown the meanings (planner.py), because
# a bare label like "managing_people" is easy to misread.
#
# PROJECT CHANGE: the lab's 9 subjects were written for the handbook and the playbook.
# The project's index also holds the IT knowledge base, vendor contracts, employment
# records, internal memos and IT/HR policies, which had no home in the old list. The old
# "devices_security_and_systems" bucket lumped devices, access, security and moonlighting
# together; it is split into three, and two new subjects cover contracts and personal
# records. Still broad (13 buckets), still one list for the tagger and the planner.
# Because the split changes where some lab documents belong, all 102 are re-tagged:
# subjects.json starts empty in this project.
SUBJECTS = {
    "pay_and_benefits":                 "compensation, insurance, retirement, perks, allowances, expenses",
    "time_off_and_leave":               "vacation, holidays, sabbatical, parental/medical leave",
    "severance_and_termination":        "severance pay and the offboarding/termination process",
    "hiring_and_onboarding":            "recruiting, interviewing, offers, preboarding, new-hire onboarding",
    "careers_titles_and_promotions":    "levels, titles, career growth, promotions",
    "performance_and_feedback":         "reviews, performance management, feedback, coaching, recognition",
    "managing_people":                  "1:1s, manager standards, difficult conversations, boundaries",
    "company_culture_and_norms":        "rituals, how we work, getting started, remote work, general guidance",
    "devices_and_equipment":            "laptops, monitors, headsets, provisioning, equipment budgets and responsibility",
    "system_access_and_accounts":       "access requests and approvals, licenses and seats, logins, MFA, passwords, VPN, Okta, IT support tickets",
    "security_and_compliance":          "security rules, acceptable use, data access and privacy, phishing/email alerts, moonlighting/conflicts",
    "vendor_contracts_and_procurement": "vendor and SaaS agreements, SLAs, renewals, seat limits, contract owners, purchasing",
    "employee_records":                 "a named person's offer letter, employment summary, contractor statement of work, addendum or approval profile",
}

_TAG_TOOL = {
    "type": "function",
    "function": {
        "name": "tag_subjects",
        "description": "Record the subjects this internal document covers.",
        "parameters": {
            "type": "object", "additionalProperties": False, "required": ["subjects"],
            "properties": {"subjects": {
                "type": "array",
                "description": "Every subject the article substantially covers (1-3 is typical).",
                "items": {"type": "string", "enum": list(SUBJECTS)},
            }},
        },
    },
}
# PROJECT CHANGE: the tagger is shown each subject's meaning too, as the planner is.
# With 13 subjects, labels like "employee_records" vs "hiring_and_onboarding" are easy
# to confuse; the tagger and the planner should read the same definitions.
_TAG_TOOL["function"]["parameters"]["properties"]["subjects"]["description"] += (
    " What each one covers:\n" + "\n".join(f"- {name}: {meaning}" for name, meaning in SUBJECTS.items()))


def tag_article(text: str) -> list[str]:
    """Ask the model which SUBJECTS an article covers. A FORCED tool call gives
    structured, enum-constrained output, so we get back a clean list from the
    allowed vocabulary — no parsing prose."""
    response = call_llm(
        model=PRIMARY_MODEL_WITH_FALLBACK,
        reasoning="off",
        messages=[{"role": "user", "content":
            "Classify this internal document by subject. Pick every subject it "
            "substantially covers from the allowed list.\n\n" + text[:6000]}],
        tools=[_TAG_TOOL],
        # Forced: the model MUST answer by calling tag_subjects.
        tool_choice="tag_subjects",
        max_tokens=300,
        stream=False,
    )
    llm_output = response.choices[0]
    # finish_reason "length" means the call was cut off mid-JSON: no usable tags.
    if llm_output.finish_reason == "length" or not llm_output.message.tool_calls:
        return []
    picked = json.loads(llm_output.message.tool_calls[0].function.arguments).get("subjects", [])
    return list(dict.fromkeys(s for s in picked if s in SUBJECTS))  # valid + deduped


def load_or_tag(articles: dict[str, str]) -> dict[str, list[str]]:
    """articles: {key: full_text}. Returns {key: [subjects]}, cached to
    subjects.json so tagging runs once — the model is called only on a cache miss."""
    cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}
    changed = False
    for key, text in articles.items():
        if key not in cache:
            cache[key] = tag_article(text)
            print(f"  tagged {key}: {', '.join(cache[key]) or '(none)'}")
            changed = True
    if changed:
        CACHE_FILE.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return cache
