"""Who may read the manager playbook: decided from the records, not from a label.

The access filter needs an audience: 'employee' sees the handbook only, 'manager' sees
the playbook too. The obvious source is the user group, and it is wrong. Yael Romano
(E018) runs Customer Success and is in the REGULAR group, like most managers here. What
makes someone a manager is a fact in the data: another employee's manager_id is theirs.

data/people.json is a slice of the NovaOps employees table (id, name, role, manager,
user group). The caller's id comes from the login, never from the question.
"""
import json
from functools import lru_cache
from pathlib import Path

PEOPLE = Path(__file__).resolve().parents[1] / "data" / "people.json"


@lru_cache(maxsize=1)
def _people() -> dict[str, dict]:
    return {p["employee_id"]: p for p in json.loads(PEOPLE.read_text(encoding="utf-8"))}


def audience_for(employee_id: str) -> str:
    """'manager' if anyone reports to this employee, else 'employee'. Unknown ids fail closed."""
    people = _people()
    if employee_id not in people:
        return "employee"
    has_reports = any(p["manager_id"] == employee_id for p in people.values())
    return "manager" if has_reports else "employee"


def describe(employee_id: str) -> str:
    p = _people().get(employee_id, {})
    return f"{employee_id} {p.get('full_name', '?')} ({p.get('role', '?')}, {p.get('user_group_id', '?')})"
