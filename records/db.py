"""
The NovaOps database, behind four plain Python functions.

This file is plumbing, not the lesson: a tiny SQLite layer over the NovaOps seed data.
The exercises turn these functions into TOOLS a model can ask for. All four only read.

  - get_employee()                 look up people
  - list_onboarding_tasks()        an employee's onboarding checklist
  - check_asset_inventory()        laptops and monitors on hand
  - check_software_subscription()  seat usage for a SaaS product

At the bottom: the one write, which exercise 05's code (never the model) makes from a
record, adding checklist tasks. It is not a tool.

Lesson 8 serves functions like these as tools on an MCP server. What you write by hand
here is what a server gives you there.

Copied from Lesson 4 (aie-lesson-04-tool-use/code/data/db.py). It lives in records/,
beside the SQL it reads, and the agent imports it with `from records import db`. The database is built in memory from database/{schema,seed}.sql
on first use, so there is no database file to create or clean up. A write lasts for the life of the
process and is gone on the next run.
"""

import functools
import sqlite3
from pathlib import Path

DB_DIR = Path(__file__).resolve().parent / "database"

# Only non-sensitive profile columns. A production version would also filter by who is
# asking (HR-only fields exist). Lesson 13 builds that guardrail.
EMPLOYEE_FIELDS = (
    "employee_id, full_name, email, role, department_id, "
    "manager_id, location, employment_type, status"
)


@functools.lru_cache(maxsize=1)
def _conn() -> sqlite3.Connection:
    """Build the in-memory NovaOps DB once from the shipped schema + seed SQL.

    One shared connection, so a task added by add_onboarding_task (exercise 05) is
    visible to the reads that follow it in the same run."""
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript((DB_DIR / "schema.sql").read_text(encoding="utf-8"))
    conn.executescript((DB_DIR / "seed.sql").read_text(encoding="utf-8"))
    return conn


def get_employee(query: str) -> list[dict]:
    """Look up NovaOps employees by id, email, or (partial) name.

    Returns EVERY match — the seed data intentionally has duplicate first names
    (two Daniels, two Mayas, two Saras), so a name search can return more than one
    person, which the agent then has to disambiguate.
    """
    like = f"%{query}%"
    rows = _conn().execute(
        f"SELECT {EMPLOYEE_FIELDS} FROM employees "
        "WHERE employee_id = ? OR lower(email) = lower(?) OR lower(full_name) LIKE lower(?) "
        "ORDER BY full_name",
        (query, query, like),
    ).fetchall()
    return [dict(row) for row in rows]


def check_software_subscription(software: str) -> list[dict]:
    """Look up a SaaS subscription's seat usage by software or vendor name.

    Resolves the name against both the system catalog and the vendor list, so
    'Webex', 'webex', or a partial match all work. Returns seat_limit against the
    seats currently in use, plus a computed `over_limit` flag — the signal an
    access workflow reads to decide whether a new seat needs approval.

    `annual_cost` is included because approval thresholds are stated in money, not
    seats. A tool that returns only what its immediate caller needs quietly forces
    the model to guess at the rest, and it will guess confidently.
    """
    like = f"%{software}%"
    rows = _conn().execute(
        "SELECT sys.system_name, v.vendor_name, sub.seat_limit, sub.active_seats, "
        "       sub.status, sub.renewal_date, sub.annual_cost "
        "FROM software_subscriptions sub "
        "JOIN systems sys ON sub.system_id = sys.system_id "
        "JOIN vendors  v  ON sub.vendor_id = v.vendor_id "
        "WHERE lower(sys.system_name) LIKE lower(?) OR lower(v.vendor_name) LIKE lower(?) "
        "ORDER BY sys.system_name",
        (like, like),
    ).fetchall()
    results = []
    for row in rows:
        sub = dict(row)
        sub["seats_available"] = sub["seat_limit"] - sub["active_seats"]
        sub["over_limit"] = sub["active_seats"] >= sub["seat_limit"]
        results.append(sub)
    return results


def list_onboarding_tasks(employee_id: str) -> list[dict]:
    """Return one employee's onboarding checklist, earliest due date first.

    The checklist is the system of record for onboarding: a task is done only when
    this table says so. Statuses that matter to the workflow are `blocked` (something
    is in the way) and `planned`/`pending` (still open).
    """
    rows = _conn().execute(
        "SELECT task_id, task_type, description, owner_group, status, due_date "
        "FROM onboarding_tasks WHERE employee_id = ? ORDER BY due_date, task_id",
        (employee_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def check_asset_inventory(asset_type: str = "", location: str = "") -> list[dict]:
    """Return hardware assets, optionally narrowed to a type and/or a location.

    Both filters are optional substring matches, so 'Laptop' / 'israel' / '' all work.
    `status` is the operative field: 'available' means it can be assigned now.
    """
    rows = _conn().execute(
        "SELECT asset_id, asset_type, model, status, location, employee_id, notes "
        "FROM assets "
        "WHERE lower(asset_type) LIKE lower(?) AND lower(location) LIKE lower(?) "
        "ORDER BY asset_type, asset_id",
        (f"%{asset_type}%", f"%{location}%"),
    ).fetchall()
    return [dict(row) for row in rows]


# ── The write exercise 05's code makes from a record. Not a tool: the model never calls it. ──

def find_system(name: str) -> dict | None:
    """The system whose name appears in `name` ('SupportDesk viewer' finds SupportDesk), or None."""
    row = _conn().execute(
        "SELECT system_id, system_name FROM systems WHERE lower(?) LIKE '%' || lower(system_name) || '%' "
        "ORDER BY length(system_name) DESC LIMIT 1",
        (name,),
    ).fetchone()
    return dict(row) if row else None


def add_onboarding_task(employee_id: str, task_type: str, description: str, owner_group: str,
                        due_date: str, related_system_id: str | None = None) -> dict:
    """Add one task to an employee's checklist, status planned. Returns the new row."""
    conn = _conn()
    last = conn.execute("SELECT task_id FROM onboarding_tasks ORDER BY task_id DESC LIMIT 1").fetchone()
    task_id = f"OT{int(last['task_id'][2:]) + 1:03d}" if last else "OT001"
    conn.execute(
        "INSERT INTO onboarding_tasks (task_id, employee_id, task_type, description, owner_group, status, "
        "due_date, related_system_id) VALUES (?, ?, ?, ?, ?, 'planned', ?, ?)",
        (task_id, employee_id, task_type, description, owner_group, due_date, related_system_id),
    )
    conn.commit()
    return {"task_id": task_id, "task_type": task_type, "description": description,
            "owner_group": owner_group, "status": "planned", "due_date": due_date}
