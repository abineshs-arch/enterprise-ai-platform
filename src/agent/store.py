"""Module 6 - agent storage in PostgreSQL: runs, pending_actions (HITL),
timestamped audit log, mock CRM and mock email outbox."""
import os
import uuid

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

load_dotenv()
URL = os.getenv("CHAT_DB_URL")

SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_runs (
    run_id TEXT PRIMARY KEY, goal TEXT NOT NULL, status TEXT NOT NULL,
    steps JSONB NOT NULL DEFAULT '[]', messages JSONB NOT NULL DEFAULT '[]',
    final_answer TEXT, tokens INT NOT NULL DEFAULT 0,
    cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS pending_actions (
    action_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES agent_runs(run_id) ON DELETE CASCADE,
    tool TEXT NOT NULL, args JSONB NOT NULL, risk TEXT NOT NULL, reason TEXT,
    status TEXT NOT NULL DEFAULT 'pending', decided_by TEXT, decided_at TIMESTAMPTZ,
    result JSONB, created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS audit_log (
    id SERIAL PRIMARY KEY, ts TIMESTAMPTZ NOT NULL DEFAULT now(),
    run_id TEXT, event TEXT NOT NULL, detail JSONB);
CREATE TABLE IF NOT EXISTS crm_records (
    customer_id TEXT PRIMARY KEY, status TEXT, notes TEXT, next_follow_up DATE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS email_outbox (
    id SERIAL PRIMARY KEY, run_id TEXT, to_addr TEXT NOT NULL, subject TEXT NOT NULL,
    body TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'draft',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(), sent_at TIMESTAMPTZ);
"""
RUN_FIELDS = {"status", "steps", "messages", "final_answer", "tokens", "cost_usd"}


def conn():
    return psycopg.connect(URL, autocommit=True, row_factory=dict_row)


def init():
    with conn() as c:
        c.execute(SCHEMA)


# ---------- audit log ----------
def audit(run_id, event, detail=None):
    with conn() as c:
        c.execute("INSERT INTO audit_log (run_id, event, detail) VALUES (%s, %s, %s)",
                  (run_id, event, Jsonb(detail or {})))


def get_audit(run_id):
    with conn() as c:
        return c.execute("SELECT ts, event, detail FROM audit_log WHERE run_id = %s "
                         "ORDER BY id", (run_id,)).fetchall()


# ---------- runs ----------
def create_run(goal):
    run_id = "run_" + uuid.uuid4().hex[:10]
    with conn() as c:
        c.execute("INSERT INTO agent_runs (run_id, goal, status) VALUES (%s, %s, 'running')",
                  (run_id, goal))
    audit(run_id, "run_started", {"goal": goal})
    return run_id


def save_run(run_id, **fields):
    sets, vals = [], []
    for k, v in fields.items():
        if k in RUN_FIELDS:
            sets.append(f"{k} = %s")
            vals.append(Jsonb(v) if k in ("steps", "messages") else v)
    with conn() as c:
        c.execute(f"UPDATE agent_runs SET {', '.join(sets)}, updated_at = now() "
                  f"WHERE run_id = %s", (*vals, run_id))


def get_run(run_id):
    with conn() as c:
        return c.execute("SELECT * FROM agent_runs WHERE run_id = %s", (run_id,)).fetchone()


# ---------- HITL pending actions ----------
def create_pending(run_id, tool, args, risk, reason):
    action_id = "act_" + uuid.uuid4().hex[:10]
    with conn() as c:
        c.execute("INSERT INTO pending_actions (action_id, run_id, tool, args, risk, reason) "
                  "VALUES (%s, %s, %s, %s, %s, %s)",
                  (action_id, run_id, tool, Jsonb(args), risk, reason))
    audit(run_id, "hitl_pause", {"action_id": action_id, "tool": tool, "args": args})
    return action_id


def get_pending(action_id):
    with conn() as c:
        return c.execute("SELECT * FROM pending_actions WHERE action_id = %s",
                         (action_id,)).fetchone()


def list_pending():
    with conn() as c:
        return c.execute("SELECT * FROM pending_actions WHERE status = 'pending' "
                         "ORDER BY created_at").fetchall()


def decide(action_id, approved, by):
    status = "approved" if approved else "rejected"
    with conn() as c:
        row = c.execute("UPDATE pending_actions SET status = %s, decided_by = %s, "
                        "decided_at = now() WHERE action_id = %s AND status = 'pending' "
                        "RETURNING *", (status, by, action_id)).fetchone()
    if row:
        audit(row["run_id"], f"hitl_{status}", {"action_id": action_id, "by": by})
    return row


def mark_executed(action_id, result):
    with conn() as c:
        c.execute("UPDATE pending_actions SET status = 'executed', result = %s "
                  "WHERE action_id = %s", (Jsonb(result), action_id))


# ---------- mock CRM ----------
def crm_get(customer_id):
    with conn() as c:
        return c.execute("SELECT * FROM crm_records WHERE customer_id = %s",
                         (customer_id,)).fetchone()


def crm_update(customer_id, status=None, notes=None, next_follow_up=None):
    with conn() as c:
        return c.execute(
            "INSERT INTO crm_records (customer_id, status, notes, next_follow_up) "
            "VALUES (%s, %s, %s, %s) ON CONFLICT (customer_id) DO UPDATE SET "
            "status = COALESCE(EXCLUDED.status, crm_records.status), "
            "notes = COALESCE(EXCLUDED.notes, crm_records.notes), "
            "next_follow_up = COALESCE(EXCLUDED.next_follow_up, crm_records.next_follow_up), "
            "updated_at = now() RETURNING *",
            (customer_id, status, notes, next_follow_up)).fetchone()


# ---------- mock email outbox ----------
def draft_email(run_id, to_addr, subject, body):
    with conn() as c:
        return c.execute("INSERT INTO email_outbox (run_id, to_addr, subject, body) "
                         "VALUES (%s, %s, %s, %s) RETURNING id", (run_id, to_addr, subject, body)
                         ).fetchone()["id"]


def send_email(email_id):
    with conn() as c:
        return c.execute("UPDATE email_outbox SET status = 'sent', sent_at = now() "
                         "WHERE id = %s RETURNING *", (email_id,)).fetchone()


if __name__ == "__main__":
    init()
    rid = create_run("test run")
    aid = create_pending(rid, "send_email", {"to": "a@b.com"}, "high", "sends email")
    print("Pending:", get_pending(aid)["status"])
    print("Decide:", decide(aid, True, "abinesh")["status"])
    print("CRM:", crm_update("C00001", status="at_risk", notes="test note"))
    for row in get_audit(rid):
        print(f"  {row['ts']:%H:%M:%S}  {row['event']:<14} {row['detail']}")