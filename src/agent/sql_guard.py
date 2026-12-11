"""Module 6 - guarded read-only SQL for the agent's 'query sales DB' tool.
Single SELECT/WITH only, no write keywords, max 50 rows, 5 s timeout,
run as the read-only role agent_reader."""
import os
import re

import psycopg
from dotenv import load_dotenv

load_dotenv()
READER_URL = os.getenv("AGENT_DB_READER_URL")
FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|grant|revoke|"
                       r"truncate|copy|merge|call|do|vacuum|set)\b", re.I)


def schema_text():
    """Short schema description given to the LLM so it can write SQL."""
    with psycopg.connect(READER_URL) as c:
        rows = c.execute(
            "SELECT table_name, column_name, data_type FROM information_schema.columns "
            "WHERE table_name IN ('customers', 'orders') "
            "ORDER BY table_name, ordinal_position").fetchall()
    out = {}
    for t, col, typ in rows:
        out.setdefault(t, []).append(f"{col} ({typ})")
    return "\n".join(f"{t}: {', '.join(cols)}" for t, cols in out.items())


def run_select(sql, max_rows=50):
    s = sql.strip().rstrip(";").strip()
    if ";" in s or not re.match(r"^(select|with)\b", s, re.I) or FORBIDDEN.search(s):
        raise ValueError("Only a single read-only SELECT query is allowed")
    with psycopg.connect(READER_URL) as c:
        c.execute("SET statement_timeout = 5000")
        cur = c.execute(f"SELECT * FROM ({s}) AS q LIMIT {int(max_rows)}")
        cols = [d.name for d in cur.description]
        rows = [[None if v is None else str(v) for v in r] for r in cur.fetchall()]
        return {"columns": cols, "rows": rows}


if __name__ == "__main__":
    print("Schema for the agent:\n" + schema_text())
    print("\nTest query:", run_select(
        "SELECT region, count(*) AS customers FROM customers GROUP BY region ORDER BY 2 DESC"))
    try:
        run_select("DROP TABLE customers")
    except ValueError as e:
        print("Guard test (DROP blocked):", e)