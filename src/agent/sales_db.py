"""Module 6 - load the Day 1 clean data (customers, orders) into PostgreSQL
and create a read-only role 'agent_reader' that can only SELECT."""
import os
from pathlib import Path

import pandas as pd
import psycopg
from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
ADMIN_URL = os.getenv("CHAT_DB_URL")
TABLES = {"customers": "customers_clean.csv", "orders": "orders_clean.csv"}


def pg_type(s):
    if pd.api.types.is_bool_dtype(s):
        return "BOOLEAN"
    if pd.api.types.is_integer_dtype(s):
        return "BIGINT"
    if pd.api.types.is_float_dtype(s):
        return "DOUBLE PRECISION"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "TIMESTAMP"
    return "TEXT"


def load_table(conn, name, df):
    for col in df.columns:
        if "date" in col.lower():
            df[col] = pd.to_datetime(df[col], errors="coerce")
    cols = ", ".join(f'"{c}" {pg_type(df[c])}' for c in df.columns)
    conn.execute(f"DROP TABLE IF EXISTS {name} CASCADE")
    conn.execute(f"CREATE TABLE {name} ({cols})")
    clean = df.astype(object).where(df.notna(), None)
    col_list = ", ".join(f'"{c}"' for c in df.columns)
    with conn.cursor() as cur:
        with cur.copy(f"COPY {name} ({col_list}) FROM STDIN") as cp:
            for row in clean.itertuples(index=False):
                cp.write_row(row)
    return len(df)


def load():
    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        for name, file in TABLES.items():
            n = load_table(conn, name, pd.read_csv(PROCESSED / file))
            print(f"Loaded {name}: {n} rows")
        conn.execute("""DO $$ BEGIN
            IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'agent_reader') THEN
                CREATE ROLE agent_reader LOGIN PASSWORD 'reader';
            END IF; END $$;""")
        conn.execute("GRANT SELECT ON customers, orders TO agent_reader")
    print("Read-only role agent_reader can SELECT customers, orders")


if __name__ == "__main__":
    load()