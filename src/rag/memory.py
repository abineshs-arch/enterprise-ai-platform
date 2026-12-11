"""Module 5 - chat history in PostgreSQL with a sliding window + summarisation.

- Every message is stored with its token count (tiktoken).
- The last WINDOW_MESSAGES messages (within WINDOW_TOKENS) are sent as recent history.
- Older messages are folded into a running summary by the LLM, so the prompt
  never grows without limit.
- Tokens and cost are tracked per session.
"""
import os

import psycopg
from dotenv import load_dotenv

from src.llm.client import LLMClient, count_tokens

load_dotenv()
WINDOW_MESSAGES, WINDOW_TOKENS = 6, 1200

SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id TEXT PRIMARY KEY,
    summary TEXT NOT NULL DEFAULT '',
    summarised_upto INT NOT NULL DEFAULT 0,
    total_tokens INT NOT NULL DEFAULT 0,
    cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE TABLE IF NOT EXISTS chat_messages (
    id SERIAL PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    tokens INT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now());
"""


class ChatMemory:
    def __init__(self, llm=None, url=None):
        self.url = url or os.getenv("CHAT_DB_URL")
        if not self.url:
            raise RuntimeError("CHAT_DB_URL is missing in .env")
        self.llm = llm or LLMClient()
        with self._conn() as c:
            c.execute(SCHEMA)

    def _conn(self):
        return psycopg.connect(self.url, autocommit=True)

    def ensure_session(self, sid):
        with self._conn() as c:
            c.execute("INSERT INTO chat_sessions (session_id) VALUES (%s) "
                      "ON CONFLICT DO NOTHING", (sid,))

    def add_message(self, sid, role, content):
        self.ensure_session(sid)
        with self._conn() as c:
            c.execute("INSERT INTO chat_messages (session_id, role, content, tokens) "
                      "VALUES (%s, %s, %s, %s)", (sid, role, content, count_tokens(content)))

    def add_usage(self, sid, tokens, cost):
        with self._conn() as c:
            c.execute("UPDATE chat_sessions SET total_tokens = total_tokens + %s, "
                      "cost_usd = cost_usd + %s WHERE session_id = %s", (tokens, cost, sid))

    def _summarise(self, old_summary, messages):
        convo = "\n".join(f"{r}: {t}" for _, r, t, _ in messages)
        prompt = ("Update the running summary of a customer-support chat. Keep facts, "
                  "the customer's goal, and open questions. Max 80 words.\n\n"
                  f"CURRENT SUMMARY:\n{old_summary or '(empty)'}\n\nNEW MESSAGES:\n{convo}")
        return self.llm.generate(prompt, temperature=0, max_tokens=300).strip()

    def history(self, sid):
        """Summary of older messages + sliding window of recent ones, as text."""
        self.ensure_session(sid)
        with self._conn() as c:
            summary, upto = c.execute("SELECT summary, summarised_upto FROM chat_sessions "
                                      "WHERE session_id = %s", (sid,)).fetchone()
            rows = c.execute("SELECT id, role, content, tokens FROM chat_messages "
                             "WHERE session_id = %s AND id > %s ORDER BY id",
                             (sid, upto)).fetchall()
        window, used = [], 0
        for row in reversed(rows):
            if len(window) >= WINDOW_MESSAGES or used + row[3] > WINDOW_TOKENS:
                break
            window.insert(0, row)
            used += row[3]
        older = rows[:len(rows) - len(window)]
        if older:
            summary = self._summarise(summary, older)
            with self._conn() as c:
                c.execute("UPDATE chat_sessions SET summary = %s, summarised_upto = %s "
                          "WHERE session_id = %s", (summary, older[-1][0], sid))
        lines = [f"Summary of earlier conversation: {summary}"] if summary else []
        lines += [f"{r.capitalize()}: {t}" for _, r, t, _ in window]
        return "\n".join(lines)

    def stats(self, sid):
        with self._conn() as c:
            s = c.execute("SELECT summary, total_tokens, cost_usd FROM chat_sessions "
                          "WHERE session_id = %s", (sid,)).fetchone()
            n = c.execute("SELECT count(*) FROM chat_messages WHERE session_id = %s",
                          (sid,)).fetchone()[0]
        return {"messages": n, "summary": s[0], "total_tokens": s[1],
                "cost_usd": round(s[2], 6)}

    def clear(self, sid):
        with self._conn() as c:
            c.execute("DELETE FROM chat_sessions WHERE session_id = %s", (sid,))


def main():
    from src.rag.answer import RAGPipeline
    rag = RAGPipeline()
    mem = ChatMemory(rag.llm)
    sid = "demo-session"
    mem.clear(sid)
    turns = ["What is the refund window for a monthly plan?",
             "And for annual plans?",                       # follow-up needs history
             "How long does the refund take to reach me?",
             "Which payment methods do you accept?",
             "Can Enterprise customers pay by bank transfer?"]
    for q in turns:
        before = rag.llm.usage.total_tokens
        hist = mem.history(sid)
        r = rag.answer(q, history=hist)
        mem.add_message(sid, "user", q)
        mem.add_message(sid, "assistant", r["answer"])
        used = rag.llm.usage.total_tokens - before
        mem.add_usage(sid, used, used / 1e6 * rag.llm.price)
        print(f"\nQ: {q}\nA: {r['answer']}\n   (history sent: {len(hist)} chars, {used} tokens this turn)")
    print("\nSession stats:", mem.stats(sid))


if __name__ == "__main__":
    main()