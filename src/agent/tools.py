"""Module 6 - agent tools with JSON schemas (Pydantic), risk levels and approval rules.
Write/send tools (send_email, update_crm) require human approval (HITL).
Tool outputs are PII-masked and scanned for indirect prompt injection."""
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable, List, Optional, Type

import requests
from pydantic import BaseModel, Field

from src.agent import store
from src.agent.guards import mask_pii, sanitize_observation
from src.agent.ml_tools import classify_ticket, predict_churn
from src.agent.sql_guard import run_select, schema_text

REPORT_DIR = Path(__file__).resolve().parents[2] / "reports" / "agent_reports"


class SqlArgs(BaseModel):
    sql: str = Field(description="ONE read-only PostgreSQL SELECT query")


class SearchArgs(BaseModel):
    query: str
    top_k: int = Field(3, ge=1, le=5)


class CustomerArgs(BaseModel):
    customer_id: str = Field(description="Customer ID, e.g. C00042")


class TicketArgs(BaseModel):
    text: str


class FxArgs(BaseModel):
    amount: float = Field(gt=0)
    from_currency: str = Field(min_length=3, max_length=3)
    to_currency: str = Field(min_length=3, max_length=3)


class DraftArgs(BaseModel):
    to: str = Field(description="Customer ID (preferred, e.g. C00042) or email address")
    subject: str
    body: str


class SendArgs(BaseModel):
    email_id: int


class CrmArgs(BaseModel):
    customer_id: str
    status: Optional[str] = Field(None, description="e.g. at_risk, contacted, retained")
    notes: Optional[str] = None
    next_follow_up: Optional[date] = None


class ReportArgs(BaseModel):
    title: str
    findings: List[str]
    recommendations: List[str] = []


# ---------- implementations: fn(args, ctx) -> dict ----------
_retriever = None


def t_search(a, ctx):
    global _retriever
    if _retriever is None:
        from src.rag.retriever import HybridRetriever
        _retriever = HybridRetriever(ctx.get("llm"))
    hits, _ = _retriever.search(a.query, top_k=a.top_k, use_rewrite=False, use_hyde=False)
    return {"results": [{"source": f"{h['file']}, Page {h['page']}",
                         "score": h.get("rerank_score"), "text": h["text"][:500]} for h in hits]}


def t_fx(a, ctx):
    url = f"https://open.er-api.com/v6/latest/{a.from_currency.upper()}"
    r = requests.get(url, timeout=5)
    r.raise_for_status()
    data = r.json()
    if data.get("result") != "success":
        raise RuntimeError("Exchange-rate API returned an error")
    rate = data["rates"][a.to_currency.upper()]
    return {"rate": rate, "converted": round(a.amount * rate, 2),
            "updated": data.get("time_last_update_utc"), "source": "open.er-api.com"}


def t_draft(a, ctx):
    to = a.to
    if re.fullmatch(r"C\d+", to):      # look up the address server-side (LLM never sees it)
        rows = run_select(f"SELECT email FROM customers WHERE customer_id = '{to}'")["rows"]
        if not rows:
            raise ValueError(f"Unknown customer_id {to}")
        to = rows[0][0]
    email_id = store.draft_email(ctx["run_id"], to, a.subject, a.body)
    return {"email_id": email_id, "status": "draft", "to": a.to}


def t_send(a, ctx):
    row = store.send_email(a.email_id)
    if not row:
        raise ValueError(f"Email {a.email_id} not found")
    return {"email_id": a.email_id, "status": "sent (mock outbox)"}


def t_report(a, ctx):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / f"{ctx['run_id']}.md"
    lines = [f"# {a.title}", "", "## Findings"] + [f"- {f}" for f in a.findings]
    if a.recommendations:
        lines += ["", "## Recommendations"] + [f"- {r}" for r in a.recommendations]
    path.write_text("\n".join(lines), encoding="utf-8")
    return {"report": str(path.relative_to(REPORT_DIR.parents[1]))}


@dataclass
class Tool:
    name: str
    description: str
    args: Type[BaseModel]
    fn: Callable
    risk: str = "low"
    needs_approval: bool = False


TOOLS = [
    Tool("query_sales_db", "Run one read-only SQL SELECT on the sales database.",
         SqlArgs, lambda a, c: run_select(a.sql)),
    Tool("search_knowledge_base", "Search company policies, guides, FAQs, contracts, "
         "invoices and incident reports. Returns cited passages.", SearchArgs, t_search),
    Tool("predict_churn", "ML model: churn probability and risk band for a customer.",
         CustomerArgs, lambda a, c: predict_churn(a.customer_id)),
    Tool("classify_ticket", "NLP: intent, category, priority, sentiment and entities "
         "of a support ticket text.", TicketArgs, lambda a, c: classify_ticket(a.text)),
    Tool("get_exchange_rate", "Live external API: convert an amount between currencies.",
         FxArgs, t_fx),
    Tool("draft_email", "Save an email draft (not sent). Returns email_id.", DraftArgs, t_draft),
    Tool("send_email", "Send a drafted email by email_id.", SendArgs, t_send,
         risk="high", needs_approval=True),
    Tool("update_crm", "Update a customer's CRM record (status, notes, follow-up date).",
         CrmArgs, lambda a, c: store.crm_update(a.customer_id, a.status, a.notes,
                                                 a.next_follow_up), risk="medium",
         needs_approval=True),
    Tool("create_summary_report", "Write a markdown summary report of findings.",
         ReportArgs, t_report),
]
BY_NAME = {t.name: t for t in TOOLS}


def describe_tools():
    out = []
    for t in TOOLS:
        schema = t.args.model_json_schema()
        desc = t.description
        if t.name == "query_sales_db":
            desc += "\nTables:\n" + schema_text()
        out.append({"name": t.name, "description": desc, "risk": t.risk,
                    "needs_human_approval": t.needs_approval,
                    "parameters": {"properties": schema.get("properties", {}),
                                   "required": schema.get("required", [])}})
    return json.dumps(out, indent=1, default=str)


def validate(name, raw_args):
    if name not in BY_NAME:
        raise KeyError(f"Unknown tool '{name}'. Use one of: {', '.join(BY_NAME)}")
    tool = BY_NAME[name]
    return tool, tool.args.model_validate(raw_args or {})


def run_tool(tool, args, ctx):
    """Execute a tool; errors become observations so the agent can recover."""
    try:
        result = tool.fn(args, ctx)
        text, _ = mask_pii(json.dumps(result, default=str))
        text, hits = sanitize_observation(text)
        return {"ok": True, "result": text[:3000], "injection_flags": len(hits)}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    store.init()
    ctx = {"run_id": "tool_test", "llm": None}
    print(f"{len(TOOLS)} tools:", ", ".join(BY_NAME))
    tests = [
        ("query_sales_db", {"sql": "SELECT customer_id, contract_type FROM customers "
                                   "WHERE churn = 1 LIMIT 2"}),
        ("predict_churn", {"customer_id": "C99999"}),          # error -> observation
        ("get_exchange_rate", {"amount": 100, "from_currency": "USD", "to_currency": "INR"}),
        ("search_knowledge_base", {"query": "refund window monthly plan", "top_k": 1}),
        ("classify_ticket", {"text": "Please reset my password, I am locked out"}),
    ]
    for name, args in tests:
        tool, a = validate(name, args)
        print(f"\n{name}: {str(run_tool(tool, a, ctx))[:300]}")
    try:
        validate("get_exchange_rate", {"amount": -5})
    except Exception as e:
        print("\nSchema validation works:", type(e).__name__)