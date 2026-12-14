"""Shared pytest fixtures.

The real Gemini client is replaced by FakeLLM, so tests are fast, free and repeatable.
Postgres (port 15433) and Qdrant (port 6333) must be running in Docker.
"""
import json

import pytest
from fastapi.testclient import TestClient

from src.llm.client import Usage

SCHEMA_REPLIES = {
    "Classification": {"doc_type": "policy", "reason": "fake classifier"},
    "GeneralAnalysis": {"summary": "Refund rules.", "key_points": ["14 days"],
                        "action_items": ["Check the payment date"]},
}


class FakeLLM:
    """Scripted stand-in for LLMClient with the same public methods."""

    def __init__(self, *args, **kwargs):
        self.model = self.fallback = "fake-llm"
        self.price = 0.40
        self.usage = Usage()
        self.script = []           # queued agent steps (dicts) or raw strings

    def _count(self, text):
        self.usage.calls += 1
        self.usage.input_tokens += 10
        self.usage.output_tokens += len(text) // 4 + 1

    def generate(self, prompt, system=None, temperature=0.2, schema=None,
                 max_tokens=4096, top_p=None):
        name = getattr(schema, "__name__", None)
        if name == "Step":
            item = self.script.pop(0) if self.script else {
                "thought": "All done.", "action": "final_answer",
                "action_input_json": json.dumps({"answer": "Done."})}
            reply = item if isinstance(item, str) else json.dumps(item)
        elif name == "Rewrites":
            q = str(prompt).rsplit("QUESTION:", 1)[-1].strip()
            reply = json.dumps({"standalone": q, "variations": [q]})
        elif name in SCHEMA_REPLIES:
            reply = json.dumps(SCHEMA_REPLIES[name])
        elif schema is not None:
            raise NotImplementedError(f"FakeLLM has no reply for schema {name}")
        else:
            reply = "Monthly plans can be refunded within 14 days."
        self._count(reply)
        return reply

    def stream(self, prompt, system=None, temperature=0.2, max_tokens=2048, top_p=None):
        text = "Monthly plans can be refunded within 14 days [Source: refund_policy.pdf, Page 1]."
        for word in text.split(" "):
            yield word + " "
        self._count(text)

    def cost_report(self):
        u = self.usage
        return {"calls": u.calls, "input_tokens": u.input_tokens,
                "output_tokens": u.output_tokens, "total_tokens": u.total_tokens,
                "retries": 0, "cost_usd": round(u.cost(self.price), 6)}


@pytest.fixture(scope="session")
def client():
    import api.main as main
    import api.security as security
    main.LLMClient = FakeLLM            # every component gets the fake
    security.RATE = 10_000              # tests must not hit the normal rate limit
    with TestClient(main.app) as c:
        yield c


@pytest.fixture(scope="session")
def headers():
    import api.security as security
    return {"x-api-key": security.API_KEY}


@pytest.fixture
def fake_llm(client):
    import api.main as main
    llm = main.S["llm"]
    llm.script.clear()
    return llm