"""Shared Gemini client for Modules 4-6.

- Retries with exponential backoff on 429 / 5xx (and empty replies)
- Switches to a fallback model after repeated failures
- Token counting: tiktoken estimate + real usage reported by Gemini
- Cost tracking from COST_PER_1M_TOKENS in .env
- Streaming, JSON (Pydantic schema) output, temperature and top_p controls
"""
import os
import random
import time
from dataclasses import dataclass

import tiktoken
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

load_dotenv()
ENC = tiktoken.get_encoding("cl100k_base")
RETRY_CODES = {429, 500, 502, 503, 504}


def count_tokens(text):
    """Token estimate with tiktoken (used for budgets and context windows)."""
    return len(ENC.encode(text or ""))


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    retries: int = 0

    @property
    def total_tokens(self):
        return self.input_tokens + self.output_tokens

    def cost(self, per_million):
        return self.total_tokens / 1_000_000 * per_million


class LLMClient:
    def __init__(self, model=None, max_retries=5):
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is missing in .env")
        self.client = genai.Client(api_key=key)
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.fallback = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash")
        self.max_retries = max_retries
        self.price = float(os.getenv("COST_PER_1M_TOKENS", "0.40"))
        self.usage = Usage()

    # ---------- helpers ----------
    def _config(self, system, temperature, schema, max_tokens, top_p=None):
        kw = dict(system_instruction=system, temperature=temperature,
                  max_output_tokens=max_tokens)
        if top_p is not None:
            kw["top_p"] = top_p
        if schema is not None:
            kw.update(response_mime_type="application/json", response_schema=schema)
        return types.GenerateContentConfig(**kw)

    def _record(self, resp, prompt, text):
        um = getattr(resp, "usage_metadata", None)
        self.usage.calls += 1
        self.usage.input_tokens += (um.prompt_token_count if um and um.prompt_token_count
                                    else count_tokens(str(prompt)))
        self.usage.output_tokens += (um.candidates_token_count if um and um.candidates_token_count
                                     else count_tokens(text))

    def _backoff(self, attempt, reason):
        wait = min(60, 2 ** attempt) + random.uniform(0, 1)
        self.usage.retries += 1
        print(f"  [retry] {reason} -> waiting {wait:.1f}s (attempt {attempt + 1})")
        time.sleep(wait)

    def _pick_model(self, attempt):
        return self.fallback if attempt >= 2 else self.model

    # ---------- public API ----------
    def generate(self, prompt, system=None, temperature=0.2, schema=None,
                 max_tokens=4096, top_p=None):
        """One full reply as text (JSON text when a schema is given)."""
        cfg = self._config(system, temperature, schema, max_tokens, top_p)
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.models.generate_content(
                    model=self._pick_model(attempt), contents=prompt, config=cfg)
                text = resp.text or ""
                if not text.strip():
                    raise ValueError("empty reply")
                self._record(resp, prompt, text)
                return text
            except errors.APIError as e:
                code = getattr(e, "code", None)
                if code not in RETRY_CODES or attempt == self.max_retries:
                    raise
                self._backoff(attempt, f"HTTP {code}")
            except ValueError:
                if attempt == self.max_retries:
                    raise
                self._backoff(attempt, "empty reply")

    def stream(self, prompt, system=None, temperature=0.2, max_tokens=2048, top_p=None):
        """Yield the reply piece by piece (for streaming chat)."""
        cfg = self._config(system, temperature, None, max_tokens, top_p)
        for attempt in range(self.max_retries + 1):
            parts, last = [], None
            try:
                for chunk in self.client.models.generate_content_stream(
                        model=self._pick_model(attempt), contents=prompt, config=cfg):
                    last = chunk
                    if chunk.text:
                        parts.append(chunk.text)
                        yield chunk.text
                self._record(last, prompt, "".join(parts))
                return
            except errors.APIError as e:
                code = getattr(e, "code", None)
                if parts or code not in RETRY_CODES or attempt == self.max_retries:
                    raise
                self._backoff(attempt, f"HTTP {code}")

    def cost_report(self):
        u = self.usage
        return {"calls": u.calls, "input_tokens": u.input_tokens,
                "output_tokens": u.output_tokens, "total_tokens": u.total_tokens,
                "retries": u.retries, "cost_usd": round(u.cost(self.price), 6)}


if __name__ == "__main__":
    llm = LLMClient()
    print("Model:", llm.model, "| fallback:", llm.fallback)
    print("tiktoken estimate for 'Hello Yoho team':", count_tokens("Hello Yoho team"))
    print("Reply:", llm.generate("Reply with exactly: Gemini OK", top_p=0.5))
    print("Streaming: ", end="")
    for piece in llm.stream("Count from 1 to 5, separated by spaces."):
        print(piece, end="", flush=True)
    print("\nUsage:", llm.cost_report())