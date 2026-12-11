"""Module 5 - grounded answers with citations.

retrieve (hybrid) -> relevance guard -> token-budgeted context
-> Gemini answers ONLY from context with [Source: file, Page X] after each fact
-> citations checked against the retrieved chunks.
Fallback when the answer is not in the documents: "I don't have information on that."
"""
import os
import re

from src.llm.client import LLMClient, count_tokens
from src.rag.retriever import HybridRetriever

NO_INFO = "I don't have information on that."
MIN_RERANK = float(os.getenv("RAG_MIN_RERANK", "-5"))
MAX_CONTEXT_TOKENS = 2000
CITE_RE = re.compile(r"\[Source:\s*([^,\]]+),\s*Page\s*(\d+)\]")

SYSTEM = f"""You are the NovaSuite customer-support assistant.
Rules:
1. Answer ONLY using the CONTEXT below. Never use outside knowledge.
2. After every fact, add its citation exactly as written in the context,
   for example [Source: refund_policy.pdf, Page 1].
3. If the context does not contain the answer, reply exactly: {NO_INFO}
4. Be short and clear: 1-4 sentences."""


def build_context(chunks):
    parts, used, total = [], [], 0
    for c in chunks:
        block = f"[Source: {c['file']}, Page {c['page']}]\n{c['text']}"
        t = count_tokens(block)
        if total + t > MAX_CONTEXT_TOKENS:
            break
        parts.append(block)
        used.append(c)
        total += t
    return "\n\n".join(parts), used, total


def check_citations(answer, used):
    allowed = {(c["file"], int(c["page"])) for c in used}
    cited = [(f.strip(), int(p)) for f, p in CITE_RE.findall(answer)]
    return {"cited": [f"{f} p{p}" for f, p in cited],
            "all_valid": all(c in allowed for c in cited),
            "has_citation": bool(cited)}


class RAGPipeline:
    def __init__(self, llm=None):
        self.llm = llm or LLMClient()
        self.retriever = HybridRetriever(self.llm)

    def _prepare(self, question, history=""):
        chunks, info = self.retriever.search(question, history=history, top_k=5)
        top = chunks[0]["rerank_score"] if chunks else -99
        if top < MIN_RERANK:
            return None, [], {"top_rerank": top, **info}
        context, used, tokens = build_context(chunks)
        prompt = (f"CHAT HISTORY:\n{history or '(none)'}\n\nCONTEXT:\n{context}\n\n"
                  f"QUESTION: {question}")
        return prompt, used, {"top_rerank": top, "context_tokens": tokens, **info}

    @staticmethod
    def _sources(used):
        return [{"file": c["file"], "page": c["page"], "title": c["title"],
                 "score": c.get("rerank_score")} for c in used]

    def answer(self, question, history=""):
        prompt, used, info = self._prepare(question, history)
        if prompt is None:
            return {"answer": NO_INFO, "sources": [], "grounded": False, "info": info}
        text = self.llm.generate(prompt, system=SYSTEM, temperature=0.1, max_tokens=600).strip()
        grounded = NO_INFO not in text
        return {"answer": text, "sources": self._sources(used) if grounded else [],
                "grounded": grounded, "citations": check_citations(text, used),
                "contexts": [c["text"] for c in used], "info": info}

    def stream_answer(self, question, history=""):
        """Yields events: sources first, then tokens, then done (for SSE)."""
        prompt, used, info = self._prepare(question, history)
        if prompt is None:
            yield {"type": "sources", "sources": []}
            yield {"type": "token", "text": NO_INFO}
            yield {"type": "done", "answer": NO_INFO, "info": info}
            return
        yield {"type": "sources", "sources": self._sources(used)}
        parts = []
        for piece in self.llm.stream(prompt, system=SYSTEM, temperature=0.1, max_tokens=600):
            parts.append(piece)
            yield {"type": "token", "text": piece}
        text = "".join(parts).strip()
        yield {"type": "done", "answer": text, "citations": check_citations(text, used),
               "info": info}


def main():
    rag = RAGPipeline()
    questions = [
        "How long do I have to ask for a refund on a monthly plan?",
        "What was the root cause of INC-2026-047?",
        "What is the notice period in the Kaveri Foods contract?",
        "What is on the office canteen menu?",
    ]
    for q in questions:
        r = rag.answer(q)
        print(f"\nQ: {q}\nA: {r['answer']}")
        print(f"   top rerank={r['info']['top_rerank']} | citations={r.get('citations')}")

    print("\nStreaming demo:")
    for ev in rag.stream_answer("Which browsers are supported?"):
        if ev["type"] == "sources":
            print("  sources:", [f"{s['file']} p{s['page']}" for s in ev["sources"]])
        elif ev["type"] == "token":
            print(ev["text"], end="", flush=True)
    print("\n\nLLM usage:", rag.llm.cost_report())


if __name__ == "__main__":
    main()