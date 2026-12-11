"""Module 5 - hybrid retriever.

question -> (1) query rewriting (LLM: standalone query + 2 variations)
         -> (2) HyDE (LLM writes a hypothetical answer passage)
         -> (3) BM25 keyword search + Qdrant vector search for every query
         -> (4) Reciprocal Rank Fusion (RRF, k=60) merges all ranked lists
         -> (5) cross-encoder reranking of the top 20 -> best top_k chunks
"""
import json
import re
import time
from typing import List

from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.llm.client import LLMClient
from src.rag.ingest import CHUNKS_FILE, COLLECTION, embed_query, embedder, qdrant

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RRF_K, CANDIDATES = 60, 20


class Rewrites(BaseModel):
    standalone: str
    variations: List[str]


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridRetriever:
    def __init__(self, llm=None):
        self.llm = llm or LLMClient()
        with open(CHUNKS_FILE, encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        self.by_id = {c["id"]: c for c in self.chunks}
        self.bm25 = BM25Okapi([tokenize(c["title"] + " " + c["text"]) for c in self.chunks])
        self.qdrant = qdrant()
        self.reranker = CrossEncoder(RERANK_MODEL)

    # ---------- LLM helpers ----------
    def rewrite(self, question, history=""):
        prompt = ("Rewrite the user's question for searching a company knowledge base "
                  "(policies, guides, FAQs, pricing, contracts, invoices, incident reports). "
                  "First make it a standalone question using the chat history, then give "
                  "2 different phrasings that use likely keywords.\n\n"
                  f"CHAT HISTORY:\n{history or '(none)'}\n\nQUESTION: {question}")
        raw = self.llm.generate(prompt, schema=Rewrites, temperature=0)
        return Rewrites.model_validate_json(raw)

    def hyde(self, question):
        prompt = ("Write a short passage (2-3 sentences) that could appear in a company "
                  "policy, guide or contract and would answer this question.\n\n"
                  f"QUESTION: {question}")
        return self.llm.generate(prompt, temperature=0.3, max_tokens=300)

    # ---------- search methods ----------
    def bm25_search(self, query, n=CANDIDATES):
        scores = self.bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:n]
        return [self.chunks[i]["id"] for i in top if scores[i] > 0]

    def vector_search(self, vector, n=CANDIDATES):
        hits = self.qdrant.query_points(COLLECTION, query=vector, limit=n).points
        return [str(h.id) for h in hits]

    @staticmethod
    def rrf(ranked_lists):
        scores = {}
        for lst in ranked_lists:
            for rank, cid in enumerate(lst):
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
        return sorted(scores, key=lambda c: -scores[c])

    def search(self, question, history="", top_k=5,
               use_rewrite=True, use_hyde=True, use_rerank=True):
        t0, info = time.time(), {}
        queries = [question]
        if use_rewrite:
            rw = self.rewrite(question, history)
            queries = [rw.standalone] + rw.variations[:2]
            info["rewrites"] = queries

        lists = []
        for q in queries:
            lists.append(self.bm25_search(q))
            lists.append(self.vector_search(embed_query(q)))
        if use_hyde:
            passage = self.hyde(queries[0])
            info["hyde"] = passage
            vec = embedder().encode(passage, normalize_embeddings=True).tolist()
            lists.append(self.vector_search(vec))

        results = [dict(self.by_id[c]) for c in self.rrf(lists)[:CANDIDATES]]
        if use_rerank and results:
            scores = self.reranker.predict([(queries[0], r["text"]) for r in results])
            for r, s in zip(results, scores):
                r["rerank_score"] = round(float(s), 3)
            results.sort(key=lambda r: -r["rerank_score"])
        info["seconds"] = round(time.time() - t0, 2)
        return results[:top_k], info


def main():
    r = HybridRetriever()
    tests = [
        "My money got taken two times, when will I get it back?",
        "What was the root cause of INC-2026-047?",
        "What is the notice period in the Kaveri Foods contract?",
        "What is on the office canteen menu?",          # not in the documents
    ]
    for q in tests:
        print(f"\nQ: {q}")
        vec_only = r.vector_search(embed_query(q), n=1)
        print(f"  vector-only top-1: {r.by_id[vec_only[0]]['file']}")
        hits, info = r.search(q, top_k=3)
        print(f"  rewrites: {info['rewrites']}")
        for h in hits:
            print(f"  hybrid  {h['rerank_score']:>7}  {h['file']} p{h['page']}: {h['text'][:70]}...")
        print(f"  ({info['seconds']}s)")
    print("\nLLM usage:", r.llm.cost_report())


if __name__ == "__main__":
    main()