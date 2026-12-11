"""Module 5 - async FastAPI service for the RAG assistant.

GET    /health
POST   /rag/search            hybrid search only (no LLM answer)
POST   /rag/chat              streaming answer (Server-Sent Events) + PostgreSQL history
GET    /rag/sessions/{id}     messages, summary, tokens, cost
DELETE /rag/sessions/{id}

Run: uvicorn api.rag_api:app --port 8000
"""
import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.llm.client import count_tokens
from src.rag.answer import RAGPipeline
from src.rag.memory import ChatMemory

MAX_MESSAGE_TOKENS = 500
MAX_SESSION_TOKENS = int(os.getenv("MAX_SESSION_TOKENS", "50000"))
state = {}


@asynccontextmanager
async def lifespan(app):
    state["rag"] = RAGPipeline()            # loads models once at startup
    state["mem"] = ChatMemory(state["rag"].llm)
    yield


app = FastAPI(title="NovaSuite RAG API", version="1.0", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(5, ge=1, le=10)


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=2000)


@app.get("/health")
async def health():
    return {"status": "ok", "chunks": len(state["rag"].retriever.chunks)}


@app.post("/rag/search")
async def search(req: SearchRequest):
    hits, info = await run_in_threadpool(state["rag"].retriever.search, req.query, "", req.top_k)
    return {"query": req.query, "rewrites": info.get("rewrites"), "seconds": info["seconds"],
            "results": [{"file": h["file"], "page": h["page"], "title": h["title"],
                         "score": h.get("rerank_score"), "text": h["text"]} for h in hits]}


@app.post("/rag/chat")
async def chat(req: ChatRequest):
    if count_tokens(req.message) > MAX_MESSAGE_TOKENS:
        raise HTTPException(413, f"Message is longer than {MAX_MESSAGE_TOKENS} tokens")
    rag, mem, sid = state["rag"], state["mem"], req.session_id
    await run_in_threadpool(mem.ensure_session, sid)
    stats = await run_in_threadpool(mem.stats, sid)
    if stats["total_tokens"] >= MAX_SESSION_TOKENS:
        raise HTTPException(429, "Token budget for this session is used up")
    history = await run_in_threadpool(mem.history, sid)

    def events():
        before = rag.llm.usage.total_tokens
        try:
            for ev in rag.stream_answer(req.message, history):
                if ev["type"] == "done":
                    used = rag.llm.usage.total_tokens - before
                    cost = used / 1e6 * rag.llm.price
                    mem.add_message(sid, "user", req.message)
                    mem.add_message(sid, "assistant", ev["answer"])
                    mem.add_usage(sid, used, cost)
                    ev = {**ev, "tokens": used, "cost_usd": round(cost, 6)}
                yield f"data: {json.dumps(ev, default=str)}\n\n"
        except Exception as e:                      # send the error to the client
            yield f"data: {json.dumps({'type': 'error', 'detail': str(e)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/rag/sessions/{session_id}")
async def session_stats(session_id: str):
    await run_in_threadpool(state["mem"].ensure_session, session_id)
    return await run_in_threadpool(state["mem"].stats, session_id)


@app.delete("/rag/sessions/{session_id}")
async def clear_session(session_id: str):
    await run_in_threadpool(state["mem"].clear, session_id)
    return {"cleared": session_id}