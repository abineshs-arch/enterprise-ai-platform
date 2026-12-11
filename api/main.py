"""Day 4 - main FastAPI application.

Public: GET /health
Protected (x-api-key + rate limit): /predict/churn, /predict/ticket, /analyze/document,
/search, /chat (streaming), /agent/run, /agent/approve/{action_id}, /agent/runs/{id},
/agent/runs/{id}/audit, /agent/pending
Run: uvicorn api.main:app --port 8000
"""
import json
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from api.schemas import (AgentRunRequest, ApproveRequest, ChatRequest, ChurnRequest,
                         SearchRequest, TicketRequest)
from api.security import add_cors, rate_limit
from src.agent import store
from src.agent import tools as agent_tools
from src.agent.agent import ReActAgent
from src.agent.guards import check_input
from src.agent.ml_tools import classify_ticket, predict_churn, predict_churn_features
from src.llm import doc_analyzer
from src.llm.client import LLMClient, count_tokens
from src.llm.resume_analyzer import analyse_resume
from src.rag.answer import RAGPipeline
from src.rag.memory import ChatMemory

MAX_MESSAGE_TOKENS = 500
MAX_SESSION_TOKENS = int(os.getenv("MAX_SESSION_TOKENS", "50000"))
S = {}


@asynccontextmanager
async def lifespan(app):
    llm = LLMClient()                        # one shared client = one cost tracker
    S.update(llm=llm, rag=RAGPipeline(llm), mem=ChatMemory(llm), agent=ReActAgent(llm))
    agent_tools._retriever = S["rag"].retriever    # agent reuses the loaded retriever
    yield


app = FastAPI(title="Enterprise AI Platform API", version="1.0", lifespan=lifespan)
add_cors(app)
P = [Depends(rate_limit)]


def guard_or_400(text):
    g = check_input(text)
    if not g.allowed:
        raise HTTPException(400, "Blocked: possible prompt-injection attempt")
    return g.text


@app.get("/health")
async def health():
    return {"status": "ok", "model": S["llm"].model,
            "rag_chunks": len(S["rag"].retriever.chunks), "usage": S["llm"].cost_report()}


@app.post("/predict/churn", dependencies=P)
async def churn(req: ChurnRequest):
    try:
        if req.customer_id:
            return await run_in_threadpool(predict_churn, req.customer_id)
        return await run_in_threadpool(predict_churn_features, req.features)
    except ValueError as e:
        raise HTTPException(404, str(e))


@app.post("/predict/ticket", dependencies=P)
async def ticket(req: TicketRequest):
    return await run_in_threadpool(classify_ticket, req.text)


@app.post("/analyze/document", dependencies=P)
async def analyze_document(file: UploadFile | None = File(None), text: str | None = Form(None),
                           mode: str = Form("auto"), job_description: str | None = Form(None)):
    if not file and not text:
        raise HTTPException(400, "Send a file (PDF/TXT) or text")
    if mode not in ("auto", "resume"):
        raise HTTPException(400, "mode must be 'auto' or 'resume'")
    content = text or ""
    if file:
        data = await file.read()
        if len(data) > 5_000_000:
            raise HTTPException(413, "File is larger than 5 MB")
        if (file.filename or "").lower().endswith(".pdf"):
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(data)
            content = doc_analyzer.read_pdf(tmp.name)
            Path(tmp.name).unlink(missing_ok=True)
        else:
            content = data.decode("utf-8", errors="ignore")
    llm = S["llm"]

    def work():
        if mode == "resume":
            extra = {"job": job_description} if job_description else {}
            return {"mode": "resume", **analyse_resume(content, llm=llm, **extra)}
        cls = doc_analyzer.classify(llm, content)
        result, fixes = doc_analyzer.extract(llm, content, cls.doc_type)
        return {"mode": "auto", "doc_type": cls.doc_type, "self_corrections": fixes,
                "analysis": result.model_dump()}

    return await run_in_threadpool(work)


@app.post("/search", dependencies=P)
async def search(req: SearchRequest):
    q = guard_or_400(req.query)
    hits, info = await run_in_threadpool(S["rag"].retriever.search, q, "", req.top_k)
    keep = ("file", "page", "section", "date", "title", "text")
    return {"query": q, "rewrites": info.get("rewrites"), "seconds": info["seconds"],
            "results": [{**{k: h.get(k) for k in keep}, "score": h.get("rerank_score")}
                        for h in hits]}


@app.post("/chat", dependencies=P)
async def chat(req: ChatRequest):
    msg = guard_or_400(req.message)
    if count_tokens(msg) > MAX_MESSAGE_TOKENS:
        raise HTTPException(413, f"Message is longer than {MAX_MESSAGE_TOKENS} tokens")
    rag, mem, sid = S["rag"], S["mem"], req.session_id
    await run_in_threadpool(mem.ensure_session, sid)
    if (await run_in_threadpool(mem.stats, sid))["total_tokens"] >= MAX_SESSION_TOKENS:
        raise HTTPException(429, "Token budget for this session is used up")
    history = await run_in_threadpool(mem.history, sid)

    def events():
        before = rag.llm.usage.total_tokens
        try:
            for ev in rag.stream_answer(msg, history):
                if ev["type"] == "done":
                    used = rag.llm.usage.total_tokens - before
                    cost = used / 1e6 * rag.llm.price
                    mem.add_message(sid, "user", msg)
                    mem.add_message(sid, "assistant", ev["answer"])
                    mem.add_usage(sid, used, cost)
                    ev = {**ev, "tokens": used, "cost_usd": round(cost, 6)}
                yield f"data: {json.dumps(ev, default=str)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'detail': str(e)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/agent/run", dependencies=P)
async def agent_run(req: AgentRunRequest):
    return await run_in_threadpool(S["agent"].run, req.goal)


@app.post("/agent/approve/{action_id}", dependencies=P)
async def agent_approve(action_id: str, req: ApproveRequest):
    try:
        return await run_in_threadpool(S["agent"].resume, action_id, req.approved, req.reviewer)
    except ValueError as e:
        raise HTTPException(404, str(e))


@app.get("/agent/runs/{run_id}", dependencies=P)
async def agent_get_run(run_id: str):
    if not store.get_run(run_id):
        raise HTTPException(404, "Run not found")
    return S["agent"].result(run_id)


@app.get("/agent/runs/{run_id}/audit", dependencies=P)
async def agent_audit(run_id: str):
    return [{"ts": str(r["ts"]), "event": r["event"], "detail": r["detail"]}
            for r in store.get_audit(run_id)]


@app.get("/agent/pending", dependencies=P)
async def agent_pending():
    return [{k: (str(v) if k.endswith("_at") else v) for k, v in row.items()}
            for row in store.list_pending()]