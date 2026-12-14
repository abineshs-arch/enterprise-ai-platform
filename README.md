# Enterprise AI Customer Intelligence & Operations Platform

End-to-end AI platform for a fictional SaaS company (NovaSuite): data pipeline, ML models,
ticket NLP, LLM document analysis, hybrid RAG assistant, and a safe ReAct operations agent
with human-in-the-loop approvals - served by a secured FastAPI backend and a web UI.

## Architecture

```
 CSV / Excel / JSON / REST API ──► Ingestion & EDA (pandas) ──► PostgreSQL (sales DB)
                                        │
            ┌───────────────────────────┼──────────────────────────────┐
            ▼                           ▼                              ▼
   ML (scikit-learn, XGBoost)   Ticket NLP (TF-IDF, PyTorch,     LLM layer (Gemini)
   churn / revenue / K-Means    DistilBERT, NER)                 doc + resume analyser
            │                           │                              │
            └──────────────┬────────────┴──────────────┬───────────────┘
                           ▼                           ▼
              ReAct agent (9 JSON-schema tools)   Hybrid RAG (Qdrant + BM25 + RRF,
              HITL approvals · guards · audit     HyDE, reranker, citations)
                           │                           │
                           └─────────► FastAPI (x-api-key, rate limit, CORS) ◄── Web UI
```

## Tech stack
Python 3.14 · pandas · scikit-learn · XGBoost · PyTorch · Hugging Face Transformers ·
sentence-transformers · Gemini (google-genai) · tiktoken · Qdrant · PostgreSQL · rank-bm25 ·
FastAPI · Pydantic · pytest · HTML/JS

## Setup
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env          # then fill in your own values - never commit .env
docker start enterprise-pg qdrant
```
First-time data build (in order):
```powershell
python -m src.ingestion.generate_data; python -m src.ingestion.generate_tickets
python -m src.ingestion.pipeline
python -m src.ml.train_revenue; python -m src.ml.train_churn; python -m src.ml.segment
python -m src.nlp.baseline; python -m src.nlp.distilbert_finetune
python -m src.rag.make_docs; python -m src.rag.ingest
python -m src.agent.sales_db
```

## Run
```powershell
uvicorn api.main:app --port 8000                  # API  (docs: http://localhost:8000/docs)
python -m http.server 5500 --directory ui         # UI   (http://localhost:5500)
python -m pytest --cov=api --cov=src/agent --cov=src/rag --cov-report=term
```

## API
| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Service status (public) |
| POST | /predict/churn | Churn probability + risk band |
| POST | /predict/ticket | Intent, category, priority, sentiment, entities |
| POST | /analyze/document | PDF/text → validated JSON (auto or resume mode) |
| POST | /search | Top-k hybrid search with score, section, date |
| POST | /chat | Streaming cited RAG answer, history in PostgreSQL |
| POST | /agent/run | Run the ReAct agent |
| POST | /agent/approve/{action_id} | Approve / reject a paused action (HITL) |
| GET | /agent/runs/{id}, /agent/runs/{id}/audit, /agent/pending | Run, audit log, approvals |

All routes except /health need the `x-api-key` header; rate limit 30/min per key; CORS limited to the UI origin.

## Results
| Area | Result |
|---|---|
| Churn (leakage-free pipeline, 5-fold CV) | Logistic Regression best: CV ROC-AUC 0.791, test 0.792 |
| Revenue regression | Test R² 0.76 (CV 0.81); regularisation did not help |
| Segmentation | K-Means k = 6 (silhouette); churn 11% to 44% across segments |
| Ticket intent (unseen phrasing, macro-F1) | TF-IDF 0.30 · Word2Vec 0.15 · PyTorch net 0.07 · **DistilBERT 0.71** |
| Ticket category (macro-F1) | TF-IDF 0.53 → **DistilBERT 0.78** |
| Document analyser | 12/12 documents classified correctly; all checked fields correct |
| RAG (RAGAS metrics, 25 + 3 golden questions) | **Faithfulness 1.00** · relevancy 0.87 · context precision 0.94 · recall 0.96 |
| Out-of-scope questions | 3/3 answered "I don't have information on that" |
| HITL | 100% of write/send tool calls intercepted (tests + live runs) |
| Tests | 44 passed; coverage 61% of api + src/agent + src/rag |

## Safety controls
- Prompt-injection blocking on input; tool outputs scanned and marked untrusted
- PII masking (email, phone, PAN, Aadhaar, Luhn-checked cards) on input, output and tool results
- Secrets masked in output; `.env` is git-ignored
- Read-only DB role + single-SELECT SQL guard (50 rows, 5 s timeout)
- Risk-based HITL: `send_email` (high) and `update_crm` (medium) wait in `pending_actions`
- Timestamped audit log, 15-step limit, per-run token/cost cap, 429 backoff with fallback model

## Known limitations (honest findings)
- All data is synthetic; ticket phrasings come from templates.
- gemini-flash-lite occasionally returned invalid JSON or an unrelated "thought"; the agent
  recovered (invalid output → retry) and schema validation + HITL prevented any harm.
- RAG had 1 false refusal out of 25; `RAG_MIN_RERANK` can be tuned.
- RAGAS metrics are implemented with Gemini as judge (same definitions as the ragas library).
- Coverage excludes one-off build/evaluation scripts (make_docs, evaluate, golden).

## Project structure
`src/ingestion` data pipeline · `src/ml` models · `src/nlp` ticket NLP · `src/llm` Gemini client and
analysers · `src/rag` documents, retrieval, memory, evaluation · `src/agent` agent, tools, guards,
storage · `api` FastAPI · `ui` web UI · `tests` pytest · `reports` results and charts · `docs` briefs.# Enterprise AI Customer Intelligence & Operations Platform

Work in progress - full documentation comes at the end.
