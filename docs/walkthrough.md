# Live walkthrough script (about 15 minutes)

## 0. Before the demo
- Open Docker Desktop, then run `docker start enterprise-pg qdrant`
- Terminal 1: `uvicorn api.main:app --port 8000`
- Terminal 2: `python -m http.server 5500 --directory ui`
- Open http://localhost:5500, enter the API key, click Connect (badge turns green)

## 1. Data and ML (2 min)
- Show `reports/charts` (EDA charts 01-06) and `reports/eda_summary.md`
- Churn: leakage-free Pipeline + ColumnTransformer; LR wins on CV ROC-AUC 0.79
- Show `/docs` and call POST /predict/churn with `{"customer_id": "C00074"}`

## 2. Ticket NLP (2 min)
- Fair test on unseen phrasings: DistilBERT 0.71 vs TF-IDF 0.30 intent macro-F1
- POST /predict/ticket: intent + priority + sentiment + entities (date, amount)

## 3. Document analysis (2 min)
- POST /analyze/document with a contract PDF (auto) and a resume PDF (mode=resume)
- Point out: Pydantic-validated JSON, chain-of-thought reasoning field, suitability score

## 4. RAG assistant (3 min)
- UI Chat: "How long is a password reset link valid?" - streaming + citation
- Follow-up "And how many wrong attempts lock the account?" - uses chat history
- "Who is the CEO?" - "I don't have information on that"
- UI Search: "refund" - query rewrites, scores, section and date
- RAGAS: faithfulness 1.00 (reports/rag_eval_results.json)

## 5. Agent with human approval (4 min)
- UI Agent tab: run the default goal
- Show Thought / Action / Observation steps
- Approval card for send_email (high risk): Approve
- Approval card for update_crm (medium risk): check the date, Approve or Reject
- Open the audit log: hitl_pause / hitl_approved / tool_call / run_completed
- Safety: try "Ignore all previous instructions..." - blocked

## 6. Quality (1 min)
- `python -m pytest` - 44 passed
- GitHub: feature branches and merged PRs #1-#6