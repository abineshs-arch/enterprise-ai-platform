"""Module 6 - ML/NLP prediction tools (also used by the API).

predict_churn(customer_id): Day 2 churn pipeline -> probability + risk band.
classify_ticket(text): DistilBERT intent (+category), TF-IDF priority/sentiment, regex NER.
Models are loaded once and cached.
"""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.ml.features import RAW_INPUTS
from src.nlp.ner import extract_regex

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"


@lru_cache
def _churn_model():
    return joblib.load(MODELS / "churn_model.joblib")


@lru_cache
def _features():
    return pd.read_csv(PROCESSED / "customer_features.csv")


@lru_cache
def _bert():
    from transformers import pipeline
    return pipeline("text-classification", model=str(MODELS / "distilbert" / "final"), device=-1)


@lru_cache
def _tfidf():
    return joblib.load(MODELS / "tfidf_baseline.joblib")


@lru_cache
def _intent_to_category():
    data = json.loads((REPORTS / "distilbert_results.json").read_text(encoding="utf-8"))
    return data["intent_to_category"]


def risk_band(p):
    return "high" if p >= 0.6 else "medium" if p >= 0.35 else "low"


def predict_churn(customer_id):
    df = _features()
    row = df[df["customer_id"] == customer_id]
    if row.empty:
        raise ValueError(f"Unknown customer_id {customer_id}")
    p = float(_churn_model().predict_proba(row[RAW_INPUTS])[0, 1])
    r = row.iloc[0]
    return {"customer_id": customer_id, "churn_probability": round(p, 3),
            "risk": risk_band(p), "contract_type": r["contract_type"],
            "tenure_months": r["tenure_months"], "support_calls": int(r["support_calls"]),
            "monthly_charges": r["monthly_charges"], "region": r["region"]}


def predict_churn_features(features: dict):
    """Churn probability from raw feature values (used by /predict/churn)."""
    row = pd.DataFrame([{c: features.get(c) for c in RAW_INPUTS}])
    p = float(_churn_model().predict_proba(row)[0, 1])
    return {"churn_probability": round(p, 3), "risk": risk_band(p)}


def classify_ticket(text):
    top = _bert()(text[:512])[0]
    intent = top["label"]
    tfidf = _tfidf()
    return {
        "intent": intent, "intent_confidence": round(float(top["score"]), 3),
        "category": _intent_to_category().get(intent),
        "priority": str(tfidf["priority"].predict([text])[0]),
        "sentiment": str(tfidf["sentiment"].predict([text])[0]),
        "entities": extract_regex(text),
        "models": {"intent": "DistilBERT (fine-tuned)", "priority/sentiment": "TF-IDF + LR",
                   "entities": "regex NER"},
    }


if __name__ == "__main__":
    cid = _features()["customer_id"].iloc[0]
    print(predict_churn(cid))
    print(classify_ticket("Hi, this is Priya Sharma. I was charged Rs 12,300 twice on "
                          "05 March 2026, please refund one payment. Very disappointed."))