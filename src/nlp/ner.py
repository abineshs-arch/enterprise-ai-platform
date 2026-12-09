"""Module 3 - NER for names, dates and money amounts.

Dates and money: regex (their formats are well defined).
Names: regex pattern vs pretrained BERT-NER (dslim/bert-base-NER).
Scored against the true entities stored in every ticket.
"""
import json
import re

import pandas as pd

from src.nlp.data import REPORTS, load_tickets

RUPEE = "\u20b9"
MONEY_RE = re.compile(rf"(?:{RUPEE}\s?|Rs\.?\s?|INR\s?)\d{{1,3}}(?:,\d{{2,3}})*(?:\.\d+)?")
MONTHS = ("January|February|March|April|May|June|July|August|"
          "September|October|November|December")
DATE_RE = re.compile(
    rf"\b\d{{1,2}}\s(?:{MONTHS})\s\d{{4}}\b"        # 05 March 2026
    r"|\b\d{4}-\d{2}-\d{2}\b"                       # 2026-03-05
    r"|\b\d{1,2}/\d{1,2}/\d{4}\b")                  # 05/03/2026
NAME_RE = re.compile(r"(?:this is|I am|name is)\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)")


# ---------- normalise so "Rs 12,300" == "12300" and dates compare as ISO ----------
def norm_amount(x):
    digits = re.sub(r"[^\d]", "", str(x).split(".")[0])
    return digits or None


def norm_date(x):
    d = pd.to_datetime(str(x), dayfirst=True, errors="coerce")
    return d.strftime("%Y-%m-%d") if pd.notna(d) else str(x).strip().lower()


def norm_name(x):
    return " ".join(str(x).split()).lower()


NORM = {"names": norm_name, "dates": norm_date, "amounts": norm_amount}


# ---------- extractors ----------
def extract_regex(text):
    """Fast rule-based extractor (also used later by the API)."""
    return {
        "names": NAME_RE.findall(text),
        "dates": DATE_RE.findall(text),
        "amounts": MONEY_RE.findall(text),
    }


def bert_names(texts, threshold=0.60):
    """PER entities from BERT-NER, rebuilt from the original text.

    'first' aggregation joins word pieces (Kart + ##hik -> Karthik).
    Neighbouring PER spans are merged (Karthik + Nair -> Karthik Nair).
    """
    from transformers import pipeline
    ner = pipeline("token-classification", model="dslim/bert-base-NER",
                   aggregation_strategy="first", device=-1)
    texts = list(texts)
    out = []
    for text, res in zip(texts, ner(texts, batch_size=32)):
        spans = []
        for r in res:
            if r["entity_group"] != "PER" or r["score"] < threshold:
                continue
            if spans and r["start"] - spans[-1][1] <= 1:
                spans[-1][1] = r["end"]
            else:
                spans.append([r["start"], r["end"]])
        out.append([text[s:e] for s, e in spans])
    return out


# ---------- scoring ----------
def score(preds, truths, kind):
    tp = fp = fn = 0
    f = NORM[kind]
    for p, t in zip(preds, truths):
        p = {f(x) for x in p if f(x)}
        t = {f(x) for x in t if f(x)}
        tp += len(p & t)
        fp += len(p - t)
        fn += len(t - p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(f1, 4), "true_entities": tp + fn}


def truth(df, kind):
    vals = []
    for e in df["entities"]:
        v = e.get(kind, []) if isinstance(e, dict) else []
        vals.append(v if isinstance(v, list) else [v])
    return vals


def main():
    df = load_tickets()
    regex = [extract_regex(t) for t in df["text"]]
    results = {}

    for kind in ["dates", "amounts", "names"]:
        r = score([x[kind] for x in regex], truth(df, kind), kind)
        results[f"{kind}_regex"] = r
        print(f"{kind:<8} regex     P={r['precision']:.3f} R={r['recall']:.3f} "
              f"F1={r['f1']:.3f}  ({r['true_entities']} true)")

    print("\nRunning BERT-NER for names...")
    bn = bert_names(df["text"])
    r = score(bn, truth(df, "names"), "names")
    results["names_bert"] = r
    print(f"names    BERT-NER  P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f}")

    print("\nExamples (tickets that contain a name):")
    names_true = truth(df, "names")
    shown = 0
    for i in range(len(df)):
        if names_true[i] and shown < 3:
            print(f"  TEXT : {df['text'][i]}")
            print(f"  REGEX: {regex[i]} | BERT names: {bn[i]}")
            print(f"  TRUE : {df['entities'][i]}\n")
            shown += 1

    (REPORTS / "ner_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved reports/ner_results.json")


if __name__ == "__main__":
    main()