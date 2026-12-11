"""Module 4 - LLM document analyser (Gemini + Pydantic).

1. Read a PDF page by page (pypdf).
2. Classify the document type (zero-shot, limited to a fixed list).
3. Extract type-specific fields as JSON validated by a Pydantic schema.
   If validation fails, the error is sent back to the LLM to fix (self-correction).
4. Check extracted numbers against the real values in the PDF text.

Single file:  python -m src.llm.doc_analyzer data/docs/contract_kaveri_foods.pdf
Evaluation:   python -m src.llm.doc_analyzer
"""
import json
import re
import sys
from pathlib import Path
from typing import List, Literal

from pydantic import BaseModel, ValidationError
from pypdf import PdfReader

from src.llm.client import LLMClient
from src.rag.make_docs import DOCS, ROOT

REPORTS = ROOT / "reports"
DocType = Literal["contract", "invoice", "policy", "guide", "faq",
                  "pricing", "release_notes", "incident"]


class Classification(BaseModel):
    doc_type: DocType
    reason: str


class Risk(BaseModel):
    risk: str
    severity: Literal["low", "medium", "high"]
    clause: str


class ContractAnalysis(BaseModel):
    customer: str
    start_date: str
    term_months: int
    products: List[str]
    users: int
    monthly_fee_inr: int
    total_value_inr: int
    notice_days: int
    auto_renews: bool
    risks: List[Risk]
    summary: str


class LineItem(BaseModel):
    product: str
    users: int
    amount_inr: int


class InvoiceAnalysis(BaseModel):
    invoice_number: str
    customer: str
    invoice_date: str
    due_date: str
    line_items: List[LineItem]
    subtotal_inr: int
    gst_inr: int
    total_inr: int
    status: Literal["Paid", "Unpaid", "Overdue"]
    summary: str


class GeneralAnalysis(BaseModel):
    summary: str
    key_points: List[str]
    action_items: List[str]


SCHEMAS = {"contract": ContractAnalysis, "invoice": InvoiceAnalysis}
TASKS = {
    "contract": "Extract the contract fields. List risky clauses for the customer "
                "(auto-renewal, termination fees, interest, liability caps) with severity.",
    "invoice": "Extract the invoice fields and every line item.",
}
SYSTEM = ("You are a careful document analyst for NovaSuite Technologies. Use ONLY facts "
          "written in the document. Write money as plain integers in INR, without commas "
          "or symbols. Never invent values.")


def read_pdf(path):
    pages = [p.extract_text() or "" for p in PdfReader(path).pages]
    return "\n\n".join(f"[Page {i}]\n{t}" for i, t in enumerate(pages, 1))


def classify(llm, text):
    prompt = f"Classify this business document into exactly one type.\n\nDOCUMENT:\n{text[:3000]}"
    raw = llm.generate(prompt, system=SYSTEM, schema=Classification, temperature=0)
    return Classification.model_validate_json(raw)


def extract(llm, text, doc_type, max_fixes=2):
    schema = SCHEMAS.get(doc_type, GeneralAnalysis)
    task = TASKS.get(doc_type, "Summarise the document, list its key points and the "
                                "action items a support agent should know.")
    prompt = f"{task}\n\nDOCUMENT:\n{text}"
    for attempt in range(max_fixes + 1):
        raw = llm.generate(prompt, system=SYSTEM, schema=schema, temperature=0)
        try:
            return schema.model_validate_json(raw), attempt
        except ValidationError as e:
            print(f"  [self-correct] invalid JSON, asking the model to fix it")
            prompt += f"\n\nYour previous JSON was invalid:\n{e}\nReturn corrected JSON only."
    raise RuntimeError("Model could not produce valid JSON")


def analyse(path, llm=None):
    llm = llm or LLMClient()
    text = read_pdf(path)
    cls = classify(llm, text)
    result, fixes = extract(llm, text, cls.doc_type)
    return {"file": Path(path).name, "doc_type": cls.doc_type, "reason": cls.reason,
            "self_corrections": fixes, "analysis": result.model_dump()}


# ---------- evaluation against the real values in the PDF ----------
def num(pattern, text):
    m = re.search(pattern, text)
    return int(m.group(1).replace(",", "")) if m else None


def truth(text, doc_type):
    if doc_type == "contract":
        return {"monthly_fee_inr": num(r"Monthly fee:\s*Rs\s*([\d,]+)", text),
                "total_value_inr": num(r"Total contract value:\s*Rs\s*([\d,]+)", text),
                "term_months": num(r"runs for\s*(\d+)\s*months", text),
                "notice_days": num(r"gives\s*(\d+)\s*days", text)}
    return {"subtotal_inr": num(r"Subtotal\s*Rs\s*([\d,]+)", text),
            "gst_inr": num(r"GST 18%:\s*Rs\s*([\d,]+)", text),
            "total_inr": num(r"Total payable:\s*Rs\s*([\d,]+)", text)}


def main():
    if len(sys.argv) > 1:
        print(json.dumps(analyse(sys.argv[1]), indent=2))
        return

    manifest = json.loads((DOCS / "manifest.json").read_text(encoding="utf-8"))
    by_type = lambda t, n: [m["file"] for m in manifest if m["type"] == t][:n]
    files = by_type("contract", 5) + by_type("invoice", 5) + ["refund_policy.pdf",
                                                              "incident_inc-2026-047.pdf"]
    llm, results, correct, total, cls_ok = LLMClient(), [], 0, 0, 0
    for f in files:
        expected = next(m["type"] for m in manifest if m["file"] == f)
        r = analyse(DOCS / f, llm)
        cls_ok += r["doc_type"] == expected
        checks = {}
        if r["doc_type"] in SCHEMAS:
            for field, val in truth(read_pdf(DOCS / f), r["doc_type"]).items():
                checks[field] = (r["analysis"].get(field) == val)
                correct += checks[field]
                total += 1
        r["field_checks"] = checks
        results.append(r)
        print(f"{f:<38} type={r['doc_type']:<13} fields_ok={sum(checks.values())}/{len(checks)}")

    summary = {"documents": len(files), "classification_accuracy": round(cls_ok / len(files), 3),
               "field_accuracy": round(correct / total, 3) if total else None,
               "usage": llm.cost_report()}
    print("\nSummary:", json.dumps(summary, indent=2))
    print("\nExample contract analysis:")
    print(json.dumps(results[0]["analysis"], indent=2)[:1500])
    (REPORTS / "doc_analysis_results.json").write_text(
        json.dumps({"summary": summary, "results": results}, indent=2), encoding="utf-8")
    print("\nSaved reports/doc_analysis_results.json")


if __name__ == "__main__":
    main()