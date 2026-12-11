"""Module 5 - RAG evaluation with the RAGAS metric definitions (Gemini as judge).

faithfulness      = supported claims / all claims in the answer
answer_relevancy  = mean cosine(question, questions generated from the answer)
context_precision = RAGAS formula: sum(precision@k * useful_k) / number of useful chunks
context_recall    = ground-truth statements found in the contexts / all statements
Also: refusal accuracy on the 3 out-of-scope questions. Target: faithfulness > 0.85.
"""
import json
import re
from typing import List

import numpy as np
from pydantic import BaseModel

from src.rag.answer import NO_INFO, RAGPipeline
from src.rag.golden import GOLDEN, NO_INFO_EXPECTED
from src.rag.ingest import embedder
from src.rag.make_docs import ROOT

REPORTS = ROOT / "reports"
TARGET = 0.85


class Claim(BaseModel):
    claim: str
    supported: bool


class Statement(BaseModel):
    statement: str
    in_context: bool


class Judgement(BaseModel):
    claims: List[Claim]
    generated_questions: List[str]
    context_useful: List[bool]
    truth_statements: List[Statement]


JUDGE = """You are a strict RAG evaluator. Follow each instruction exactly.
1. claims: split the ANSWER into short factual claims. For each, supported=true ONLY if
   the CONTEXTS directly state it.
2. generated_questions: write 3 questions that the ANSWER answers.
3. context_useful: for EACH context in order (exactly {n} values), true if it helps
   to reach the GROUND TRUTH.
4. truth_statements: split the GROUND TRUTH into statements; in_context=true if the
   CONTEXTS contain it.

QUESTION: {q}
GROUND TRUTH: {gt}
ANSWER: {a}
CONTEXTS:
{ctx}"""


def context_precision(useful):
    hits, score = 0, 0.0
    for k, u in enumerate(useful, 1):
        if u:
            hits += 1
            score += hits / k
    return score / hits if hits else 0.0


def relevancy(question, generated):
    if not generated:
        return 0.0
    vecs = embedder().encode([question] + generated, normalize_embeddings=True)
    return float(np.mean(vecs[1:] @ vecs[0]))


def main():
    rag = RAGPipeline()
    rows = []
    for i, (q, gt) in enumerate(GOLDEN, 1):
        r = rag.answer(q)
        refused = NO_INFO in r["answer"]
        row = {"question": q, "ground_truth": gt, "answer": r["answer"], "refused": refused}
        if gt == NO_INFO_EXPECTED:
            row["refusal_correct"] = refused
        elif refused:
            row.update(faithfulness=None, answer_relevancy=0.0,
                       context_precision=0.0, context_recall=0.0)
        else:
            ctxs = r["contexts"]
            clean = re.sub(r"\[Source:[^\]]*\]", "", r["answer"])
            ctx_text = "\n".join(f"[{j}] {c}" for j, c in enumerate(ctxs, 1))
            prompt = JUDGE.format(n=len(ctxs), q=q, gt=gt, a=clean, ctx=ctx_text)
            j = Judgement.model_validate_json(
                rag.llm.generate(prompt, schema=Judgement, temperature=0))
            useful = (j.context_useful + [False] * len(ctxs))[:len(ctxs)]
            row.update(
                faithfulness=sum(c.supported for c in j.claims) / max(1, len(j.claims)),
                answer_relevancy=relevancy(q, j.generated_questions),
                context_precision=context_precision(useful),
                context_recall=sum(s.in_context for s in j.truth_statements)
                / max(1, len(j.truth_statements)),
                unsupported=[c.claim for c in j.claims if not c.supported])
        rows.append(row)
        print(f"[{i:>2}/{len(GOLDEN)}] faith={row.get('faithfulness', '-')!s:<6.6} "
              f"refused={refused!s:<5} {q[:60]}")

    answerable = [r for r in rows if r["ground_truth"] != NO_INFO_EXPECTED]
    mean = lambda k: round(float(np.mean([r[k] for r in answerable
                                          if r.get(k) is not None])), 3)
    summary = {
        "questions": len(rows),
        "faithfulness": mean("faithfulness"),
        "answer_relevancy": mean("answer_relevancy"),
        "context_precision": mean("context_precision"),
        "context_recall": mean("context_recall"),
        "false_refusals": sum(r["refused"] for r in answerable),
        "refusal_accuracy_out_of_scope": round(np.mean(
            [r["refusal_correct"] for r in rows if "refusal_correct" in r]), 3),
        "usage": rag.llm.cost_report(),
    }
    summary["faithfulness_target_met"] = summary["faithfulness"] > TARGET
    print("\n" + json.dumps(summary, indent=2))
    (REPORTS / "rag_eval_results.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=2, default=str), encoding="utf-8")
    print("\nSaved reports/rag_eval_results.json")


if __name__ == "__main__":
    main()