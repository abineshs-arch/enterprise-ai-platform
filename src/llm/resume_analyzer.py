"""Module 4 - resume / evaluation analyser with a job-suitability score.

Structured prompting:
- system instructions: role, rules, scoring rubric, fairness rule
- few-shot: 2 worked examples in the prompt
- chain-of-thought: 'reasoning' is the FIRST schema field, so the model reasons
  step by step before it writes the score
- temperature / top_p: low values give consistent scores
Output: validated JSON (Pydantic). Input: a PDF path, a .txt path, or plain text.
"""
import json
import sys
from pathlib import Path
from typing import List, Literal

from pydantic import BaseModel, Field

from src.agent.guards import mask_pii
from src.llm.client import LLMClient
from src.llm.doc_analyzer import read_pdf
from src.llm.resume_samples import FEW_SHOT, JOB, RESUME_DIR, make_samples

REPORTS = Path(__file__).resolve().parents[2] / "reports"

SYSTEM = """You are a fair technical recruiter for Yoho Technologies.
Score the resume against the JOB DESCRIPTION using this rubric:
- 60 points: must-have coverage (6 points per must-have with real evidence)
- 25 points: relevant experience or strong hands-on projects
- 15 points: nice-to-have skills
Bands: 75-100 strong_fit, 50-74 possible_fit, 0-49 not_a_fit.
Rules: use ONLY evidence in the resume; never invent skills; ignore name, gender,
age, college prestige and contact details (fairness). Think step by step in
'reasoning' first: go through each must-have, then experience, then decide."""


class Analysis(BaseModel):
    reasoning: str = Field(description="Step-by-step check of each must-have, then the decision")
    candidate_name: str
    current_role: str
    years_experience: float
    skills: List[str]
    education: List[str]
    strengths: List[str]
    gaps: List[str]
    suitability_score: int
    recommendation: Literal["strong_fit", "possible_fit", "not_a_fit"]


def band(score):
    return "strong_fit" if score >= 75 else "possible_fit" if score >= 50 else "not_a_fit"


def load_text(source):
    p = Path(str(source))
    if p.suffix.lower() == ".pdf" and p.exists():
        return read_pdf(p)
    if p.suffix.lower() == ".txt" and p.exists():
        return p.read_text(encoding="utf-8")
    return str(source)


def analyse_resume(source, job=JOB, llm=None, temperature=0.0, top_p=0.1):
    llm = llm or LLMClient()
    text, pii = mask_pii(load_text(source))          # contact details never reach the LLM
    prompt = (f"JOB DESCRIPTION:\n{job}\n\n{FEW_SHOT}\n\nNow analyse this resume. "
              f"Reason step by step in 'reasoning' first.\nRESUME:\n{text}")
    raw = llm.generate(prompt, system=SYSTEM, schema=Analysis,
                       temperature=temperature, top_p=top_p)
    a = Analysis.model_validate_json(raw)
    a.suitability_score = max(0, min(100, a.suitability_score))
    checks = {"pii_masked": pii}
    if a.recommendation != band(a.suitability_score):            # rule check
        checks["recommendation_fixed"] = f"{a.recommendation} -> {band(a.suitability_score)}"
        a.recommendation = band(a.suitability_score)
    return {**a.model_dump(), "checks": checks}


def main():
    if len(sys.argv) > 1:
        print(json.dumps(analyse_resume(sys.argv[1]), indent=2))
        return
    pdf = make_samples()
    llm = LLMClient()
    sources = [RESUME_DIR / "priya_ml_engineer.txt", pdf, RESUME_DIR / "divya_frontend.txt"]
    results = []
    for src in sources:
        r = analyse_resume(src, llm=llm)
        results.append({"file": Path(src).name, **r})
        print(f"\n{Path(src).name}: {r['candidate_name']} -> {r['suitability_score']} "
              f"({r['recommendation']})")
        print("  strengths:", r["strengths"][:3])
        print("  gaps     :", r["gaps"][:3])
        print("  checks   :", r["checks"])

    print("\nTemperature / top-p consistency test (same resume, 3 runs each):")
    low = [analyse_resume(pdf, llm=llm, temperature=0.0, top_p=0.1)["suitability_score"]
           for _ in range(3)]
    high = [analyse_resume(pdf, llm=llm, temperature=1.0, top_p=1.0)["suitability_score"]
            for _ in range(3)]
    print(f"  temperature 0.0 / top_p 0.1 -> {low}")
    print(f"  temperature 1.0 / top_p 1.0 -> {high}")
    print("\nReasoning (chain-of-thought) for the first resume:\n ", results[0]["reasoning"][:600])
    (REPORTS / "resume_analysis_results.json").write_text(json.dumps(
        {"job": JOB, "results": results, "consistency": {"low": low, "high": high},
         "usage": llm.cost_report()}, indent=2, default=str), encoding="utf-8")
    print("\nSaved reports/resume_analysis_results.json")


if __name__ == "__main__":
    main()