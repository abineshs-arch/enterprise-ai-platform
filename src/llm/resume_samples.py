"""Job description, few-shot examples and 3 test resumes for the resume analyser."""
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

RESUME_DIR = Path(__file__).resolve().parents[2] / "data" / "resumes"

JOB = """Role: GenAI / ML Engineer (Chennai)
Must have (10): Python, pandas, scikit-learn, PyTorch or TensorFlow, Hugging Face
Transformers, LLM APIs, RAG with a vector database, FastAPI, SQL, Git.
Nice to have: Docker, cloud (AWS/GCP/Azure), MLOps, agents/tool calling, RAG evaluation.
Experience: 1-3 years in ML/AI, or strong hands-on projects."""

FEW_SHOT = """EXAMPLE 1
RESUME: Data Analyst, 2 years. Excel, SQL, Power BI dashboards, basic Python (pandas). B.Com.
OUTPUT: {"reasoning": "Must-haves: Python (basic) yes, pandas yes, SQL yes; scikit-learn, PyTorch, Transformers, LLM APIs, RAG, FastAPI, Git missing. 3 of 10 covered. Experience is analytics, not ML.", "suitability_score": 32, "recommendation": "not_a_fit", "strengths": ["SQL", "pandas"], "gaps": ["No ML or deep-learning frameworks", "No LLM or RAG work"]}

EXAMPLE 2
RESUME: ML Engineer, 2 years. Python, pandas, scikit-learn, PyTorch, Hugging Face fine-tuning, OpenAI API, RAG chatbot with Qdrant and FastAPI, Docker, Git, SQL.
OUTPUT: {"reasoning": "Must-haves: all 10 covered with project evidence. 2 years relevant experience. Nice-to-haves: Docker yes, cloud not shown.", "suitability_score": 88, "recommendation": "strong_fit", "strengths": ["End-to-end RAG project", "Transformer fine-tuning"], "gaps": ["No cloud deployment shown"]}"""

RESUMES = {
    "priya_ml_engineer": """Priya Raman | priya.raman@example.com | +91 9840012345
ML Engineer, Zentek Analytics, Chennai (Jun 2023 - present, 2.5 years)
- Fine-tuned DistilBERT with Hugging Face for ticket routing (F1 0.91)
- Built a RAG assistant: Qdrant, Gemini API, FastAPI, Docker, deployed on GCP
- Churn models with scikit-learn and XGBoost; SQL feature pipelines; Git and CI
Skills: Python, pandas, PyTorch, Transformers, LLM APIs, RAGAS, PostgreSQL
Education: B.Tech Computer Science (2023)""",
    "arun_career_switch": """Arun Kumar | arun.k@example.com | +91 9123456780
Electrical Maintenance Engineer, textile mill (4 years) - PLC maintenance, reports
AI/ML course projects (2026):
- Customer churn prediction with scikit-learn pipelines and XGBoost
- DistilBERT support-ticket classifier (PyTorch, Hugging Face Trainer)
- Hybrid RAG with Qdrant, BM25 and reranking, streaming FastAPI backend
- ReAct agent with tool calling and human approval
Skills: Python, pandas, SQL, Git, Docker (basic)
Education: B.E. Electrical Engineering""",
    "divya_frontend": """Divya M | divya.m@example.com | +91 9988776655
Frontend Developer, 3 years - React, TypeScript, Redux, CSS
- Built dashboards for a fintech app; REST API integration; Jest testing
Skills: JavaScript, React, Node.js basics, Git
Education: B.Sc Computer Science""",
}


def make_samples():
    """Write the resumes as .txt files plus one PDF (to test PDF input)."""
    RESUME_DIR.mkdir(parents=True, exist_ok=True)
    for name, text in RESUMES.items():
        (RESUME_DIR / f"{name}.txt").write_text(text, encoding="utf-8")
    pdf = RESUME_DIR / "arun_career_switch.pdf"
    style = getSampleStyleSheet()["BodyText"]
    SimpleDocTemplate(str(pdf), pagesize=A4).build(
        [Paragraph(escape(line), style) for line in RESUMES["arun_career_switch"].splitlines()])
    return pdf