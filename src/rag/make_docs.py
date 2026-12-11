"""Build all knowledge-base PDFs into data/docs and write manifest.json."""
import json
from collections import Counter
from pathlib import Path
from xml.sax.saxutils import escape

from pypdf import PdfReader
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from src.rag.docs_guides import FAQS, GUIDES, PRICING
from src.rag.docs_policies import CO, POLICIES
from src.rag.docs_records import RECORDS

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "data" / "docs"
ALL_DOCS = POLICIES + GUIDES + PRICING + FAQS + RECORDS
SECTIONS_PER_PAGE = 2
STYLES = getSampleStyleSheet()


def footer(canvas, pdf):
    canvas.setFont("Helvetica", 8)
    canvas.drawString(40, 25, f"{CO} - Internal")
    canvas.drawRightString(555, 25, f"Page {pdf.page}")


def build(d):
    story = [Paragraph(escape(d["title"]), STYLES["Title"]),
             Paragraph(escape(CO), STYLES["Italic"]), Spacer(1, 12)]
    for i, (head, text) in enumerate(d["sections"]):
        if i and i % SECTIONS_PER_PAGE == 0:
            story.append(PageBreak())
        story += [Paragraph(escape(head), STYLES["Heading2"]),
                  Paragraph(escape(text), STYLES["BodyText"]), Spacer(1, 8)]
    SimpleDocTemplate(str(DOCS / d["file"]), pagesize=A4, title=d["title"]).build(
        story, onFirstPage=footer, onLaterPages=footer)


def main():
    DOCS.mkdir(parents=True, exist_ok=True)
    manifest = []
    for d in ALL_DOCS:
        build(d)
        pages = len(PdfReader(DOCS / d["file"]).pages)
        manifest.append({"file": d["file"], "title": d["title"], "type": d["type"], "pages": pages})
    (DOCS / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Built {len(manifest)} PDFs in data/docs")
    print("By type:", dict(Counter(m["type"] for m in manifest)))
    print("Total pages:", sum(m["pages"] for m in manifest))
    sample = PdfReader(DOCS / "refund_policy.pdf")
    print("\nCheck - refund_policy.pdf page 2 text:")
    print(sample.pages[1].extract_text()[:300])


if __name__ == "__main__":
    main()