"""Module 5 - ingest the 56 PDFs into Qdrant.

Page-aware chunking (tiktoken, 220 tokens, 40 overlap), title header on every chunk,
embeddings with BAAI/bge-small-en-v1.5 (384-d), stored in Qdrant with metadata:
file, title, type, page, section, date (+ date_source) for citations and filters.
Chunks are also saved to data/processed/chunks.jsonl for BM25.
"""
import json
import os
import re
import uuid
from datetime import date

import pandas as pd
from dotenv import load_dotenv
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from src.llm.client import ENC
from src.rag.make_docs import ALL_DOCS, DOCS, ROOT

load_dotenv()
COLLECTION = "novasuite_docs"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CHUNKS_FILE = ROOT / "data" / "processed" / "chunks.jsonl"
CHUNK_TOKENS, OVERLAP = 220, 40
DATE_RE = re.compile(r"\b\d{1,2} (?:January|February|March|April|May|June|July|August|"
                     r"September|October|November|December) \d{4}\b")
PAYLOAD = ("file", "title", "type", "page", "section", "date", "date_source", "text")

_model = None


def qdrant():
    return QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))


def embedder():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def embed_query(text):
    return embedder().encode(QUERY_PREFIX + text, normalize_embeddings=True).tolist()


def clean(text):
    """Remove the page footer and squeeze whitespace."""
    lines = [l for l in text.splitlines() if " - Internal" not in l]
    return " ".join(" ".join(lines).split())


def split_tokens(text):
    ids = ENC.encode(text)
    if len(ids) <= CHUNK_TOKENS:
        return [text]
    out, step = [], CHUNK_TOKENS - OVERLAP
    for s in range(0, len(ids), step):
        out.append(ENC.decode(ids[s:s + CHUNK_TOKENS]))
        if s + CHUNK_TOKENS >= len(ids):
            break
    return out


def doc_date(file, full_text):
    """First date written in the document, else the file's published date."""
    m = DATE_RE.search(full_text)
    if m:
        return pd.to_datetime(m.group(0)).date().isoformat(), "document"
    mtime = (DOCS / file).stat().st_mtime
    return date.fromtimestamp(mtime).isoformat(), "file"


def find_sections(text, headings):
    found = [h for h in headings if h.lower() in text.lower()]
    return " | ".join(found) if found else "(continued)"


def make_chunks():
    manifest = json.loads((DOCS / "manifest.json").read_text(encoding="utf-8"))
    headings = {d["file"]: [h for h, _ in d["sections"]] for d in ALL_DOCS}
    chunks = []
    for m in manifest:
        pages = [clean(p.extract_text() or "") for p in PdfReader(DOCS / m["file"]).pages]
        d, d_src = doc_date(m["file"], " ".join(pages))
        for p, body in enumerate(pages, 1):
            if not body:
                continue
            for i, piece in enumerate(split_tokens(body)):
                chunks.append({
                    "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{m['file']}#{p}#{i}")),
                    "file": m["file"], "title": m["title"], "type": m["type"], "page": p,
                    "section": find_sections(piece, headings.get(m["file"], [])),
                    "date": d, "date_source": d_src, "text": piece,
                    "embed_text": f"{m['title']} (page {p}): {piece}",
                })
    return chunks


def main():
    chunks = make_chunks()
    sizes = [len(ENC.encode(c["text"])) for c in chunks]
    print(f"{len(chunks)} chunks | tokens per chunk: min {min(sizes)}, "
          f"avg {sum(sizes) / len(sizes):.0f}, max {max(sizes)}")

    print("Embedding...")
    vectors = embedder().encode([c["embed_text"] for c in chunks], batch_size=32,
                                normalize_embeddings=True, show_progress_bar=True)

    client = qdrant()
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(COLLECTION, vectors_config=VectorParams(
        size=vectors.shape[1], distance=Distance.COSINE))
    points = [PointStruct(id=c["id"], vector=v.tolist(), payload={k: c[k] for k in PAYLOAD})
              for c, v in zip(chunks, vectors)]
    for s in range(0, len(points), 128):
        client.upsert(COLLECTION, points=points[s:s + 128])
    print(f"Qdrant collection '{COLLECTION}': {client.count(COLLECTION).count} points")

    CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHUNKS_FILE, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({k: c[k] for k in ("id",) + PAYLOAD}) + "\n")
    print(f"Saved {CHUNKS_FILE.relative_to(ROOT)}")

    print("\nMetadata examples:")
    for f in ("refund_policy.pdf", "incident_inc-2026-047.pdf", "invoice_inv_2026_1001.pdf"):
        c = next(c for c in chunks if c["file"] == f)
        print(f"  {c['file']} p{c['page']} | section: {c['section']} | "
              f"date: {c['date']} ({c['date_source']})")

    q = "How many days do I have to get a refund on a monthly plan?"
    hits = client.query_points(COLLECTION, query=embed_query(q), limit=1).points
    h = hits[0].payload
    print(f"\nTest search -> {h['file']} p{h['page']} | section: {h['section']}")


if __name__ == "__main__":
    main()