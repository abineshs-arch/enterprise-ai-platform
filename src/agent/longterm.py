"""Module 6 - long-term agent memory in Qdrant (vector memory).

remember(): stores a fact or run summary as an embedding.
recall(): finds past memories similar in meaning to a new goal.
"""
import uuid
from datetime import datetime, timezone

from qdrant_client.models import Distance, PointStruct, VectorParams

from src.rag.ingest import embed_query, embedder, qdrant

COLLECTION = "agent_memory"
_client = None


def client():
    global _client
    if _client is None:
        _client = qdrant()
        if not _client.collection_exists(COLLECTION):
            _client.create_collection(COLLECTION, vectors_config=VectorParams(
                size=384, distance=Distance.COSINE))
    return _client


def remember(text, run_id, kind="run_summary"):
    vec = embedder().encode(text, normalize_embeddings=True).tolist()
    client().upsert(COLLECTION, points=[PointStruct(
        id=str(uuid.uuid4()), vector=vec,
        payload={"text": text, "run_id": run_id, "kind": kind,
                 "ts": datetime.now(timezone.utc).isoformat()})])


def recall(query, k=3, min_score=0.55):
    hits = client().query_points(COLLECTION, query=embed_query(query), limit=k).points
    return [{"text": h.payload["text"], "run_id": h.payload["run_id"],
             "score": round(h.score, 3)} for h in hits if h.score >= min_score]


if __name__ == "__main__":
    remember("Customer C00042 in North region is at churn risk; manager asked for a "
             "retention email with a 10% discount.", "run_test")
    print(recall("Which customer needed a retention offer?"))