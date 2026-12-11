"""Small client to test the streaming RAG API (run while the API is running)."""
import json

import httpx

URL = "http://localhost:8000"


def chat(sid, message):
    print(f"\nYou: {message}\nBot: ", end="", flush=True)
    with httpx.stream("POST", f"{URL}/rag/chat", timeout=120,
                      json={"session_id": sid, "message": message}) as r:
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            ev = json.loads(line[6:])
            if ev["type"] == "sources":
                sources = [f"{s['file']} p{s['page']}" for s in ev["sources"]]
            elif ev["type"] == "token":
                print(ev["text"], end="", flush=True)
            elif ev["type"] == "done":
                print(f"\n   sources: {sources}\n   tokens: {ev['tokens']} | cost: ${ev['cost_usd']}")
            elif ev["type"] == "error":
                print("\nERROR:", ev["detail"])


def main():
    print("Health:", httpx.get(f"{URL}/health").json())
    s = httpx.post(f"{URL}/rag/search", json={"query": "MFA for admins", "top_k": 3}, timeout=60).json()
    print("Search:", [(h["file"], h["page"], h["score"]) for h in s["results"]])
    sid = "api-demo"
    httpx.delete(f"{URL}/rag/sessions/{sid}")
    chat(sid, "How many wrong password attempts lock my account?")
    chat(sid, "And how long is it locked for?")
    chat(sid, "Who won the cricket world cup?")
    print("\nSession:", httpx.get(f"{URL}/rag/sessions/{sid}").json())


if __name__ == "__main__":
    main()