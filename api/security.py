"""API security: x-api-key check, per-key rate limiting (sliding window), CORS."""
import os
import secrets
import time
from collections import defaultdict, deque
from threading import Lock

from dotenv import load_dotenv
from fastapi import Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader

load_dotenv()
API_KEY = os.getenv("API_KEY", "")
RATE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
ORIGINS = [o.strip() for o in os.getenv(
    "CORS_ORIGINS", "http://localhost:5500,http://127.0.0.1:5500").split(",") if o.strip()]

header = APIKeyHeader(name="x-api-key", auto_error=False)
_hits = defaultdict(deque)
_lock = Lock()


def require_api_key(key: str = Depends(header)):
    if not API_KEY:
        raise HTTPException(500, "API_KEY is not configured on the server")
    if not key or not secrets.compare_digest(key, API_KEY):
        raise HTTPException(401, "Invalid or missing x-api-key")
    return key


def rate_limit(key: str = Depends(require_api_key)):
    now = time.monotonic()
    with _lock:
        q = _hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= RATE:
            retry = int(60 - (now - q[0])) + 1
            raise HTTPException(429, f"Rate limit is {RATE} requests per minute",
                                headers={"Retry-After": str(retry)})
        q.append(now)
    return key


def add_cors(app):
    app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_credentials=False,
                       allow_methods=["GET", "POST", "DELETE"],
                       allow_headers=["x-api-key", "content-type"])