"""FastAPI wrapper for the Zotero RAG Assistant."""

from __future__ import annotations

import os
import subprocess
import sys

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import asyncio
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from src.config import settings
from src.generation.generator import get_generator
from src.ingestion.embedder import SentenceTransformerEmbedder
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import FAISSVectorStore


# ---------------------------------------------------------------------------
# Lifespan — load all heavy resources exactly once at startup
# ---------------------------------------------------------------------------

def _index_path() -> str:
    return str(Path(settings.data_dir) / "paper_index.faiss")


def _child_log() -> Any:
    """Open the capture file for a spawned script's stdout/stderr.

    The scripts configure their own log files, but that only starts once they
    import successfully. Anything earlier — a bad interpreter path, an import
    error, a traceback on startup — would vanish if the stream went to DEVNULL,
    leaving a failed run indistinguishable from a successful one.
    """
    path = Path("logs/api_subprocess.log")
    path.parent.mkdir(parents=True, exist_ok=True)
    return open(path, "a", encoding="utf-8")


def _require_configured_token() -> None:
    """Fail closed: never serve the LAN-facing endpoints without a token."""
    if not settings.api_token:
        raise RuntimeError(
            "API_TOKEN is empty; refusing to start. The server listens on "
            "0.0.0.0, so it must not run unauthenticated. Set API_TOKEN in .env."
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Checked before the index loads so a missing token fails in seconds, not
    # after the embedder has been pulled onto the GPU.
    _require_configured_token()
    store = FAISSVectorStore.load(_index_path())
    store.check_embedding_model(settings.embedding_model)
    app.state.embedder = SentenceTransformerEmbedder(settings.embedding_model)
    app.state.retriever = Retriever(store, app.state.embedder)
    app.state.generator = get_generator()
    yield


app = FastAPI(title="Zotero RAG Assistant", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

# auto_error=False so a missing header gets the same 401 as a wrong one,
# instead of HTTPBearer's own error response.
_bearer = HTTPBearer(auto_error=False)


def require_token(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> None:
    supplied = credentials.credentials if credentials else ""
    # compare_digest: a plain == leaks how many leading characters matched
    # through response timing. Bytes, because it rejects non-ASCII str.
    if not settings.api_token or not secrets.compare_digest(
        supplied.encode(), settings.api_token.encode()
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )


_protected = [Depends(require_token)]


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/ingest", dependencies=_protected)
async def ingest():
    # Fire-and-forget: embed run can take minutes on CPU; caller gets a response immediately.
    env = {**os.environ, "PYTHONPATH": "."}
    # The parent's handle is closed straight after Popen; the child keeps its own.
    with _child_log() as log:
        subprocess.Popen(
            [sys.executable, "scripts/ingest_papers.py", "--resume"],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    return {"status": "started"}


@app.post("/sync", dependencies=_protected)
async def sync():
    # Runs sync_zotero.py, which copies new PDFs then internally POSTs to /ingest.
    env = {**os.environ, "PYTHONPATH": "."}
    with _child_log() as log:
        subprocess.Popen(
            [sys.executable, "scripts/sync_zotero.py"],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    return {"status": "started"}


@app.post("/reload", dependencies=_protected)
async def reload(request: Request):
    # Re-read the on-disk index into memory. Called after a background ingest so
    # newly embedded papers become queryable without restarting the server.
    store = FAISSVectorStore.load(_index_path())
    # Checked before swapping in, so a mismatched rebuild keeps the old index serving.
    store.check_embedding_model(request.app.state.embedder.model_name)
    # A new Retriever rebuilds BM25 too, so keyword search covers the new papers.
    request.app.state.retriever = Retriever(store, request.app.state.embedder)
    return {"status": "reloaded", "vectors": store.size}


@app.post("/query", dependencies=_protected)
async def query(body: QueryRequest, request: Request):
    retriever: Retriever = request.app.state.retriever
    generator = request.app.state.generator

    def _run() -> dict[str, Any]:
        chunks = retriever.search(body.query, top_k=body.top_k)
        return generator.generate_answer(
            body.query,
            chunks,
            max_tokens=settings.max_tokens_per_response,
        )

    result = await asyncio.get_event_loop().run_in_executor(None, _run)
    return {
        "answer": result["answer"],
        "cost_usd": result["cost_usd"],
        "model": result["model"],
    }
