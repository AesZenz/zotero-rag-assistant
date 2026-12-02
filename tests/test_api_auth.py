"""Bearer-token auth on the FastAPI server.

The lifespan's heavy pieces (FAISS load, embedder, Retriever, generator) and
the subprocess launches are patched out, so these run with no index, no model
download, no network and no secrets.
"""

from __future__ import annotations

from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from src.config import settings

TOKEN = "test-token-not-a-secret"

PROTECTED: list[tuple[str, dict | None]] = [
    ("/ingest", None),
    ("/sync", None),
    ("/reload", None),
    ("/query", {"query": "what is attention?", "top_k": 2}),
]


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr(settings, "api_token", TOKEN)
    generator = MagicMock()
    generator.generate_answer.return_value = {
        "answer": "stub",
        "cost_usd": 0.0,
        "model": "stub-model",
    }
    with (
        patch.object(api_main, "FAISSVectorStore") as store_cls,
        patch.object(api_main, "SentenceTransformerEmbedder"),
        patch.object(api_main, "Retriever"),
        patch.object(api_main, "get_generator", return_value=generator),
        patch.object(api_main.subprocess, "Popen"),
        # Keeps /ingest and /sync from appending to the real logs/ file.
        patch.object(api_main, "_child_log", MagicMock()),
    ):
        store_cls.load.return_value.size = 0
        with TestClient(api_main.app) as test_client:
            yield test_client


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_health_needs_no_token(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize(("path", "body"), PROTECTED)
def test_missing_token_is_401(client: TestClient, path: str, body: dict | None) -> None:
    response = client.post(path, json=body)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize(("path", "body"), PROTECTED)
def test_wrong_token_is_401(client: TestClient, path: str, body: dict | None) -> None:
    response = client.post(path, json=body, headers=_auth("wrong-token"))
    assert response.status_code == 401


@pytest.mark.parametrize(("path", "body"), PROTECTED)
def test_right_token_passes(client: TestClient, path: str, body: dict | None) -> None:
    response = client.post(path, json=body, headers=_auth(TOKEN))
    assert response.status_code == 200


def test_non_bearer_scheme_is_401(client: TestClient) -> None:
    response = client.post("/sync", headers={"Authorization": f"Basic {TOKEN}"})
    assert response.status_code == 401


def test_non_ascii_token_is_401_not_500(client: TestClient) -> None:
    # compare_digest raises TypeError on non-ASCII str; the bytes comparison
    # must turn this into a plain rejection.
    response = client.post("/sync", headers={"Authorization": "Bearer töken".encode("latin-1")})
    assert response.status_code == 401


def test_refuses_to_start_without_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "api_token", "")
    with patch.object(api_main, "FAISSVectorStore") as store_cls:
        with pytest.raises(RuntimeError, match="API_TOKEN"):
            with TestClient(api_main.app):
                pass
        # Fails before touching the index.
        store_cls.load.assert_not_called()
