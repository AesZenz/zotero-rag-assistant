from unittest.mock import MagicMock, patch

import pytest

from src.generation.ollama_client import OllamaClient

CHUNKS = [{"text": "TORGO is a dysarthric speech database.", "source": "rudzicz.pdf"}]


def _ok_response() -> MagicMock:
    resp = MagicMock(status_code=200)
    resp.json.return_value = {
        "choices": [{"message": {"content": "An answer [1]."}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3},
    }
    return resp


@pytest.fixture
def mock_post():
    with patch("src.generation.ollama_client.requests.post") as post:
        post.return_value = _ok_response()
        yield post


def test_generate_answer_sends_reasoning_effort(mock_post):
    with patch("src.generation.ollama_client.settings.ollama_reasoning_effort", "none"):
        OllamaClient(model="qwen").generate_answer("What is TORGO?", CHUNKS)

    payload = mock_post.call_args.kwargs["json"]
    assert payload["reasoning_effort"] == "none"
    assert payload["stream"] is False


def test_stream_answer_sends_reasoning_effort(mock_post):
    with patch("src.generation.ollama_client.settings.ollama_reasoning_effort", "low"):
        OllamaClient(model="qwen").stream_answer("What is TORGO?", CHUNKS)

    payload = mock_post.call_args.kwargs["json"]
    assert payload["reasoning_effort"] == "low"
    assert payload["stream"] is True
