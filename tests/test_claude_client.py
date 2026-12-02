from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.generation.claude_client import ClaudeGenerator, _thinking_params


def _response(stop_reason: str, blocks: list, category: str | None = None):
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category=category) if category else None,
        content=blocks,
    )


def _block(type_: str, text: str = ""):
    return SimpleNamespace(type=type_, text=text)


def test_thinking_off_uses_between_tools():
    assert _thinking_params("none") == {
        "thinking": {"type": "between_tools"},
        "output_config": {"effort": "low"},
    }


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_thinking_on_sends_effort_only(effort):
    # Omitting `thinking` is what runs adaptive thinking on current models.
    assert _thinking_params(effort) == {"output_config": {"effort": effort}}


def test_extract_answer_skips_thinking_blocks():
    response = _response("end_turn", [_block("thinking"), _block("text", "TORGO [1].")])
    assert ClaudeGenerator._extract_answer(response) == "TORGO [1]."


def test_extract_answer_reports_refusal_instead_of_partial_text():
    response = _response("refusal", [_block("text", "partial")], category="bio")
    answer = ClaudeGenerator._extract_answer(response)
    assert "declined" in answer
    assert "bio" in answer


def test_request_params_enable_server_side_fallback():
    with patch("src.generation.claude_client.settings.anthropic_api_key", "test-key"):
        generator = ClaudeGenerator(model="claude-sonnet-5-5")
    params = generator._request_params([{"role": "user", "content": "q"}], 2000)
    assert params["fallbacks"] == "default"
    assert params["betas"] == ["server-side-fallback-2026-07-01"]
    assert params["max_tokens"] == 2000
