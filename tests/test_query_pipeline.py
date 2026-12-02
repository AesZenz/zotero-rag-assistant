"""Tests for query decomposition in retrieve(): full top_k per sub-question, dedup, ordering."""

from unittest.mock import MagicMock, patch

from src.retrieval.retriever import retrieve


def _make_chunk(chunk_id: int, score: float, source: str = "paper.pdf") -> dict:
    return {"chunk_id": chunk_id, "score": score, "text": "text", "source_file": source}


def _make_retriever(search_results: list[list[dict]]) -> MagicMock:
    retriever = MagicMock(mode="dense")
    retriever.search.side_effect = search_results
    return retriever


def _run_decomposed(retriever, top_k: int, sub_questions: list[str]) -> list[dict]:
    with patch("src.retrieval.query_decomposer.decompose_query", return_value=sub_questions):
        return retrieve(retriever, "question", top_k, decompose=True)


def test_all_unique_chunks_returned_no_truncation():
    """3 sub-questions × top_k=5 → 15 unique chunks, not truncated to 5 or 10."""
    retriever = _make_retriever([
        [_make_chunk(i, 0.9 - i * 0.05) for i in range(5)],
        [_make_chunk(i, 0.9 - i * 0.05) for i in range(5, 10)],
        [_make_chunk(i, 0.9 - i * 0.05) for i in range(10, 15)],
    ])
    results = _run_decomposed(retriever, top_k=5, sub_questions=["q1", "q2", "q3"])
    assert len(results) == 15


def test_dedup_keeps_max_score():
    """Same chunk returned by two sub-questions — keep the higher score."""
    retriever = _make_retriever([
        [_make_chunk(1, 0.5)],
        [_make_chunk(1, 0.9)],
    ])
    results = _run_decomposed(retriever, top_k=1, sub_questions=["q1", "q2"])
    assert len(results) == 1
    assert results[0]["score"] == 0.9


def test_dedup_keeps_same_chunk_id_from_different_papers():
    # chunk_id restarts in every paper; deduplicating on it alone dropped
    # chunk 3 of one paper whenever chunk 3 of another was already pooled.
    retriever = _make_retriever([
        [_make_chunk(3, 0.9, source="a.pdf")],
        [_make_chunk(3, 0.8, source="b.pdf")],
    ])
    results = _run_decomposed(retriever, top_k=1, sub_questions=["q1", "q2"])
    assert {r["source_file"] for r in results} == {"a.pdf", "b.pdf"}


def test_results_sorted_descending_by_score():
    retriever = _make_retriever([
        [_make_chunk(0, 0.3), _make_chunk(1, 0.8)],
        [_make_chunk(2, 0.5), _make_chunk(3, 0.95)],
    ])
    results = _run_decomposed(retriever, top_k=2, sub_questions=["q1", "q2"])
    scores = [c["score"] for c in results]
    assert scores == sorted(scores, reverse=True)


def test_retriever_called_once_per_sub_question():
    retriever = _make_retriever([
        [_make_chunk(0, 0.9)],
        [_make_chunk(1, 0.8)],
        [_make_chunk(2, 0.7)],
    ])
    _run_decomposed(retriever, top_k=1, sub_questions=["q1", "q2", "q3"])
    assert retriever.search.call_count == 3


def test_no_decomposition_is_a_single_search():
    retriever = _make_retriever([[_make_chunk(0, 0.9)]])
    results = retrieve(retriever, "question", 5, decompose=False)
    retriever.search.assert_called_once_with("question", top_k=5)
    assert len(results) == 1
