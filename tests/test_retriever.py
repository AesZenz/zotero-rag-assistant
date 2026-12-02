"""Tests for hybrid retrieval: tokenizer, RRF, BM25 and the fused Retriever."""

import numpy as np
import pytest

from src.retrieval.retriever import (
    BM25Index,
    Retriever,
    reciprocal_rank_fusion,
    tokenize,
)
from src.retrieval.vector_store import FAISSVectorStore

DIM = 8
TEXTS = [
    "The TORGO database contains dysarthric speech from speakers with cerebral palsy.",
    "Working memory capacity predicts fluid intelligence in adults.",
    "NIRS-X adapts near-infrared spectroscopy models for real-world BCIs.",
    "Speech recognition for impaired speakers remains difficult.",
]


class _FakeEmbedder:
    """Query vectors chosen per test; the text itself is ignored."""

    model_name = "fake"

    def __init__(self, vector: list[float]) -> None:
        self.vector = vector

    def embed_query(self, text: str) -> list[float]:
        return self.vector


def _unit(i: int) -> list[float]:
    v = np.zeros(DIM, dtype=np.float32)
    v[i] = 1.0
    return v.tolist()


@pytest.fixture
def store() -> FAISSVectorStore:
    # Chunk i points along axis i, so a query along axis i is its dense #1.
    s = FAISSVectorStore(embedding_dim=DIM)
    s.add_chunks([
        {"text": t, "chunk_id": i, "source_file": f"p{i}.pdf", "embedding": _unit(i)}
        for i, t in enumerate(TEXTS)
    ])
    return s


def test_tokenize_drops_stopwords_and_lowercases():
    assert tokenize("Give me an overview of the TORGO dataset") == ["torgo", "dataset"]


def test_tokenize_keeps_compounds_and_their_parts():
    assert tokenize("What is NIRS-X?") == ["nirs-x", "nirs", "x"]


def test_rrf_rewards_agreement_over_a_single_top_rank():
    # Doc 2 is #2 in both lists; docs 1 and 3 are each #1 once and absent elsewhere.
    fused = reciprocal_rank_fusion([[1, 2], [3, 2]], k=60)
    assert fused[0][0] == 2
    assert fused[0][1] == pytest.approx(2 / 62)


def test_bm25_ranks_exact_term_first():
    index = BM25Index(TEXTS)
    assert index.search("NIRS-X", k=4)[0] == 2


def test_bm25_returns_nothing_for_unindexed_terms():
    assert BM25Index(TEXTS).search("quantum chromodynamics", k=4) == []


def test_hybrid_surfaces_keyword_match_that_dense_ranks_last(store):
    # Dense query points at chunk 1 (working memory), so the TORGO chunk is far
    # down the dense list; the keyword "TORGO" must still bring it into top 2.
    retriever = Retriever(store, _FakeEmbedder(_unit(1)), mode="hybrid")
    results = retriever.search("TORGO", top_k=2)
    assert {r["chunk_id"] for r in results} == {0, 1}
    assert all("rrf_score" in r for r in results)


def test_hybrid_results_report_cosine_score(store):
    retriever = Retriever(store, _FakeEmbedder(_unit(1)), mode="hybrid")
    by_id = {r["chunk_id"]: r for r in retriever.search("TORGO", top_k=2)}
    assert by_id[1]["score"] == pytest.approx(1.0)
    assert by_id[0]["score"] == pytest.approx(0.0)


def test_dense_mode_matches_store_search(store):
    retriever = Retriever(store, _FakeEmbedder(_unit(3)), mode="dense")
    assert retriever.search("anything", top_k=2) == store.search(_unit(3), top_k=2)


def test_unknown_mode_raises(store):
    with pytest.raises(ValueError, match="RETRIEVAL_MODE"):
        Retriever(store, _FakeEmbedder(_unit(0)), mode="sparse")
