"""
Query-time retrieval for the Zotero RAG Assistant.

``Retriever`` is the single entry point from a question string to ranked
chunks. In ``hybrid`` mode it fuses dense (FAISS) and keyword (BM25) rankings
with Reciprocal Rank Fusion; in ``dense`` mode it is a thin wrapper around
``FAISSVectorStore.search``.

Why hybrid: dense embeddings blur rare names, acronyms and numbers (TORGO,
NIRS-X, "OPM-MEG"), which BM25 matches exactly. RRF combines the two by rank
alone, so the incomparable score scales (cosine vs BM25) never need tuning.
"""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Any

import bm25s

from src.config import settings
from src.utils.logging import get_logger

if TYPE_CHECKING:
    from src.ingestion.embedder import SentenceTransformerEmbedder
    from src.retrieval.vector_store import FAISSVectorStore

logger = get_logger(__name__)

# Question filler that would otherwise dominate short queries ("give me an
# overview of ..."). Kept small on purpose: BM25's IDF already discounts
# common words, this only removes words that carry no topic at all.
_STOPWORDS = frozenset(
    """a an and are as at be been being between both but by can could did do does
    each for from give has have he her his how i if in into is it its me more
    most no not of on or our overview she so such tell than that the their
    them then there these they this those to us was we were what when where
    which who why will with would you your about describe explain""".split()  # noqa: SIM905
)
# Keeps compounds like "nirs-x", "opm-meg", "3.5" together; their parts are
# added separately in tokenize() so "OPM" alone still matches "OPM-MEG".
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_COMPOUND_SEP = re.compile(r"[-_.]")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens for BM25, minus stopwords, plus compound parts."""
    tokens: list[str] = []
    for token in _TOKEN.findall(text.lower()):
        if token in _STOPWORDS:
            continue
        tokens.append(token)
        if _COMPOUND_SEP.search(token):
            tokens.extend(
                p for p in _COMPOUND_SEP.split(token) if p and p not in _STOPWORDS
            )
    return tokens


def reciprocal_rank_fusion(
    rankings: list[list[int]], k: int = 60
) -> list[tuple[int, float]]:
    """Fuse ranked id lists: each id scores sum(1 / (k + rank)) over the lists.

    k=60 is the value from the original RRF paper (Cormack et al., 2009); it
    flattens the head of each list so one ranker's #1 cannot outvote broad
    agreement further down.

    Returns:
        (id, fused score) pairs, best first.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)


class BM25Index:
    """In-memory BM25 over chunk texts; ids are positions in the FAISS index."""

    def __init__(self, texts: list[str]) -> None:
        t0 = time.perf_counter()
        self._bm25 = bm25s.BM25()
        self._bm25.index([tokenize(t) for t in texts], show_progress=False)
        self._size = len(texts)
        logger.info(
            "BM25 index built over %d chunks in %.1fs",
            len(texts),
            time.perf_counter() - t0,
        )

    def search(self, query: str, k: int) -> list[int]:
        """Ids of the *k* best keyword matches; empty if no query term is indexed."""
        tokens = tokenize(query)
        if not tokens:
            return []
        ids, scores = self._bm25.retrieve(
            [tokens], k=min(k, self._size), show_progress=False
        )
        # Zero score means no query term occurs in the chunk: not a match at all.
        return [int(i) for i, s in zip(ids[0], scores[0]) if s > 0]


class Retriever:
    """Question in, ranked chunk dicts out.

    Args:
        store: Loaded vector store.
        embedder: Embedder matching the store's model.
        mode: ``"hybrid"`` or ``"dense"``. Defaults to ``settings.retrieval_mode``.
    """

    def __init__(
        self,
        store: FAISSVectorStore,
        embedder: SentenceTransformerEmbedder,
        mode: str | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.mode = (mode or settings.retrieval_mode).strip().lower()
        if self.mode not in {"hybrid", "dense"}:
            raise ValueError(
                f"RETRIEVAL_MODE must be 'hybrid' or 'dense', got '{self.mode}'"
            )
        # Built eagerly so the first query does not pay the ~5s indexing cost.
        self._bm25 = (
            BM25Index([c.get("text", "") for c in store.chunks()])
            if self.mode == "hybrid"
            else None
        )

    def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        """Return the *top_k* best chunks for *query*.

        Every result carries ``score`` (cosine similarity to the query, as in
        dense mode). Hybrid results are ordered by ``rrf_score`` instead and
        may include keyword matches with a low cosine score.
        """
        query_embedding = self.embedder.embed_query(query)
        if self._bm25 is None:
            return self.store.search(query_embedding, top_k=top_k)

        candidates = max(top_k, settings.hybrid_candidates)
        dense_ids = self.store.search_ids(query_embedding, candidates)
        keyword_ids = self._bm25.search(query, candidates)
        fused = reciprocal_rank_fusion([dense_ids, keyword_ids], k=settings.rrf_k)[
            :top_k
        ]

        ids = [doc_id for doc_id, _ in fused]
        results = self.store.get(ids, query_embedding)
        for result, (_, rrf_score) in zip(results, fused):
            result["rrf_score"] = rrf_score
        return results


def _chunk_key(chunk: dict[str, Any]) -> tuple[str, Any]:
    # chunk_id restarts at 0 in every paper, so it is only unique per source.
    return (
        chunk.get("source_file") or chunk.get("source") or "",
        chunk.get("chunk_id"),
    )


def retrieve(
    retriever: Retriever,
    question: str,
    top_k: int,
    decompose: bool = False,
    api_key: str = "",
    decomposition_model: str = "claude-haiku-4-5-20251001",
) -> list[dict[str, Any]]:
    """Retrieve for *question*, optionally splitting it into sub-questions first.

    With decomposition each sub-question gets the full *top_k*; the pooled
    results are deduplicated per chunk (keeping the best score) and returned
    in full, best first.
    """
    if not decompose:
        return retriever.search(question, top_k=top_k)

    from src.retrieval.query_decomposer import decompose_query

    sub_questions = decompose_query(question, api_key, model=decomposition_model)
    logger.info(
        "Query decomposed into %d sub-questions: %s", len(sub_questions), sub_questions
    )
    sort_key = "rrf_score" if retriever.mode == "hybrid" else "score"
    seen: dict[tuple[str, Any], dict[str, Any]] = {}
    for sub_question in sub_questions:
        for chunk in retriever.search(sub_question, top_k=top_k):
            key = _chunk_key(chunk)
            if key not in seen or chunk.get(sort_key, 0.0) > seen[key].get(
                sort_key, 0.0
            ):
                seen[key] = chunk
    return sorted(seen.values(), key=lambda c: c.get(sort_key, 0.0), reverse=True)
