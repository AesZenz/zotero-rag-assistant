"""
Embedding module for the Zotero RAG Assistant.

Wraps sentence-transformers to produce dense vector embeddings for text chunks.
Uses a singleton model instance so the weights are loaded only once per process.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from tqdm import tqdm

from src.config import settings
from src.utils.logging import get_logger

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = get_logger(__name__)


def resolve_device(requested: str) -> str:
    """Map the ``embedding_device`` setting to a concrete torch device.

    "auto" prefers the Apple Silicon GPU, then CUDA, then CPU, so the same
    config works on the Mac Studio and on the Linux CI runners.
    """
    if requested != "auto":
        return requested

    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"



class SentenceTransformerEmbedder:
    """Embed text using a sentence-transformers model.

    The underlying model is loaded lazily on first use and cached for the
    lifetime of the instance.

    Args:
        model_name: HuggingFace model identifier or local path.
            Defaults to ``settings.embedding_model``.
        device: Torch device or "auto". Defaults to ``settings.embedding_device``.
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
    ) -> None:
        # Defaults are read at call time, not as default args, so every caller
        # follows .env instead of silently pinning the model it was written for.
        self.model_name = model_name or settings.embedding_model
        self._requested_device = device or settings.embedding_device
        self._model: SentenceTransformer | None = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_model(self) -> SentenceTransformer:
        """Load (or return cached) the sentence-transformers model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            device = resolve_device(self._requested_device)
            logger.info("Loading embedding model '%s' on %s…", self.model_name, device)
            t0 = time.perf_counter()
            self._model = SentenceTransformer(self.model_name, device=device)
            logger.info(
                "Model loaded in %.2fs (dim=%d)",
                time.perf_counter() - t0,
                self._model.get_embedding_dimension(),
            )
        return self._model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query.

        Uses ``encode_query`` so models that expect a query instruction (e.g.
        Qwen3-Embedding) get it from their own config; for symmetric models
        like bge-m3 and mpnet it is identical to plain ``encode``.

        Args:
            text: The query string to embed.

        Returns:
            A list of floats representing the dense embedding vector.

        Raises:
            ValueError: If *text* is empty.
        """
        if not text or not text.strip():
            raise ValueError("embed_query received an empty string")

        model = self._load_model()
        embedding = model.encode_query(text, convert_to_numpy=True, show_progress_bar=False)
        # mode.encode() returns pytorch tensor by default; we want numpy because
        # this is easier to work with outside of DL libraries
        return embedding.tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of passages (chunks) using batched inference.

        Args:
            texts: Non-empty list of strings to embed.

        Returns:
            A list of embedding vectors in the same order as *texts*.

        Raises:
            ValueError: If *texts* is empty.
        """
        if not texts:
            raise ValueError("embed_batch received an empty list")

        model = self._load_model()
        logger.info("Embedding batch of %d texts…", len(texts))
        t0 = time.perf_counter()

        embeddings = model.encode_document(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=settings.embedding_batch_size,
        )

        elapsed = time.perf_counter() - t0
        logger.info(
            "Batch embedded %d texts in %.2fs (%.1f texts/s)",
            len(texts),
            elapsed,
            len(texts) / elapsed if elapsed > 0 else float("inf"),
        )
        return [emb.tolist() for emb in embeddings]

    @property
    def embedding_dim(self) -> int:
        """Dimensionality of the embedding vectors produced by this model."""
        return self._load_model().get_embedding_dimension()


# ---------------------------------------------------------------------------
# Module-level convenience function
# ---------------------------------------------------------------------------

def embed_chunks(
    chunks: list[dict],
    embedder: SentenceTransformerEmbedder | None = None,
) -> list[dict]:
    """Add an ``embedding`` field to each chunk dict.

    Embeds every chunk's ``text`` field and stores the resulting vector under
    the ``embedding`` key.  The original chunk dicts are mutated in place *and*
    returned for convenience.

    Args:
        chunks: Output of :func:`src.ingestion.chunker.chunk_document` or
            :func:`~.chunk_text`.  Each dict must contain a ``text`` key.
        embedder: An existing :class:`SentenceTransformerEmbedder` instance to
            reuse.  If ``None`` a new one is created with the default model.

    Returns:
        The same list of dicts, each enriched with an ``embedding`` field.

    Raises:
        KeyError: If any chunk dict is missing the ``text`` key.
    """
    if not chunks:
        logger.warning("embed_chunks called with an empty chunk list")
        return chunks

    if embedder is None:
        embedder = SentenceTransformerEmbedder()

    texts = [chunk["text"] for chunk in chunks]
    step = settings.embedding_batch_size

    embeddings: list[list[float]] = []
    for i in tqdm(range(0, len(texts), step), desc="Embedding chunks", unit="batch"):
        batch = texts[i : i + step]
        embeddings.extend(embedder.embed_batch(batch))

    for chunk, embedding in zip(chunks, embeddings):
        chunk["embedding"] = embedding

    logger.info(
        "Added embeddings to %d chunks (dim=%d)",
        len(chunks),
        len(embeddings[0]) if embeddings else 0,
    )
    return chunks
