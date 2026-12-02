"""Rebuild a FAISS index with a different embedding model, reusing its chunks.

Reads the chunk texts and metadata from an existing index's ``.meta.json``
sidecar and embeds them again with ``EMBEDDING_MODEL``. No PDF parsing,
chunking or noise filtering runs, so the new index holds exactly the same
chunks as the source: comparing the two measures the embedder and nothing else.

Usage:
  EMBEDDING_MODEL=BAAI/bge-m3 pixi run reembed --output data/paper_index_bge-m3.faiss
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

# Must be set before any src imports: src.utils.logging reads LOG_FILE at import time.
os.environ.setdefault("LOG_FILE", "logs/reembed.log")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from tqdm import tqdm

from src.ingestion.embedder import SentenceTransformerEmbedder
from src.retrieval.vector_store import FAISSVectorStore

DEFAULT_SOURCE = "data/paper_index.faiss"
# Chunks per encode call. encode() sorts each call by length before batching,
# so bigger slices waste less padding; this only bounds peak memory.
SLICE = 2048


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--source", type=Path, default=Path(DEFAULT_SOURCE),
                        help="Index whose chunks are re-embedded.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Where to write the new index. Must differ from --source.")
    return parser.parse_args()


def reembed(source: Path, output: Path) -> FAISSVectorStore:
    chunks = FAISSVectorStore.load(str(source)).chunks()
    embedder = SentenceTransformerEmbedder()
    store = FAISSVectorStore(
        embedding_dim=embedder.embedding_dim, embedding_model=embedder.model_name
    )
    print(f"Re-embedding {len(chunks):,} chunks with {embedder.model_name} "
          f"(dim={embedder.embedding_dim})")

    t0 = time.perf_counter()
    for start in tqdm(range(0, len(chunks), SLICE), unit="slice"):
        batch = chunks[start : start + SLICE]
        vectors = embedder.embed_batch([c["text"] for c in batch])
        store.add_chunks([{**c, "embedding": v} for c, v in zip(batch, vectors)])

    elapsed = time.perf_counter() - t0
    print(f"Embedded in {elapsed / 60:.1f} min ({len(chunks) / elapsed:.0f} chunks/s)")
    store.save(str(output))
    print(f"Saved {store.size:,} vectors to '{output}'")
    return store


def main() -> None:
    args = _parse_args()
    if args.output.resolve() == args.source.resolve():
        # Overwriting in place would destroy the only copy to compare against.
        print("Error: --output must differ from --source.", file=sys.stderr)
        sys.exit(1)
    reembed(args.source, args.output)


if __name__ == "__main__":
    main()
