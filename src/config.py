"""
Centralised configuration for the Zotero RAG Assistant.

All environment variables are declared here with types and defaults that match
.env.example. Import the ``settings`` singleton from this module; do not call
``os.getenv`` directly in other modules.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Generation backend
    generation_backend: str = "claude"
    ollama_model: str = "qwen3.8:27b-mtp-q8_0"
    # none | low | medium | high. Qwen3.x reasoning shares max_tokens_per_response
    # with the answer, so higher levels need a higher limit; "none" turns thinking
    # off. Non-thinking models (phi4-mini, llama3.2) accept and ignore it.
    # "none" is the default: on the 84-question golden set, "low" scored no more
    # faithful (Haiku judge, 0.954 vs 0.948) and was ~10s slower per answer.
    ollama_reasoning_effort: str = "none"

    # Anthropic / Claude
    anthropic_api_key: str = ""
    claude_model: str = "claude-sonnet-5-5"
    # none | low | medium | high. "none" turns thinking off (between_tools);
    # the others run adaptive thinking at that effort. Thinking tokens count
    # toward max_tokens_per_response and are billed as output.
    claude_reasoning_effort: str = "low"
    max_tokens_per_response: int = 2000
    max_cost_per_query_usd: float = 0.05

    # HTTP API
    # Bearer token required on every endpoint except GET /health. The server
    # binds 0.0.0.0 (so the n8n container can reach it) and refuses to start
    # while this is empty, rather than serve the LAN unauthenticated.
    api_token: str = ""

    # Paths
    pdf_library_path: str | None = None
    data_dir: str = "./data"

    # Embeddings
    # bge-m3 over all-mpnet-base-v2: golden-set chunk hit@5 64% vs 58%, entity
    # questions (TORGO, NIRS-X) paper hit@5 83% vs 33%. mpnet also cut 95% of
    # the 512-token chunks at its 384-token limit; bge-m3 reads up to 8192.
    embedding_model: str = "BAAI/bge-m3"
    use_local_embeddings: bool = True
    # "auto" picks mps > cuda > cpu, so the same code runs on the Mac and on CI.
    embedding_device: str = "auto"
    embedding_batch_size: int = 32

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 50

    # Retrieval
    top_k_chunks: int = 5
    # "hybrid" fuses dense (FAISS) and keyword (BM25) rankings with Reciprocal
    # Rank Fusion; "dense" is embeddings only. hybrid_candidates is how deep
    # each ranker looks before fusing; rrf_k is the RRF damping constant.
    # Default stays "dense": hybrid gained on the golden set (chunk hit@5
    # 64.3% -> 66.7%, MRR 0.535 -> 0.587) and on exact-name questions, but
    # pushed the TORGO paper out of the top 5 for "overview of the TORGO
    # dataset" in favour of papers that merely use it. Field-test before switching.
    retrieval_mode: str = "dense"
    hybrid_candidates: int = 50
    rrf_k: int = 60
    use_reranking: bool = False

    # Query decomposition
    query_decomposition: bool = False
    query_decomposition_model: str = "claude-haiku-4-5-20251001"

    # Vector store
    vector_store_type: str = "faiss"

    # Logging
    log_level: str = "INFO"
    log_file: str | None = None

    # Evaluation
    num_generated_questions: int = 20
    test_gen_temperature: float = 0.7
    eval_questions_path: str | None = None

    # Test data
    test_pdf_path: str = "data/path/to/your/test.pdf"


settings = Settings()
