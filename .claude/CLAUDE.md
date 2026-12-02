# zotero-rag-assistant

RAG system for querying ~600 academic PDFs. Learning project — build with understanding, not just generation.

## Environment

- **Task runner**: pixi only. Never suggest `pip install` or bare `python` calls.
- **Run scripts**: always `PYTHONPATH=. python scripts/...` or `pixi run <task>`.
- **pixi args**: pass task args directly (`pixi run ingest-library --resume`). Never use `--` — pixi has no separator convention and forwards `--` as a literal arg, which argparse rejects (`unrecognized arguments: -- --resume`).
- **Config**: all env vars come from `src/config.py` (`Settings(BaseSettings)`). No `os.getenv()` calls — use `settings.<field>`.
- **dotenv**: Pydantic reads `.env` directly. Never add `load_dotenv()`.
- **Import ordering constraint**: if a script overrides `os.environ` before src imports (e.g. `LOG_FILE`), `from src.config import settings` must come *after* those overrides.
- **Hardware**: Mac Studio 2025, M4 Max, 64 GB, macOS 14+, native osx-arm64 (pixi platform entry `mac-studio`; `osx-64` was dropped with the Intel iMac). Embeddings run on the GPU via MPS (`EMBEDDING_DEVICE=auto`); Ollama runs local models on the same machine.

## Stack

| Layer | Key files | Notes |
|---|---|---|
| Ingestion | `src/ingestion/` | PyMuPDF → tiktoken chunker (512/50) → noise filter → embedder |
| Embedder | `src/ingestion/embedder.py` | `BAAI/bge-m3`, 1024-dim; model/device/batch from settings; `embed_query()` for queries, `embed_batch()` for chunks |
| Retrieval | `src/retrieval/retriever.py` | `Retriever.search()` / `retrieve()` — the only query path (CLI, API, evaluators). `RETRIEVAL_MODE=dense` (default) or `hybrid` (BM25 + RRF) |
| Vector store | `src/retrieval/vector_store.py` | FAISS `IndexFlatIP` + `.meta.json` (chunks) + `.info.json` (embedding model), ~34K vectors |
| Generation | `src/generation/` | `get_generator()` factory; backends: `claude` (Sonnet 5.5) or `ollama` (Qwen3.8 27B) |
| Config | `src/config.py` | Single `settings` singleton, 30 typed fields |
| Evaluation | `src/evaluation/` | Retrieval metrics + Claude-as-judge faithfulness |
| Scripts | `scripts/` | `query_assistant.py`, `ingest_papers.py`, `reembed_index.py`, `run_evaluation.py` |
| CI | `.github/workflows/tests.yml` | `unit` + `integration` jobs on `ubuntu-latest` via setup-pixi; no secrets — all external clients mocked |

## Key Constraints & Gotchas

- **Embedding model is pinned per index**: `.info.json` records it and every loader calls `check_embedding_model()`. Changing `EMBEDDING_MODEL` means rebuilding the index (`pixi run reembed --output <new path>`), never `ingest --resume` into the old one.
- **Reasoning tokens share `MAX_TOKENS_PER_RESPONSE`** (2000) with the answer, for both Qwen (`OLLAMA_REASONING_EFFORT`, default `none`) and Claude (`CLAUDE_REASONING_EFFORT`, default `low`). Raising effort without raising the limit truncates answers.
- **Sonnet 5.5 rejects `thinking: {type: "disabled"}`** (400): effort `none` maps to `{"type": "between_tools"}` in `claude_client.py`.
- **FAISS flat index**: `IndexFlatIP` is correct at ~34K vectors. Do not suggest IVF.
- **`linux-64` in `pixi.toml` platforms**: only there for the CI runners — this machine never uses it. Removing it breaks every workflow run; keep `pixi.lock` resolved for it.
- **Vectors normalised twice**: `faiss.normalize_L2()` called at write and query time. bge-m3 already outputs unit vectors; this is a safety net — leave it.
- **Query decomposition is OFF** (`QUERY_DECOMPOSITION=false`). Each sub-question now gets the full `top_k`; not re-evaluated since that fix.
- **Ollama timeout**: `timeout=(10, None)` — 10s connect, no read timeout. Required for slow prefill on the 27B model.
- **Retrieval goes through `src/retrieval/retriever.py`**: don't call `store.search(embedder.embed_query(...))` in new query paths. Chunk identity is `(source_file, chunk_id)` — `chunk_id` restarts in every paper.
- **REPL duplication**: the REPL loop in `query_assistant.py` still re-implements `run_query()`'s display/streaming/cost code (retrieval itself is shared).
- **API requires a bearer token**: every endpoint except `GET /health` checks `Authorization: Bearer <settings.api_token>`; the server refuses to start with an empty `API_TOKEN`. Any new caller of the API (script, workflow, test) must send it, and must check the status code — `requests.post` does not raise on 401.
- **ChromaDB installed but unused** — safe to ignore.

## Code Style

- No nested loops or chained `elif` unless strictly necessary.
- Comments explain *why*, not *what*.
- Short, composable functions over monolithic blocks.
- Typing throughout.

## Do Not

- Do not add `load_dotenv()` anywhere.
- Do not use `os.getenv()` — always `settings.<field>`.
- Do not suggest IVF index.
- Do not read `PROJECT_STATUS.md` unless explicitly asked — it's a changelog, not active context.
