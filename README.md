# Zotero RAG Assistant

![Tests](https://github.com/AesZenz/zotero-rag-assistant/actions/workflows/tests.yml/badge.svg)

A retrieval-augmented generation (RAG) system for querying a personal Zotero research library (~600 papers, mainly from psychology and neuroscience) using local embeddings and the Claude API or a local Ollama model. Runs natively on Apple Silicon (Mac Studio, M4 Max), with embeddings on the GPU via PyTorch MPS. Built as a learning project to understand RAG architecture from the ground up — each component was implemented independently before any orchestration layer was introduced.

---

## What It Does

Ask a question in natural language → the system retrieves the most relevant passages from your PDF library → Claude answers using only that context, with numbered citations back to the source chunks.

```
$ pixi run query "What does the literature say about working memory and fluid intelligence?"

[streaming answer with chunk citations]
[claude-sonnet-5-5 · 412 tokens · $0.012345]
```

---

## Architecture

![Architecture](docs/architecture_gh_opt.svg)

**Ingestion:** PDFs are parsed with PyMuPDF, split into 512-token sliding-window chunks (50-token overlap, tiktoken `cl100k_base`), filtered for noise (reference lists, affiliations, funding blocks — ~45% of chunks dropped), then embedded with `BAAI/bge-m3` (1024-dim, batch inference on the Apple GPU via MPS).  
**Retrieval:** embeddings are stored in a FAISS `IndexFlatIP` index with L2-normalised cosine similarity; optionally fused with BM25 keyword search (`RETRIEVAL_MODE=hybrid`, Reciprocal Rank Fusion); an optional query decomposer splits complex queries into sub-questions via Claude before merging and deduplicating results.  
**Generation:** a backend selector routes to either the Anthropic API (`claude_client.py`, cost tracked per query) or a local Ollama instance (`ollama_client.py`).  
**Evaluation:** question generation from index chunks via Claude, retrieval metrics (Precision@K / Recall@K / MRR), and answer quality scoring (faithfulness + answer relevancy) via Claude-as-judge (`answer_evaluator.py`).

All layers are independently testable. The pipeline was built one component at a time, with each stage confirmed working before moving to the next.

---

## Key Design Decisions

**Token-based chunking over character-based** — tiktoken gives token-accurate splits that respect LLM context limits. Chunk size (512) and overlap (50) are environment-configurable, not hardcoded.

**Noise filtering as a separate module** — reference lists, author affiliations, and funding acknowledgments degrade retrieval quality without contributing semantic signal. Filtering post-chunking but pre-embedding keeps the parser and chunker concerns clean. Confirmed ~45% chunk drop rate on a test paper, with all drops verified as legitimate noise.

**`bge-m3` over `all-mpnet-base-v2`** — measured on the same 34,380 chunks (re-embedded with `pixi run reembed`): golden-set chunk hit@5 58.3% → 64.3%, MRR@20 0.460 → 0.547; entity/acronym questions (TORGO, NIRS-X) right-paper hit@5 33% → 83%. mpnet also silently truncated 95% of the 512-token chunks at its 384-token input limit; bge-m3 reads up to 8192. The extra cost (2.2 GB model, ~21 min full re-embed on the M4 Max GPU) is irrelevant on this machine.

**FAISS `IndexFlatIP` over IVF clustering** — exact cosine similarity is fast enough at ~34K vectors. IVF approximate search would add complexity with no meaningful latency benefit at this scale.

**Local embeddings only** — zero embedding cost. The only API spend is at query time (Claude generation), which is tracked per-query and per-session.

**Each index records its embedding model** — a `.info.json` sidecar names the model, and the API, CLI, evaluator and `ingest --resume` refuse to query or extend an index with a different one. A dimension check is not enough: bge-m3 and Qwen3-Embedding-0.6B are both 1024-dim, so a mismatched query would rank by meaningless scores without any error.

**Reasoning effort is configurable per backend** — Claude runs at `low`; Qwen3.8 thinking is off (`OLLAMA_REASONING_EFFORT=none`): on the 84-question golden set, judged by Claude Haiku against the same contexts, `low` was no more faithful (0.954 vs 0.948) but ~10s slower per answer. Thinking tokens share `MAX_TOKENS_PER_RESPONSE` (2000) with the answer, so higher efforts need a higher limit.

**Vectors are normalised at write and query time** — `bge-m3` already outputs unit-norm vectors; `faiss.normalize_L2()` is a safety net, since cosine similarity via inner product requires unit vectors.

---

## What's Built

| Component | File | Status |
|---|---|---|
| PDF parser | `src/ingestion/pdf_parser.py` | ✅ complete |
| Text chunker | `src/ingestion/chunker.py` | ✅ complete |
| Noise filter | `src/ingestion/noise_filter.py` | ✅ complete |
| Embedder | `src/ingestion/embedder.py` | ✅ complete |
| FAISS vector store | `src/retrieval/vector_store.py` | ✅ complete |
| Retriever (dense / hybrid BM25 + RRF) | `src/retrieval/retriever.py` | ✅ complete (hybrid opt-in) |
| Query decomposer | `src/retrieval/query_decomposer.py` | ✅ complete (off by default) |
| Claude generation layer | `src/generation/claude_client.py` | ✅ complete |
| Ollama generation layer | `src/generation/ollama_client.py` | ✅ complete |
| Backend selector | `src/generation/generator.py` | ✅ complete |
| Centralised config | `src/config.py` | ✅ complete |
| Query CLI | `scripts/query_assistant.py` | ✅ complete |
| Bulk ingestion script | `scripts/ingest_papers.py` | ✅ complete |
| Re-embed script | `scripts/reembed_index.py` | ✅ complete |
| Evaluation module | `src/evaluation/` | ✅ complete |
| Pytest test suite | `tests/` | ✅ complete |
| FastAPI HTTP server | `api/main.py` | ✅ complete |
| Zotero sync script | `scripts/sync_zotero.py` | ✅ complete |
| n8n automation workflow | `integrations/n8n/zotero_sync.json` | ✅ complete |
| CI test workflow | `.github/workflows/tests.yml` | ✅ complete |

---

## Setup

### Prerequisites
- Apple Silicon Mac, macOS 14+ (the only local platform in `pixi.toml`; `linux-64` is there for CI)
- [pixi](https://prefix.dev/) for environment management
- Anthropic API key
- A directory of PDFs (Zotero export or otherwise)

### Install
```bash
cp .env.example .env
# edit .env with your API key and PDF path
pixi install
```

### Start the HTTP API server

```bash
pixi run api
```

Starts a FastAPI server at `http://localhost:8000` with five endpoints. Every endpoint except `/health` requires `Authorization: Bearer $API_TOKEN`; the server refuses to start while `API_TOKEN` is empty.
- `GET /health` — liveness check (no token)
- `POST /ingest` — fires off `ingest_papers.py --resume` as a background subprocess (returns immediately)
- `POST /sync` — runs `sync_zotero.py` (copies new PDFs from Zotero, then triggers `/ingest`); used by the n8n workflow
- `POST /reload` — re-reads the on-disk FAISS index into memory; called automatically after a background ingest so new papers become queryable without restarting the server
- `POST /query` — embeds the query, retrieves chunks, generates an answer; body: `{"query": "...", "top_k": 5}`

**Prerequisites:** A populated FAISS index in `DATA_DIR`; `API_TOKEN` set in `.env`.

```bash
curl -X POST http://localhost:8000/query \
  -H "Authorization: Bearer $API_TOKEN" -H "Content-Type: application/json" \
  -d '{"query": "What is TORGO?"}'
```

> The API server and n8n start automatically on login via launchd — see [Background Services](#background-services) below.

### Sync new PDFs from Zotero

```bash
pixi run sync-zotero
```

Reads Zotero's local SQLite database (read-only), finds new PDFs in the `Psy/Neuroscience/AI` collection that aren't yet in `PDF_LIBRARY_PATH`, copies them over, and triggers `/ingest` via HTTP if any were added.

**Prerequisites:** `PDF_LIBRARY_PATH` set in `.env`; the API server (`pixi run api`) must be running for ingest to be triggered automatically.

### Ingest the full library
```bash
# Full run
pixi run ingest-library

# Resume an interrupted run (skips already-indexed papers)
pixi run ingest-library --resume
```
### Switch the embedding model
```bash
# Rebuild from the existing index's chunks (no PDF parsing), into a new file
EMBEDDING_MODEL=BAAI/bge-m3 pixi run reembed --output data/paper_index_new.faiss
```
Compare with `pixi run evaluate --index data/paper_index_new.faiss` (with the same `EMBEDDING_MODEL`), then rename the new files to `data/paper_index.faiss*`, set `EMBEDDING_MODEL` in `.env`, and restart the API. See `docs/usage.rst`.

### Query
```bash
# Single question (Claude)
pixi run query "your question here"

# Interactive REPL (Claude)
pixi run query

# Use the local Ollama backend instead (default model: qwen3.8:27b-mtp-q8_0)
# (requires `ollama serve` running as a background process in a separate terminal)
pixi run query-ollama "your question here"
pixi run query-ollama

# Enable query decomposition (splits complex questions into sub-questions before retrieval)
# Off by default — see QUERY_DECOMPOSITION in .env
QUERY_DECOMPOSITION=true pixi run query "your question here"
QUERY_DECOMPOSITION=true pixi run query-ollama "your question here"

# Pass additional options directly (no `--` — pixi forwards args as-is)
pixi run query --top-k 8 --max-tokens 600 --verbose "your question"
```

---

## Configuration

```bash
# .env
ANTHROPIC_API_KEY=your-key-here
API_TOKEN=...                    # required by the API; pixi run python -c "import secrets; print(secrets.token_urlsafe(32))"
CLAUDE_MODEL=claude-sonnet-5-5
CLAUDE_REASONING_EFFORT=low      # none | low | medium | high
GENERATION_BACKEND=claude        # or 'ollama' for local inference
OLLAMA_MODEL=qwen3.8:27b-mtp-q8_0  # only used when GENERATION_BACKEND=ollama
OLLAMA_REASONING_EFFORT=none     # none | low | medium | high
PDF_LIBRARY_PATH=/path/to/zotero/folder
EMBEDDING_MODEL=BAAI/bge-m3      # must match the model the index was built with
EMBEDDING_DEVICE=auto            # mps > cuda > cpu
EMBEDDING_BATCH_SIZE=32
CHUNK_SIZE=512
CHUNK_OVERLAP=50
TOP_K_CHUNKS=5
MAX_TOKENS_PER_RESPONSE=2000     # includes thinking tokens
USE_LOCAL_EMBEDDINGS=true
RETRIEVAL_MODE=dense             # or 'hybrid': BM25 keyword + dense, fused with RRF
QUERY_DECOMPOSITION=false        # set true to split complex queries into sub-questions
QUERY_DECOMPOSITION_MODEL=claude-haiku-4-5-20251001
```

---

## Cost

| Operation | Cost |
|---|---|
| Embedding (full library) | $0 — local, Apple GPU (~21 min for ~34K chunks) |
| Query (Claude Sonnet 5.5, effort low) | ~$0.014 per question (median 3.8s) |
| Query (local Qwen3.8 27B) | $0 (median ~21s per answer on the M4 Max) |

---

## Testing

A pytest suite covers all core modules. 85 tests, all passing.

```bash
# Unit tests only (excludes integration test)
pixi run test

# All tests including full pipeline integration test
pixi run test-all

# Unit tests with coverage report
pixi run test-cov
```

**Coverage:**

| Test file | What it covers |
|---|---|
| `test_pdf_parser.py` | Text extraction, metadata keys, page count, encrypted PDF handling |
| `test_chunker.py` | Chunk count, token overlap, metadata propagation, empty input |
| `test_noise_filter.py` | Reference lists, body text pass-through, funding blocks, affiliations |
| `test_embedder.py` | Output shape/dtype, empty-input raises, `embed_chunks` helper, device resolution (ST mocked) |
| `test_vector_store.py` | Add/search correctness, top-k, score ordering, save/load round-trip, dimension mismatch, embedding-model check |
| `test_claude_client.py` | Reasoning-effort mapping, refusal handling, server-side fallback params |
| `test_ollama_client.py` | `reasoning_effort` sent in both streaming and non-streaming payloads |
| `test_config.py` | Env-var override, field types, `ValidationError` on invalid input |
| `test_retriever.py` | BM25 tokenizer, RRF fusion, keyword match surfacing in hybrid mode, dense passthrough |
| `test_query_decomposer.py` | Valid JSON parsing, malformed/empty fallback to original query (Anthropic mocked) |
| `test_query_pipeline.py` | `retrieve()` with decomposition: full `top_k` per sub-question, dedup per (paper, chunk) keeps max score, descending sort |
| `test_integration.py` | Full parse → chunk → filter → embed → FAISS → search round-trip (`@pytest.mark.integration`) |

> The integration test uses a deterministic mock embedder so no real model is loaded.

### Continuous integration

`.github/workflows/tests.yml` runs both suites on GitHub Actions — `unit` (`pixi run test`) and `integration` (`pixi run test-all`) as parallel `ubuntu-latest` jobs — on every pull request and on pushes to `main` that touch `src/**`, `tests/**`, or the pixi manifests. No secrets are configured: `sentence_transformers` and `anthropic.Anthropic` are mocked in the tests and every `Settings` field has a default, so the suite runs without an API key or a `.env` file.

---

## Background Services

The API server runs as a launchd user agent; n8n runs as a Docker Compose service. Both start on their own and come back after a crash.

### n8n workflow automation

An n8n workflow (`integrations/n8n/zotero_sync.json`) runs every hour and POSTs to `http://host.docker.internal:8000/sync`, triggering the full Zotero → PDF copy → re-index pipeline with no manual intervention. A run that finds no new PDFs exits in about a second without ingesting. Hourly rather than a fixed daily time because Docker Desktop's VM is paused while the Mac sleeps: n8n's timers stop counting, so a once-a-day run drifts late by the sleep time and is skipped if the Mac is asleep again by then. An hourly rule only shifts the next run. To view or edit the workflow, open the n8n editor at `http://localhost:5678`.

n8n is defined in `docker-compose.yml` (image pinned to `n8nio/n8n:2.8.4`, bind-mounting the real `~/.n8n`):

```bash
docker compose up -d      # start
docker compose ps         # status
docker compose logs -f n8n
docker compose down       # stop
```

`restart: unless-stopped` brings the container back after a crash and when Docker Desktop starts — but **Docker Desktop itself must be set to open at login**, or the hourly trigger never fires.

Four things that trip people up:

- **`host.docker.internal`, not `127.0.0.1`.** A container has its own loopback, so `127.0.0.1` from inside n8n means the container, not the Mac. This is also why the `api` pixi task binds `0.0.0.0` (see [Known Limitations](#known-limitations)).
- **The repo file is an export, not the live workflow.** What executes lives in `~/.n8n/database.sqlite`. Editing `integrations/n8n/zotero_sync.json` does not change the running workflow, and vice versa. After editing in the editor, re-export with **⋯ → Download** and replace the repo copy. To load the repo copy into a fresh n8n: **Workflows → Import from file**. To push an edited repo copy into the running container without the UI: `docker cp integrations/n8n/zotero_sync.json zotero-rag-n8n:/tmp/z.json`, then `docker exec zotero-rag-n8n n8n import:workflow --input=/tmp/z.json` (this deactivates the workflow), `docker exec zotero-rag-n8n n8n publish:workflow --id=b5AQiD9y0BV0Ab4B`, and `docker restart zotero-rag-n8n` — the CLI writes the database, but a running n8n only picks up the new schedule on restart.
- **Deleting a paper in Zotero only trashes it.** `sync_zotero.py` skips trashed items (Zotero's `deletedItems` table), so they are never copied. Papers already ingested before being trashed stay in the index and in `data/`; nothing removes them automatically.
- **The HTTP Request node needs the `Zotero RAG API token` credential.** It is a Header Auth credential (Name `Authorization`, Value `Bearer <API_TOKEN>`) stored encrypted in n8n, not in the export — on a fresh n8n, recreate it and select it in the node. A 401 in the execution means a wrong or unselected credential (e.g. n8n's default "quickstart" Header Auth account); "refused the connection" means the API is not running. After rotating `API_TOKEN`, update the credential too.

### Managing the launchd service

| Service | plist | Disable | Re-enable |
|---|---|---|---|
| FastAPI server | `com.zotero-rag.api.plist` | `launchctl unload ~/Library/LaunchAgents/com.zotero-rag.api.plist` | `launchctl load ~/Library/LaunchAgents/com.zotero-rag.api.plist` |

Any change to the API — code, `.env`, or the `api` task's flags — needs a service restart. The task deliberately runs without `uvicorn --reload`: when startup failed (e.g. empty `API_TOKEN`), the reload watcher stayed alive, so launchd saw the service as running and never restarted it while port 8000 was dead. Without it, a failed startup exits and `KeepAlive` retries.

```bash
launchctl kickstart -k gui/$(id -u)/com.zotero-rag.api
```

Logs are written to `~/Library/Logs/`:
- `zotero-rag-api.stdout.log` / `zotero-rag-api.stderr.log`

n8n no longer has a plist — its logs come from `docker compose logs n8n`.

---

## Ideas for further improvements

- **Verify and expand test suite** — manual review of generated tests; add edge cases as gaps are found
- **Reranking** — cross-encoder reranking post-retrieval for higher precision (though for the current DB size, precision is good enough)
- **Hybrid retrieval as default** — built (`src/retrieval/retriever.py`, `RETRIEVAL_MODE=hybrid`): BM25 keyword search fused with the embeddings via Reciprocal Rank Fusion. It helps exact-name questions (entity chunk hit@5 17% → 50%) but displaced the TORGO paper on an overview query, so it stays opt-in until field-tested
- **Matryoshka Embeddings** - Deferred for now; maybe worth considering if index grows to 100K+ vectors (currently ~34K vectors in FAISS index) and two-stage retrieval needs to be considered for better latency.
---

## Known Limitations

- HTML web snapshots in Zotero exports are silently skipped (PDF parser only)
- **The API listens on the local network, protected by a bearer token.** The `api` task binds `0.0.0.0` so the n8n container can reach it via `host.docker.internal`, which also makes it reachable from anything on the LAN. Every endpoint except `GET /health` requires `Authorization: Bearer $API_TOKEN`, so a LAN client without the token cannot spend Anthropic credits through `/query` or trigger `/sync` / `/ingest`; the server refuses to start with an empty `API_TOKEN`. The token travels in plain HTTP (no TLS), so it protects against casual LAN access, not against someone sniffing the local network. Not internet-exposed (router NAT). Containerising the api, which would have removed the LAN listener, is shelved: Docker on macOS has no MPS access.
- **A green n8n execution does not prove the sync ran.** `/sync` and `/ingest` start their work in a detached subprocess and return immediately, so n8n records success the moment the process is spawned — it never learns the outcome. This is deliberate (a full re-embed takes ~21 minutes; waiting would time out the request), but it means the workflow cannot report failure. The output is at least kept now: `logs/sync.log`, `logs/ingestion.log`, and `logs/api_subprocess.log` for anything that dies before logging starts.
