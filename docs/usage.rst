Usage
=====

All commands are run via ``pixi run <task>``. Tasks in the ``docs`` environment
require ``pixi run -e docs <task>``.

----

HTTP API Server
---------------

``api``
^^^^^^^

.. code-block:: bash

   pixi run api

Starts a FastAPI + Uvicorn server at ``http://localhost:8000``. All heavy
resources (vector store, embedder, generator) are loaded once at startup via
FastAPI's lifespan mechanism.

The task binds ``--host 0.0.0.0`` rather than the uvicorn default of
``127.0.0.1``. This is required for the containerised n8n service: a container
has its own loopback, so n8n reaching the host via ``host.docker.internal``
arrives on the Mac's gateway address, which a loopback-bound server refuses.
The cost is that the server is reachable from the local network, so every
endpoint except ``GET /health`` requires a bearer token:

.. code-block:: bash

   curl -X POST http://localhost:8000/sync -H "Authorization: Bearer $API_TOKEN"

The token comes from ``API_TOKEN`` in ``.env``. If it is empty the server
refuses to start rather than serve the LAN unauthenticated. Missing or wrong
tokens get ``401``. ``sync_zotero.py`` and ``ingest_papers.py`` read the same
setting when they call ``/ingest`` and ``/reload``; the n8n workflow sends it
through a Header Auth credential. See Known Limitations in ``README.md``.

The task runs without ``--reload`` on purpose. With it, a failed startup left
the reload watcher alive, so launchd considered the service healthy while
nothing listened on port 8000. Without it, a failed startup exits and launchd's
``KeepAlive`` retries. The cost is that every change — code, ``.env`` or flags —
needs a service restart:

.. code-block:: bash

   launchctl kickstart -k gui/$(id -u)/com.zotero-rag.api

**Endpoints:**

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Endpoint
     - Description
   * - ``GET /health``
     - Liveness check; returns ``{"status": "ok"}``. The only endpoint that
       needs no token.
   * - ``POST /ingest``
     - Launches ``scripts/ingest_papers.py --resume`` as a background
       subprocess and returns immediately — the embedding run can take minutes
       and the caller does not need to wait. When the run finishes and
       new papers were added, the script POSTs to ``/reload`` itself so the
       fresh index becomes queryable without a restart.
   * - ``POST /reload``
     - Re-reads the FAISS index from disk into memory and returns
       ``{"status": "reloaded", "vectors": N}``. Called automatically at the end
       of an ingest; also safe to call by hand to pick up an index rebuilt out
       of band. An index built with a different ``EMBEDDING_MODEL`` is refused
       and the old one keeps serving.
   * - ``POST /sync``
     - Runs ``scripts/sync_zotero.py`` as a background subprocess (copies new
       PDFs from Zotero, then triggers ``/ingest``). Used by the n8n automation
       workflow, which sends the token via its ``Zotero RAG API token``
       Header Auth credential (Name ``Authorization``, Value
       ``Bearer <API_TOKEN>``).
   * - ``POST /query``
     - Accepts JSON body ``{"query": "...", "top_k": 5}``. Embeds the query,
       searches the FAISS index, generates an answer via the configured
       backend, and returns ``{"answer": "...", "cost_usd": 0.0, "model": "..."}``.

**Prerequisites:** A populated FAISS index in ``DATA_DIR`` (run
``pixi run ingest`` first) and ``API_TOKEN`` set.

**Relevant environment variables:**

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - Description
   * - ``API_TOKEN``
     - Required. Bearer token for every endpoint except ``/health``. Generate
       one with
       ``pixi run python -c "import secrets; print(secrets.token_urlsafe(32))"``.
       Changing it means restarting the service and updating the n8n credential.

``sync-zotero``
^^^^^^^^^^^^^^^

.. code-block:: bash

   pixi run sync-zotero

Reads Zotero's local SQLite database at ``~/Zotero/zotero.sqlite`` (in
read-only mode), queries the ``Psy/Neuroscience/AI`` collection for PDF
attachments, copies any files not already present in ``PDF_LIBRARY_PATH``,
and then POSTs to ``http://localhost:8000/ingest`` if new PDFs were copied.

**Relevant environment variables:**

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - Description
   * - ``PDF_LIBRARY_PATH``
     - Destination directory where synced PDFs are written.

**Prerequisites:** ``PDF_LIBRARY_PATH`` set in ``.env``. For automatic
re-ingestion, the API server (``pixi run api``) must be running before this
task is invoked — if not reachable, the sync still copies files but logs a
warning instead of failing.

**Logging:** writes to ``logs/sync.log`` as well as the console. When the API
triggers this script via ``POST /sync`` it runs detached, so that file is the
only record of what happened — including attachments listed in Zotero's
database whose PDF is missing from local storage, which are skipped with a
warning.

----

Ingestion
---------

``ingest`` / ``ingest-library``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   pixi run ingest
   # or equivalently:
   pixi run ingest-library

Reads every PDF from the directory specified by ``PDF_LIBRARY_PATH``, extracts
text, chunks it into token-sized windows, filters noise (references,
affiliations, headers/footers), embeds the chunks with the local
sentence-transformers model, and writes the resulting FAISS index to
``DATA_DIR``.

**Relevant environment variables** (set in ``.env``):

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - Description
   * - ``PDF_LIBRARY_PATH``
     - Path to the folder containing your Zotero PDFs.
   * - ``DATA_DIR``
     - Output directory for the FAISS index and metadata (default: ``./data``).
   * - ``EMBEDDING_MODEL``
     - HuggingFace model used for embeddings (default: ``BAAI/bge-m3``,
       1024-dim). The model is recorded in ``paper_index.faiss.info.json``;
       ``--resume`` refuses to add vectors from a different model. To switch
       models, use ``reembed`` below.
   * - ``EMBEDDING_DEVICE``
     - ``auto`` (default) picks ``mps`` (Apple GPU), then ``cuda``, then
       ``cpu``. Set explicitly to force a device.
   * - ``EMBEDDING_BATCH_SIZE``
     - Chunks per forward pass (default: ``32``).
   * - ``CHUNK_SIZE``
     - Tokens per chunk (default: ``512``).
   * - ``CHUNK_OVERLAP``
     - Token overlap between consecutive chunks (default: ``50``).

``reembed``
^^^^^^^^^^^

.. code-block:: bash

   EMBEDDING_MODEL=BAAI/bge-m3 pixi run reembed --output data/paper_index_new.faiss
   # optional: --source data/paper_index.faiss (the default)

Rebuilds an index with ``EMBEDDING_MODEL`` from the chunk texts stored in an
existing index's ``.meta.json`` sidecar. No PDF parsing, chunking or noise
filtering runs, so the new index holds exactly the same chunks as the source —
comparing the two (``pixi run evaluate --index ...``) measures the embedder and
nothing else. ``--output`` must differ from ``--source``.

The full library (~34K chunks) takes about 21 minutes with bge-m3 on the M4
Max GPU. To make the new index live, rename it to ``data/paper_index.faiss``
(with its ``.meta.json`` and ``.info.json``), set ``EMBEDDING_MODEL`` in
``.env`` to match, and restart the API:

.. code-block:: bash

   launchctl kickstart -k gui/$(id -u)/com.zotero-rag.api

----

Querying
--------

``query``
^^^^^^^^^

.. code-block:: bash

   pixi run query

Launches the interactive query assistant using the **Claude API** as the
generation backend. Embeds the query locally, retrieves the top-K most
relevant chunks from the FAISS index, and streams Claude's answer to the
terminal.

**Relevant environment variables:**

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - Description
   * - ``ANTHROPIC_API_KEY``
     - Required. Your Anthropic API key.
   * - ``CLAUDE_MODEL``
     - Claude model to use (default: ``claude-sonnet-5-5``). Requests enable
       server-side fallback, so a declined request is retried on a fallback
       model; a final refusal is reported instead of a partial answer.
   * - ``CLAUDE_REASONING_EFFORT``
     - ``none`` | ``low`` (default) | ``medium`` | ``high``. ``none`` turns
       thinking off; the others run adaptive thinking at that effort. Thinking
       tokens count toward ``MAX_TOKENS_PER_RESPONSE`` and are billed as output.
   * - ``MAX_TOKENS_PER_RESPONSE``
     - Maximum output tokens per answer, thinking included (default: ``2000``).
       A cut-off answer is flagged in the CLI.
   * - ``MAX_COST_PER_QUERY_USD``
     - Soft cost cap per query in USD (default: ``0.05``).
   * - ``TOP_K_CHUNKS``
     - Number of chunks to retrieve per query (default: ``5``).
   * - ``RETRIEVAL_MODE``
     - ``dense`` (default) or ``hybrid``. Hybrid also runs BM25 keyword search
       over the chunk texts (built in memory at startup, ~4s) and fuses both
       rankings with Reciprocal Rank Fusion. Helps exact names and acronyms;
       can rank papers that merely mention a term above the paper about it.
   * - ``HYBRID_CANDIDATES`` / ``RRF_K``
     - How deep each ranker looks before fusing (default ``50``) and the RRF
       damping constant (default ``60``).

**Prerequisites:** A populated FAISS index in ``DATA_DIR`` (run ``pixi run ingest`` first).

``query-ollama``
^^^^^^^^^^^^^^^^

.. code-block:: bash

   pixi run query-ollama

Identical to ``query`` but forces ``GENERATION_BACKEND=ollama``, routing
generation through a locally running Ollama server instead of the Claude API.
Useful for fully offline, cost-free querying.

.. important::

   Ollama must be running as a background process **before** invoking this
   task. Start it in a separate terminal and leave that terminal open for the
   duration of your session:

   .. code-block:: bash

      # In a separate terminal — keep it open
      ollama serve

   If Ollama is not reachable the task will fail immediately with a descriptive
   error message.

**Relevant environment variables:**

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - Description
   * - ``OLLAMA_MODEL``
     - Ollama model tag to use (default: ``qwen3.8:27b-mtp-q8_0``). The model
       must have been pulled first: ``ollama pull qwen3.8:27b-mtp-q8_0``. A q4
       quantisation of the same model generates roughly 1.7x faster.
   * - ``OLLAMA_REASONING_EFFORT``
     - ``none`` (default) | ``low`` | ``medium`` | ``high``. On the 84-question
       golden set, ``low`` was no more faithful than ``none`` but ~10s slower
       per answer (median 32s vs 21s). Reasoning shares
       ``MAX_TOKENS_PER_RESPONSE`` with the answer. Non-thinking models ignore it.
   * - ``TOP_K_CHUNKS``
     - Number of chunks to retrieve per query (default: ``5``).

**Prerequisites:** Ollama installed, ``ollama serve`` running in a separate
terminal, and the target model pulled (``ollama pull <model>``).

----

Evaluation
----------

``generate-eval-questions``
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   pixi run generate-eval-questions
   # with options:
   pixi run generate-eval-questions --n 50
   pixi run generate-eval-questions --n 50 --index-path data/paper_index.faiss

Samples ``n`` chunks from the FAISS index and uses Claude to generate one
self-contained research question per chunk. Results are written to
``data/eval/eval_questions.jsonl`` for use by the ``evaluate`` task.

**Options:**

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Flag
     - Description
   * - ``--n``
     - Number of questions to generate (default: ``20``).
   * - ``--index-path``
     - Path to the FAISS index file (default: ``data/paper_index.faiss``).
   * - ``--model``
     - Claude model to use for question generation (default: ``claude-haiku-4-5-20251001``).

**Prerequisites:** A populated FAISS index and ``ANTHROPIC_API_KEY`` set.

``evaluate``
^^^^^^^^^^^^

.. code-block:: bash

   pixi run evaluate

Runs the full RAG evaluation pipeline:

1. **Retrieval metrics** — for each eval question, embeds it, searches the
   index, and checks whether the source chunk appears in the top-K results.
   Computes Precision\@K, Recall\@K, and MRR.
2. **Answer quality** — generates an answer for each question and scores it
   with Claude-as-judge (faithfulness + answer relevancy).

Results are printed to the terminal and saved to ``data/eval/``.

**Relevant environment variables:**

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Variable
     - Description
   * - ``GENERATION_BACKEND``
     - Backend for answer generation during evaluation: ``claude`` (default)
       or ``ollama``.
   * - ``ANTHROPIC_API_KEY``
     - Required when using the Claude backend or Claude-as-judge scoring.
   * - ``TOP_K_CHUNKS``
     - Number of chunks to retrieve per question (default: ``5``).

**Prerequisites:** ``data/eval/eval_questions.jsonl`` produced by
``generate-eval-questions``, and a populated FAISS index.

----

Development
-----------

``test``
^^^^^^^^

.. code-block:: bash

   pixi run test

Runs the unit test suite (excludes the ``@pytest.mark.integration`` test) with
verbose pytest output. No model downloads or API calls — all external
dependencies are mocked.

``test-all``
^^^^^^^^^^^^

.. code-block:: bash

   pixi run test-all

Runs all tests including the full-pipeline integration test
(``tests/test_integration.py``). The integration test uses a deterministic mock
embedder so no real model is loaded, but it does require the ``tests/fixtures/``
sample PDF to be present.

``test-cov``
^^^^^^^^^^^^

.. code-block:: bash

   pixi run test-cov

Runs the unit tests (same scope as ``test``) with a coverage report printed to
the terminal (``--cov=src --cov-report=term-missing``).

``test-parser`` / ``test-chunker`` / ``test-embedder`` / ``test-vector-store``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   pixi run test-parser
   pixi run test-chunker
   pixi run test-embedder
   pixi run test-vector-store

Standalone smoke-test scripts for individual pipeline components. Useful for
quickly verifying a single component after making changes.

``format``
^^^^^^^^^^

.. code-block:: bash

   pixi run format

Runs ``black`` over ``src/``, ``scripts/``, and ``tests/`` to auto-format code.

``lint``
^^^^^^^^

.. code-block:: bash

   pixi run lint

Runs ``ruff`` over ``src/``, ``scripts/``, and ``tests/`` to check for style
and correctness issues without modifying files.

``check``
^^^^^^^^^

.. code-block:: bash

   pixi run check

Convenience task that runs ``format``, ``lint``, and ``test`` in sequence.
Use this before committing to ensure the codebase is clean.

``notebook``
^^^^^^^^^^^^

.. code-block:: bash

   pixi run notebook

Opens JupyterLab in the ``notebooks/`` directory.

``docs``
^^^^^^^^

.. code-block:: bash

   pixi run -e docs docs

Builds this documentation with Sphinx and writes the HTML output to
``docs/_build/html/``. Open ``docs/_build/html/index.html`` in a browser to
view the result.

.. note::

   The ``docs`` task is only available in the ``docs`` environment and must be
   invoked with ``pixi run -e docs docs``.

Continuous integration
^^^^^^^^^^^^^^^^^^^^^^

``.github/workflows/tests.yml`` runs the same two pixi tasks on GitHub Actions:
``unit`` (``pixi run test``) and ``integration`` (``pixi run test-all``), as
parallel ``ubuntu-latest`` jobs that install the environment with
``prefix-dev/setup-pixi`` and its build cache. The workflow triggers on every
pull request and on pushes to ``main``, filtered to changes under ``src/`` or
``tests/`` and to the pixi manifests.

No repository secrets are configured. ``sentence_transformers`` and
``anthropic.Anthropic`` are patched in the tests, and every field on
``Settings`` has a default (including ``anthropic_api_key``), so the suite
imports and runs on a clean runner with no ``.env`` file and no API key. Adding
a test that performs real network or API calls would break this and require
``ANTHROPIC_API_KEY`` to be wired in as a secret.

.. note::

   ``linux-64`` is present in ``pixi.toml``'s ``platforms`` solely for these
   runners. Removing it — or leaving ``pixi.lock`` unresolved for it — breaks
   every CI run.
