# Agentic RAG with LangChain + LangGraph: Plan

**Purpose.** What is being built and in which order: goals, requirements, architecture overview, milestones and the cut line, the Milestone 1 task list with acceptance criteria, repository layout, risks, and the Milestone 2/3 designs.
Agent design, stack and configuration, working process, and current status are in the sibling files.

**See also:** [STATUS](STATUS.md) · [AGENT](AGENT.md) · [TECH_STACK](TECH_STACK.md) · [PROCESS](PROCESS.md)

| | |
|---|---|
| Repo | `github.com/hossainshakhawat/langchain-chatboot` (holds only its initial `README.md`; this PR holds five documents and no code) |
| Version, date | see [STATUS](STATUS.md#current-version) |
| Target | Python 3.11+, LangChain 1.x, LangGraph 1.x; library behaviour checked on Python 3.11.18, 3.12.16 and 3.13.5 ([Verified behaviours](TECH_STACK.md#verified-behaviours)) |

**Scope.** **Milestone 1 (M1) is a thin vertical slice** ([Milestones](#milestones), [Task breakdown](#task-breakdown)): ingest text/Markdown, PDF and Hugging Face datasets; configurable chunk size and overlap; a dispatcher with a configurable number N of concurrent retrieval agents (N = 1 included); **local models only (this application sends no text off the machine), no default provider**; library, CLI and a plain HTTP wrapper. Heavier designs are **Milestone 2 (M2)** ([Appendix A](#appendix-a-milestone-2-and-3)); items tagged **[M2]** belong there. File map: [AGENT](AGENT.md) the agents; [TECH_STACK](TECH_STACK.md) stack and contracts; [PROCESS](PROCESS.md) workflow and tests; [STATUS](STATUS.md) decisions and progress.

## Goals and non-goals

### Goals

| # | Goal | Measurable outcome |
|---|---|---|
| G1 | Answer questions over a private corpus with cited sources, via a multi-agent agentic RAG flow on LangGraph | Every `citations[]` entry resolves to a stored chunk |
| G2 | A **dispatcher** fans a question out to **N concurrent retrieval agents** per query; N = `agents.max_concurrent_agents`, 1-16, default 4 | Peak concurrent agents <= N for N in {1, 2, 4, 8} |
| G3 | Ingest **Hugging Face datasets, PDF, TXT/MD** in M1 (DOCX, HTML, CSV, JSON in M2), and any other format through a loader plugin | Fixture test per built-in; unknown formats use a plugin or fail with `UNSUPPORTED_FORMAT`; image-only PDFs fail with `NO_TEXT_LAYER` |
| G4 | **Configurable chunking** (size and overlap in M1; token and markdown strategies in M2), validated | Invalid combinations fail with `CONFIG_INVALID`; changing settings and re-ingesting leaves no duplicates |
| G5 | [M2] Grader/rewriter loop with a hard cap | Rounds never exceed `loop.max_rewrite_rounds` |
| G6 | Idempotent re-ingestion (M1: chunk IDs plus upsert) | Second ingest of an unchanged corpus: zero store writes, zero embedding calls |
| G7 | One config schema, YAML plus env override; **no default model provider** | Every config field is read by code (meta-test); a missing provider fails startup with `CONFIG_PROVIDER_NOT_SET` |
| G8 | Safe by default | Each M1 mitigation in [Security and threat model](PROCESS.md#security-stride) has a named test |
| G9 | **This application sends no document text off the machine:** LLM and embeddings are local; the privacy guard rejects non-loopback model endpoints, cloud model tags and remote tracing. A local model server that forwards requests itself is outside the guard and is covered by deployment requirements ([Privacy guard](TECH_STACK.md#privacy-guard)) | Guard tests; a Python-level socket-block fixture (catches Python-level egress only); a network-less CI run (M1.13) |

**Non-goals:** free-form tool-calling agents ([AD1](TECH_STACK.md#decisions)); **OCR** (scanned PDFs fail with `NO_TEXT_LAYER`, decision D2); hosted or remote model providers (decisions D1, D4); multi-user hosting; an HTTP API beyond the three endpoints of [CLI and HTTP contract](TECH_STACK.md#cli-and-http-contract).

## Requirements

**Functional.** FR1 query returns `answer, citations, status, degraded, usage`. FR2 the dispatcher splits a question into 1..`max_subquestions` sub-questions. FR3 **per query**, at most `min(request max_agents, agents.max_concurrent_agents)` agents run at once. FR4 each agent attempt has a timeout, bounded retries with backoff and jitter, and failure isolation. FR5 [M2] sufficiency grader plus rewriter loop. FR6 the synthesizer answers only from retrieved chunks, cites them, and says when evidence is insufficient. FR7 ingest local files, directories and HF datasets, through a loader registry with plugins. FR8 chunking configurable globally and per run. FR9 deterministic doc and chunk IDs; edits replace stale chunks; M1 erasure is `--reset`. FR10 CLI, HTTP and Python API share one error shape `{"error": {"code","message","details"}}`. FR11 per-query token accounting with a budget. **FR12 soft and hard request deadlines that return the evidence collected so far ([Deadlines](AGENT.md#deadlines)).** **FR13 startup fails with `CONFIG_PROVIDER_NOT_SET` when a provider is missing and with `PRIVACY_VIOLATION` when an endpoint or tracing setting would send data off the machine.**

**Non-functional.** NFR1 p95 query latency about 60 s with defaults on an 8B-class local model on one GPU (reported, not gated; A9). NFR2 up to about 500k chunks on one machine. NFR3 all tests except live offline and, by fixture, unable to open non-loopback sockets from Python. NFR4 an interrupted ingest is re-runnable. NFR5 ruff and mypy clean, coverage >= 85%.

**Assumptions.** A1 small trusted team, one machine, loopback use. A2 **no default provider**; the operator installs a local model server or model files (D1, D4). A3 a **local** embedding model is available (Ollama embedding model, local server, or sentence-transformers files). A4 documents have a text layer (D2). A5 one writing process at a time. A6 documents are untrusted and may contain PII, which must not leave the machine. A7 Python 3.11 floor, CI on 3.11 and 3.12. A8 model names in examples are placeholders. **A9 local-latency assumption (to be calibrated by the live smoke test, M1.11):** an 8B-class quantized chat model on one consumer GPU produces about 15-40 tokens/s and may need up to 30 s to load cold; a local embedding model embeds a batch of 32 short chunks in about 1-3 s when warm; CPU-only machines are several times slower and must raise the timeouts (the startup check, Deadlines (AGENT.md), says by how much).

## Architecture

```mermaid
flowchart LR
  subgraph Clients
    CLI["CLI (typer): rag ingest / query / config / serve (M2: docs, eval)"]
    API["HTTP wrapper: GET /health, POST /query, POST /ingest"]
    LIB["Python facade: RagApp"]
  end
  subgraph App["agentic_rag process"]
    CFG["Config: pydantic-settings, YAML + env, privacy guard"]
    subgraph QueryPath["Query path (LangGraph)"]
      G["StateGraph: dispatcher, retrieval agents, aggregate, grader, rewriter, synthesizer"]
      RT["runtime: usage tracker, budgets, deadlines (M2: model-server gate)"]
    end
    subgraph IngestPath["Ingestion path"]
      SRC["Sources: path, Hugging Face"]
      REG["Loader registry and plugins"]
      SPL["Splitter factory"]
      PIPE["IngestionPipeline: ids, skip if stored, upsert (M2: fingerprints)"]
    end
  end
  subgraph Storage["data_dir"]
    VS[("Chroma persistent, cosine")]
    MAN[("SQLite manifest and write lock (M2.3)")]
  end
  subgraph Local["This machine only (loopback)"]
    LLM["Local chat model server"]
    EMB["Local embedding model"]
  end
  HF["Hugging Face Hub (data IN only)"]
  CLI --> LIB
  API --> LIB
  LIB --> CFG
  LIB --> G
  LIB --> PIPE
  SRC --> REG --> SPL --> PIPE
  HF -.-> SRC
  PIPE --> EMB
  PIPE --> VS
  PIPE --> MAN
  G --> RT
  G --> VS
  G --> LLM
  G --> EMB
```

## Milestones

**Milestone 1: thin vertical slice (build first).** A library, a CLI and a plain HTTP wrapper over the same functions:
- **Ingest:** text/Markdown and **PDF** (one `pypdf` loader), then the **Hugging Face dataset loader**. A loader registry, config-listed plugins and a LangChain-loader adapter give *any other format* a defined path; unknown extensions fail with `UNSUPPORTED_FORMAT`.
- **Chunking:** `recursive` splitter, configurable `chunk_size` and `chunk_overlap`, validated, overridable per run. **Re-ingest without a database:** deterministic chunk IDs plus Chroma upsert ([Idempotency](TECH_STACK.md#idempotency)).
- **Query:** dispatcher, **N concurrent retrieval agents** (LangGraph `max_concurrency`), aggregate, synthesizer with citations. One agent type, **no rewrite loop**.
- **Local-only models:** required `models.chat` and `models.embeddings` providers (Ollama, a local OpenAI-compatible server, in-process sentence-transformers), privacy guard, telemetry off ([Configuration](TECH_STACK.md#configuration), Security and threat model (PROCESS.md)).
- **Degradation:** per-step timeouts, retries, crash isolation, token budget, soft deadline ("synthesize now"), hard deadline ("extractive fallback") (Deadlines (AGENT.md)), tolerant parsing of small-model output ([Nodes](AGENT.md#nodes)).
- **Interfaces:** CLI `rag ingest|query|config|serve`; HTTP `GET /health`, `POST /query`, `POST /ingest` (CLI and HTTP contract (TECH_STACK.md)).

**Not in M1:** model-server gate, grader/rewriter loop, config fingerprints, SQLite manifest and lock, DOCX/HTML/CSV/JSON loaders, `token`/`markdown` chunking, `rag docs`, `rag eval`, any remote provider or tracing.

**Milestone 2: build each item when its trigger fires** (observable events; designs in Appendix A):

| Feature (task) | Build when |
|---|---|
| Model-server gate, gate-aware startup bound (M2.1) | a second concurrent query per process is wanted (raising `api.max_concurrent_queries` above 1), or the local server times out at N agents |
| Grader/rewriter loop (M2.2) | a measured set of answerable questions fails after one round and a second round fixes them |
| SQLite manifest, fingerprints, write lock, `rag docs`, `--reindex` (M2.3) | a second person or job ingests, a document must be listed or erased, option changes must be detected without `--reset`, or the corpus passes about 50k chunks |
| DOCX, HTML, CSV, JSON loaders; `text_fallback`; `unstructured` (M2.4) | the first real corpus contains that format |
| `token` and `markdown` strategies, per-extension overrides (M2.5) | embedding-limit errors, or eval shows heading-aware chunks help |
| Log redaction, audit events (M2.6) | a log review or audit trail is requested |
| Eval harness (M2.7) | before the first round of chunk-size or prompt tuning |
| Predictive rewrite skipping (M3) | the simple soft-deadline rule skips needed rewrites in over 10% of logged queries |

**Deferred, not scheduled:** HTTP pagination, CRUD, streaming, upload, jobs, multi-user auth, rate limiting; URL loader (would need an SSRF guard); PII redaction; OCR; multi-turn memory; hybrid search and reranking; Qdrant adapter; Dockerfile; eval judge; remote providers and tracing (rejected by decision D4).

## Task breakdown

"Done" is defined in [PROCESS](PROCESS.md#definition-of-done). A task also owns the [STRIDE](PROCESS.md#security-stride) and [failure-matrix](PROCESS.md#testing-strategy) test rows that name it (test names omit `test_`). Dependencies are pinned to the verified set ([Verified behaviours](TECH_STACK.md#verified-behaviours)) with next-major upper bounds. **M1 is a complete, shippable slice; no M1 task depends on an M2 task.**

**Milestone 1 acceptance (all must hold before M2 starts):**
1. `rag ingest tests/fixtures/corpus --chunk-size 500 --chunk-overlap 50` ingests the Markdown, text and PDF fixtures; a second run makes zero embedding calls and zero store writes (G6).
2. `rag ingest --hf ORG/NAME --hf-limit 200` works through the real `datasets` iterable API in the contract test (fake `load_dataset_fn` over `Dataset.from_dict(...).to_iterable_dataset()`); one real small public dataset is checked in the live tier.
3. `rag query` returns an answer with citations that resolve to stored chunks for N = 1 and N = 4, and peak concurrent agents never exceeds N for N in {1, 2, 4, 8}.
4. The soft- and hard-deadline tests (F14, F15) pass with the criteria below.
5. **Startup without a provider fails with `CONFIG_PROVIDER_NOT_SET`; every remote provider, endpoint or tracing setting fails with `PRIVACY_VIOLATION`** (F20, F21); all non-live tests run under the Python-level socket-block fixture and in the network-less CI job (M1.13).
6. The three HTTP endpoints behave as in [CLI and HTTP contract](TECH_STACK.md#cli-and-http-contract), including the Host/Origin checks and one query at a time (F23).
7. All non-live tests pass offline on Python 3.11 and 3.12 in CI; the ledger test is green for the M1 rows; the network-less run (M1.13) is green.

| Task | Interfaces and tests beyond the STRIDE and failure-matrix rows (files are in [Repository layout](#repository-layout)) | Acceptance |
|---|---|---|
| **M1.0** Skeleton, CI, errors, types | `pyproject.toml`: extras `ollama` (`langchain-ollama`), `openai-compatible` (`langchain-openai`, local server only), `local-embeddings` (`langchain-huggingface`, `sentence-transformers`), `api` (`fastapi`, `uvicorn`; versions chosen and pinned at M1.0 with next-major bounds, not checked here); **no hosted-provider extras**; `chromadb>=1.5,<2`; CI on 3.11 and 3.12, privacy-guard tests on both (ruff, mypy, pytest `-m "not live"`, coverage >= 85%, `pip-audit`); `RagError(code, message, details)` per [error code](TECH_STACK.md#cli-and-http-contract); autouse `block_non_loopback_sockets` (patches `socket.socket.connect`, `connect_ex`, `sendto`, `socket.create_connection` and `socket.getaddrinfo`; loopback names and addresses pass, anything else raises); tests: layering, error payload shape, `socket_fixture_blocks_remote_connect`, `socket_fixture_blocks_getaddrinfo_and_sendto`, `socket_fixture_allows_loopback` | CI green. **Gate:** before M1.7 and M1.10, re-check S1a, S1b, S1c, S3 ([Verified behaviours](TECH_STACK.md#verified-behaviours)) on the locked versions; a failure needs an amendment to the affected decision in [TECH_STACK](TECH_STACK.md#decisions) |
| **M1.1** Configuration and privacy guard | `load_config`, `effective_chunking`, `validate_runtime(cfg) -> list[str]`, `config/privacy.py: check_endpoint`; rows F7, F16, F20, F21, X6, X7, X11; tests: precedence, secret rejection, every field referenced, the [Privacy guard](TECH_STACK.md#privacy-guard) tests (incl. `cloud_model_tag_rejected`) | Every [Splitting](TECH_STACK.md#chunking) and [Startup validation](TECH_STACK.md#startup-validation) rule has a failing-input test. **Startup-check criteria (A9 defaults):** no warning (180.5 s <= 240 s); `agent_max_attempts=4` warns (303.5 s > 240 s) with text containing "other queries"; `soft_deadline_s=400` raises `CONFIG_INVALID` naming `limits.soft_deadline_s` (400+30+120 > 420) |
| **M1.2** Model factory, runtime, logging | `llm.py` (`build_chat_models`, `build_embeddings`: `ollama` via `langchain-ollama`, `openai_compatible` via `langchain-openai` with explicit `base_url` and a placeholder key, `huggingface_local` via `langchain-huggingface`; missing extra → `CONFIG_INVALID` with an install hint; every build calls `check_endpoint`; clients get `trust_env=False`, `follow_redirects=False` and the `127.0.0.1` literal for `localhost`), `set_telemetry_env`, `UsageTracker` (estimates tokens when none reported), `Deadline`, `RunContext`, `guarded_call`, `run_with_policy`, `is_transient`; rows X5, X8, F9; tests: usage sums under concurrency, `usage_estimated_when_server_reports_none`, fake-clock deadlines, retry/backoff/cancellation, `query_model_override_to_remote_rejected`, `endpoint_env_vars_do_not_redirect_client` (also with `base_url` omitted and with `OPENAI_PROXY`), `localhost_is_rewritten_to_loopback_literal`, `client_built_with_trust_env_false_and_no_redirects`, `offline_flag_sets_hf_offline_env` | No network; injected `sleep`; fakes are built without importing a provider package |
| **M1.3** IDs, path security, splitting | `ensure_data_dir` 0700, `resolve_under_roots`, `check_no_overlap`, `split_document`; rows X2, X9, F8, F19 | No chunk exceeds `chunk_size`; chunks never span pages |
| **M1.4** Text/Markdown and PDF loaders, registry | fixture generator (good, image-only, encrypted, truncated, empty PDFs; a PNG named `.pdf`); rows F1-F4, X3 | Pages 1-based; only typed `RagError`s escape a loader |
| **M1.5** Hugging Face loader | `HuggingFaceDatasetLoader(load_dataset_fn=None)`; rows X4, F6; tests: real iterable-dataset contract, stable `doc_key`s, `hf_non_streaming_uses_select_and_cache` | A 200-row dataset ingests twice, second run a no-op (after M1.8) |
| **M1.6** Any other format | `LangChainLoaderAdapter`, plugin loading; row F5 | A fake `BaseLoader` for `.xyz` ingests end to end |
| **M1.7** Chroma store | `ChunkStore`, `ChromaChunkStore`, a contract suite parametrised over backends; row F17; tests: **empty, one-key and two-key filters**, **upsert larger than the batch limit** (limit patched to 50 with 120 chunks, plus one slow real run of 5,500), store never calls an embedding function, `chroma_client_telemetry_disabled` | `score = clamp(1 - distance, 0, 1)`; filters and slicing as in [Store](TECH_STACK.md#store) |
| **M1.8** Pipeline, `rag ingest`, minimal `RagApp` | `IngestionPipeline`, `RagApp.build/ingest`, CLI `ingest` and `config`; rows F8, F18, X3, X5, X9; tests: edits replace stale chunks, batches span documents (200 one-chunk documents, batch 32, 7 embedding calls), file size checked before a loader opens the file, `--reset`, exit codes 2 and 3 | Milestone criterion 1; report counts equal store counts |
| **M1.9** Graph pure parts | `normalize_plan`, `merge_context`, `extractive_answer(chunks, *, max_chunks, snippet_chars=300) -> (text, citations)`, `render_sources`, `parsing.parse_dispatch_plan(raw, *, question, max_subquestions)` (JSON object or array in prose or fences, else numbered or bulleted lines, else `None`); rows X1, F15, F22 | No I/O. **Extractive criterion:** 8 input chunks and `max_chunks=5` give exactly 5 numbered excerpts `[1]..[5]` in `merge_context` order with source and page; `citations[i]` is the chunk of excerpt `i+1`; deterministic; no provider package imported |
| **M1.10** Graph nodes, assembly, deadlines | `GraphDeps`, `build_graph` (`context_schema=RunContext`, **no node `timeout=`**), `run_query`, `extractive_result`; the dispatcher asks for structured output, on a parse error runs `parse_dispatch_plan` on the raw text, then falls back to one task; rows X1, F9-F13, F19, F22; tests: agent never raises, search-timeout retry does not re-embed, abstain without evidence; concurrency and deadline tests: see [AGENT](AGENT.md#agent-level-tests) | Milestone criteria 3 and 4; with M=6 and a 50 ms store the observed peak is `min(N, 6)` |
| **M1.11** `rag query`, README, decisions section, ledger gate, live smoke | `RagApp.query`, CLI `query`, README quick start (install and start a local model server first; states the deployment requirements `OLLAMA_NO_CLOUD=1`, a default-deny OS egress rule for the service user, the cleartext warning for a non-loopback `api.host`, one `rag serve` per `data_dir`), the Decisions section of TECH_STACK (AD1 to AD6); tests: JSON shape, `--max-agents` and `--top-k` reach the graph, error exit 4, extractive fallback exits 0, **`every_section9_test_exists`** (G8: expands `{}` groups in the Security and threat model (PROCESS.md) and Testing strategy (PROCESS.md) tables, fails if a test is not defined under `tests/`); live, skipped without a local server: `local_stack_smoke` (ingest the fixture corpus, query, record per-step latencies to calibrate A9, and check that the server refuses cloud models; verify at implementation) | `rag query --json` validates against `QueryResult`; the quick start works from a clean clone once a provider is configured |
| **M1.12** HTTP wrapper | `api.py: create_app(app, cfg)` (`docs_url=None, redoc_url=None, openapi_url=None`; Host/Origin middleware; token compared as bytes; `api.max_concurrent_queries`), CLI `serve` (one worker process; holds the advisory `data_dir/.serve.lock`); row F23; tests: `api_health_ok`, `api_query_returns_query_result`, `api_ingest_under_allowed_roots`, `api_error_shape_and_status_mapping`, `api_allows_loopback_host_with_port`, `api_second_concurrent_query_returns_busy`, `api_serve_runs_single_worker`, `cli_refuses_while_serve_lock_held`, `serve_lock_released_on_exit`, `stale_serve_lock_is_ignored` | Milestone criterion 6; the wrapper holds only validation, auth, Host/Origin checks, error mapping and calls into `RagApp` |
| **M1.13** Network-less CI run | `ci.yml` job `offline-netns`: `unshare -rn` (loopback up inside) running `pytest -m "not live"`; fallback `docker run --network none` (verify at implementation); test `netns_blocks_non_loopback_connect` (connect to a public IP literal fails: "Network is unreachable"); one-off probe with `ANONYMIZED_TELEMETRY` and `HF_HUB_DISABLE_TELEMETRY` deliberately unset, to see whether Rust-level code (Chroma, `hf_xet`) tries to connect | Job green with default flags; negative control green; probe result recorded in [STATUS](STATUS.md) (a failure there is a finding, not a gate) |

**M2 and M3 tasks (M2.1-M2.7, M3)** have their triggers in [Milestones](#milestones) and designs in [Appendix A](#appendix-a-milestone-2-and-3). Each keeps every M1 test green and extends the ledger test to its own rows.

## Observability design (Langfuse, optional)

**Goal.** Monitor the agents (latency, tokens, retries, errors, deadline and budget events, retrieval counts and scores) in a **self-hosted Langfuse on this machine**, without weakening G9 (no document text leaves the machine). Decision record: [AD6](TECH_STACK.md#decisions). Status: implemented on branch `feat/langfuse-observability` (O1 to O7); what is verified and what is not: see [STATUS](STATUS.md).

**Constraints that shape the design.**

1. **Off by default.** `observability.langfuse.enabled: false`; nothing is imported or connected until it is enabled. The SDK is an optional extra (`observability`); the base install and the offline CI job never import it.
2. **The privacy guard is the only gate.** The Langfuse host goes through the same loopback / exact-private-IP rule as model endpoints (`check_endpoint` family). A non-loopback host (Langfuse Cloud included) is `PRIVACY_VIOLATION` with `details.kind = "observability"`, unless `privacy.allow_remote_providers` is true (the existing explicit, logged escape hatch). The four LangChain/LangSmith tracing variables stay rejected and forced to `false`.
3. **Metadata only by default.** Spans carry an allow-list of numbers, flags and short enumerated names (the table in the README). No prompt, model output, question, document text or user file path unless `capture_content: true`, which is accepted only with a loopback host (a listed LAN IP and the remote hatch do not qualify). One redaction layer ([`observability/telemetry.py`](TECH_STACK.md#decisions)) sits before the SDK; an export-stage allow-list (`mask_otel_spans`) is a second line. A canary test proves it.
4. **Failure isolation.** A bounded in-flight counter with drop-on-overflow, exceptions swallowed and counted, a flush timeout, a one-time warning when the server is unreachable. A Langfuse failure never fails, slows or changes a request or an ingest.
5. **Hermetic client.** Explicit host; the SDK's own `LANGFUSE_HOST` / `LANGFUSE_BASE_URL`, the proxy variables and every `OTEL_EXPORTER_OTLP_*` / `OTEL_EXPORTER_OTLP_TRACES_*` variable (endpoint, headers, TLS files, compression, timeout, protocol) are not read, nor are the `OTEL_BSP_*` batch-processor variables (own exporter session with `trust_env=False` and no redirects, the OTLP variables removed from the environment while the exporter is built, own `httpx` client, own tracer provider, media upload off). Verified against loopback servers (see the ledger), not from memory.
6. **No branching at call sites.** A `Telemetry` facade with a no-op implementation is reached through a `ContextVar`, so `guarded_call`, the graph nodes and the ingest pipeline never ask "is Langfuse on".

**Not used on purpose:** the SDK's LangChain `CallbackHandler`. It records node inputs and outputs (the state holds the question and chunk text) and masks after the fact; an allow-list built in our code is safer. The facade creates SDK observations explicitly.

**Tasks** (each commit keeps every existing test green):

| Task | Content | Acceptance |
|---|---|---|
| **O1** Config and guard | `observability.langfuse` section, env-var names for keys, `check_observability` in the guard, `set_telemetry_env` rules | every rejection path has a test; defaults unchanged |
| **O2** Facade, no-op, redaction | `observability/telemetry.py`: `Telemetry`, `NoopTelemetry`, allow-list redactor, counters | canary never reaches the backend with `capture_content: false` |
| **O3** Isolation | admission control, swallowed and counted errors, flush/shutdown timeout | client raising, hanging, queue full: request result identical |
| **O4** SDK backend | hermetic Langfuse construction (optional extra) | loopback fake server receives only metadata, nothing else is contacted |
| **O5** Instrumentation | `run_query`, node spans, `guarded_call`, ingest, app/CLI/API lifecycle, `/health` counters | one trace per query and per ingest run; results unchanged |
| **O6** Docs | README, TECH_STACK (schema, guard, AD6, ledger rows), AGENT, STATUS, PROCESS | honest "not verified against a real server" wording |
| **O7** CI | extra in the test job and the audit export; offline job without the extra | offline-netns stays green; base install has no langfuse import |

## Repository layout

```
langchain-chatboot/   README.md (exists), pyproject.toml, uv.lock, .env.example, .github/workflows/ci.yml, config/config.example.yaml, docs/{STATUS,PLAN,AGENT,TECH_STACK,PROCESS}.md
  src/agentic_rag/    errors.py types.py llm.py runtime.py app.py api.py cli.py   config/{schema,loading,privacy}.py   store/{base,chroma}.py   observability/logging.py
                      ingestion/{ids,splitting,registry,security,pipeline}.py, manifest.py [M2.3]   ingestion/loaders/{base,text,pdf,hf_dataset,langchain_adapter}.py, {docx,html,csv_,json_,unstructured_fallback}.py [M2.4]
                      graph/{state,schemas,prompts,planning,parsing,routing,build,run}.py   graph/nodes/{dispatcher,retrieval_agent,aggregate,synthesizer}.py, {grader,rewriter}.py [M2.2]   eval/{runner,metrics}.py [M2.7]
  tests/              fakes.py conftest.py (autouse socket-block fixture) fixtures/ unit/ contract/ integration/ cli/ api/ live/   (eval/datasets/fixture.jsonl [M2.7])
```

Layering (`layers_do_not_import_upward`): a package may import only packages **earlier** in `errors, types, config, observability, runtime, llm, store, ingestion, graph, app, api, eval, cli`. `ingestion` and `store` receive embeddings by injection (they may import `runtime`, not `llm`); `api` and `eval` drive `RagApp`; only `cli` imports `api`, `eval` and `app`.

## Risks

Open risks are summarised on [STATUS](STATUS.md#open-risks).

| # | Risk (likelihood / impact) | Mitigation |
|---|---|---|
| RK1 | LangChain/LangGraph APIs change again (high / medium) | Version ranges and lockfile; our own interfaces (`ChunkStore`, `DocumentLoader`, `llm.py`); M1.0 gate re-checks S1a, S1b, S1c, S3 |
| RK2 | `max_concurrency` stops throttling `Send` (low / medium) | Guard test `peak_concurrency_never_exceeds_n`; per-query semaphore fallback |
| RK3 | Local compute: every query makes at least 2 chat calls plus embeddings on the owner's hardware (high / medium) | Token budget, `passthrough`, small role limits; deadlines; N tuned to server parallelism; [M2.1] gate |
| RK4 | Thread-based loader timeouts cannot kill a stuck parser (medium / medium) | Size and page caps; failure reported, run continues |
| RK6 | Prompt injection partly succeeds, and small models resist it less (medium / medium) | Defence in depth (Security and threat model (PROCESS.md)); no tools, so the worst case is manipulated answer text; live injection rows |
| RK8 | Per-page chunking cuts context at page breaks (medium / low) | Accepted; revisit with eval data |
| RK9 | Local model server down, model not pulled, or out of memory (medium / high) | Typed errors (`UPSTREAM_MODEL_ERROR`) with a hint, retries for connection errors only, extractive fallback mid-query, startup `rag config validate` |
| RK10 | The extractive fallback is excerpts, not an answer, and slow local models trigger it more (high / medium) | Labelled (`answer_mode=extractive`, `degraded`), cites sources, costs nothing; deadlines sized for local latency (A9); live smoke test calibrates them |
| RK11 | M1 has no manifest: changes that do not alter chunk text go undetected; concurrent ingests unsupported (medium / low) | Documented; `rag ingest --reset`; triggers for M2.3 in [Milestones](#milestones) |
| RK12 | Small local models give malformed plans or verdicts, and weak citations (high / medium) | Tolerant parser then single-task fallback; `passthrough` dispatcher; citation markers validated in code; M2 grader errors count as sufficient |
| RK13 | A library starts phoning home or an env var redirects a client, silently breaking the no-egress promise (medium / high) | Privacy guard, hermetic clients, telemetry flags, Python-level socket-block fixture plus the network-less run (M1.13); re-check on dependency upgrades; the OS egress rule is a README deployment requirement, outside the repo |
| RK14 | The HTTP wrapper is exposed beyond localhost (low / high) | Loopback default, Host/Origin allow-list, no reset over HTTP, docs endpoints off, mandatory token and a cleartext warning for other binds, no upload, no model parameters, `allowed_roots` only |
| RK15 | The local model server forwards text itself (Ollama cloud models, a forwarding gateway) (low / high) | `-cloud` and `:cloud` tags rejected; `OLLAMA_NO_CLOUD=1` and a default-deny OS egress rule are README requirements; live smoke check; the guard's scope is stated in G9 |

## Appendix A: Milestone 2 and 3

Each design is **built when its trigger fires** (Milestones); until then it is a design on file, not a commitment. Each M2 task adds its config keys (tagged `[M2.x]` in [Example config](TECH_STACK.md#example-config)) and the tests named here, keeps every M1 test green and extends the ledger test to its own rows.

**A.1 M2.1 Model-server gate and gate-aware startup bound.** *Purpose:* cap in-flight model-server calls process-wide (local servers often serialise parallel requests). M1 avoids the need by running one query at a time in `rag serve` (`api.max_concurrent_queries: 1`); M2.1 is what allows a higher value. *Rules:* `Gates.llm = asyncio.Semaphore(P)`, `P = agents.provider_max_concurrent_calls`; **only `guarded_call` acquires it, once per model call**; the permit wait is outside the step timeout; the gate is free during searches and backoff. *Startup bound (PR-2):* with `Q = agents.expected_concurrent_queries`, `N_eff = min(N, M)`, `lg = 1 if local_grading else 0`, `T = agent_timeout_s`: `gate_wait = ((Q*N_eff*(1+lg) - 1) // P) * T` and `round = ceil(M/N) * (attempts * ((1+lg)*(T + gate_wait) + T) + waits)`; the worst case adds `dispatcher_timeout` and any wait on other queries, and the check warns, naming the gate, when it exceeds the soft deadline. Example: P=1, N=M=4, Q=1, A9 defaults give `gate_wait = 90 s` and the warning fires. *Tests:* **saturation** (P=1, N=4, M=4, `agent_timeout_s` shorter than the summed call time: peak calls 1, all 4 agents `ok`, no retries or timeouts, done inside `request_timeout_s`); **bound** (the P=1 example; with P=8 the M1 result is unchanged); the gate is taken once per call, not held during search, released on backoff, error and cancellation.

**A.2 M2.3 Manifest, fingerprints, write lock, `rag docs`.** *Purpose:* detect loader or chunk-option changes, list and erase documents, make a second writer safe. *Rules:* SQLite (WAL) `data_dir/manifest.db` with `documents(doc_id, doc_key, source_uri, source_json, content_hash, config_fingerprint, chunk_ids, ingested_at)` and `meta`; `config_fingerprint = sha256(loader name, loader options used, resolved chunking section)`; **skip** when `doc_id` exists with the same `content_hash` and fingerprint, else re-split, re-embed, replace. Adds `rag docs list|delete|prune|gc`, `--dry-run`, `--reindex` (re-read every document whose `source_json` is still readable: the recovery path, R1-M11), `data_dir/.lock` (`DATA_DIR_LOCKED`) and a per-document lock. *Tests:* fingerprint changes with every chunking field; second writer refused; delete order (chunks then manifest); prune, gc, dry run, reindex; crash after upsert before manifest commit recovers; M1's zero-call re-ingest still holds.

**A.3 M2.2 Grader/rewriter loop.** *Purpose:* recover from a first round that misses. *Rules:* nodes of Nodes (AGENT.md), `loop` config, roles `agent_grader`, `sufficiency_grader`, `rewriter`, `agents.local_grading`; `recursion_limit = 4R+10`; after the soft deadline the grader writes `stop_rewrite=True` and no new round starts; verdicts go through a tolerant parser (JSON or a yes/no keyword) and an unparseable verdict counts as sufficient (`degraded`), because small local models answer inconsistently (RK12). *Tests:* exactly R rewrites with an unsatisfiable grader; duplicate sub-questions stop the loop; no new round after the soft deadline; grader and rewriter errors degrade; verdict parser cases; abstain vs hedge.

**A.4 M2.4-M2.7.** *M2.4 loaders:* `docx` (`python-docx`, zip size and ratio checked first), `html` (`beautifulsoup4`), `csv`/`tsv`, `json`/`jsonl`, `text_fallback` (first 8 KiB UTF-8, no NUL, under 1% control characters), `unstructured` (optional extra); tests: a happy-path and a failure fixture per format. *M2.5 chunking:* `token` and `markdown` strategies, per-extension overrides, `--strategy`, the unit-change rule (Splitting (TECH_STACK.md)), `TIKTOKEN_CACHE_DIR` pre-populated ([Telemetry and offline](TECH_STACK.md#telemetry-and-offline)); tests: token counting, header metadata, unit change without size rejected, override precedence. *M2.6 audit and redaction:* log redaction filter, audit events `ingest_started`, `ingest_finished`, `document_deleted`. *M2.7 eval:* `eval/{runner,metrics}.py`, `rag eval run [--live]` ([Evaluation](PROCESS.md#evaluation-plan)); tests: metrics, threshold gate, offline smoke over the whole pipeline.

**A.5 M3, not scheduled.** *Predictive rewrite skipping:* the grader skips a rewrite when `elapsed + rewriter_timeout + last_round_s + grader_timeout + synthesizer_timeout + rewrite_margin_s > request_timeout_s` (needs `round_started_at` and `last_round_s`; trigger in Milestones). Also: HTTP extras (pagination, CRUD, streaming, upload, jobs, multi-user auth, rate limits), URL loader with an SSRF guard, PII redaction, metrics, eval judge and sweeps, hybrid search and reranking, Qdrant adapter, Dockerfile, multi-turn memory. **Not planned:** OCR (D2), remote providers, tracing and cost accounting (D4).
