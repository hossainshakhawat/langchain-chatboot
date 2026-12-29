# Agentic RAG with LangChain + LangGraph: Design and Implementation Plan

| | |
|---|---|
| Repo | `github.com/hossainshakhawat/langchain-chatboot` (holds only its initial `README.md`; this document is the only file in the PR, no code) |
| Status | v6, revised after three independent architecture reviews and the repo owner's PR review (Appendix B) |
| Date | 2026-12-29 |
| Target | Python 3.11+, LangChain 1.x, LangGraph 1.x; library behaviour checked on Python 3.11.18, 3.12.16 and 3.13.5 (§16.2) |

**Scope.** **Milestone 1 (M1) is a thin vertical slice** (§1.2, §15): ingest text/Markdown, PDF and Hugging Face datasets; chunk with configurable size and overlap; answer with a dispatcher and a configurable number N of concurrent retrieval agents (N = 1 included); degrade gracefully at a soft and a hard deadline; library plus CLI. Heavier designs are **Milestone 2 (M2)**, summarised in Appendix A and built only when a named trigger fires; items tagged **[M2]** belong there.

**How to read.** §1-3 what and why. §4-6 design (graph, concurrency and deadlines, ingestion). §7 config. §8 CLI and Python contract. §9-11 security, observability, evaluation. §12 testing. §13 ADRs. §14 layout. §15 M1 tasks. §16 references and verified behaviours. §17 risks and decisions. Appendix A: M2/M3 designs. Appendix B: review history and finding ids.

---

## 1. Goals and non-goals

### 1.1 Goals

| # | Goal | Measurable outcome |
|---|---|---|
| G1 | Answer questions over a private corpus with cited sources, via a multi-agent agentic RAG flow on LangGraph | Every `citations[]` entry resolves to a stored chunk |
| G2 | A **dispatcher** fans a question out to **N concurrent retrieval agents** per query; N = `agents.max_concurrent_agents`, 1-16, default 4 | Peak concurrent agents <= N for N in {1, 2, 4, 8} |
| G3 | Ingest **Hugging Face datasets, PDF, TXT/MD** in M1 (DOCX, HTML, CSV, JSON in M2), and any other format through a loader plugin | Fixture test per built-in; unknown formats use a plugin or fail with `UNSUPPORTED_FORMAT` |
| G4 | **Configurable chunking** (size and overlap in M1; token and markdown strategies in M2), validated | Invalid combinations fail with `CONFIG_INVALID`; changing settings and re-ingesting leaves no duplicates |
| G5 | [M2] Grader/rewriter loop with a hard cap | Rounds never exceed `loop.max_rewrite_rounds` |
| G6 | Idempotent re-ingestion (M1: chunk IDs plus upsert) | Second ingest of an unchanged corpus: zero store writes, zero embedding calls |
| G7 | One config schema, YAML plus env override | Every config field is read by code (meta-test) |
| G8 | Safe by default | Each M1 mitigation in §9 has a named test |

**Non-goals:** free-form tool-calling agents (ADR-001); a hosted service, auth or multi-tenancy.

### 1.2 Milestones and the cut line

**Milestone 1: thin vertical slice (build first).** A library plus CLI, no services:
- **Ingest:** text/Markdown and **PDF** (one `pypdf` loader, cheap enough for M1), then the **Hugging Face dataset loader** as the second step. A loader registry, config-listed plugins and a LangChain-loader adapter give *any other format* a defined path; unknown extensions fail with `UNSUPPORTED_FORMAT`.
- **Chunking:** `recursive` splitter, configurable `chunk_size` and `chunk_overlap`, validated, overridable per run. **Re-ingest without a database:** deterministic chunk IDs plus Chroma upsert (§6.4).
- **Query:** dispatcher, **N concurrent retrieval agents** (LangGraph `max_concurrency`), aggregate, synthesizer with citations. One agent type, **no rewrite loop**.
- **Safety and degradation:** per-step timeouts, retries, crash isolation, token budget, soft deadline ("synthesize now"), hard deadline ("extractive fallback") (§5.4), path and HF-id validation, prompt-injection fencing. **CLI:** `rag ingest`, `rag query`, `rag config show|validate`.

**Not in M1:** provider gate, grader/rewriter loop, config fingerprints, SQLite manifest and lock, DOCX/HTML/CSV/JSON loaders, `token`/`markdown` chunking and overrides, `rag docs`, `rag eval`, LangSmith, cost pricing.

**Milestone 2: build each item when its trigger fires** (observable events, not dates; designs in Appendix A):

| Feature (task) | Build when |
|---|---|
| Provider gate, gate-aware startup bound (M2.1) | more than one query runs at once in a process, or the provider returns 429s at N agents |
| Grader/rewriter loop (M2.2) | a measured set of answerable questions fails after one round and a second round fixes them |
| SQLite manifest, fingerprints, write lock, `rag docs`, `--reindex` (M2.3) | a second person or job ingests, a document must be listed or erased, option changes must be detected without `--reset`, or the corpus passes about 50k chunks |
| DOCX, HTML, CSV, JSON loaders; `text_fallback`; `unstructured` (M2.4) | the first real corpus contains that format |
| `token` and `markdown` strategies, per-extension overrides (M2.5) | embedding-limit errors, or eval shows heading-aware chunks help |
| Cost pricing and budget, LangSmith, redaction, audit events (M2.6) | the owner sets a cost ceiling, or traces are needed to debug |
| Eval harness (M2.7) | before the first round of chunk-size or prompt tuning |
| Predictive rewrite skipping (M3) | the simple soft-deadline rule skips needed rewrites in over 10% of logged queries |

**Deferred, not scheduled:** HTTP API (contract reserved in §8; needs bearer auth, loopback bind, upload cap, bounded job queue); URL loader with an SSRF guard (resolve DNS once, check every address against private, loopback, link-local and reserved ranges, connect to the validated IP, re-validate redirects, `trust_env=False`, host allow-list, size caps); PII redaction; OCR; multi-turn memory; hybrid search and reranking; Qdrant adapter; Dockerfile and backup script; eval judge and sweeps; metrics export.

---

## 2. Requirements and assumptions

**Functional.** FR1 query returns `answer, citations, status, degraded, usage`. FR2 the dispatcher splits a question into 1..`max_subquestions` sub-questions. FR3 **per query**, at most `min(request max_agents, agents.max_concurrent_agents)` agents run at once. FR4 each agent attempt has a timeout, bounded retries with backoff and jitter, and failure isolation. FR5 [M2] sufficiency grader plus rewriter loop. FR6 the synthesizer answers only from retrieved chunks, cites them, and says when evidence is insufficient. FR7 ingest local files, directories and HF datasets, through a loader registry with config-listed plugins. FR8 chunking configurable globally and per run. FR9 deterministic doc and chunk IDs; edits replace stale chunks; M1 erasure is `--reset`. FR10 CLI and Python API with one error shape `{"error": {"code","message","details"}}`. FR11 per-query token accounting with a budget. **FR12 soft and hard request deadlines that return the evidence collected so far, never nothing when evidence exists (§5.4).**

**Non-functional.** NFR1 p95 query latency about 20 s with defaults on a hosted LLM (reported, not gated). NFR2 up to about 500k chunks on one machine. NFR3 all tests except live offline, with fake LLMs and embeddings. NFR4 an interrupted ingest is re-runnable. NFR5 ruff and mypy clean, coverage >= 85%.

**Assumptions.** A1 small trusted team, CLI or library use on one machine. A2 hosted chat provider with an API key, OpenAI by default. A3 hosted embeddings by default; local sentence-transformers as an optional extra. A4 mostly text-layer documents. A5 one writing process at a time. A6 documents are untrusted and may contain PII. A7 Python 3.11 floor, CI on 3.11 and 3.12. A8 model IDs in examples are placeholders.

---

## 3. Architecture

```mermaid
flowchart LR
  subgraph Clients
    CLI["CLI (typer): rag ingest / query / config (M2: docs, eval)"]
    LIB["Python facade: RagApp"]
  end
  subgraph App["agentic_rag process"]
    CFG["Config: pydantic-settings, YAML + env"]
    subgraph QueryPath["Query path (LangGraph)"]
      G["StateGraph: dispatcher, retrieval agents, aggregate, grader, rewriter, synthesizer"]
      RT["runtime: usage tracker, budgets, deadlines (M2: provider gate)"]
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
  subgraph External
    LLM["Chat model provider"]
    EMB["Embedding provider"]
    HF["Hugging Face Hub"]
    LS["LangSmith (optional)"]
  end
  CLI --> LIB
  LIB --> CFG
  LIB --> G
  LIB --> PIPE
  SRC --> REG --> SPL --> PIPE
  HF --> SRC
  PIPE --> EMB
  PIPE --> VS
  PIPE --> MAN
  G --> RT
  G --> VS
  G --> LLM
  G --> EMB
  G -.-> LS
```

Components (modules in §14): **config**, **errors** and **types**, **llm** (`init_chat_model`, `init_embeddings`), **runtime** (`UsageTracker`, `guarded_call`, `run_with_policy`, deadlines), **ingestion** (loaders, registry, splitting, ids, security, pipeline), **store** (`ChunkStore`, Chroma), **graph** (state, nodes, routing, planning, prompts, `run_query`), **app/cli** (`RagApp` wires everything with injectable fakes), **observability**, [M2] **eval**. **Design stance:** retrieval agents are bounded pipelines (embed, search), not free-form tool-calling agents; their only capability is searching the store, which bounds cost and latency and limits what an injected document can do (ADR-001).

---

## 4. The LangGraph state graph

```mermaid
flowchart TD
  S(["START"]) --> D["dispatcher: plan sub-questions"]
  D -->|"Send x M"| A["retrieval_agent (M tasks, at most N at once)"]
  A --> AGG["aggregate: dedupe, rank, trim"]
  AGG -->|"all agents failed"| F(["END: error"])
  AGG -->|"M1: always. M2: when rounds = 0 or soft deadline passed"| SY
  AGG --> GR["grader (M2): sufficient? (no LLM call below the relevant-chunk floor)"]
  GR -->|"sufficient, or round >= max_rewrite_rounds"| SY["synthesizer: answer with citations"]
  GR -->|"insufficient and round < max_rewrite_rounds"| RW["rewriter (M2): new sub-questions"]
  RW -->|"Send x M"| A
  RW -->|"nothing new to ask"| SY
  SY --> E(["END"])
  SY -.->|"synthesizer failure, or hard deadline anywhere"| X(["extractive fallback: top chunks with sources, no LLM call"])
  classDef m2 stroke-dasharray:5 5
  class GR,RW m2
```

### 4.1 Nodes

| Node | Writes | LLM calls | Notes |
|---|---|---|---|
| `dispatcher` | `plan`, `round=0`, `sub_questions_history` | 1, or 0 with `strategy: passthrough` | Structured output `DispatchPlan`; any error falls back to one task with the original question (`degraded`); `normalize_plan` caps and de-duplicates |
| `retrieval_agent` | `agent_results` (append), `RunContext.progress` | 0 | Embed, search (via `to_thread`). **Never raises** except `BudgetExceeded` and cancellation; returns `ok`, `failed`, `timeout`, or `skipped` when the soft deadline passed before a step started |
| `aggregate` | `context`, `all_agents_failed`, `degraded` | 0 | Rules in §4.2 |
| `grader` [M2.2] | `grade`, `evidence_sufficient`, `stop_rewrite` | 1, or 0 below `min_relevant_chunks` | Sees numbered snippets, never chunk IDs |
| `rewriter` [M2.2] | `plan`, `round+1`, history | 1 | Code drops sub-questions already asked; nothing left → `synthesizer` |
| `synthesizer` | `answer`, `citations`, `status`, `rounds`, `soft_deadline_hit`, `answer_mode` | 1, or 0 with `on_insufficient: abstain` | Numbered-source prompt; code validates `[n]` markers and drops invalid ones; raises `UpstreamModelError` on failure (§5.4) |

### 4.2 Behaviour rules

- **Ranking.** Dedupe by `chunk_id` keeping the best score; pick round-robin across sub-questions (each in score order) up to `max_context_chunks` and `max_context_tokens`, so none starves; final order score descending, then `chunk_id`.
- **Degraded.** `degraded=true` when any agent ended `failed`, `timeout` or `skipped`, or any fallback fired. Zero `ok` agents ends the query with `ALL_AGENTS_FAILED` (`REQUEST_TIMEOUT` when the soft deadline skipped them all).
- **LLM fallbacks after retrieval worked.** [M2.2] grader error: treat as sufficient; rewriter error: go to the synthesizer (both `degraded`). Synthesizer error: the **extractive fallback** when chunks exist, else `UPSTREAM_MODEL_ERROR`.
- **Insufficient evidence.** `status=insufficient_evidence`. `on_insufficient: hedge` (default) runs the synthesizer with a hedging prompt; `abstain` returns `abstain_message` with no LLM call. An empty context always abstains. `require_citations: true` turns an answer with no valid `[n]` marker into `insufficient_evidence`.
- **`max_rewrite_rounds = 0` (the only M1 value):** the graph is built without grader and rewriter; `evidence_sufficient` is `null`.

### 4.3 Loop cap [M2.2]

`round` increments only in `rewriter`; `route_after_grade` compares it to `max_rewrite_rounds` (at most R+1 retrieval rounds). Backstop: `recursion_limit = 4R+10`. Check S1e (§16.2) measured the minimum completing limit as `4R+6` for R = 0, 1, 2, 5, so 4 are spare. `GraphRecursionError` maps to `LOOP_LIMIT_EXCEEDED` and signals a routing bug. M1 (R = 0): limit 10.

### 4.4 State schema

```python
# graph/state.py   (shared types live in types.py, §8)
AgentStatus  = Literal["ok", "failed", "timeout", "skipped"]      # skipped: soft deadline passed before the step started
AnswerStatus = Literal["answered", "insufficient_evidence", "extractive_fallback"]
class AgentTask(TypedDict): task_id: str; round: int; index: int; sub_question: str
class AgentTaskInput(TypedDict): task: AgentTask; request_id: str; filters: dict | None; top_k: int   # the only payload a Send worker sees
# AgentResult(task_id, round, sub_question, status, chunks: list[RetrievedChunk], error: ErrorInfo | None, attempts, latency_ms)
# RetrievedChunk(chunk_id, doc_id, text, score 0..1, relevant: bool | None (None = ungraded, counts as relevant), metadata)
class RagInput(TypedDict):  question: str; request_id: str; filters: dict | None; top_k: int | None      # None = retrieval.top_k
class RagOutput(TypedDict): answer: str | None; citations: list[Citation]; status: AnswerStatus; answer_mode: Literal["llm", "extractive"]
                            evidence_sufficient: bool | None; rounds: int; degraded: bool; soft_deadline_hit: bool; agent_results: list[AgentResult]
class RagState(TypedDict, total=False):     # RagInput and RagOutput fields, plus:
    plan: list[AgentTask]; round: int; context: list[RetrievedChunk]; all_agents_failed: bool
    sub_questions_history: Annotated[list[str], operator.add]; agent_results: Annotated[list[AgentResult], operator.add]
    grade: SufficiencyVerdict | None; stop_rewrite: bool                       # [M2.2]
    round_started_at: float | None; last_round_s: float | None                 # [M3] predictive rewrite skipping
```

Fields without a reducer are overwritten; `operator.add` appends; parallel update order is not guaranteed; a `Send` worker receives only its payload (refs 1-3). Token usage lives in `UsageTracker`, not in state. Every writer of `degraded` writes `True`.

### 4.5 Node contracts

`retrieval_agent` always returns an `AgentResult`. One attempt is embed (provider call) then search; **each step has its own `agent_timeout_s`**, so a node takes at most `attempts * 2 * agent_timeout_s + waits` of work (`waits` in §5.4); queue wait is **not** part of that bound. `grader` and `rewriter` never see chunk IDs; `synthesizer` never emits a citation number it was not given. **Retry note (R1-m19):** `run_with_policy` is kept over LangGraph's `RetryPolicy` because tests need an injectable clock, crashes must become results, and `BudgetExceeded` must pass through; if live check S7 shows `RetryPolicy(retry_on=...)` plus a final `try/except` is enough, M1.2 may be simplified.

---

## 5. Dispatcher fan-out and concurrency

### 5.1 Model

1. `dispatcher` produces M tasks (1..`max_subquestions`). `route_after_plan` returns M `Send("retrieval_agent", AgentTaskInput)` objects that run in one super-step, with `top_k = state.top_k or cfg.retrieval.top_k` and `filters` merged over `retrieval.filter` (validated against `filterable_keys` by `RagApp.query`).
2. **Per-query cap = LangGraph `max_concurrency`** (core requirement, M1): `run_query` passes `config["max_concurrency"] = min(request max_agents or cfg N, cfg N)`. Check S1a: 8 tasks with cap 2 peaked at 2, cap 1 at 1, no cap at 8. No in-node semaphore is needed. The LangGraph docs do not state this throttling, so it is **observed, not documented**: `peak_concurrency_never_exceeds_n` guards it and a per-query semaphore in the node is the fallback (RK2).
3. **Provider gate [M2.1].** M1 has none: a query is bounded by N, M, per-step timeouts and the token budget, and the CLI runs one query per process; `guarded_call` already takes a `gates` parameter, so M2 adds the gate without touching callers (A.1).
4. **Sync libraries.** Chroma and pypdf are synchronous. `ChunkStore.search` takes a **precomputed vector** and runs in `asyncio.to_thread`; the agent embeds the query itself through `guarded_call`, so the store never calls a provider behind our back (§6.6).

### 5.2 Agent execution policy

```python
# runtime.py
async def guarded_call(tracker, gates: Gates | None, role: str, fn, *, timeout_s: float | None, est_tokens: int = 0) -> T:
    tracker.check_budget()                                   # cheap early exit
    async with (gates.llm if gates else nullcontext()):      # M1: gates is None. M2: the permit wait is NOT covered by timeout_s
        tracker.check_budget()                               # re-check after the permit
        async with asyncio.timeout(timeout_s): result = await fn()     # TimeoutError is transient
    tracker.record(role, result, est_tokens); return result
async def run_with_policy(fn, *, max_attempts, initial_backoff_s, max_backoff_s, jitter, is_transient, sleep=asyncio.sleep, rng=None) -> PolicyOutcome[T]
    # retries only: no gate, no timeout of its own; PolicyOutcome.status in {"ok", "failed", "timeout"}
```

The agent's `fn` is `embed (guarded_call, timeout_s=agent_timeout_s)` then `search (asyncio.timeout(agent_timeout_s))`; the query vector is kept in the closure, so a retry after a search timeout does not embed (or pay) again.
- **Timeouts by caller.** The value given to `guarded_call` is the effective bound, so client settings must fit inside it: agent embedding uses `agent_timeout_s` with `models.embeddings.timeout_s <= agent_timeout_s` and `max_retries: 0` (validated; `run_with_policy` owns retries); dispatcher and synthesizer use `models.<role>.timeout_s`; ingestion embedding batches use `models.embeddings.timeout_s`.
- **Retries.** `agent_max_attempts` total attempts of the embed-then-search sequence; delay `min(max_backoff, initial * 2**(attempt-1))`, full jitter if enabled. **Transient errors:** `TimeoutError`, `httpx.TransportError`, `status_code` in {408, 409, 429, 500, 502, 503, 504}, classes named `*RateLimitError`, `*APIConnectionError`, `*APITimeoutError`; 401/403, validation and programming errors fail at once.
- **Crash isolation.** The node catches `Exception` and returns `AgentResult(status="failed", error=AGENT_CRASH)`, because a raising branch discards the whole super-step (S1c). `BudgetExceeded` and `CancelledError` are re-raised.
- **No node-level timeout (R1-B1).** S1b: `TimeoutPolicy(run_timeout=0.5)` with N=1 and four 0.3 s tasks raised `NodeTimeoutError` at 0.50 s because queue wait counts, so a node timeout would turn normal queueing into a failed query.

### 5.3 Backpressure

Tasks beyond N wait inside LangGraph (the wait counts against the request deadlines only); budgets are checked before every call (`BUDGET_EXCEEDED`); the soft deadline stops new work and the hard deadline cancels pending tasks. [M2] Calls beyond the provider gate queue FIFO.

### 5.4 N = 1, deadlines and startup checks

**N = 1.** Same code path: `max_concurrency=1` runs the M tasks one at a time (S1a), so latency is about the sum of the agents. LangGraph does not guarantee task order, so tests assert "serial" only; with deterministic retrieval the merged context is identical for N=1 and N=4. Cheapest mode: `dispatcher.strategy: passthrough` (one task, no dispatcher LLM call).

**Soft deadline (`limits.soft_deadline_s`, default 100): "synthesize now".** `RunContext.deadline.soft_passed()` is read at step boundaries with an injected clock.
1. A `retrieval_agent` that has not started a step when the soft deadline has passed returns `status="skipped"` without calling anything. Running steps finish, so the overrun is at most one `agent_timeout_s`.
2. What was collected goes to the synthesizer, with `timeout = min(models.synthesizer.timeout_s, hard_remaining - 1)`. The result has `degraded=true`, `soft_deadline_hit=true` and normal citations. [M2.2] The grader and rewriter are skipped and no new round starts.
3. If nothing was collected the query ends with `REQUEST_TIMEOUT` (`details.phase = "soft_deadline"`).

**Hard deadline (`limits.request_timeout_s`, default 180): extractive fallback, not an empty error.** `run_query` wraps `graph.ainvoke` in `asyncio.timeout(request_timeout_s)`. Cancelling the graph discards its state, so every finished `AgentResult` is also appended to `RunContext.progress`, a plain list owned by the query (`RunContext` lives in `runtime.py`, below `graph`, so nodes and `run.py` do not import each other). When `run_query` catches `TimeoutError`, `BudgetExceeded` or `UpstreamModelError` (a failing or stuck synthesizer) and `progress` holds chunks, it returns an **extractive fallback** instead of raising:
- `status="extractive_fallback"`, `answer_mode="extractive"`, `degraded=true`, `deadline_hit="hard"` for a timeout.
- `answer` is the top `limits.extractive_max_chunks` merged chunks (default 5) as numbered excerpts with source and page, built by the pure `extractive_answer(chunks, max_chunks)`; `citations` are those chunks. **No LLM call, no network.** `usage` is the tracker snapshot, so calls already paid for stay visible.
- With no chunks the original error is raised; `limits.extractive_fallback: false` does the same. Programming errors (`INTERNAL`) are never masked.

**Startup checks** (`validate_runtime(cfg)`, run by `rag config validate` and `RagApp.build`):
- Error: `request_timeout_s < agent_timeout_s`.
- Error: `soft_deadline_s + agent_timeout_s + models.synthesizer.timeout_s > request_timeout_s`, so a soft-deadline synthesis always fits before the hard deadline. Defaults: 100 + 10 + 60 = 170 <= 180.
- Warning: `N > max_subquestions`.
- Warning: the **pre-synthesis worst case** exceeds `soft_deadline_s`. With `waits = sum(min(retry_max_backoff_s, retry_initial_backoff_s * 2**k) for k in range(agent_max_attempts - 1))`, M1 computes `dispatcher_timeout + ceil(M/N) * (agent_max_attempts * 2 * agent_timeout_s + waits)` (the dispatcher term is 0 with `passthrough`). Defaults: `30 + 1 * (2*2*10 + 0.5) = 70.5 s <= 100 s`.
- **What the check does not bound (PR-2):** waiting caused by other queries, and provider-side rate limiting and latency spikes. It bounds this query's own steps, not the query, and the warning text says so; those cases are what the soft and hard deadlines are for. The gate-aware version is in A.1.

Predictive rewrite skipping is deferred to M3 (A.5); M2.2 ships the simple rule "no new round after the soft deadline".

---

## 6. Ingestion pipeline

**M1 flow:** validate the source (roots, size, magic bytes) → loader yields `RawDocument` → `doc_id` → split → chunk IDs → **skip the document if every chunk ID is already stored** → embed the missing chunks in batches → upsert → delete stale chunks of that `doc_id`. A crash after the upsert leaves extra chunks that the next run of the same document removes; nothing is deleted before the new chunks are stored and IDs are deterministic, so re-ingesting converges.

### 6.1 Loader interface and registry

Interfaces (`ingestion/loaders/base.py`): `Source(kind: "path" | "huggingface", uri, path, loader, trusted_root, options)`; `LoaderLimits(max_file_bytes, max_text_chars_per_document, max_pages, timeout_s)`; `RawPart(text, locator)` with locator `{"page": n}` or `{"row": n}`; `RawDocument(doc_key, title, parts, metadata)`; and `DocumentLoader` (a `Protocol` with `name`, `extensions`, `sniff(head: bytes) -> bool` on the first 8 KiB, and `load(source, limits) -> Iterator[RawDocument]`).


Loaders are sync generators run with `asyncio.to_thread` under `loader_timeout_s` (a stuck parser thread cannot be killed, RK4).

**Path trust (R2-MJ2).** *A path the operator names on the command line is trusted; `ingest.allowed_roots` governs every other path source.* The CLI turns each `PATH` into a `Source` with `trusted_root` = its resolved directory (parent for a file); everything the walker finds must still resolve under it after symlink resolution, so traversal and symlink escape are rejected. `Source`s without `trusted_root` (Python API, a future HTTP API) must resolve under `allowed_roots`; `rag ingest` with no `PATH` and no `--hf` ingests `allowed_roots`. **The overlap rule is symmetric and applies on every route (R3-M4):** a source root that contains `data_dir`, or sits inside it, fails with `PATH_NOT_ALLOWED` (`CONFIG_INVALID` for `allowed_roots`). The defaults cannot overlap (`data_dir: ./.rag_data`, `allowed_roots: ["./data/inbox"]`), so `rag ingest ./data/inbox` and the no-path route behave the same.

**Registry.** Order: explicit `source.loader`; extension; magic-byte sniff (extension and sniff **disagreeing**, such as a PNG named `.pdf`, fails with `UNSUPPORTED_FORMAT`, `reason=extension_content_mismatch`); then `unknown_format_policy`: `fail` (default, lists the supported extensions). **Any other format:** `ingest.plugins: ["pkg.mod:Class"]` imports extra `DocumentLoader` classes at startup, and `LangChainLoaderAdapter(name, extensions, factory)` wraps any LangChain `BaseLoader` (M1.6). [M2.4] adds `text_fallback` and `unstructured` policies.

| Loader | Ext | Library | Behaviour and typed failures |
|---|---|---|---|
| `text` (also Markdown) | `.txt`, `.md`, `.markdown` | stdlib | `utf-8-sig` then UTF-16 with BOM; Markdown stays raw. `ENCODING_ERROR`, `EMPTY_DOCUMENT`, binary → `UNSUPPORTED_FORMAT` |
| `pdf` | `.pdf` | `pypdf` | One part per page (1-based), empty pages skipped. `PDF_CORRUPT` (empty, bad header, truncated), `PDF_ENCRYPTED` (unless `password_env` is set), `PDF_NO_TEXT` (image-only), `TOO_MANY_PAGES` |
| `huggingface` | (kind) | `datasets` | §6.1.1 |

[M2.4] adds `docx`, `html`, `csv`/`tsv`, `json`/`jsonl` loaders (A.4). Loaders map pypdf's `EmptyFileError`, `PdfStreamError` and `FileNotDecryptedError` (S5) to the codes above.

#### 6.1.1 Hugging Face datasets

- **Dataset id is validated:** `^[A-Za-z0-9][\w.-]*/[\w.-]+$`, not an existing local path, and builder names (`json csv text parquet arrow imagefolder audiofolder webdataset sql pandas xml`) are rejected, because `load_dataset` accepts local directories and its `json`/`text` builders read arbitrary local files, bypassing `allowed_roots` (S3). `data_files` and `data_dir` are not exposed; `split` must match `^[A-Za-z0-9_]+$`.
- **No slice syntax:** `split="train[:5]"` raises `ValueError: Bad split` with `streaming=True` (S3). `max_rows` uses `IterableDataset.take()`, `skip_rows` uses `.skip()` (ref 10). CLI: `--hf-limit N`.
- Call: `load_dataset(path, name=config_name, split=split, revision=revision, streaming=True)`. We never pass `trust_remote_code`; the library does **not** reject it (S3), so `test_hf_never_passes_trust_remote_code` is the guard. `HF_TOKEN` comes from the environment.
- One `RawDocument` per row: `text_fields` joined by blank lines; `metadata_fields` copied as scalars; `doc_key = hf://{dataset}@{revision}/{config}/{split}#id={row[id_field]}` (without `id_field` the row index is used, stable only with a pinned revision, which `hf_revision_unpinned` warns about). The contract test runs a real `Dataset.from_dict(...).to_iterable_dataset()` through an injectable `load_dataset_fn`.

### 6.2 Splitting (configurable chunking)

M1 has one strategy, `recursive` (`RecursiveCharacterTextSplitter`, sizes in characters). [M2.5] adds `token`, `markdown` and per-extension overrides (A.4). **Validation** (`CONFIG_INVALID` with `details.field`). The library accepts `chunk_overlap == chunk_size` (S4), so our rules are stricter: `chunk_size` 64..8000 characters; `0 <= chunk_overlap < chunk_size` and `chunk_overlap <= chunk_size // 2`. **Precedence:** per-run value (`--chunk-size`, `--chunk-overlap`) > base config ([M2.5] per-run > per-extension override > base; an override that changes the unit, characters to tokens, must set both size and overlap). Everything is re-validated after merging by `effective_chunking(cfg, run)`; the per-run type is `ChunkingOverrides(strategy, chunk_size, chunk_overlap)`, all optional.

Each `RawPart` is split on its own and its locator copied to its chunks, so chunks never span pages (clean citations; sentences are cut at page breaks, RK8). More than `max_chunks_per_document` fails the document with `TOO_MANY_CHUNKS`. `add_start_index=True` adds `start_index` and keeps caller metadata (S4).

### 6.3 Stable IDs and metadata

`doc_id = sha256(doc_key)[:16]`; `chunk_id = f"{doc_id}-{index:05d}-{sha256(text)[:12]}"`. Same content and chunking give the same IDs, so re-ingest is a no-op; any chunk setting change changes text or index, so the old IDs are deleted as stale. An edit near the start of a long document re-embeds all of it (accepted). Chunk metadata (scalars only): `doc_id, chunk_id, chunk_index, source_uri, source_kind, title, page, row, start_index, loader, ingested_at`; [M2] adds `Header 1..3`, `content_hash`, `config_fingerprint`, `embedding_fingerprint`. `source_uri` is the resolved file URI (or `hf://...`), never the caller's raw string.

### 6.4 Idempotency: store-only in M1, manifest in M2

**M1 (no database).** After splitting, `store.existing_ids(chunk_ids)` tells which chunks are stored. All present → the document is skipped (zero embedding calls, zero writes, G6). Otherwise only the missing chunks are embedded and upserted, then `store.ids_for_doc(doc_id) - new_ids` is deleted; this handles edits and chunk-size changes because both change the IDs.
- **Embedding guard:** collection metadata records `embedding_model` and dimension; opening it with another model fails with `EMBEDDING_MISMATCH` unless `rag ingest --reset` (drop and recreate). The real distance space is read back and compared, because Chroma silently ignores a different space on reopen (S2).
- **Accepted limits (RK11):** a change that does not alter chunk text (loader options) is not detected until the text changes or `--reset`; no listing, prune or gc; one writer at a time, documented, not enforced. **[M2.3]** replaces the store lookup with a SQLite manifest, fingerprints and a write lock (A.2).

### 6.5 Pipeline interface

`IngestionPipeline(cfg, registry, store, embeddings, usage).ingest(sources, *, run_chunking=None, reset=False, on_progress=None) -> IngestReport`; the report counts documents seen, ingested and skipped-unchanged, chunks upserted and deleted, and per-document failures.


With `continue_on_error`, failures are collected per document (`source_uri`, `doc_key`, `error`). `max_files_per_run`, `max_total_bytes_per_run` and `max_embedding_chars_per_run` abort before embedding spend. Embedding runs in batches of `embed_batch_size`, `embed_concurrency` in flight, each through `guarded_call` inside `run_with_policy`; sync store calls run in `asyncio.to_thread`. **Batches span documents:** chunks from successive documents are pooled until a batch is full (100k single-row HF documents cost about `chunks / embed_batch_size` calls, not 100k); a document is upserted only after all its chunks are embedded.

### 6.6 Store, embeddings, operations

**Default:** Chroma persistent client in `data_dir/chroma`, cosine, one collection.

```python
class ChunkStore(Protocol):       # stores and searches PRECOMPUTED vectors; never calls an embedding provider
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None   # idempotent by chunk_id
    def delete(self, chunk_ids: Sequence[str]) -> None;   def existing_ids(self, chunk_ids) -> set[str];   def ids_for_doc(self, doc_id: str) -> set[str]
    async def search(self, vector: Sequence[float], *, k: int, filter: Mapping[str, Scalar] | None = None) -> list[ScoredChunk]
    def count(self) -> int;  def space(self) -> str;  def reset(self) -> None                # reset: drop and recreate the collection
```

The adapter uses the `chromadb` client directly (`get_or_create_collection(name, configuration={"hnsw": {"space": "cosine"}}, metadata={"embedding_model": ...})`). Observed with chromadb 1.5.9 (S2, S2b, S2c):
- `upsert` on an existing id **overwrites document and metadata without error**; `query` returns cosine `distances`, converted with `score = clamp(1 - distance, 0, 1)`; an empty collection returns `[[]]`; `space()` reads `collection.configuration["hnsw"]["space"]`.
- **Filters (R3-M1):** `where={}` and a two-key `where` both raise `ValueError`. The adapter translates: `{}` or `None` → no `where`; one key → `{k: v}`; several → `{"$and": [...]}`. The default `retrieval.filter: {}` depends on this.
- **Batch limit (R3-M2):** `client.get_max_batch_size()` is 5461 and a 5462-id upsert raises `InternalError`, so `upsert` and `delete` slice by it (a document may have up to 10000 chunks). A crash between slices leaves orphans that the next run of that document removes.
- **Collection name:** 3-512 characters from `[a-zA-Z0-9._-]`, starting and ending alphanumeric (validated, §7.3). Vectors are always passed, so Chroma's default embedding function is never invoked.

**There is no LangChain `VectorStore` or retriever in this design.** The real reason is that `langchain-chroma` embeds on its own, an ungated provider call (ADR-003). LangChain still supplies models, embeddings, splitters, `Document` and loaders; LangGraph runs the graph. **Qdrant** (`langchain-qdrant`; general knowledge, not re-checked) is the deferred alternative for multi-writer, a shared service or hybrid search, at the cost of a server to run; Chroma wins now for zero ops on one machine (about 500k chunks, one writer).

**Embeddings:** `init_embeddings("openai:text-embedding-3-small")`; the optional `local-embeddings` extra (`langchain-huggingface`, a heavy `torch` install) needs no key. **Operations (M1):** one writer at a time; **querying while another process ingests is unsupported** (embedded Chroma is not multi-process safe). Backup: stop writers, copy `data_dir`.

---

## 7. Configuration

### 7.1 Mechanics

- Pydantic models in `config/schema.py`, root `AppConfig(BaseSettings)`, `extra="forbid"` everywhere. Precedence, low to high: defaults, YAML (`--config` or `RAG_CONFIG`, default `./config/config.yaml` if present), environment, CLI flags. Check S6: YAML 3 with env `RAG_AGENTS__N=8` gave 8 (`env_prefix="RAG_"`, `env_nested_delimiter="__"`). Examples: `RAG_AGENTS__MAX_CONCURRENT_AGENTS=8`, `RAG_CHUNKING__CHUNK_SIZE=800`; lists and maps are JSON strings.
- **Secrets are env-only** (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `HF_TOKEN`, `LANGSMITH_API_KEY`) and held as `SecretStr`. A YAML key is rejected when its lower-cased whole name matches `^(.+_)?(api_?key|secret|password|passwd|token|access_key|private_key)$` and does not end in `_env`; a string value is rejected when it matches `^(sk-|hf_|ghp_|xox[bp]-)[A-Za-z0-9_-]{16,}$`. Accepted: `max_tokens`, `max_context_tokens`, `tiktoken_encoding`, `password_env`. Errors name the key path, never the value (R1-B2).
- `rag config show` prints the effective config without secrets; `rag config validate` only loads and cross-validates (exit 0 or 2).

### 7.2 Example config (every knob)

```yaml
version: 1
app: {data_dir: ./.rag_data, log_level: INFO, log_format: json, log_document_text: false}   # data_dir must not overlap allowed_roots or a named ingest path; json | console
models:                            # "provider:model"; keys from env; model IDs are examples
  dispatcher:         {model: "openai:gpt-5.4-mini", temperature: 0.0, max_tokens: 400,  timeout_s: 30, max_retries: 2}
  synthesizer:        {model: "openai:gpt-5.4-mini", temperature: 0.1, max_tokens: 1200, timeout_s: 60, max_retries: 2}
  embeddings:         {model: "openai:text-embedding-3-small", dimensions: null, timeout_s: 10, max_retries: 0}   # timeout <= agent_timeout_s, no client retries
  agent_grader:       {model: "openai:gpt-5.4-mini", temperature: 0.0, max_tokens: 300,  timeout_s: 10, max_retries: 0}   # [M2.2] only with local_grading
  sufficiency_grader: {model: "openai:gpt-5.4-mini", temperature: 0.0, max_tokens: 300,  timeout_s: 30, max_retries: 2}   # [M2.2]
  rewriter:           {model: "openai:gpt-5.4-mini", temperature: 0.2, max_tokens: 400,  timeout_s: 30, max_retries: 2}   # [M2.2]
  pricing: {}                      # [M2.6] "openai:gpt-5.4-mini": {input_per_mtok: 0.15, output_per_mtok: 0.60}
dispatcher: {strategy: llm, max_subquestions: 4}       # llm | passthrough (one task, no LLM call); 1..16
agents:
  max_concurrent_agents: 4         # N PER QUERY, 1..16 (LangGraph max_concurrency)
  agent_timeout_s: 10              # per STEP (embed call, search; [M2.2] grade call)
  agent_max_attempts: 2            # including the first
  retry_initial_backoff_s: 0.5
  retry_max_backoff_s: 8.0
  retry_jitter: true
  local_grading: false             # [M2.2]
  provider_max_concurrent_calls: 8 # [M2.1] process-wide cap P
  expected_concurrent_queries: 1   # [M2.1] Q in the gate-aware bound
retrieval: {top_k: 5, filter: {}, filterable_keys: ["source_kind", "loader", "doc_id"], max_context_chunks: 12, max_context_tokens: 6000}   # tokens approximate (chars/4)
loop: {max_rewrite_rounds: 2, min_relevant_chunks: 2, grader_snippet_chars: 600}   # M1 accepts only max_rewrite_rounds: 0; the rest is [M2.2]
synthesizer:
  require_citations: true
  on_insufficient: hedge           # hedge (LLM, partial answer) | abstain (fixed message, no LLM call)
  abstain_message: "I could not find enough information in the indexed documents to answer this."
vector_store: {provider: chroma, collection: default}     # chroma only; cosine fixed
chunking:
  strategy: recursive              # recursive (M1) | token | markdown [M2.5]
  chunk_size: 1000                 # characters (recursive), tokens (token)
  chunk_overlap: 200
  separators: null
  add_start_index: true
  min_chunk_chars: 50
  # [M2.5] tiktoken_encoding: cl100k_base; markdown_headers: ["#", "##", "###"]; markdown_second_stage: recursive
  # [M2.5] overrides: {".md": {strategy: markdown, chunk_size: 800, chunk_overlap: 100}}   (a unit change must restate size and overlap)
ingest:
  allowed_roots: ["./data/inbox"]  # for path sources NOT named on the command line and for `rag ingest` with no PATH
  follow_symlinks: false
  recursive: true
  include_globs: ["**/*"]
  exclude_globs: ["**/.*", "**/~$*"]
  max_file_bytes: 52428800         # 50 MiB
  max_files_per_run: 5000
  max_total_bytes_per_run: 2147483648
  max_text_chars_per_document: 5000000
  max_chunks_per_document: 10000
  max_embedding_chars_per_run: 200000000
  continue_on_error: true
  unknown_format_policy: fail      # fail (M1) | text_fallback | unstructured [M2.4]
  plugins: []                      # e.g. ["my_pkg.loaders:EpubLoader"]
  loader_timeout_s: 120
  embed_batch_size: 64
  embed_concurrency: 2
  loaders:
    text: {encodings: ["utf-8-sig", "utf-16"]}
    pdf: {max_pages: 2000, password_env: null}          # NAME of an env var holding the password
    huggingface: {split: train, config_name: null, revision: null, text_fields: ["text"], id_field: null, metadata_fields: [], max_rows: 100000, skip_rows: 0}   # split is a NAME; pin revision in production
    # [M2.4] docx: {max_uncompressed_bytes: 104857600, max_compression_ratio: 100, include_tables: true}; html: {drop_tags: [script, style, nav, footer, form]}
    # [M2.4] csv: {mode: row, text_columns: [], id_column: null, delimiter: ",", encoding: utf-8, max_field_bytes: 1000000}; json: {text_fields: [], id_field: null}
limits:
  max_question_chars: 2000
  request_timeout_s: 180           # HARD deadline: extractive fallback if any evidence was collected, else REQUEST_TIMEOUT
  soft_deadline_s: 100             # SOFT deadline: stop starting work, synthesize from what is collected (degraded)
  extractive_fallback: true        # false: raise the original error instead of returning excerpts
  extractive_max_chunks: 5
  max_tokens_per_request: 60000    # includes estimated embedding tokens (chars/4)
  max_cost_usd_per_request: null   # [M2.6] requires models.pricing
observability: {langsmith: {enabled: false, project: agentic-rag, hide_inputs: true}}   # [M2.6] key from env
evaluation: {dataset: eval/datasets/fixture.jsonl, ks: [1, 3, 5], thresholds: {hit_rate_at_5: 0.80, citation_validity: 1.00}}   # [M2.7]
```

### 7.3 Cross-field validation (`CONFIG_INVALID`, `details.field` = dotted path)

`1 <= max_concurrent_agents <= 16`; `1 <= max_subquestions <= 16`; `max_rewrite_rounds == 0` in M1 (`0..5` with [M2.2]); `agent_max_attempts >= 1`; `retry_initial_backoff_s <= retry_max_backoff_s`; `request_timeout_s >= agent_timeout_s`; `soft_deadline_s + agent_timeout_s + models.synthesizer.timeout_s <= request_timeout_s`; `extractive_max_chunks >= 1`; `data_dir` and every `allowed_roots` entry must not overlap in either direction; `vector_store.collection` matches `^[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]$`; `models.embeddings` (and [M2.2] `agent_grader`) have `timeout_s <= agent_timeout_s` and `max_retries == 0`; chunking rules of §6.2; `retrieval.filter` keys within `filterable_keys`; each `ingest.plugins` path implements `DocumentLoader`; model strings match `^[a-z0-9_-]+:.+$`; no secret-looking keys or values. The M1 schema contains exactly the keys not tagged `[M2*]`; a tagged key in an M1 config fails as an unknown key. **Meta-test (G7):** `every_config_field_is_referenced` fails if a config leaf name appears nowhere in `src/` outside `config/`.

---

## 8. CLI and Python API contract

Command `rag` (`agentic_rag.cli:app`, typer). Global: `--config PATH`, `--json`. Exit codes: `0` ok, `1` eval gate failed, `2` usage or config error, `3` ingest finished with failures, `4` runtime error (provider, storage, lock, budget, timeout). With `--json`, errors go to stderr as the single error shape.

| Command | Purpose |
|---|---|
| `rag ingest PATH... [--hf ORG/NAME --hf-split S --hf-config C --hf-revision R --hf-text-field F... --hf-limit N] [--loader NAME] [--chunk-size N --chunk-overlap N] [--reset]` | Ingest; chunk flags are per-run values (§6.2); `--reset` drops and recreates the collection first |
| `rag query QUESTION [--max-agents N] [--top-k K] [--filter KEY=VALUE]... [--trace]` | Run the graph once; answer then numbered sources; filter keys are whitelisted |
| `rag config show` / `validate` | §7 |
| [M2] `rag ingest --strategy/--dry-run/--reindex`, `rag docs list/delete/prune/gc`, `rag eval run` | Appendix A |

Examples: `rag ingest ./data/inbox --chunk-size 500 --chunk-overlap 50`; `rag ingest --hf rajpurkar/squad --hf-split train --hf-text-field context --hf-limit 200 --hf-revision <sha>`.

**Python facade** (`app.py`, the single layer the CLI wraps): `RagApp.build(cfg, *, embeddings=None, chat_models=None, store=None)` (the injection point for tests), `await app.ingest(sources, **kw) -> IngestReport`, `await app.query(question, *, max_agents=None, top_k=None, filters=None) -> QueryResult`. `query` validates question length (`max_question_chars`), `top_k` and `filters` (keys must be in `retrieval.filterable_keys`, else `INVALID_REQUEST`) before running the graph.

**Shared types** (`types.py`, imports only `errors`): `Scalar`, `ErrorInfo`, `Citation(n, chunk_id, doc_id, source, page, snippet)`, `AgentStatus`, `AnswerStatus`, `RetrievedChunk`, `AgentResult`, `Chunk`, `ScoredChunk`, `ChunkingOverrides`, `Usage(input_tokens, output_tokens, estimated_cost_usd, llm_calls)` (`llm_calls` counts chat and embedding calls), `QueryRequest`, and `QueryResult(request_id, status, answer, evidence_sufficient, rounds, degraded, citations, usage, trace, answer_mode: llm|extractive, deadline_hit: none|soft|hard)`.

`rag query --json` prints a `QueryResult`; `status` is `answered`, `insufficient_evidence` or `extractive_fallback` (exit code 0 for all three; `degraded` and `deadline_hit` say why); `--trace` fills `trace` per agent. A typical answer carries `citations: [{"n": 1, "chunk_id": "...", "doc_id": "...", "source": "file:///data/inbox/policy.pdf", "page": 4, "snippet": "..."}]` and `usage: {input_tokens, output_tokens, estimated_cost_usd: null, llm_calls}`.


**Error shape (the only one):** `{"error": {"code": "CONFIG_INVALID", "message": "chunk_overlap must be smaller than chunk_size", "details": {"field": "chunking.chunk_overlap"}}}`. `message` is safe to show; `details` is an object and never holds secrets, stack traces or document text. `rag ingest --json` prints an `IngestReport` whose failures use the same `error` object.

| Group | Codes |
|---|---|
| Request, config | `INVALID_REQUEST`, `CONFIG_INVALID`, `NOT_FOUND` |
| Ingest, per document | `UNSUPPORTED_FORMAT`, `FILE_TOO_LARGE`, `PATH_NOT_ALLOWED`, `EMPTY_DOCUMENT`, `ENCODING_ERROR`, `PDF_CORRUPT`, `PDF_ENCRYPTED`, `PDF_NO_TEXT`, `TOO_MANY_PAGES`, `TOO_MANY_CHUNKS`, `LOADER_TIMEOUT`, `HF_*` (`DATASET_INVALID`, `DATASET_NOT_FOUND`, `AUTH_REQUIRED`, `FIELD_MISSING`, `NETWORK_ERROR`); [M2.4] `DOCX_CORRUPT`, `ARCHIVE_TOO_LARGE`, `CSV_MALFORMED`, `FIELD_TOO_LARGE`, `JSON_MALFORMED`, `JSON_UNSUPPORTED_SHAPE` |
| Ingest, run level | `EMBEDDING_MISMATCH`, `RUN_LIMIT_EXCEEDED`; [M2.3] `DATA_DIR_LOCKED` |
| Query | `ALL_AGENTS_FAILED`, `UPSTREAM_MODEL_ERROR`, `BUDGET_EXCEEDED`, `REQUEST_TIMEOUT`, `INTERNAL`; [M2.2] `LOOP_LIMIT_EXCEEDED` |

**HTTP (deferred, reserved):** `/v1` with bearer auth, the same error shape and additive changes only: `POST /v1/query`, `POST /v1/ingest` (202 + `job_id`), `GET /v1/documents`, `DELETE /v1/documents/{doc_id}`, `/healthz`.

---

## 9. Security and threat model (STRIDE)

Boundaries: **B1** operator input; **B2** untrusted document content (files, HF rows); **B3** prompts sent to providers; **B4** local disk; **B5** outbound network. Principle: **document text is data, never instructions**, and LLM stages that read documents have no tools. [M2] marks a mitigation that ships with that milestone. Tests are named without the `test_` prefix.

| # | B | Threat (STRIDE) | Mitigation | Tests |
|---|---|---|---|---|
| X1 | B2 | **Prompt injection via ingested documents** (T, E) | Chunks sit in escaped `<source n=..>` fences and prompts say "data only" (as in the LangChain agentic-RAG tutorial, ref 5); structured output for the dispatcher; no tools; citation numbers validated in code; output is plain text we never execute. Mitigated, not eliminated (RK6) | `every_system_prompt_declares_sources_as_data`, `closing_tag_in_chunk_text_is_escaped`, `e2e_injection_chunk_cannot_alter_citation_set` |
| X2 | B1, B2 | Path traversal, symlink escape (T, I) | `resolve(strict=True)` then `is_relative_to(trusted_root)` (§6.1); symlinks not followed and re-checked; overlap with `data_dir` rejected either way; no upload feature | `path_traversal_rejected`, `named_path_is_trusted_but_symlink_escape_rejected` |
| X3 | B2 | Huge file or PDF, parser DoS (D); extension spoofing (S) | Size check before reading, `max_pages`, `max_chunks_per_document`, loader timeout, magic bytes must agree with the extension. [M2] zip size and ratio check | `file_too_large_rejected_before_read`, `pdf_too_many_pages`, `extension_content_mismatch_fails` |
| X4 | B1, B5 | **HF dataset id reaches the local filesystem** (I, E); unpinned revision (T) | Id regex, local-path and builder rejection, no `data_files`/`data_dir`, no remote code (§6.1.1); warning when unpinned | `hf_rejects_local_path`, `hf_rejects_builder_names`, `hf_never_passes_trust_remote_code` |
| X5 | B1 | Denial of wallet (D) | Bounded fan-out, per-node `max_tokens`, `max_tokens_per_request`, `max_question_chars`, ingest run limits, soft and hard deadlines. [M2] cost budget, rewrite-loop cap | `budget_exceeded_raises_before_next_call`, `run_limits_abort_before_embedding` |
| X6 | B1, B3 | Secrets in config, logs, traces (I) | Env-only secrets, `SecretStr`, key and value detectors (§7.1); logs carry hashes and lengths, never chunk or question text. [M2] redaction filter; LangSmith off by default with `hide_inputs` | `secret_key_in_yaml_rejected`, `logs_never_contain_chunk_text_at_info` |
| X7 | B3 | PII sent to third-party providers (I) | **Documented risk; redaction deferred** (decision D4, §17.1). README warns about provider data flow; local-embeddings extra. M1 erasure is `--reset`; [M2] `docs delete` | none in M1 |
| X8 | B4 | Concurrent writers corrupt the index (T, D) | `data_dir` created mode 0700; single writer is a documented requirement; the embedding-model guard blocks mixed indexes. [M2] `data_dir/.lock` | `data_dir_permissions_0700`, `embedding_mismatch_blocks_run` |
| X9 | B1 | Filter keys reach the store (T); repudiation (R) | Whitelist (`filterable_keys`). [M2] audit events with `request_id` | `filter_key_not_whitelisted_rejected` |

Information exposure (I): the CLI prints local paths and snippets, fine under A1; a future HTTP API would expose both to every token holder and needs its own review. Supply chain: version ranges plus lockfile, `pip-audit` and a secret scan in CI. **G8 is enforced by `every_section9_test_exists` (M1.11)**, which checks that every test named in the §9 and §12 tables is defined under `tests/`, skipping rows tagged [M2].

---

## 10. Observability and cost

- **Logs** (M1.2). `structlog`, JSON or console. Fields: `ts, level, event, request_id, node?, task_id?, attempt?, latency_ms?, status?, error_code?`. Events: `query_started`, `dispatcher_plan|fallback`, `agent_attempt|finished`, `query_finished`, `document_ingested|skipped|failed`, `ingest_finished`, `budget_exceeded`. Logs carry `question_len`, `question_sha8` and `chunk_ids`; raw text only with `log_document_text: true`.
- **Tracing [M2.6].** Optional LangSmith: when `enabled`, the app sets `LANGSMITH_TRACING=true`, `LANGSMITH_PROJECT`, and `LANGSMITH_HIDE_INPUTS=true` when `hide_inputs` (ref 11); `LANGSMITH_API_KEY` stays in the environment. Runs carry `tags=["agentic-rag"]` and `metadata={"request_id": ...}`.
- **Usage and budgets.** `UsageTracker` records `usage_metadata` per role through a callback; a callback exception is **swallowed** unless the handler sets `raise_error=True` (S6), so budgets never depend on callbacks. `guarded_call` (§5.2) is the only way code calls a model or embedder: check budget, run under its timeout, record usage. `BudgetExceeded` ends the query as `BUDGET_EXCEEDED` (or the extractive fallback when chunks exist). Embedding calls report no usage, so tokens are estimated as chars/4 and counted against `max_tokens_per_request`; overshoot is at most one call per in-flight agent. [M2.6] cost = tokens × `models.pricing`; without pricing cost is `null`.

## 11. Evaluation [M2.7]

`tests/fixtures/corpus/` (about 10 short synthetic documents) and `eval/datasets/fixture.jsonl` (about 30 rows `{id, question, gold_doc_keys, answerable}`, 6 unanswerable, 3 injection rows with a canary). **Offline** `rag eval run` (fakes) checks plumbing and metric code (`hit_rate@k`, `mrr`, `citation_validity`). **Live** `--live` gates `hit_rate@5 >= 0.80` and `citation_validity == 1.00` and reports `abstain_rate`, `injection_resistance`, cost and p95 latency. Deferred: faithfulness judge, baselines, chunk-size sweep. Every wrong-answer bug adds a fixture row.

---

## 12. Testing strategy

Tiers: unit, contract (`ChunkStore` suite per backend), integration and CLI (fakes, real Chroma in `tmp_path`), live (`@pytest.mark.live`, needs keys), static (ruff, mypy, coverage >= 85%). Everything except live is offline; CI runs on Python 3.11 and 3.12.

**Doubles** (`tests/fakes.py`): `ScriptedChatModel(BaseChatModel)` whose `with_structured_output(schema)` pops queued Pydantic objects or raises queued exceptions (the stock `GenericFakeChatModel` raises `NotImplementedError` there, S4); `DeterministicFakeEmbedding` from `langchain_core.embeddings.fake`; `InstrumentedStore` (peak concurrent `search`), `FlakyStore`, and `FakeClock` (`advance(s)`, used as `Deadline`'s clock so deadline tests never sleep).

**Failure inputs** (offline; names omit `test_`; the task that owns each is in parentheses; [M2] variants are in Appendix A):

| # | Failure input | Expected | Tests |
|---|---|---|---|
| F1 | 0-byte `.txt` / `.pdf`; truncated or garbage PDF | `EMPTY_DOCUMENT` / `PDF_CORRUPT`; run continues | `pdf_empty_file`, `pdf_corrupt_truncated`, `text_loader_empty_file` (M1.4) |
| F2 | Scanned (image-only) PDF; encrypted PDF | `PDF_NO_TEXT` with page count and hint; `PDF_ENCRYPTED` | `pdf_scanned_no_text`, `pdf_encrypted` (M1.4) |
| F3 | Binary `.txt`; non-UTF-8 text | `UNSUPPORTED_FORMAT`; `ENCODING_ERROR` | `text_loader_rejects_binary_with_txt_extension`, `text_loader_bad_encoding` (M1.4) |
| F4 | Unknown extension | `UNSUPPORTED_FORMAT` listing supported extensions | `unknown_policy_fail` (M1.4) |
| F5 | Any-format plugin | Adapter wraps a fake `BaseLoader`; config plugin loads | `langchain_adapter_e2e_ingest`, `config_plugin_loaded` (M1.6) |
| F6 | HF missing field, dataset not found, auth required | typed codes | `hf_missing_field`, `hf_dataset_not_found`, `hf_auth_required` (M1.5) |
| F7 | Bad config: overlap >= size, size 0, N=0 or 17, unknown key, secret key, `agent_timeout_s` > `request_timeout_s`, no room for the synthesizer before the hard deadline, bad collection name | `CONFIG_INVALID`, exit 2, field named | `chunk_overlap_must_be_less_than_size`, `max_concurrent_agents_bounds`, `soft_deadline_must_leave_room_for_synthesizer`, `collection_name_rule` (M1.1) |
| F8 | Path outside `allowed_roots` typed on the CLI; source overlapping `data_dir` either way | Named path ingests; symlink escape and any overlap rejected; defaults do not overlap | `named_path_containing_or_inside_data_dir_rejected`, `default_data_dir_and_allowed_roots_do_not_overlap`, `cli_named_path_outside_allowed_roots_ingests` (M1.3, M1.8) |
| F9 | Provider 429; provider 401 | Retry then success, or agent `failed` when exhausted; no retry on 401 | `no_retry_on_auth_error`, `e2e_provider_rate_limit_retry_then_success` (M1.2, M1.10) |
| F10 | Agent crash; agent timeout; all agents fail | Siblings kept (`AGENT_CRASH`, `timeout`, `degraded`); `ALL_AGENTS_FAILED`, no invented answer | `agent_crash_is_isolated_from_siblings`, `all_agents_failed_raises_error` (M1.10) |
| F11 | Budget hit inside an agent | `BUDGET_EXCEEDED`, not `ALL_AGENTS_FAILED` | `budget_exceeded_in_agent_surfaces_as_budget_error` (M1.10) |
| F12 | Dispatcher error; synthesizer error | Dispatcher falls back to one task; synthesizer error with chunks gives the extractive fallback, with none `UPSTREAM_MODEL_ERROR` | `dispatcher_llm_error_falls_back_to_single_task`, `synthesizer_error_with_chunks_returns_extractive_fallback` (M1.10) |
| F13 | Request deadline with N=1 and slow agents | Pending agents cancelled; no timeout caused by queueing | `request_deadline_cancels_pending_agents`, `n1_slow_agents_do_not_trip_timeouts` (M1.10) |
| F14 | **Soft deadline** passes while agents are queued or running | Unstarted agents end `skipped`; synthesizer runs on what exists; `degraded`, `soft_deadline_hit`, citations resolve; nothing collected → `REQUEST_TIMEOUT` | `soft_deadline_skips_unstarted_agents_and_synthesizes_degraded`, `soft_deadline_with_no_evidence_raises_request_timeout` (M1.10) |
| F15 | **Hard deadline** with a stuck synthesizer, a synthesizer exception, or `BudgetExceeded` in the synthesizer | `extractive_fallback`, top chunks with sources, **no provider call**, `usage` lists calls made; with no chunks or `extractive_fallback: false`, the original error code | `extractive_answer_is_pure_and_cites_every_excerpt` (M1.9); `hard_deadline_returns_extractive_fallback_with_usage`, `extractive_fallback_makes_no_provider_call` (M1.10) |
| F16 | Startup check | Soft-deadline room is an error; a pre-synthesis worst case above the soft deadline is a warning that says what it cannot bound | `startup_warns_when_pre_synthesis_worst_case_exceeds_soft_deadline`, `startup_message_states_unbounded_waits` (M1.1) |
| F17 | Embedding model or space changed | `EMBEDDING_MISMATCH`, nothing written | `distance_space_mismatch_detected` (M1.7, M1.8) |
| F18 | Crash after upsert before stale-chunk delete; re-ingest of an unchanged corpus | Next run converges, no duplicates; second run makes zero embedding calls and writes | `crash_between_upsert_and_stale_delete_converges`, `ingest_then_reingest_is_noop` (M1.8) |
| F19 | Empty store; one long line; emoji | Abstains; split within size, no broken characters | `e2e_empty_store_abstains`, `no_separator_single_long_line_still_splits` (M1.3, M1.10) |

---

## 13. Architecture decision records

Four records (condensed; M1.11 expands them into `docs/adr/NNNN-title.md` with Status, Context, Decision, Alternatives, Consequences). Other decisions live in this document.

**ADR-001: `StateGraph` with `Send` fan-out, bounded agents, `max_concurrency` as the per-query cap.** The dispatcher route returns `Send` objects; workers append to a reduced `agent_results`; agents have no tools; per-step `asyncio.timeout`, in-node retries, no node-level timeout, no checkpointer. *Alternatives:* one node with `asyncio.gather` (hides agents from traces); a prebuilt tool-calling supervisor (LLM-controlled flow, unbounded cost, larger injection surface). *Consequences:* a raising branch discards its super-step, so workers return failure results; the `max_concurrency` throttling is observed (S1a), not documented, so a test guards it.

**ADR-002: Own loader interface and deterministic IDs; SQLite manifest in M2.** The LangChain docs flag the classic community PDF, text and JSON loaders as unmaintained (ref 7), and we need uniform limits, typed errors and idempotent re-ingest. Built-ins use `pypdf`, stdlib and `datasets`; the adapter and config plugins cover the rest; content-derived chunk IDs give skip, replace and stale removal without a database. *Alternatives:* `UnstructuredLoader` or Docling for everything (heavy system dependencies); LangChain's `index()` with `RecordManager` (API not checked). *Consequences:* a few small loaders we own and test.

**ADR-003: Chroma behind our own `ChunkStore`, used through the `chromadb` client with precomputed vectors.** **There is no LangChain `VectorStore` or retriever in this design.** The real reason is the **ungated embed call**: `langchain-chroma` embeds documents and queries itself, putting a provider call inside the store, outside `guarded_call` (no gate, budget, per-step timeout or usage accounting); its raw-distance by-vector score (S2b) is a smaller extra point. *Alternatives:* `langchain-chroma` with an `Embeddings` wrapper routed through `guarded_call` (workable, but hides gate, budget and timeout in a callback chain); a Qdrant server (deferred). *Consequences:* the adapter owns filter translation, upsert slicing, the collection-name rule and the space check, each covered by a contract test (M1.7).

**ADR-004: Thin vertical slice first; degrade gracefully instead of discarding paid work (PR-3, PR-4).** M1 ships ingest, the dispatcher with `max_concurrency`, one agent type and the synthesizer, without gate, rewrite loop, fingerprints or manifest; each heavy feature has a build trigger (§1.2). A soft deadline synthesizes from the evidence collected; the hard deadline and a failing synthesizer return an extractive fallback built from `RunContext.progress`, a plain list that survives graph cancellation. *Alternatives:* a LangGraph checkpointer (persistence for one list); per-node timeouts (count queue wait, S1b). *Consequences:* two more result fields (`answer_mode`, `deadline_hit`); extractive text is excerpts, not an answer (RK10); M1 trades change detection for a database-free ingest (RK11).
---

## 14. Repository layout (proposed)

```
langchain-chatboot/   README.md (exists), pyproject.toml, uv.lock, .env.example, .github/workflows/ci.yml, config/config.example.yaml, docs/PLAN.md, docs/adr/0001..0004-*.md
  src/agentic_rag/    errors.py types.py llm.py runtime.py app.py cli.py   config/{schema,loading}.py   store/{base,chroma}.py   observability/{logging.py, tracing.py [M2.6]}
                      ingestion/{ids,splitting,registry,security,pipeline}.py, manifest.py [M2.3]   ingestion/loaders/{base,text,pdf,hf_dataset,langchain_adapter}.py, {docx,html,csv_,json_,unstructured_fallback}.py [M2.4]
                      graph/{state,schemas,prompts,planning,routing,build,run}.py   graph/nodes/{dispatcher,retrieval_agent,aggregate,synthesizer}.py, {grader,rewriter}.py [M2.2]   eval/{runner,metrics}.py [M2.7]
  tests/              fakes.py conftest.py fixtures/ unit/ contract/ integration/ cli/ live/   (eval/datasets/fixture.jsonl [M2.7])
```

Layering (`layers_do_not_import_upward`): a package may import only packages **earlier** in `errors, types, config, observability, runtime, llm, store, ingestion, graph, app, eval, cli`. `ingestion` and `store` receive embeddings by injection (they may import `runtime`, not `llm`); only `cli` imports `eval` and `app`.

---

## 15. Phased task breakdown

"Done" = the listed tests pass and ruff and mypy are clean for touched modules. A task also owns the §9/§12 test rows that name it (test names omit `test_`); the middle column names the remaining tests by area. Dependencies are pinned to the verified set (§16.2) with next-major upper bounds. **M1 is a complete, shippable slice; no M1 task depends on an M2 task.**

**Milestone 1 acceptance (all must hold before M2 starts):**
1. `rag ingest tests/fixtures/corpus --chunk-size 500 --chunk-overlap 50` ingests the Markdown, text and PDF fixtures with the default config; a second run makes zero embedding calls and zero store writes (G6).
2. `rag ingest --hf ORG/NAME --hf-limit 200` works through the real `datasets` iterable API in the contract test (fake `load_dataset_fn` over `Dataset.from_dict(...).to_iterable_dataset()`); one real small public dataset is checked in the live tier.
3. `rag query` returns an answer with citations that resolve to stored chunks for N = 1 and N = 4, and peak concurrent agents never exceeds N for N in {1, 2, 4, 8}.
4. The soft- and hard-deadline tests (F14, F15) pass with the criteria below.
5. All non-live tests pass offline on Python 3.11 and 3.12 in CI; the ledger test is green for the M1 rows.

| Task | Interfaces and tests beyond the §9/§12 rows (files are in §14) | Acceptance |
|---|---|---|
| **M1.0** Skeleton, CI, errors, types | `pyproject.toml` (extras `openai`, `anthropic`, `local-embeddings`; `chromadb>=1.5,<2`, no `langchain-chroma`), CI on 3.11 and 3.12 (ruff, mypy, pytest `-m "not live"`, coverage >= 85%, `pip-audit`); `RagError(code, message, details)` with one subclass per §8 code; tests: imports, layering, error payload shape | CI green. **Gate:** before M1.7 and M1.10 start, re-check S1a, S1b, S1c, S3 (§16.2) on the locked versions; a failing item needs an ADR amendment |
| **M1.1** Configuration | `load_config(path, cli_overrides, env)`, `effective_chunking(cfg, run)`, `validate_runtime(cfg) -> list[str]` (errors raise, warnings returned); rows F7, F16, X6; tests: example validates, env/CLI/YAML precedence, secret rejection and redaction, every field referenced | Every M1 rule of §6.2 and §7.3 has a failing-input test. **Startup-check criteria:** defaults give no warning (70.5 s <= 100 s); `agent_max_attempts=4, agent_timeout_s=20` warns with text containing "other queries"; `soft_deadline_s=150` raises `CONFIG_INVALID` naming `limits.soft_deadline_s` |
| **M1.2** Model factory, runtime, logging | `UsageTracker`, `Deadline`, `RunContext`, `guarded_call`, `run_with_policy`, `is_transient` (`gates=None`); rows X5, F9; tests: per-role specs, missing-extra hint, usage sums under concurrency, budget re-checked after the permit, embedding tokens estimated, fake-clock deadlines, retry/backoff/cancellation, JSON logs with `request_id` | No network; injected `sleep`; `estimated_cost_usd` is `null` in M1 |
| **M1.3** IDs, path security, splitting | `ensure_data_dir` 0700, `resolve_under_roots`, `check_no_overlap`, `split_document`; rows X2, X8, F8, F19; tests: stable IDs, size and overlap respected, page locators copied | No chunk exceeds `chunk_size`; chunks never span pages |
| **M1.4** Text/Markdown and PDF loaders, registry | fixture generator (good, image-only, encrypted, truncated, empty PDFs; a PNG named `.pdf`); rows F1-F4, X3 | Pages 1-based; only typed `RagError`s escape a loader |
| **M1.5** Hugging Face loader | `HuggingFaceDatasetLoader(load_dataset_fn=None)`; rows X4, F6; tests: split must be a name, `take`/`skip`, real iterable-dataset contract, stable `doc_key`s | A 200-row dataset ingests twice, second run a no-op (after M1.8) |
| **M1.6** Any other format | `LangChainLoaderAdapter`, plugin loading; row F5 | A fake `BaseLoader` for `.xyz` ingests end to end and is searchable |
| **M1.7** Chroma store | `ChunkStore`, `ChromaChunkStore`, a contract suite parametrised over backends; row F17; tests: idempotent upsert, overwrite, delete, scores in 0..1, **empty, one-key and two-key filters**, space read from configuration, search does not block the loop, store never calls an embedding function, **upsert larger than the batch limit** (limit patched to 50 with 120 chunks, plus one slow real run of 5,500) | `score = clamp(1 - distance, 0, 1)`; filters and slicing as in §6.6 |
| **M1.8** Pipeline, `rag ingest`, minimal `RagApp` | `IngestionPipeline`, `RagApp.build/ingest`, CLI `ingest` and `config`; rows F8, F18, X3, X5, X8; tests: edits replace stale chunks, chunk-size change leaves no duplicates, batches span documents (200 one-chunk documents, batch 64, 4 embedding calls), file size checked before any loader opens the file, `--reset`, exit codes 2 and 3, `rag ingest ./data/inbox` equals the no-path route | Milestone criterion 1; report counts equal store counts |
| **M1.9** Graph pure parts | `normalize_plan`, `merge_context`, `extractive_answer(chunks, *, max_chunks, snippet_chars=300) -> (text, citations)`, `render_sources` with escaped fences; rows X1, F15; tests: plan dedupe, trim, cap, empty fallback; merge order, dedupe, caps | No I/O. **Extractive criterion:** 8 input chunks and `max_chunks=5` give exactly 5 numbered excerpts `[1]..[5]` in `merge_context` order, each with source and page; `citations[i]` is the chunk of excerpt `i+1`; same input, same output; nothing imports a provider package |
| **M1.10** Graph nodes, assembly, deadlines | `GraphDeps`, `build_graph` with `context_schema=RunContext` and **no node `timeout=`**, `run_query`, `extractive_result`; rows X1, X6, F9-F13, F19; tests: plan and passthrough, agent never raises, search-timeout retry does not re-embed, per-query `top_k`, abstain without evidence; **concurrency:** `peak_concurrency_never_exceeds_n[1,2,4,8]` (counter at node entry and exit, no semaphore in the node), N=1 serial, N=1 and N=4 same context with deterministic fakes, request `max_agents` capped by config | Milestone criteria 3 and 4; with M=6 and a 50 ms store the observed peak is `min(N, 6)` |
| **M1.11** `rag query`, README, ADR files, ledger gate | `RagApp.query`, CLI `query`, README quick start, `docs/adr/0001-0004`; row X9; tests: JSON shape, `--max-agents` and `--top-k` reach the graph, error exit 4, extractive fallback exits 0, **`every_section9_test_exists`** (G8: expands `{}` groups in the §9 and §12 tables and fails if a test is not defined under `tests/`) | `rag query --json` validates against `QueryResult`; the README quick start works from a clean clone with the default config and the corpus path typed on the command line |

**M1.10 deadline tests** (rows F14, F15). Soft-deadline tests use `FakeClock` and never sleep; hard-deadline tests use `request_timeout_s=0.3` with a helper that builds the config without `validate_runtime`, because 0.3 s breaks the §5.4 room rule on purpose.
- `soft_deadline_skips_unstarted_agents_and_synthesizes_degraded`: N=1, M=4, `soft_deadline_s=100`, the fake store's `search` advances the clock 40 s (embedding 0), "passed" means elapsed >= soft. **Pass:** agents 1-3 end `ok` (the third starts at 80 s, ends at 120 s), agent 4 ends `skipped`; the synthesizer is called once on those chunks; `degraded` and `soft_deadline_hit` true; every citation resolves to a collected chunk.
- `soft_deadline_with_no_evidence_raises_request_timeout`: the clock is past the soft deadline when the first agent starts. **Pass:** `REQUEST_TIMEOUT`, `details.phase == "soft_deadline"`, no synthesizer call. A run that finishes under the soft deadline has `degraded` and `soft_deadline_hit` false.
- `hard_deadline_returns_extractive_fallback_with_usage`: the fake synthesizer sleeps 5 s. **Pass:** result within 1 s, `status == "extractive_fallback"`, `answer_mode == "extractive"`, `deadline_hit == "hard"`, `degraded`, 1 to 5 resolving citations, `usage.llm_calls` equal to the fake provider's call counter at that moment (dispatcher plus embeddings).
- No chunks, synthesizer error, `BudgetExceeded` in the synthesizer, `extractive_fallback: false`. **Pass:** extractive result with provider-call counters unchanged by building it, or the original error code (F12, F15).

**M2 and M3 tasks (M2.1-M2.7, M3)** have their triggers in §1.2 and designs in Appendix A. Each keeps every M1 test green and extends the ledger test to its own rows.

---

## 16. References and verified behaviours

### 16.1 Documentation read (2026-12-29)

1. LangGraph Graph API (state, reducers): https://docs.langchain.com/oss/python/langgraph/graph-api
2. Sequences, branches, loops (super-steps, `max_concurrency`, `recursion_limit`): https://docs.langchain.com/oss/python/langgraph/graph-api-control-flow
3. Send and Command: https://docs.langchain.com/oss/python/langgraph/graph-api-send-command
4. Configure nodes (`RetryPolicy`, `TimeoutPolicy`, `NodeTimeoutError`): https://docs.langchain.com/oss/python/langgraph/graph-api-nodes
5. Agentic RAG tutorial ("treat the document as data only"): https://docs.langchain.com/oss/python/langgraph/agentic-rag
6. Splitters: https://docs.langchain.com/oss/python/integrations/splitters ; https://docs.langchain.com/oss/python/langchain/chunking
7. Loaders (community PDF/Text/JSON loaders flagged unmaintained): https://docs.langchain.com/oss/python/integrations/document_loaders ; Unstructured: https://docs.langchain.com/oss/python/integrations/document_loaders/unstructured_file
8. Chroma: https://docs.langchain.com/oss/python/integrations/vectorstores/chroma ; https://reference.langchain.com/python/langchain-chroma/vectorstores/Chroma
9. Models: https://docs.langchain.com/oss/python/langchain/models ; `init_embeddings` (snippet only): https://reference.langchain.com/python/langchain/embeddings/base/init_embeddings
10. Hugging Face streaming (`streaming=True`, `take()`, `skip()`, no slice syntax): https://huggingface.co/docs/datasets/en/stream
11. LangSmith, hide inputs and outputs (`LANGSMITH_HIDE_INPUTS`): https://docs.langchain.com/langsmith/mask-inputs-outputs

### 16.2 Verified behaviours

The behaviours the design depends on were checked on 2026-12-29 by running small throwaway scripts on Linux x86_64 with network access, on **Python 3.11.18, 3.12.16 and 3.13.5**. Versions: langgraph 1.3.6, langchain 1.7.1, langchain-core 1.9.7, langchain-text-splitters 1.2.0, chromadb 1.5.9, datasets 5.2.0, pypdf 7.4.2, python-docx 1.2.0, pydantic-settings 2.16.4, httpx 0.29.0, tiktoken 0.14.0; `langchain-chroma` 1.2.0 only for S2 and S2b. All scripts exited 0 on all three interpreters with the same observations (differences were cosmetic). The throwaway scripts are not part of this PR and can be shared on request. "same" in the last column means identical on 3.11, 3.12 and 3.13.

| Id | Claim | How checked | Result |
|---|---|---|---|
| S1a | `max_concurrency` throttles `Send` fan-out | 8 `Send` tasks, peak counted at node entry and exit, no semaphore | cap 2 → peak 2, cap 1 → 1, none → 8; same. **Observed, not documented** (RK2) |
| S1b | A node `TimeoutPolicy` counts queue wait | `run_timeout=0.5`, N=1, four 0.3 s tasks | `NodeTimeoutError` at 0.50 s; same |
| S1c, S1d | A raising `Send` branch fails the whole `ainvoke`; `input_schema`, `output_schema`, `context_schema`, `Runtime`, `ainvoke(context=)`, `draw_mermaid` work as used | small graphs | same |
| S1e | Minimum completing `recursion_limit` is `4R+6` | stub graph, M=3 `Send`s, R = 0, 1, 2, 5 | 6, 10, 14, 26; same (a reviewer got the same on 3.14) |
| S2, S2b, S2c | Chroma: same-id upsert overwrites; reopening with another space is ignored; direct `chromadb` with precomputed vectors gives cosine distances and supports `where`, `delete`, empty query `[[]]`; `langchain-chroma`'s by-vector relevance returned raw distance; `where={}` and a two-key `where` raise `ValueError`; `get_max_batch_size()` is 5461 and a 5462-id upsert raises `InternalError` (slices succeed); 1-character collection name rejected; space readable from `collection.configuration` | temp-directory scripts | same |
| S3 | HF streaming: `split="train[:5]"` → `ValueError: Bad split`; `.take()`, `.skip()` work; local directories and `json`/`text` builders accepted by `load_dataset`; `trust_remote_code=False` not rejected | local `Dataset` fixtures; missing-id lookup | same (missing-id lookup online and offline: 3.13 only) |
| S4, S5, S6 | Recursive splitter keeps metadata, adds `start_index`, stays within size, accepts `chunk_overlap == chunk_size`; `GenericFakeChatModel.with_structured_output` raises `NotImplementedError`; pypdf errors (`EmptyFileError`, `PdfStreamError`, `FileNotDecryptedError`), junk DOCX → `BadZipFile`; YAML-then-env precedence; callback exceptions swallowed unless `raise_error=True`; `AIMessage.usage_metadata` exists | scripts, generated fixtures | same |
| S7 | Real provider calls: `with_structured_output`, real `usage_metadata`, 429 exception shape | **not run** (needs API keys) | verify at implementation |

### 16.3 Ledger

- **Verified by running:** the table above, plus import locations (`Send`, `TimeoutPolicy` in `langgraph.types`; `NodeTimeoutError`, `GraphRecursionError` in `langgraph.errors`; `Runtime` in `langgraph.runtime`).
- **Imports verified, real calls unverified:** `init_chat_model`, `init_embeddings`.
- **Verify at implementation:** the `LANGSMITH_PROJECT` env name (`LANGSMITH_TRACING`, `LANGSMITH_API_KEY` appear in ref 5; `LANGSMITH_HIDE_INPUTS` in ref 11) [M2.6]; and the S7 items.

---

## 17. Risks, decisions and open questions

| # | Risk (likelihood / impact) | Mitigation |
|---|---|---|
| RK1 | LangChain/LangGraph APIs change again (high / medium) | Version ranges and lockfile; our own interfaces (`ChunkStore`, `DocumentLoader`, `llm.py`); M1.0 gate re-checks S1a, S1b, S1c, S3 |
| RK2 | `max_concurrency` stops throttling `Send` (low / medium) | Guard test `peak_concurrency_never_exceeds_n`; per-query semaphore fallback |
| RK3 | Cost: at least 2 chat calls per query plus embeddings; the M2 loop adds 2 per round (high / medium) | Token budget, `passthrough`, small models for non-synthesis roles; [M2.6] cost budget |
| RK4 | Thread-based loader timeouts cannot kill a stuck parser (medium / medium) | Size and page caps; failure reported, run continues |
| RK6 | Prompt injection partly succeeds (medium / medium) | Defence in depth (§9); no tools, so the worst case is manipulated answer text; live injection rows |
| RK8 | Per-page chunking cuts context at page breaks (medium / low) | Accepted; revisit with eval data |
| RK9 | Provider outage or model deprecation (medium / high) | Retries, clear errors, model IDs only in config; extractive fallback mid-query |
| RK10 | The extractive fallback is excerpts, not an answer (medium / low) | Labelled (`answer_mode=extractive`, `degraded`), cites sources, costs nothing; the soft deadline keeps it rare |
| RK11 | M1 has no manifest: changes that do not alter chunk text go undetected; concurrent ingests unsupported (medium / low) | Documented; `rag ingest --reset`; triggers for M2.3 in §1.2 |

### 17.1 Decisions (to be recorded from the repo owner's answers)

Answers go in the "Recorded answer" column in a follow-up commit; "Proposed default" is what the plan assumes and what M1 builds.

| # | Decision | Gates | Proposed default | Recorded answer |
|---|---|---|---|---|
| D1 | Default chat and embedding provider (hosted OpenAI, another hosted provider, or a local stack) | M1.2 default models, API-key docs, `local-embeddings` extra | OpenAI chat and embeddings (A2, A3); `init_chat_model` keeps it a config change | |
| D2 | Scanned PDFs: is OCR required? | An M2.4 follow-up (OCR loader); not M1 | No: scanned PDFs fail with `PDF_NO_TEXT` and a hint | |
| D3 | HTTP API: wanted soon, with per-user auth? | M3; not M1 | No: library and CLI only; contract reserved in §8 | |
| D4 | May document text be sent to third-party LLM and embedding providers? | Whether local models become mandatory in M1.2 and when PII redaction (X7) moves up | Yes, with the risk documented in the README | |

### 17.2 Other open questions (none blocks M1)

Expected corpus size and largest file (sets the `ingest.*` limits and the M2.3 trigger); multi-turn chat (the plan is single-turn); which Hugging Face datasets first and whether any are private (`HF_TOKEN`); whether URL fetching is needed (deferred); acceptable cost per query and per ingest run (sets real `limits.*`).

---

## Appendix A. Milestone 2 and 3 designs

Each design is **built when its trigger fires** (§1.2); until then it is a design on file, not a commitment. Each M2 task adds its config keys (tagged `[M2.x]` in §7.2) and the tests named here, keeps every M1 test green and extends the ledger test to its own rows.

**A.1 M2.1 Provider gate and gate-aware startup bound.** *Purpose:* cap in-flight provider calls process-wide. *Rules:* `Gates.llm = asyncio.Semaphore(P)`, `P = agents.provider_max_concurrent_calls`; **only `guarded_call` acquires it, once per provider call** (never `run_with_policy`, nodes or the search), so it counts calls, not agents; the permit wait is outside the step timeout; the gate is free during searches and backoff. *Startup bound (PR-2):* with `Q = agents.expected_concurrent_queries`, `N_eff = min(N, M)`, `lg = 1 if local_grading else 0`, `T = agent_timeout_s`: `gate_wait = ((Q*N_eff*(1+lg) - 1) // P) * T` and `round = ceil(M/N) * (attempts * ((1+lg)*(T + gate_wait) + T) + waits)`; the worst case adds `dispatcher_timeout` and any wait on other queries. Defaults (P=8, N=M=4, Q=1): gate term 0, `round=40.5 s`. With P=1: `gate_wait=30 s`, `round=100.5 s`, worst case 130.5 s, and a warning that names the gate. The bound covers this query plus the declared Q; beyond that the soft and hard deadlines take over. *Tests:* **saturation** (P=1, N=4, M=4, `agent_timeout_s` shorter than the summed call time: peak provider calls 1, all 4 agents `ok`, zero retries and timeouts, done inside `request_timeout_s`); **bound** (the P=1 numbers above; with P=8 the M1 result is unchanged); the gate is taken once per call, not held during search, released on backoff, error and cancellation, and never double-acquired by one task.

**A.2 M2.3 Manifest, fingerprints, write lock, `rag docs`.** *Purpose:* detect loader or chunk-option changes, list and erase documents, make a second writer safe. *Rules:* SQLite (WAL) `data_dir/manifest.db` with `documents(doc_id, doc_key, source_uri, source_json, content_hash, config_fingerprint, chunk_ids, ingested_at)` and `meta`; `config_fingerprint = sha256(loader name, loader options used, resolved chunking section)`; **skip** when `doc_id` exists with the same `content_hash` and fingerprint, else re-split, re-embed, replace. Adds `rag docs list|delete|prune|gc`, `--dry-run`, `--reindex` (re-read every document whose `source_json` is still readable: the recovery path, R1-M11), `data_dir/.lock` (`DATA_DIR_LOCKED`) and a per-document lock. *Tests:* fingerprint changes with every chunking field; second writer refused; delete order (chunks then manifest); prune, gc, dry run, reindex; crash after upsert before manifest commit recovers; M1's zero-call re-ingest still holds.

**A.3 M2.2 Grader/rewriter loop.** *Purpose:* recover from a first round that misses. *Rules:* nodes of §4.1, `loop` config, models `agent_grader`, `sufficiency_grader`, `rewriter`, `agents.local_grading`; `recursion_limit = 4R+10`; after the soft deadline the grader writes `stop_rewrite=True` and no new round starts. *Tests:* exactly R rewrites with an unsatisfiable grader; duplicate sub-questions stop the loop; no new round after the soft deadline; grader and rewriter errors degrade instead of failing; abstain vs hedge.

**A.4 M2.4-M2.7.** *M2.4 loaders:* `docx` (`python-docx`, zip size and ratio checked first), `html` (`beautifulsoup4`), `csv`/`tsv`, `json`/`jsonl`, `text_fallback` (first 8 KiB UTF-8, no NUL, under 1% control characters), `unstructured` (optional extra); tests: a happy-path and a failure fixture per format. *M2.5 chunking:* `token` and `markdown` strategies, per-extension overrides, `--strategy`, the unit-change rule (§6.2); tests: token counting, header metadata, unit change without size rejected, override precedence. *M2.6 cost and tracing:* `models.pricing`, `limits.max_cost_usd_per_request` (fail closed without prices), LangSmith wiring (§10), redaction filter, audit events; tests: cost `null` without pricing, tracing variables set and the API key never written. *M2.7 eval:* `eval/{runner,metrics}.py`, `rag eval run [--live]` (§11); tests: metrics, threshold gate, offline smoke over the whole pipeline.

**A.5 M3, not scheduled.** *Predictive rewrite skipping:* the grader skips a rewrite when `elapsed + rewriter_timeout + last_round_s + grader_timeout + synthesizer_timeout + rewrite_margin_s > request_timeout_s` (needs `round_started_at` and `last_round_s`; trigger in §1.2). Also: HTTP API, URL loader with SSRF guard, PII redaction, metrics, eval judge and sweeps, OCR, hybrid search and reranking, Qdrant adapter, Dockerfile and backup script, multi-turn memory.

---

## Appendix B. Review history and finding ids

The plan went through three independent architecture-review rounds, each ending "Approve with changes" (round 1: blockers R1-B1, R1-B2, 11 majors, 22 minors; round 2: 3 majors; round 3: 5 majors), and then the repo owner's PR review, whose last request ("just the plan, no implementation") produced this single file (PR-10). The review documents are not part of this PR; every finding id cited here is resolved in the table. Prefixes: `R1-`, `R2-`, `R3-` are rounds (ids restart each round), `PR-` is the owner's review, `RK` are risks (§17).

| Id | Finding (short) | What the plan does |
|---|---|---|
| R1-B1 | Node-level timeout contradicted crash isolation | No node `TimeoutPolicy` (S1b), §5.2 |
| R1-B2 | Secret-key regex rejected the shipped example | Whole-name rule plus value patterns, §7.1 |
| R1-M1 | "N agents" is per query, not per process | Per-query `max_concurrency` §5.1; gate in A.1 |
| R1-M2 | Gate wait sat inside the attempt timeout | Timeout starts after the permit, §5.2, A.1 |
| R1-M3 | CLI ingest and a service would write the same files | Single writer documented; lock in A.2 |
| R1-M4 | Fingerprints incomplete | `config_fingerprint`, A.2 |
| R1-M5 | Chunk override precedence undefined | Precedence and unit-change rule, §6.2 |
| R1-M6 | Grading path underspecified | `local_grading` off by default; floor; §4.1, A.3 |
| R1-M7 | Budgets weaker than claimed | Budgets in `guarded_call`, §10 |
| R1-M8 | HF loader took an arbitrary dataset string | Id validation, `.take()`, §6.1.1 |
| R1-M9 | Over-engineering | Milestones and cut line, §1.2 |
| R1-M10 | No early verification of library behaviour | §16.2 and the M1.0 gate |
| R1-M11 | Disaster-recovery claim unbacked | `source_json` and `--reindex`, A.2 |
| R1-m1 to m22 | Minor findings (naming, typing, test gaps, wording) | Folded into the sections they touched; **R1-m19** (retry duplication): `run_with_policy` kept, §4.5 |
| R2-MJ1 | Provider-gate ownership contradictory | `guarded_call` is the single owner, §5.2, A.1 |
| R2-MJ2 | Default `allowed_roots` contradicted the quick start | A path typed on the CLI is trusted, §6.1 |
| R2-MJ3 | Observability had no owning task | M1.2 (logging), A.4 (tracing, audit), M1.11 (ledger) |
| R3-M1 | Chroma rejects `where={}` and multi-key filters | Filter translation, §6.6, M1.7 |
| R3-M2 | Chroma batch limit of 5461 | Sliced upserts and deletes, §6.6, M1.7 |
| R3-M3 | Worst-case check did not cover the critical path | Restated after the PR review (soft deadline, stated limits, gate term in A.1), §5.4 |
| R3-M4 | `data_dir` overlap rule contradicted the defaults | Symmetric rule; defaults `./.rag_data`, `./data/inbox`; §6.1 |
| R3-M5 | Task order and layering | §14 layering; M1 tasks depend only on earlier M1 tasks |
| PR-1 | Dangling references to drafts, finding ids, spikes | One self-contained file; ids resolve here; checks in §16.2 |
| PR-2 | §5.4 check gave false assurance (gate wait excluded) | Check restated as this query's own steps vs the soft deadline, with its limits stated; gate term and warning in A.1 |
| PR-3 | Hard timeout discarded paid work | Soft deadline plus extractive fallback, §5.4, M1.10 |
| PR-4 | Too large for a first milestone | Thin M1 and M2 triggers, §1.2, §15 |
| PR-5 | Open questions block scope | Decisions table with proposed defaults, §17.1 |
| PR-6 | Header said the repo was empty | Corrected |
| PR-7 | `max_concurrency` throttling observed, not documented | Kept as RK2, guard test, S1a |
| PR-8 | Confirm Python 3.11 and 3.12 | Checked on 3.11, 3.12, 3.13 (§16.2); CI on 3.11 and 3.12 |
| PR-9 | Wide tables hard to read | §5, §9, §12 tables split or turned into lists |
| PR-10 | "Just the plan, no implementation" | One file; code limited to short signatures and config |
