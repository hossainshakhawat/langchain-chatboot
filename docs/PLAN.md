# Agentic RAG with LangChain + LangGraph: Design and Implementation Plan

| | |
|---|---|
| Repo | `github.com/hossainshakhawat/langchain-chatboot` (holds only its initial `README.md`; this PR adds the files below) |
| Status | v5: three independent design reviews and the repo owner's PR review are incorporated |
| Date | 2026-12-29 |
| Target | Python 3.11+, LangChain 1.x, LangGraph 1.x. Spikes ran on Python 3.11.18, 3.12.16 and 3.13.5 |
| Files in this PR | `docs/PLAN.md` (this file), `docs/MILESTONE2.md`, `docs/README.md`, `docs/SPIKE_RESULTS.md`, `docs/reviews/REVIEW{1,2,3}.md`, `spikes/` (scripts, `README.md`, `run_all.sh`) |

**Scope.** **Milestone 1 is a thin vertical slice** (§1.2, §15): ingest text/Markdown, PDF and Hugging Face datasets; chunk with configurable size and overlap; answer with a dispatcher and a configurable number N of concurrent retrieval agents (N = 1 included); degrade gracefully at a soft and a hard deadline; library plus CLI. The heavier designs (provider gate, rewrite loop, SQLite manifest with fingerprints and lock, more loaders and chunk strategies, eval harness) are **Milestone 2**, kept in `docs/MILESTONE2.md` and built only when a named trigger fires (§1.2). Items tagged **[M2]** are in that file.

**How to read.** §1-3 what and why. §4-6 the design (graph, concurrency and deadlines, ingestion). §7 config. §8 CLI/Python contract. §9-11 security, observability, evaluation. §12 testing. §13 ADRs. §14 layout. §15 Milestone 1 tasks. §16 references and ledger. §17 risks and decisions. Appendix A maps review finding ids to the plan.

## Changes after PR review

| # | Owner comment | What changed | Where |
|---|---|---|---|
| 1 | Dangling references (earlier drafts, finding ids, spike results and scripts) | Mentions of earlier drafts and local paths removed. Review records are in `docs/reviews/`; finding ids are written `R1-B1`, `R2-MJ1`, `R3-M3` and resolve through Appendix A. Spike scripts are in `spikes/`; `docs/SPIKE_RESULTS.md` holds a fresh run of all 9 scripts on Python 3.11, 3.12 and 3.13 with identical pins | Appendix A, §16, `spikes/` |
| 2 | §5.4 startup check gives false assurance (gate queue wait excluded) | The check is restated: it bounds the query's own steps, is compared with the **soft** deadline and says what it cannot bound. The gate term `(calls_ahead // P) * agent_timeout_s` is in the [M2] bound with a separate warning and tests | §5.4, M1.1, `docs/MILESTONE2.md` A |
| 3 | Hard `REQUEST_TIMEOUT` discards paid work | **Soft deadline** (`limits.soft_deadline_s`): synthesize from what is collected (`degraded`, citations). **Hard deadline** or a failing synthesizer: **extractive fallback** (top chunks with sources, no LLM call) when any evidence exists; `REQUEST_TIMEOUT` only when none. New state fields, config knobs, statuses and tests with pass criteria | §4.4, §5.4, §7.2, M1.10 |
| 4 | Too large for a first milestone | **Milestone 1: thin vertical slice** (text/Markdown and PDF, then HF; recursive chunking; dispatcher with `max_concurrency`; one agent type; no rewrite loop, gate, fingerprints, manifest or lock; deterministic IDs plus upsert; CLI only). Heavy features moved to `docs/MILESTONE2.md`, each with a build trigger | §1.2, §15 |
| 5 | Open questions block scope | §17 keeps the questions and adds a **Decisions** table (default provider, scanned PDFs/OCR, HTTP API, document text to third parties) with defaults and the milestone each gates | §17 |
| 6 | Header says "empty" | Corrected | header |
| 7 | `max_concurrency` throttling is observed, not documented | Kept: risk R2, guard test `test_peak_concurrency_never_exceeds_n`, now observed on Python 3.11, 3.12 and 3.13 | §5.1, §16.3 |
| 8 | Confirm Python 3.11 and 3.12 | Spikes S1-S6 ran on both with identical results; CI runs the project tests on both from M1.0 | `docs/SPIKE_RESULTS.md` |
| 9 | Wide tables | §5.2, §9 and §12 tables split into short "what" and "tests" tables or bullets | §5.2, §9, §12 |
| 10 | Size | `docs/PLAN.md` is smaller than the version under review; Milestone 2 designs moved to their own file | whole doc |

---

## 1. Goals and non-goals

### 1.1 Goals

| # | Goal | Measurable outcome |
|---|---|---|
| G1 | Answer questions over a private corpus with cited sources, via a multi-agent agentic RAG flow on LangGraph | `rag query` returns `citations[]` that all resolve to stored chunks (validity 100% in eval) |
| G2 | A **dispatcher** fans a question out to **N concurrent retrieval agents** per query. N = `agents.max_concurrent_agents`, 1-16, default 4 | Peak concurrent agents <= N for N in {1, 2, 4, 8} |
| G3 | Ingest **Hugging Face datasets, PDF, TXT/MD** in M1 (DOCX, HTML, CSV, JSON/JSONL in M2.4), and any other format through a loader plugin | Fixture test per built-in. Unknown formats use a plugin or fail with `UNSUPPORTED_FORMAT` ([M2.4] `text_fallback`) |
| G4 | **Configurable chunking** (size and overlap in M1; strategies recursive/token/markdown in M2.5), validated | Invalid combinations fail with `CONFIG_INVALID`. Changing settings and re-ingesting leaves no duplicates |
| G5 | [M2] Grader/rewriter loop with a hard cap | Rounds never exceed `loop.max_rewrite_rounds` |
| G6 | Idempotent re-ingestion (M1: chunk IDs plus upsert; M2.3: manifest) | Second ingest of an unchanged corpus: zero store writes, zero embedding calls |
| G7 | One config schema, YAML plus env override | Every config field is read by code (meta-test) |
| G8 | Safe by default | Each §9 mitigation has a named test |


### 1.2 Milestones and the cut line

**Milestone 1: thin vertical slice (build first).** A library plus CLI, no services:

- **Ingest:** text/Markdown and **PDF** (PDF is cheap: one `pypdf` loader of about 60 lines, so it is in M1), then the **Hugging Face dataset loader** as the second step. The loader registry, config-listed plugins and a LangChain-loader adapter give *any other format* a defined path; unknown extensions fail with `UNSUPPORTED_FORMAT`.
- **Chunking:** `recursive` splitter with configurable `chunk_size` and `chunk_overlap`, validated, overridable per run (`--chunk-size`, `--chunk-overlap`).
- **Idempotent re-ingest without a database:** deterministic chunk IDs plus Chroma upsert. A document is skipped when every chunk ID already exists; stale chunks of an edited document are removed by `doc_id` (§6.4).
- **Query:** dispatcher, then **N concurrent retrieval agents** (`max_concurrency`, N from 1 to 16), aggregate, synthesizer with citations. One agent type, **no rewrite loop**.
- **Safety and degradation:** per-step timeouts, retries, crash isolation, token budget, soft deadline "synthesize now" and hard deadline "extractive fallback" (§5.4), path and HF-id validation, prompt-injection fencing.
- **CLI:** `rag ingest`, `rag query`, `rag config validate`.

Not in M1: provider gate, grader/rewriter loop, config fingerprints, SQLite manifest and write lock, DOCX/HTML/CSV/JSON loaders, `token`/`markdown` chunking and per-extension overrides, `rag docs` and `rag eval`, LangSmith, cost pricing.

**Milestone 2: build each item when its trigger fires.** Triggers are observable events, not dates.

| Feature | Build when | Designed in | Task |
|---|---|---|---|
| Provider gate (`provider_max_concurrent_calls`), gate-aware startup bound | more than one query runs at a time in one process, or the provider returns 429s at N agents | §5.2, §5.6 | M2.1 |
| Grader/rewriter loop, `local_grading` | a measured set of answerable questions fails after one round and a second round fixes them | §4, §5.4 | M2.2 |
| SQLite manifest, config fingerprints, write lock, `rag docs list/delete/prune/gc`, `--reindex` | a second person or job ingests, or a document must be listed or erased, or changed loader/chunk options must be detected without `--reset`, or the corpus passes about 50k chunks | §6.4 | M2.3 |
| DOCX, HTML, CSV, JSON loaders, `text_fallback`, `unstructured` | the first real corpus contains that format | §6.1 | M2.4 |
| `token` and `markdown` strategies, per-extension overrides | embedding-limit errors, or eval shows heading-aware chunks help | §6.2 | M2.5 |
| Cost pricing and budget, LangSmith, redaction filter, audit events | the owner sets a cost ceiling, or traces are needed to debug | §10 | M2.6 |
| Eval harness (`rag eval run`) | before the first round of chunk-size or prompt tuning | §11 | M2.7 |
| Predictive rewrite skipping | the simple soft-deadline rule skips needed rewrites in more than 10% of logged queries (`soft_deadline_hit` with a rewrite pending) | §5.4 note | M3 |

**Deferred (not scheduled):**

| Item | Status | Notes kept for later |
|---|---|---|
| **HTTP API**, auth, rate limit, ingest jobs, uploads | Deferred (milestone 2) | Contract reserved in §8. Needs: bearer token with `hmac.compare_digest`, loopback default bind, streaming upload cap, one-worker job queue with a bound, rate-limit key of token plus remote address |
| **URL loader** with SSRF guard | Deferred | http/https only; resolve DNS once, check every address against private, loopback, link-local and reserved ranges, connect to the validated IP (`Host`, `sni_hostname`); re-validate redirects; `httpx.AsyncClient(trust_env=False)`; host allow-list; size and content-type caps |
| PII redaction, ingest-time injection scan; agent profiles, MMR, score threshold, `l2`/`ip` | Deferred; Cut | Redaction would join `config_fingerprint`. One `retrieval` section, cosine only |
| Prometheus, OpenTelemetry; eval sweep, baselines, judge, nightly HF eval | Deferred | Logs and optional LangSmith; offline smoke eval ships (§11) |
| Entry-point discovery, Dockerfile, backup script, migrations | Deferred | Config-listed plugin paths; backup is "stop writers, copy `data_dir`" |
| OCR, multi-turn memory, hybrid search, reranking, streaming, multi-collection, ACLs, Qdrant adapter | Deferred | Scanned PDFs fail with `PDF_NO_TEXT`; no checkpointer |
| Free-form tool-calling agents | Non-goal | Agents only retrieve (ADR-001) |

---

## 2. Requirements and assumptions

**Functional.** FR1 query returns `answer, citations, status, degraded, usage`. FR2 dispatcher splits into 1..`max_subquestions` sub-questions. FR3 **per query**, at most `min(request max_agents, agents.max_concurrent_agents)` agents run at once; queries in one process share only the provider gate. FR4 each agent attempt has a timeout, bounded retries with backoff and jitter, and failure isolation. FR5 [M2] sufficiency grader plus rewriter loop up to `max_rewrite_rounds`. FR6 synthesizer answers only from retrieved chunks, cites them, and says when evidence is insufficient. FR7 ingest local files and directories and HF datasets. FR8 loader registry with config-listed plugins. FR9 chunking configurable globally and per run ([M2.5] per extension). FR10 deterministic doc and chunk IDs; edits replace stale chunks. FR11 [M2.3] delete, prune and gc (M1: `--reset`). FR12 CLI and Python API with one error shape `{"error": {"code","message","details"}}`. FR13 per-query token accounting with a token budget ([M2.6] cost budget). **FR14 soft and hard request deadlines that return the evidence collected so far, never nothing when evidence exists (§5.4).**

**Non-functional.** NFR1 p95 query latency about 20 s with defaults on a hosted LLM (reported, not gated). NFR2 up to about 500k chunks on one machine. NFR3 all unit and integration tests offline with fake LLMs and embeddings. NFR4 an interrupted ingest is re-runnable. NFR5 ruff and mypy clean on `config`, `graph`, `ingestion`, `store`, `runtime`; coverage >= 85%.

**Assumptions.** A1 small trusted team, CLI or library use on one machine (an HTTP milestone needs real authn/authz). A2 hosted chat provider with an API key, OpenAI by default (local models via `init_chat_model` untested). A3 hosted embeddings by default; local sentence-transformers is an optional extra and becomes the default if offline use is required. A4 mostly text-layer documents (else OCR becomes a task). A5 one writing process at a time (M1: documented; [M2.3] enforced by a lock). A6 documents are untrusted and may contain PII (§9). A7 Python 3.11 floor, CI on 3.11 and 3.12; the spikes ran on 3.11, 3.12 and 3.13 with identical results (`docs/SPIKE_RESULTS.md`). A8 model IDs in examples are placeholders.

---

## 3. Architecture

```mermaid
flowchart LR
  subgraph Clients
    CLI["CLI (typer): rag ingest / query / docs / config / eval"]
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

Components (module paths in §14): **config** (schema, YAML + env + CLI merge); **errors** and **types** (one error hierarchy, shared types); **llm** (`init_chat_model`, `init_embeddings`); **runtime** (`UsageTracker`, `guarded_call`, `run_with_policy`, deadlines; [M2] provider gate); **ingestion** (loaders, registry, splitting, ids, security, pipeline; [M2.3] manifest); **store** (`ChunkStore`, Chroma); **graph** (state, nodes, routing, planning, prompts, `run_query`); **app/cli** (`RagApp` wires everything with injectable fakes; typer commands); **observability**; [M2.7] **eval**. Dashed items in the diagrams and tags **[M2]** mark Milestone 2.

**Design stance.** Retrieval agents are bounded pipelines (embed, search, optional batched grading), not free-form tool-calling agents. Their only capability is searching the store, which bounds cost and latency and limits what an injected document can do (ADR-001).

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
| `dispatcher` | `plan`, `round=0`, `sub_questions_history`, `round_started_at` [M2] | 1, or 0 with `dispatcher.strategy: passthrough` | Structured output `DispatchPlan`. Any error falls back to one task with the original question (`degraded`). `normalize_plan` caps and de-duplicates |
| `retrieval_agent` | `agent_results` (append), `RunContext.progress` | 0 (M2: or 1 batched call if `agents.local_grading`) | Embed, search (via `to_thread`). **Never raises** except `BudgetExceeded` and cancellation; returns status ok / failed / timeout, or `skipped` when the soft deadline has passed before a step starts |
| `aggregate` | `context`, `all_agents_failed`, `degraded`, `last_round_s` [M2] | 0 | §4.2 |
| `grader` [M2.2] | `grade`, `evidence_sufficient`, `stop_rewrite`, `degraded` (only when a needed rewrite is skipped) | 1, or 0 when relevant chunks < `loop.min_relevant_chunks` | Ungraded chunks (`relevant=None`) count as relevant. Sees numbered snippets, never chunk IDs |
| `rewriter` [M2.2] | `plan`, `round+1`, history, `round_started_at` | 1 | Code removes sub-questions already asked. Nothing left means go to `synthesizer` |
| `synthesizer` | `answer`, `citations`, `status`, `rounds`, `soft_deadline_hit`, `answer_mode` | 1, or 0 with `on_insufficient: abstain` | Numbered-source prompt. Code validates `[n]` markers and drops invalid ones. Raises `UpstreamModelError` on failure; `run_query` turns that into the extractive fallback when chunks exist (§5.4) |

### 4.2 Behaviour rules

- **Ranking.** Dedupe by `chunk_id` keeping the best score. Pick round-robin across the sub-questions (each in score order) up to `max_context_chunks` and `max_context_tokens`, so no sub-question starves. Final order: score descending, then `chunk_id`.
- **Degraded.** `degraded=true` when any agent ended `failed`, `timeout` or `skipped`, or any fallback fired (including the soft deadline and the extractive fallback). Zero `ok` agents ends the query with `ALL_AGENTS_FAILED` (or `REQUEST_TIMEOUT` when they were skipped by the soft deadline, §5.4).
- **LLM fallbacks after retrieval worked.** [M2.2] Grader error: treat as sufficient (`degraded`). Rewriter error: go to `synthesizer` (`degraded`). Synthesizer error: the **extractive fallback** when chunks were collected (`degraded`, `answer_mode=extractive`, §5.4), otherwise `UPSTREAM_MODEL_ERROR`.
- **Cap reached with insufficient evidence.** `status=insufficient_evidence`. `on_insufficient: hedge` (default) runs the synthesizer with a hedging prompt ("answer only what the sources support, say what is missing"); `abstain` returns `abstain_message` with no LLM call. An empty context always abstains.
- **`max_rewrite_rounds = 0` (the only value in M1).** Graph is built without grader and rewriter; `aggregate` goes to `synthesizer`; `evidence_sufficient` is `null`; `require_citations` decides `status`.
- **`require_citations: true`** turns an answer with no valid `[n]` marker into `insufficient_evidence`.

### 4.3 Loop cap [M2.2]

Logical: `round` increments only in `rewriter`; `route_after_grade` compares it to `max_rewrite_rounds` (R+1 retrieval rounds at most). Backstop: super-steps are `4R+5` (dispatcher; per round agents, aggregate, grader; per rewrite the rewriter; synthesizer). `recursion_limit = 4R+10`. S1e (`spikes/spike_recursion.py`, Python 3.11, 3.12 and 3.13) measured the minimum completing limit as `4R+6` for R = 0, 1, 2, 5, so `4R+10` leaves 4 spare. `GraphRecursionError` maps to `LOOP_LIMIT_EXCEEDED` and signals a routing bug. In M1 (R = 0) the graph has four super-steps and the limit is 10.

### 4.4 State schema

```python
# src/agentic_rag/graph/state.py
import operator
from typing import Annotated, Any, Literal, TypedDict
from agentic_rag.types import AgentResult, AgentStatus, AnswerStatus, Citation, ErrorInfo, RetrievedChunk   # defined in types.py (§8) so runtime can hold them

# types.py: AgentStatus = Literal["ok", "failed", "timeout", "skipped"]        # skipped: soft deadline passed before the step started
#           AnswerStatus = Literal["answered", "insufficient_evidence", "extractive_fallback"]
#           ErrorInfo(code, message, details)  # no secrets, no document text
#           RetrievedChunk(chunk_id, doc_id, text, score in [0,1], relevant: bool | None (None = ungraded, counts as relevant), metadata)
#           AgentResult(task_id, round, sub_question, status, chunks, error, attempts, latency_ms)
#           Citation(n, chunk_id, doc_id, source, page | None, snippet <= 300 chars)
class AgentTask(TypedDict): task_id: str; round: int; index: int; sub_question: str  # task_id = f"{request_id}:{round}:{index}"
class AgentTaskInput(TypedDict):          # the only payload a `Send` worker sees; built by route_after_plan / route_after_rewrite
    task: AgentTask; request_id: str; filters: dict[str, Any] | None; top_k: int   # top_k already resolved: query value or retrieval.top_k
class SufficiencyVerdict(TypedDict): sufficient: bool; missing: str; reason: str   # [M2.2]

class RagInput(TypedDict): question: str; request_id: str; filters: dict[str, Any] | None; top_k: int | None   # None = retrieval.top_k
class RagOutput(TypedDict):
    answer: str | None; citations: list[Citation]; status: AnswerStatus; answer_mode: Literal["llm", "extractive"]
    evidence_sufficient: bool | None; rounds: int; degraded: bool; soft_deadline_hit: bool; agent_results: list[AgentResult]

class RagState(TypedDict, total=False):        # every field declared once; no inheritance
    question: str; request_id: str; filters: dict[str, Any] | None; top_k: int | None
    plan: list[AgentTask]; round: int                                   # overwritten each round
    sub_questions_history: Annotated[list[str], operator.add]
    agent_results: Annotated[list[AgentResult], operator.add]           # all rounds; filter by .round
    context: list[RetrievedChunk]; all_agents_failed: bool; degraded: bool
    soft_deadline_hit: bool; answer_mode: Literal["llm", "extractive"]  # §5.4
    grade: SufficiencyVerdict | None; evidence_sufficient: bool | None; stop_rewrite: bool   # [M2.2] stop_rewrite: no new round, soft deadline passed
    round_started_at: float | None; last_round_s: float | None            # [M2.2] clock readings for the predictive rewrite check (M3, §5.4)
    answer: str | None; citations: list[Citation]; status: AnswerStatus; rounds: int
```

Fields without a reducer are overwritten; `operator.add` appends; parallel update order is not guaranteed; a `Send` worker receives only its payload (docs 1-3). Token usage lives in `UsageTracker`, not in state, and `run_query` adds it to the result. Every writer of `degraded` writes `True` (`test_degraded_flag_sticky`).

### 4.5 Node contracts

`retrieval_agent` always returns an `AgentResult` and re-raises only `BudgetExceeded` and `CancelledError`. One attempt is embed (provider call) and search, plus an optional grade call [M2.2]; **each step has its own `agent_timeout_s`** (with the M2 gate, started after that step's permit is held), so one attempt takes at most `(1 + 1 + local_grading) * agent_timeout_s` of work and the node at most `attempts * (1 + 1 + local_grading) * agent_timeout_s + waits` (`waits` as in §5.4). Queue wait (LangGraph slots, [M2] provider gate) is **not** part of these bounds; §5.6 adds the gate term. `aggregate` is idempotent and order-independent. `grader` and `rewriter` never see chunk IDs. `synthesizer` never emits a citation number it was not given.

**Retry note (R1-m19).** `run_with_policy` is kept over LangGraph's `RetryPolicy` because tests need an injectable clock, crashes must become results, and `BudgetExceeded` must pass through. If spike S7 shows `RetryPolicy(retry_on=...)` plus a final `try/except` is enough, M1.2 may be simplified.

---

## 5. Dispatcher fan-out and concurrency

### 5.1 Model

1. `dispatcher` produces M tasks (1..`max_subquestions`). `route_after_plan` returns M `Send("retrieval_agent", payload)` objects, which run in one super-step.
2. **Per-query cap = LangGraph `max_concurrency`** (core requirement, M1). `run_query` passes `config["max_concurrency"] = min(request max_agents or cfg N, cfg N)`. Spike S1a (langgraph 1.3.6; same on Python 3.11, 3.12, 3.13): 8 tasks with cap 2 peaked at 2, cap 1 at 1, no cap at 8. No in-node semaphore is needed. The LangGraph docs do not state this throttling, so it is **observed, not documented**: `test_peak_concurrency_never_exceeds_n` guards it and a per-query semaphore in the node is the fallback (R2).
3. **Provider gate (process-wide) [M2.1, §5.6].** M1 has none: a query is bounded by N, M, per-step timeouts and the token budget, and the CLI runs one query per process. `guarded_call` already takes a `gates` parameter, so M2 adds the gate without touching callers.
4. **Sync libraries and the store.** Chroma and pypdf are synchronous. `ChunkStore.search` takes a **precomputed vector** and runs in `asyncio.to_thread`; the agent embeds the query itself through `guarded_call`, so the store never calls a provider behind our back (§6.6).
5. `aggregate` runs once after all M tasks finish.

### 5.2 Agent execution policy

```python
# src/agentic_rag/runtime.py
async def guarded_call(tracker: UsageTracker, gates: Gates | None, role: str, fn: Callable[[], Awaitable[T]],
                       *, timeout_s: float | None, est_tokens: int = 0) -> T:
    tracker.check_budget()                                   # cheap early exit
    async with (gates.llm if gates else nullcontext()):      # M1: gates is None. M2: waiting for a permit is NOT covered by timeout_s
        tracker.check_budget()                               # re-check after the permit
        async with asyncio.timeout(timeout_s):               # TimeoutError is transient
            result = await fn()
    tracker.record(role, result, est_tokens)
    return result

async def run_with_policy(fn, *, max_attempts, initial_backoff_s, max_backoff_s, jitter, is_transient,
                          sleep=asyncio.sleep, rng=None) -> PolicyOutcome[T]:
    # retries only: no gate, no timeout of its own. PolicyOutcome: .value, .attempts, .error, .status in {"ok","failed","timeout"}
```

The agent's `fn` is `embed (guarded_call, timeout_s=agent_timeout_s)` → `search (asyncio.timeout(agent_timeout_s))` → [M2.2] optional `grade`. The query vector is computed once and kept in the closure, so a retry after a search timeout does not embed (or pay) again.

**Timeouts by caller.** The value given to `guarded_call` is the effective bound, so client settings must fit inside it. Agent embedding: `agent_timeout_s`, with `models.embeddings.timeout_s <= agent_timeout_s` and `max_retries: 0` (validated; `run_with_policy` owns retries). Dispatcher and synthesizer: `models.<role>.timeout_s`; client retries run inside it and consume it. Ingestion embedding batches: `models.embeddings.timeout_s`, each batch inside `run_with_policy`.

- **Timeout.** `agent_timeout_s` per step (provider call or search). With the M2 gate the clock starts after the permit is held, so queueing cannot cause timeouts or retry storms. A timeout is transient.
- **Retries.** `agent_max_attempts` total attempts of the whole embed → search sequence; delay `min(max_backoff, initial * 2**(attempt-1))`, full jitter if enabled.
- **Transient errors.** `TimeoutError`, `httpx.TransportError`, `status_code` or `response.status_code` in {408, 409, 429, 500, 502, 503, 504}, classes named `*RateLimitError`, `*APIConnectionError`, `*APITimeoutError`. 401/403, validation and programming errors fail at once.
- **Crash isolation.** The node catches `Exception` and returns `AgentResult(status="failed", error=AGENT_CRASH)`, because a raising branch discards the whole super-step (S1c). `BudgetExceeded` and `CancelledError` are re-raised.
- **No node-level timeout.** S1b: `TimeoutPolicy(run_timeout=0.5)` with N=1 and four 0.3 s tasks raised `NodeTimeoutError` at 0.50 s because queue wait counts. A node timeout would turn normal queueing into a failed query, so none is set.

### 5.3 Backpressure

Tasks beyond N wait inside LangGraph (the wait counts against the request deadlines only); budgets are checked before every call (`BUDGET_EXCEEDED`); the soft deadline stops new work and the hard deadline cancels pending tasks (§5.4). [M2] Calls beyond the provider gate queue FIFO.

### 5.4 N = 1, deadlines and startup checks

**N = 1.** Same code path: `max_concurrency=1` runs the M tasks one at a time (S1a), so latency is about the sum of the agents. LangGraph does not guarantee task order, so tests assert "serial" only. With deterministic retrieval and fake embeddings the merged context is identical for N=1 and N=4. Cheapest mode: `dispatcher.strategy: passthrough` (one task, no dispatcher LLM call).

**Soft deadline (`limits.soft_deadline_s`, default 100): "synthesize now".** `RunContext.deadline.soft_passed()` is read at step boundaries with an injected clock.
1. A `retrieval_agent` that has not started a step (embed or search) when the soft deadline has passed returns `AgentResult(status="skipped")` without calling anything. Running steps finish, so the overrun is at most one `agent_timeout_s`.
2. What was collected goes to the synthesizer, with `timeout = min(models.synthesizer.timeout_s, hard_remaining - 1)`. The result has `degraded=true`, `soft_deadline_hit=true` and normal citations. [M2.2] The grader and rewriter are skipped and no new round starts.
3. If nothing was collected the query ends with `REQUEST_TIMEOUT` (`details.phase = "soft_deadline"`): there is nothing to synthesize.

**Hard deadline (`limits.request_timeout_s`, default 180): extractive fallback, not an empty error.** `asyncio.timeout(request_timeout_s)` wraps `ainvoke`. Cancelling the graph discards its state, so every finished `AgentResult` is also appended to `RunContext.progress`, a plain list owned by the query. When `run_query` catches `TimeoutError`, `BudgetExceeded` or `UpstreamModelError` (a failing or stuck synthesizer) and `progress` holds chunks, it returns an **extractive fallback** instead of raising:
- `status="extractive_fallback"`, `answer_mode="extractive"`, `degraded=true`, `deadline_hit="hard"` for a timeout.
- `answer` is the top `limits.extractive_max_chunks` merged chunks (default 5) as numbered excerpts with source and page, built by the pure `extractive_answer(chunks, max_chunks)`; `citations` are those chunks. **No LLM call, no network.**
- `usage` is the tracker snapshot, so calls already paid for stay visible.
- With no chunks the original error is raised (`REQUEST_TIMEOUT`, `BUDGET_EXCEEDED`, `UPSTREAM_MODEL_ERROR`); `limits.extractive_fallback: false` does the same. Programming errors (`INTERNAL`) are never masked.

**Startup checks** (`validate_runtime(cfg)`, run by `rag config validate` and `RagApp.build`):
- Error: `request_timeout_s < agent_timeout_s`.
- Error: `soft_deadline_s + agent_timeout_s + models.synthesizer.timeout_s > request_timeout_s`, so a soft-deadline synthesis always fits before the hard deadline. Defaults: 100 + 10 + 60 = 170 <= 180.
- Warning: `N > max_subquestions`.
- Warning: the **pre-synthesis worst case** exceeds `soft_deadline_s`. With `waits = sum(min(retry_max_backoff_s, retry_initial_backoff_s * 2**k) for k in range(agent_max_attempts - 1))` (two attempts contain one wait), M1 computes `dispatcher_timeout + ceil(M/N) * (agent_max_attempts * 2 * agent_timeout_s + waits)` (two steps per attempt; the dispatcher term is 0 with `passthrough`). Defaults: `30 + 1 * (2 * 2 * 10 + 0.5) = 70.5 s <= 100 s`. [M2] adds the grader step and the gate term (§5.6).
- **What the check does not bound:** waiting caused by other queries, and the provider's own rate limiting and latency spikes. It bounds this query's own steps, not the query, and the message says so. Those cases are what the soft and hard deadlines are for.

Predictive rewrite skipping (skip a rewrite when `elapsed + rewriter + last_round + grader + synthesizer + margin > request_timeout_s`) is designed but deferred to M3; M2.2 ships the simple rule "no new round after the soft deadline".

### 5.5 Entry point

```python
# src/agentic_rag/runtime.py  (RunContext lives here, below graph, so nodes and run.py do not cycle)
@dataclass(frozen=True)
class RunContext:                       # read via Runtime[RunContext]; one per query
    request_id: str; cfg: AppConfig; usage: UsageTracker; gates: Gates | None; deadline: Deadline
    progress: list[AgentResult]         # appended by retrieval_agent as each task finishes (survives cancellation)
class Deadline:                         # injected clock; soft_passed(), hard_remaining(), elapsed()
    def __init__(self, soft_s: float, hard_s: float, clock: Callable[[], float] = time.monotonic) -> None: ...

# src/agentic_rag/graph/run.py
async def run_query(graph, cfg: AppConfig, deps: GraphDeps, req: QueryRequest, *, request_id: str) -> QueryResult:
    n = min(req.max_agents or cfg.agents.max_concurrent_agents, cfg.agents.max_concurrent_agents)
    ctx = RunContext(request_id, cfg, UsageTracker(cfg), deps.gates, Deadline(cfg.limits.soft_deadline_s, cfg.limits.request_timeout_s, deps.clock), [])
    config = {"max_concurrency": n, "recursion_limit": 4 * cfg.loop.max_rewrite_rounds + 10,       # M1: R = 0, limit 10
              "callbacks": [ctx.usage.callback()], "tags": ["agentic-rag"], "metadata": {"request_id": request_id}}
    try:
        async with asyncio.timeout(cfg.limits.request_timeout_s):
            out = await graph.ainvoke({"question": req.question, "request_id": request_id, "filters": req.filters,
                                       "top_k": req.top_k}, config, context=ctx)
        return to_query_result(out, ctx.usage.snapshot())
    except (TimeoutError, BudgetExceeded, UpstreamModelError) as e:
        if cfg.limits.extractive_fallback and (chunks := merge_context(ctx.progress, ...)):
            return extractive_result(chunks, ctx, deadline_hit="hard" if isinstance(e, TimeoutError) else "none")
        raise to_rag_error(e)
```

`route_after_plan(state, cfg)` builds the `Send` payloads (`AgentTaskInput`) with `top_k = state.top_k or cfg.retrieval.top_k`; `filters` are merged over `retrieval.filter` and were validated against `filterable_keys` by `RagApp.query`. `graph/build.py` holds `GraphDeps` (chat models, store, embeddings, gates, clock) and `build_graph`, which binds `cfg` into the routing functions with `functools.partial`.

### 5.6 Provider gate and the gate-aware startup bound [M2.1]

Designed in `docs/MILESTONE2.md` section A: `Gates.llm` is a semaphore taken only by `guarded_call`, once per provider call, outside the step timeout; the startup bound then adds `gate_wait = (calls_ahead // P) * agent_timeout_s` per gated step and warns separately. The M1 bound of §5.4 covers the query's own steps only and says so; with P=1 the M2 bound turns the default 70.5 s into 130.5 s and warns.

---

## 6. Ingestion pipeline

**M1 flow:** validate the source (roots, size, magic bytes) → loader yields `RawDocument` → `doc_id` → split → compute chunk IDs → **skip the document if every chunk ID is already in the store** → embed the missing chunks in batches → upsert → delete stale chunks of that `doc_id`. **[M2.3]** replaces the store lookup with a manifest row. A crash after the upsert leaves extra chunks that the next run of the same document removes (it finds them by `doc_id`); nothing is deleted before the new chunks are stored, and IDs are deterministic, so re-ingesting converges.

### 6.1 Loader interface and registry

```python
# src/agentic_rag/ingestion/loaders/base.py
Scalar = str | int | float | bool
@dataclass(frozen=True)
class Source:
    kind: Literal["path", "huggingface"]; uri: str            # file:///abs/x.pdf | hf://org/name@rev/config/split
    path: Path | None = None; loader: str | None = None       # path is resolved and root-checked; loader overrides detection
    trusted_root: Path | None = None                          # set by the CLI for a path the operator typed (see below)
    options: dict[str, object] = field(default_factory=dict)
@dataclass(frozen=True)
class LoaderLimits: max_file_bytes: int; max_text_chars_per_document: int; max_pages: int; timeout_s: float
@dataclass
class RawPart: text: str; locator: dict[str, Scalar] = field(default_factory=dict)       # {"page": 3} or {"row": 17}
@dataclass
class RawDocument: doc_key: str; title: str | None; parts: list[RawPart]; metadata: dict[str, Scalar] = field(default_factory=dict)
class DocumentLoader(Protocol):
    name: ClassVar[str]; extensions: ClassVar[tuple[str, ...]]
    def sniff(self, head: bytes) -> bool: ...                                   # magic bytes of the first 8 KiB
    def load(self, source: Source, limits: LoaderLimits) -> Iterator[RawDocument]: ...
```

Loaders are sync generators run with `asyncio.to_thread` under `loader_timeout_s` (a stuck parser thread cannot be killed, R4).

**Path trust (R2-MJ2).** *A path the operator names on the command line is trusted; `ingest.allowed_roots` governs every other path source.* The CLI turns each `PATH` into a `Source` with `trusted_root` = its resolved directory (its parent for a file); everything the walker finds must still resolve under it after symlink resolution, so traversal and symlink escape are rejected. `Source`s without `trusted_root` (Python API, a future HTTP API) must resolve under `allowed_roots`, and `rag ingest` with no `PATH` and no `--hf` ingests `allowed_roots`. **The overlap rule is symmetric and applies on every route:** a source root that contains `data_dir`, or sits inside it, fails with `PATH_NOT_ALLOWED` (`CONFIG_INVALID` for `allowed_roots`). The defaults cannot overlap (`data_dir: ./.rag_data`, `allowed_roots: ["./data/inbox"]`), so `rag ingest ./data/inbox` and the no-path route behave the same.

**Registry** (`ingestion/registry.py`): `register(loader, *, replace=False)`, `resolve(source, head)`, `LoaderRegistry.default(cfg)`. Order: explicit `source.loader`; extension; magic-byte sniff (extension and sniff **disagreeing**, such as a PNG named `.pdf`, fails with `UNSUPPORTED_FORMAT`, `reason=extension_content_mismatch`); then `unknown_format_policy`: `fail` (default, lists the supported extensions). **Any other format:** `ingest.plugins: ["pkg.mod:Class"]` imports extra `DocumentLoader` classes at startup, and `LangChainLoaderAdapter(name, extensions, factory)` wraps any LangChain `BaseLoader` (M1.6). [M2.4] adds `text_fallback` and `unstructured` policies.

| Loader | Ext | Library | Behaviour and typed failures |
|---|---|---|---|
| `text` (also Markdown) | `.txt`, `.md`, `.markdown` | stdlib | `utf-8-sig` then UTF-16 with BOM; Markdown stays raw. `ENCODING_ERROR`, `EMPTY_DOCUMENT`, binary → `UNSUPPORTED_FORMAT` |
| `pdf` | `.pdf` | `pypdf` | One part per page (`page` 1-based), empty pages skipped. `PDF_CORRUPT` (empty, bad header, truncated), `PDF_ENCRYPTED` (unless `password_env` is set), `PDF_NO_TEXT` (image-only), `TOO_MANY_PAGES` |
| `huggingface` | (kind) | `datasets` | §6.1.1 |

[M2.4] `docx`, `html`, `csv`/`tsv`, `json`/`jsonl` loaders with their typed failures (`DOCX_CORRUPT`, `ARCHIVE_TOO_LARGE`, `CSV_MALFORMED`, `FIELD_TOO_LARGE`, `JSON_MALFORMED`, `JSON_UNSUPPORTED_SHAPE`). The loaders map pypdf's `EmptyFileError`, `PdfStreamError` and `FileNotDecryptedError` (S5) to the codes above.

#### 6.1.1 Hugging Face datasets

- **Dataset id is validated:** `^[A-Za-z0-9][\w.-]*/[\w.-]+$`, not an existing local path, and builder names (`json csv text parquet arrow imagefolder audiofolder webdataset sql pandas xml`) are rejected. S3: `load_dataset` accepts local directories and the `json`/`text` builders read arbitrary local files, which would bypass `allowed_roots`. `data_files` and `data_dir` are not exposed; `split` must match `^[A-Za-z0-9_]+$`.
- **No slice syntax.** S3: `split="train[:5]"` raises `ValueError: Bad split` with `streaming=True`. `max_rows` uses `IterableDataset.take()` and `skip_rows` uses `.skip()` (HF streaming docs). CLI: `--hf-limit N`.
- Call: `load_dataset(path, name=config_name, split=split, revision=revision, streaming=True)`. We never pass `trust_remote_code`: the signature has no such parameter but the call does **not** reject it (it flows into `config_kwargs`, S3), so `test_hf_never_passes_trust_remote_code` is the guard. `HF_TOKEN` comes from the environment.
- One `RawDocument` per row: `text_fields` joined by blank lines; `metadata_fields` copied as scalars. `doc_key = hf://{dataset}@{revision}/{config}/{split}#id={row[id_field]}`; without `id_field` the row index is used and logged (stable only with a pinned revision, which `hf_revision_unpinned` warns about).
- Contract test: a real `Dataset.from_dict(...).to_iterable_dataset()` goes through the injectable `load_dataset_fn`, so real `.take()` and `.skip()` run.

### 6.2 Splitting (configurable chunking)

Fields and defaults are in §7.2. M1 has one strategy, `recursive` (`RecursiveCharacterTextSplitter`, sizes in characters). [M2.5] adds `token` (`.from_tiktoken_encoder`), `markdown` (`MarkdownHeaderTextSplitter`, then a second stage for long sections) and per-extension overrides.

**Validation** (failure = `CONFIG_INVALID` with `details.field`). The library accepts `chunk_overlap == chunk_size` (S4), so our rules are stricter on purpose: `chunk_size` 64..8000 characters; `0 <= chunk_overlap < chunk_size` and `chunk_overlap <= chunk_size // 2`. [M2.5] token size 16..2000; **an override that changes the unit (to or from `token`) must set both `chunk_size` and `chunk_overlap`**, so 1000 characters never silently becomes 1000 tokens (`--strategy token` alone exits 2).

**Precedence:** per-run value (`--chunk-size`, `--chunk-overlap`) > base config; [M2.5] per-run > per-extension override > base. Everything is re-validated after merging by `effective_chunking(cfg, run)`; the per-run type is `@dataclass(frozen=True) class ChunkingOverrides: strategy: str | None = None; chunk_size: int | None = None; chunk_overlap: int | None = None`.

Each `RawPart` is split on its own and its locator copied to its chunks, so chunks never span pages (clean citations; sentences are cut at page breaks, R8). More than `max_chunks_per_document` fails the document with `TOO_MANY_CHUNKS`. S4: `add_start_index=True` adds `start_index`, caller metadata is kept, chunks stayed at or below `chunk_size`.

### 6.3 Stable IDs and metadata

```python
# src/agentic_rag/ingestion/ids.py
def make_doc_id(doc_key: str) -> str:   return hashlib.sha256(doc_key.encode()).hexdigest()[:16]
def make_chunk_id(doc_id: str, index: int, text: str) -> str:
    return f"{doc_id}-{index:05d}-{hashlib.sha256(text.encode()).hexdigest()[:12]}"
def content_hash(parts: Sequence[RawPart]) -> str: ...   # [M2.3] sha256 over NFC-normalised, LF-only extracted text
```

Same content and chunking give the same IDs, so re-ingest is a no-op; any chunk setting change changes text or index, so the old IDs are deleted as stale. An edit near the start of a long document re-embeds all of it (accepted). Chunk metadata (scalars only, our portability contract): `doc_id, chunk_id, chunk_index, source_uri, source_kind, title, page, row, start_index, loader, ingested_at`; [M2.5] `Header 1..3`; [M2.3] `content_hash, config_fingerprint, embedding_fingerprint`. `source_uri` is the resolved file URI (or `hf://...`), never the caller's raw string.

### 6.4 Idempotency: store-only in M1, manifest in M2

**M1 (no database).** After splitting, `store.existing_ids(chunk_ids)` tells which chunks are already stored.
- All present → the document is skipped: zero embedding calls, zero writes (G6).
- Otherwise only the missing chunks are embedded and upserted, then `store.ids_for_doc(doc_id) - new_ids` is deleted. This handles edits and chunk-size changes, because both change the IDs.
- **Embedding guard:** the collection metadata records `embedding_model` and the dimension; opening it with another model fails with `EMBEDDING_MISMATCH` unless `rag ingest --reset` (drop and recreate the collection). The real distance space is read back and compared, because Chroma silently ignores a different space on reopen (S2).
- **Accepted limits (R11):** a change that does not alter chunk text (loader options) is not detected until the text changes or `--reset` is used; there is no listing, prune or gc; one writer at a time (documented, not enforced).

**[M2.3] Manifest, fingerprints, lock** (`docs/MILESTONE2.md` section B): a SQLite `documents` table (`content_hash`, `config_fingerprint`, `source_json`, `chunk_ids`) replaces the store lookup, and adds `rag docs list|delete|prune|gc`, `--dry-run`, `--reindex` and the `data_dir/.lock` write lock (`DATA_DIR_LOCKED`).

### 6.5 Pipeline interface

```python
# src/agentic_rag/ingestion/pipeline.py  (IngestFailure: source_uri, doc_key, error: ErrorInfo)
@dataclass
class IngestReport: documents_seen: int; documents_ingested: int; documents_skipped_unchanged: int; chunks_upserted: int; chunks_deleted: int; failures: list[IngestFailure]
class IngestionPipeline:
    def __init__(self, cfg, registry: LoaderRegistry, store: ChunkStore, embeddings: Embeddings, usage: UsageTracker) -> None: ...   # [M2] + manifest, gates
    async def ingest(self, sources: Sequence[Source], *, run_chunking: ChunkingOverrides | None = None, reset: bool = False, on_progress=None) -> IngestReport: ...
```
With `continue_on_error`, failures are collected per document. `max_files_per_run`, `max_total_bytes_per_run` and `max_embedding_chars_per_run` abort before embedding spend. Embedding runs in batches of `embed_batch_size` texts, `embed_concurrency` in flight, each through `guarded_call` (timeout `models.embeddings.timeout_s`) inside `run_with_policy`. The store's sync methods run in `asyncio.to_thread` so the loop (and `loader_timeout_s`) stays live. **Batches span documents:** chunks from successive documents are pooled until a batch is full (100k single-row HF documents cost about `chunks / embed_batch_size` calls, not 100k); a document is upserted only after all its chunks are embedded.

### 6.6 Store, embeddings, operations

**Default:** Chroma persistent client in `data_dir/chroma`, cosine, one collection.

```python
# src/agentic_rag/store/base.py   (Chunk and ScoredChunk are defined in types.py so store and ingestion both sit above them)
class ChunkStore(Protocol):            # stores and searches PRECOMPUTED vectors; never calls an embedding provider itself
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None: ...   # idempotent by chunk_id; sync, called via to_thread
    def delete(self, chunk_ids: Sequence[str]) -> None: ...
    def existing_ids(self, chunk_ids: Sequence[str]) -> set[str]: ...         # subset already stored
    def ids_for_doc(self, doc_id: str) -> set[str]: ...                       # via where={"doc_id": ...}
    async def search(self, vector: Sequence[float], *, k: int, filter: Mapping[str, Scalar] | None = None) -> list[ScoredChunk]: ...  # to_thread inside
    def count(self) -> int: ...
    def space(self) -> str: ...                                               # "cosine"
    def reset(self) -> None: ...                                              # drop and recreate the collection
```

The adapter uses the `chromadb` client directly: `PersistentClient(path=data_dir/chroma).get_or_create_collection(name, configuration={"hnsw": {"space": "cosine"}}, metadata={"embedding_model": ...})`, with `upsert`, `query(query_embeddings=[vector], n_results=k, where=where)`, `delete` and `get`. Observed with chromadb 1.5.9 (S2b, S2c; identical on Python 3.11, 3.12, 3.13):
- `upsert` on an existing id **overwrites document and metadata without error**; `query` returns cosine `distances`, converted with `score = clamp(1 - distance, 0, 1)`; an empty collection returns `[[]]`; `space()` reads `collection.configuration["hnsw"]["space"]` (reopening with another space is silently ignored).
- **Filters:** `where={}` and a two-key `where` both raise `ValueError: Expected where to have exactly one operator`. The adapter translates: `{}` or `None` → `where=None`; one key → `{k: v}`; several → `{"$and": [{k1: v1}, {k2: v2}, ...]}`. The default `retrieval.filter: {}` and repeated `--filter` flags depend on this.
- **Batch limit:** `client.get_max_batch_size()` is 5461 and an upsert of 5462 ids raises `InternalError`, so `upsert` and `delete` slice by it (a document may have up to `max_chunks_per_document` = 10000 chunks). A crash between slices leaves orphans that the next run of that document removes.
- **Collection name:** 3-512 characters from `[a-zA-Z0-9._-]`, starting and ending alphanumeric (§7.3). We always pass vectors, so Chroma's default embedding function is never invoked.

**There is no LangChain `VectorStore` or retriever in this design.** The real reason is that `langchain-chroma` embeds on its own, an ungated provider call (ADR-003). LangChain still supplies models, embeddings, splitters, `Document` and loaders, and LangGraph runs the graph. **Qdrant** (`langchain-qdrant`; general knowledge, not re-checked) is the deferred alternative for multi-writer, a shared service or hybrid search, at the cost of a server to run; Chroma wins now for zero ops on one machine (about 500k chunks, one writer).

**Embeddings:** `init_embeddings("openai:text-embedding-3-small")`; the optional `local-embeddings` extra (`langchain-huggingface`, a heavy `torch` install) needs no key. **Operations (M1):** one writer at a time, and **querying while another process ingests is unsupported** (embedded Chroma is not multi-process safe). Backup: stop writers, copy `data_dir`. [M2.3] adds the write lock and `--reindex`.

---

## 7. Configuration

### 7.1 Mechanics

- Pydantic models in `config/schema.py`, root `AppConfig(BaseSettings)`, `extra="forbid"` everywhere.
- Precedence, low to high: defaults, YAML (`--config` or `RAG_CONFIG`, default `./config/config.yaml` if present), environment, CLI flags. S6: `YamlConfigSettingsSource` with `env_prefix="RAG_"` and `env_nested_delimiter="__"` gave YAML 3, env `RAG_AGENTS__N=8` → 8. Examples: `RAG_AGENTS__MAX_CONCURRENT_AGENTS=8`, `RAG_CHUNKING__CHUNK_SIZE=800`; lists and maps are JSON strings.
- **Secrets are env-only** (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `HF_TOKEN`, `LANGSMITH_API_KEY`) and held as `SecretStr`.
- **Secret detection.** A YAML key is rejected when its lower-cased whole name matches `^(.+_)?(api_?key|secret|password|passwd|token|access_key|private_key)$` and does not end in `_env`. A string value is rejected when it matches `^(sk-|hf_|ghp_|xox[bp]-)[A-Za-z0-9_-]{16,}$`. Accepted: `max_tokens`, `max_tokens_per_request`, `max_context_tokens`, `tiktoken_encoding`, `password_env`. Rejected: `openai_api_key`, `password`, `token`, `api_key`. Errors name the key path, never the value.
- `rag config show` prints the effective config without secrets; `rag config validate` only loads and cross-validates (exit 0 or 2).

### 7.2 Example config (every knob)

```yaml
# config/config.example.yaml
version: 1
app:
  data_dir: ./.rag_data            # chroma/ (M2.3: manifest.db, .lock). Must not overlap (contain or sit inside) any allowed_roots entry or named ingest path
  log_level: INFO                  # DEBUG | INFO | WARNING | ERROR
  log_format: json                 # json | console
  log_document_text: false         # keep false: no chunk or question text in logs
models:                            # "provider:model"; keys from env; IDs are examples
  dispatcher:         {model: "openai:gpt-5.4-mini", temperature: 0.0, max_tokens: 400,  timeout_s: 30, max_retries: 2}
  agent_grader:       {model: "openai:gpt-5.4-mini", temperature: 0.0, max_tokens: 300,  timeout_s: 10, max_retries: 0}  # [M2.2] only if agents.local_grading
  sufficiency_grader: {model: "openai:gpt-5.4-mini", temperature: 0.0, max_tokens: 300,  timeout_s: 30, max_retries: 2}  # [M2.2]
  rewriter:           {model: "openai:gpt-5.4-mini", temperature: 0.2, max_tokens: 400,  timeout_s: 30, max_retries: 2}  # [M2.2]
  synthesizer:        {model: "openai:gpt-5.4-mini", temperature: 0.1, max_tokens: 1200, timeout_s: 60, max_retries: 2}
  embeddings: {model: "openai:text-embedding-3-small", dimensions: null, timeout_s: 10, max_retries: 0}   # null = model default; timeout <= agent_timeout_s and no client retries (run_with_policy owns them)
  pricing: {}                      # [M2.6] USD per 1M tokens: "openai:gpt-5.4-mini": {input_per_mtok: 0.15, output_per_mtok: 0.60}. Required for all models when max_cost_usd_per_request is set
dispatcher:
  strategy: llm                    # llm | passthrough (one task, original question, no LLM call)
  max_subquestions: 4              # 1..16
agents:
  max_concurrent_agents: 4         # N PER QUERY, 1..16 (LangGraph max_concurrency)
  agent_timeout_s: 10              # per STEP (embed call, search; [M2.2] grade call). With the M2 gate it starts after the permit is held
  agent_max_attempts: 2            # including the first
  retry_initial_backoff_s: 0.5
  retry_max_backoff_s: 8.0
  retry_jitter: true
  local_grading: false             # [M2.2] true: each agent grades its chunks with one extra batched LLM call
  provider_max_concurrent_calls: 8 # [M2.1] process-wide cap P on in-flight provider calls; held per call by guarded_call only
  expected_concurrent_queries: 1   # [M2.1] Q in the gate-aware startup bound (§5.6)
retrieval:
  top_k: 5                         # per sub-question
  filter: {}                       # default equality filter; keys must be in filterable_keys
  filterable_keys: ["source_kind", "loader", "doc_id"]
  max_context_chunks: 12
  max_context_tokens: 6000         # approximate (chars/4)
loop:                             # M1 accepts only max_rewrite_rounds: 0; the rest of the section is [M2.2]
  max_rewrite_rounds: 2            # R, 0..5. 0 = no grader or rewriter
  min_relevant_chunks: 2           # below this: insufficient without an LLM call (ungraded chunks count as relevant)
  grader_snippet_chars: 600
synthesizer:
  require_citations: true
  on_insufficient: hedge           # hedge (LLM, partial answer) | abstain (fixed message, no LLM call)
  abstain_message: "I could not find enough information in the indexed documents to answer this."
vector_store: {provider: chroma, collection: default}     # chroma only; cosine fixed
chunking:
  strategy: recursive              # recursive (M1) | token | markdown [M2.5]
  chunk_size: 1000                 # characters (recursive), tokens (token)
  chunk_overlap: 200
  tiktoken_encoding: cl100k_base    # [M2.5]
  markdown_headers: ["#", "##", "###"]   # [M2.5]
  markdown_second_stage: recursive # [M2.5] recursive | token
  separators: null
  add_start_index: true
  min_chunk_chars: 50
  overrides:                       # [M2.5] per extension; a unit change (to/from token) must restate size and overlap
    ".md":  {strategy: markdown, chunk_size: 800, chunk_overlap: 100}
    ".csv": {chunk_size: 500, chunk_overlap: 0}
ingest:
  allowed_roots: ["./data/inbox"]  # roots for path sources NOT named on the command line (Python API, future HTTP) and for `rag ingest` with no PATH. A PATH typed on the CLI is trusted (§6.1)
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
    text:  {encodings: ["utf-8-sig", "utf-16"]}
    pdf:   {max_pages: 2000, password_env: null}        # NAME of an env var holding the password
    # [M2.4] the docx, html, csv and json blocks below; M1 reads only text, pdf and huggingface
    docx:  {max_uncompressed_bytes: 104857600, max_compression_ratio: 100, include_tables: true}
    html:  {drop_tags: ["script", "style", "nav", "footer", "form"]}
    csv:   {mode: row, text_columns: [], id_column: null, delimiter: ",", encoding: utf-8, max_field_bytes: 1000000}
    json:  {text_fields: [], id_field: null}
    huggingface: {split: train, config_name: null, revision: null, text_fields: ["text"], id_field: null,
                  metadata_fields: [], max_rows: 100000, skip_rows: 0}   # split is a NAME (no slices); pin revision in production
limits:
  max_question_chars: 2000
  request_timeout_s: 180           # HARD deadline: extractive fallback if any evidence was collected, else REQUEST_TIMEOUT (§5.4)
  soft_deadline_s: 100             # SOFT deadline: stop starting work and synthesize from what is collected (degraded). Needs soft + agent_timeout_s + synthesizer.timeout_s <= request_timeout_s
  extractive_fallback: true        # false: raise the original error instead of returning excerpts
  extractive_max_chunks: 5         # chunks in the extractive fallback
  max_tokens_per_request: 60000    # includes estimated embedding tokens (chars/4)
  max_cost_usd_per_request: null   # [M2.6] a number enables it; requires models.pricing
observability:                     # [M2.6]
  langsmith: {enabled: false, project: agentic-rag, hide_inputs: true}   # enabled sets LANGSMITH_TRACING and LANGSMITH_PROJECT; hide_inputs sets LANGSMITH_HIDE_INPUTS (docs: mask-inputs-outputs); key from env
evaluation:                        # [M2.7]
  dataset: eval/datasets/fixture.jsonl
  ks: [1, 3, 5]
  thresholds: {hit_rate_at_5: 0.80, citation_validity: 1.00}
```

### 7.3 Cross-field validation (`CONFIG_INVALID`, `details.field` = dotted path)

`1 <= max_concurrent_agents <= 16`; `1 <= max_subquestions <= 16`; `max_rewrite_rounds == 0` in M1 (`0..5` with [M2.2]); `agent_max_attempts >= 1`; `agent_timeout_s > 0`; `retry_initial_backoff_s <= retry_max_backoff_s`; `request_timeout_s >= agent_timeout_s`; `0 < soft_deadline_s` and `soft_deadline_s + agent_timeout_s + models.synthesizer.timeout_s <= request_timeout_s` (§5.4); `extractive_max_chunks >= 1`; data_dir and every allowed_roots entry must not overlap in either direction (§6.1); `vector_store.collection` matches `^[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]$` (Chroma: 3-512 characters); `models.embeddings` (and [M2.2] `models.agent_grader`) have `timeout_s <= agent_timeout_s` and `max_retries == 0`; chunking rules of §6.2; `retrieval.filter` keys within `filterable_keys`; `top_k >= 1`; each `allowed_roots` entry exists (or is created, mode 0700); each `ingest.plugins` path imports and implements `DocumentLoader`; `vector_store.provider == "chroma"`; model strings match `^[a-z0-9_-]+:.+$`; no secret-looking keys or values. [M2.6] `max_cost_usd_per_request` set requires a positive price for every configured model (fail closed); [M2.4] `unstructured` policy needs the extra importable. The M1 schema contains exactly the keys not tagged `[M2*]` in §7.2; a tagged key in an M1 config fails as an unknown key. **Meta-test (G7):** `test_every_config_field_is_referenced` walks `AppConfig.model_fields` recursively and fails if a leaf name appears nowhere in `src/` outside `config/`.

---

## 8. CLI and Python API contract

Command `rag` (`agentic_rag.cli:app`, typer). Global: `--config PATH`, `--json`. Exit codes: `0` ok, `1` eval gate failed, `2` usage or config error, `3` ingest finished with failures, `4` runtime error (provider, storage, lock, budget, timeout). With `--json`, errors go to stderr as the single error shape.

| Command | Purpose |
|---|---|
| `rag ingest PATH... [--hf ORG/NAME --hf-split S --hf-config C --hf-revision R --hf-text-field F... --hf-limit N] [--loader NAME] [--chunk-size N --chunk-overlap N] [--reset]` | Ingest. Chunk flags are per-run values (§6.2). `--reset` drops and recreates the collection first. [M2.5] `--strategy recursive\|token\|markdown`; [M2.3] `--dry-run` (writes nothing, no embeddings), `--reindex` |
| `rag query QUESTION [--max-agents N] [--top-k K] [--filter KEY=VALUE]... [--trace]` | Run the graph once; answer then numbered sources. Filter keys are whitelisted |
| `rag config show` / `validate` | §7 |
| [M2.3] `rag docs list [--limit N --cursor C]`, `delete DOC_ID`, `prune [--dry-run]`, `gc [--dry-run]` | Inspect, delete, drop vanished sources, remove orphan chunks |
| [M2.7] `rag eval run [--dataset PATH] [--live]` | §11 |

Examples: `rag ingest ./data/inbox --chunk-size 500 --chunk-overlap 50`; `rag ingest --hf rajpurkar/squad --hf-split train --hf-text-field context --hf-limit 200 --hf-revision <sha>`.

**Python facade** (`src/agentic_rag/app.py`), the single layer the CLI wraps:

```python
class RagApp:
    @classmethod
    def build(cls, cfg: AppConfig, *, embeddings: Embeddings | None = None, chat_models: ChatModelSet | None = None,
              store: ChunkStore | None = None) -> "RagApp": ...        # injection point for tests
    async def ingest(self, sources: Sequence[Source], **kw) -> IngestReport: ...
    async def query(self, question: str, *, max_agents: int | None = None, top_k: int | None = None,
                    filters: Mapping[str, Scalar] | None = None) -> QueryResult: ...
    def list_documents(self, *, limit: int = 50, cursor: str | None = None) -> Page[DocumentView]: ...
    async def delete_document(self, doc_id: str) -> bool: ...
```

**Types used above** (`src/agentic_rag/types.py`, imports only `errors`; Pydantic models for the API types so they validate and serialise, TypedDicts for graph data; `Citation`, `AnswerStatus`, `AgentStatus`, `ErrorInfo`, `RetrievedChunk`, `AgentResult`, `Scalar`, `Chunk`, `ScoredChunk` are defined here and re-exported by `graph/state.py` and `ingestion/loaders/base.py`):
```python
class QueryRequest(BaseModel):  question: str = Field(min_length=1)      # max_question_chars is enforced by RagApp.query
                                max_agents: int | None = Field(None, ge=1, le=16); top_k: int | None = Field(None, ge=1, le=50)
                                filters: dict[str, Scalar] | None = None; include_trace: bool = False
class Usage(BaseModel):         input_tokens: int; output_tokens: int; estimated_cost_usd: float | None; llm_calls: int   # llm_calls counts chat and embedding calls
class QueryResult(BaseModel):   request_id: str; status: AnswerStatus; answer: str | None; evidence_sufficient: bool | None
                                rounds: int; degraded: bool; citations: list[Citation]; usage: Usage; trace: list[AgentTrace] | None
                                answer_mode: Literal["llm", "extractive"]; deadline_hit: Literal["none", "soft", "hard"]
class AgentTrace(BaseModel):    task_id: str; sub_question: str; status: AgentStatus; attempts: int; latency_ms: int; chunk_ids: list[str]
class DocumentView(BaseModel):  doc_id: str; source_uri: str; title: str | None; chunk_count: int; ingested_at: str
class Page(BaseModel, Generic[T]):  items: list[T]; next_cursor: str | None          # opaque keyset cursor
@dataclass(frozen=True)
class ChunkingOverrides:        strategy: str | None = None; chunk_size: int | None = None; chunk_overlap: int | None = None   # per-run (§6.2)
@dataclass(frozen=True)
class Chunk:                    chunk_id: str; doc_id: str; text: str; metadata: dict[str, Scalar]      # produced by splitting, stored by ChunkStore
@dataclass(frozen=True)
class ScoredChunk:              chunk_id: str; doc_id: str; text: str; score: float; metadata: dict[str, Scalar]   # score in [0,1]
```
`RagApp.query` validates `top_k` and `filters` (keys must be in `retrieval.filterable_keys`, else `INVALID_REQUEST`) before calling `run_query`; a per-query `top_k` reaches the agents through `RagInput.top_k` → `AgentTaskInput.top_k` (§5.5), not through `RunContext`.

`rag query --json` prints a `QueryResult`; `status` is `answered`, `insufficient_evidence` or `extractive_fallback` (exit code 0 for all three; `degraded` and `deadline_hit` say why); `--trace` fills `trace` with per-agent `task_id, sub_question, status, attempts, latency_ms, chunk_ids`; `estimated_cost_usd` is `null` without pricing:
```json
{"request_id": "req_01J...", "status": "answered", "answer": "Annual plans are refundable within 30 days [1].",
 "evidence_sufficient": null, "rounds": 0, "degraded": false, "answer_mode": "llm", "deadline_hit": "none",
 "citations": [{"n": 1, "chunk_id": "a1b2...-00003-9f8e7d6c5b4a", "doc_id": "a1b2...", "source": "file:///data/inbox/policy.pdf", "page": 4, "snippet": "..."}],
 "usage": {"input_tokens": 5400, "output_tokens": 410, "estimated_cost_usd": null, "llm_calls": 7}, "trace": null}
```
`rag ingest --json` prints an `IngestReport` whose failures are `{source_uri, doc_key, error:{code,message,details}}`. `rag docs list --json` prints `{"items": [{doc_id, source_uri, title, chunk_count, ingested_at}], "next_cursor": "opaque|null"}` (keyset on `doc_id`, `limit` 1..200).

**Error shape (the only one):** `{"error": {"code": "CONFIG_INVALID", "message": "chunk_overlap must be smaller than chunk_size", "details": {"field": "chunking.chunk_overlap"}}}`. `message` is safe to show; `details` is an object and never holds secrets, stack traces or document text.

| Group | Codes |
|---|---|
| Request, config | `INVALID_REQUEST`, `CONFIG_INVALID`, `NOT_FOUND` |
| Ingest, per document | `UNSUPPORTED_FORMAT`, `FILE_TOO_LARGE`, `PATH_NOT_ALLOWED`, `EMPTY_DOCUMENT`, `ENCODING_ERROR`, `PDF_CORRUPT`, `PDF_ENCRYPTED`, `PDF_NO_TEXT`, `TOO_MANY_PAGES`, `DOCX_CORRUPT`, `ARCHIVE_TOO_LARGE`, `CSV_MALFORMED`, `FIELD_TOO_LARGE`, `JSON_MALFORMED`, `JSON_UNSUPPORTED_SHAPE`, `TOO_MANY_CHUNKS`, `LOADER_TIMEOUT`, `HF_DATASET_INVALID`, `HF_DATASET_NOT_FOUND`, `HF_AUTH_REQUIRED`, `HF_FIELD_MISSING`, `HF_NETWORK_ERROR` |
| Ingest, run level | `EMBEDDING_MISMATCH`, `RUN_LIMIT_EXCEEDED`, [M2.3] `DATA_DIR_LOCKED` |
| Query | `ALL_AGENTS_FAILED`, `UPSTREAM_MODEL_ERROR`, `BUDGET_EXCEEDED`, `REQUEST_TIMEOUT`, `INTERNAL`, [M2.2] `LOOP_LIMIT_EXCEEDED` |

**HTTP (deferred, reserved):** `/v1` with bearer auth, the same error shape and additive changes only: `POST /v1/query` (response `QueryResult`), `POST /v1/ingest` (202 + `job_id`), `POST /v1/ingest/upload`, `GET /v1/ingest/jobs/{id}`, `GET /v1/documents`, `DELETE /v1/documents/{doc_id}`, `/healthz`, `/readyz`.

---

## 9. Security and threat model (STRIDE)

Boundaries: **B1** operator input; **B2** untrusted document content (files, HF rows); **B3** prompts sent to providers; **B4** local disk; **B5** outbound network. Principle: **document text is data, never instructions**, and LLM stages that read documents have no tools. Rows tagged **[M2]** describe a mitigation that ships with that milestone; the M1 column says what holds until then.

| # | Boundary | Threat (STRIDE) | Mitigation |
|---|---|---|---|
| X1 | B2 | **Prompt injection via ingested documents** (T, E) | Chunks sit in escaped `<source n=..>` fences and prompts say "data only" (the LangChain agentic-RAG tutorial's grader prompt does the same). Dispatcher uses structured output. No tools. Citation numbers validated in code. Output is plain text we never execute. Mitigated, not eliminated (R6) |
| X2 | B1, B2 | Path traversal, symlink escape (T, I) | `resolve(strict=True)` then `is_relative_to(trusted_root)`: the root is the path the operator named on the CLI, or an `allowed_roots` entry for any other source (§6.1). Symlinks not followed and re-checked. A source root overlapping `data_dir` in either direction is rejected. No upload feature |
| X3 | B2 | Huge file, huge PDF, parser DoS (D); extension spoofing (S) | Size check before reading, `max_pages`, `max_chunks_per_document`, loader timeout, magic bytes must agree with the extension. [M2] zip size and ratio check for DOCX |
| X4 | B1, B5 | **HF dataset id reaches the local filesystem** (I, E); unpinned revision (T) | Id regex, local-path and builder rejection, no `data_files`/`data_dir`, no remote code (§6.1.1); warning when the revision is unpinned |
| X5 | B1 | Denial of wallet (D) | Bounded fan-out, per-node `max_tokens`, `max_tokens_per_request` budget, `max_question_chars`, ingest run limits, soft and hard deadlines. [M2] cost budget when priced, rewrite-loop cap |
| X6 | B1, B3 | Secrets in config, logs, traces (I) | Env-only secrets, `SecretStr`, key and value detectors (§7.1); logs carry hashes and lengths, never chunk or question text. [M2] redaction filter, LangSmith off by default with `hide_inputs` |
| X7 | B3 | PII sent to third-party providers (I) | **Documented risk; redaction deferred** (Decision 4 in §17 decides whether local models become mandatory). README warns about provider data flow; local-embeddings extra. M1 erasure is `rag ingest --reset` (whole collection); [M2] per-document `docs delete` |
| X8 | B4 | Concurrent writers corrupt the index (T, D) | M1: `data_dir` is created mode 0700; a single writer is a documented requirement and an embedding-model guard in the collection metadata blocks mixed indexes. [M2] `data_dir/.lock` |
| X9 | B1 | Filter keys reach the store (T); repudiation (R) | Whitelist (`filterable_keys`). [M2] `ingest_*` and `document_deleted` audit events with `request_id` |

Tests per row (a test name appears here or in §12 exactly once; the ledger test in M1.11 checks the **M1** rows):

| # | Task | Tests |
|---|---|---|
| X1 | M1.9, M1.10 | `test_every_system_prompt_declares_sources_as_data`, `test_closing_tag_in_chunk_text_is_escaped`, `test_synth_drops_invalid_citation_markers`, `test_e2e_injection_chunk_cannot_alter_citation_set`; live injection rows |
| X2 | M1.3 | `test_path_traversal_rejected`, `test_symlink_escape_rejected`, `test_absolute_path_outside_roots_rejected`, `test_named_path_is_trusted_but_symlink_escape_rejected` |
| X3 | M1.4, M1.8 | `test_pdf_too_many_pages`, `test_extension_content_mismatch_fails`, `test_file_too_large_rejected_before_read`, `test_loader_timeout_reports_failure` |
| X3 | M2.4 | `test_docx_zip_bomb_rejected` |
| X4 | M1.5 | `test_hf_rejects_local_path`, `test_hf_rejects_builder_names`, `test_hf_id_regex`, `test_hf_never_passes_trust_remote_code`, `test_hf_unpinned_revision_warns` |
| X5 | M1.2, M1.8, M1.9 | `test_budget_exceeded_raises_before_next_call`, `test_run_limits_abort_before_embedding`, `test_normalize_plan_caps_subquestions` |
| X5 | M2.2 | `test_loop_stops_at_max_rewrite_rounds` |
| X6 | M1.1, M1.10 | `test_secret_key_in_yaml_rejected`, `test_non_secret_keys_accepted`, `test_logs_never_contain_chunk_text_at_info` |
| X6 | M2.6 | `test_secret_redaction_filter`, `test_tracing_off_by_default_sets_no_env`, `test_tracing_never_writes_api_key` |
| X7 | M2.3 | `test_delete_document_removes_chunks_and_manifest` |
| X8 | M1.3, M1.8 | `test_data_dir_permissions_0700`, `test_embedding_mismatch_blocks_run` |
| X8 | M2.3 | `test_second_writer_fails_data_dir_locked` |
| X9 | M1.11 | `test_filter_key_not_whitelisted_rejected` |
| X9 | M2.6 | `test_audit_events_logged` |

Information exposure (I): the CLI prints local paths and snippets, which is fine under A1; a future HTTP API would expose both to every token holder and needs its own review. Supply chain: version ranges plus lockfile, `pip-audit` and secret scan in CI. **Deferred features keep their requirements** (§1.2) and must land with tests. **G8 is enforced by `test_every_section9_test_exists` (M1.11, the final M1 task)**: it parses the backticked `test_*` names in the "Tests" tables of §9 and §12 of `docs/PLAN.md` for rows whose Task column starts with `M1.` and fails if any is not defined under `tests/`.

---

## 10. Observability and cost

- **Logs and tracing wiring** (M1.2: logging; [M2.6]: tracing, redaction, audit events). `observability/logging.py`: `configure_logging(cfg)`, `question_sha8` ([M2.6] a redaction processor); [M2.6] `observability/tracing.py`: `configure_tracing(cfg.observability, env)`. `structlog`, JSON or console. Fields: `ts, level, event, request_id, node?, task_id?, attempt?, latency_ms?, status?, error_code?`. Events include `query_started`, `dispatcher_plan|fallback`, `agent_attempt|finished`, `grader_verdict`, `rewrite_round`, `query_finished`, `document_ingested|skipped|failed`, `ingest_finished`, `document_deleted`, `budget_exceeded`, `chunk_override_ignored`. Logs carry `question_len`, `question_sha8` and `chunk_ids`; raw text only with `log_document_text: true`.
- **Tracing.** Optional LangSmith: when `enabled`, `configure_tracing` sets `LANGSMITH_TRACING=true` and `LANGSMITH_PROJECT`, and `LANGSMITH_HIDE_INPUTS=true` when `hide_inputs` (the docs' mask-inputs-outputs page names `LANGSMITH_HIDE_INPUTS`/`LANGSMITH_HIDE_OUTPUTS`); `LANGSMITH_API_KEY` stays in the environment. Runs carry `tags=["agentic-rag"]` and `metadata={"request_id": ...}`.
- **Usage.** `UsageTracker` (`runtime.py`) adds a callback that records `usage_metadata` per role, thread-safe. S6: a callback exception is **swallowed** unless the handler sets `raise_error=True`, so budgets never depend on callbacks.
- **Budgets are explicit.** `guarded_call(...)` (§5.2) is the only way code calls a model or embedder: `check_budget()`, acquire the provider gate for that one call, run it under its timeout, record usage. `BudgetExceeded` passes through `run_with_policy` and the agent catch-all and ends the query as `BUDGET_EXCEEDED`. Embedding calls report no usage, so tokens are estimated as chars/4 and counted against `max_tokens_per_request`. Overshoot is at most one call per in-flight agent. Cost = tokens × `models.pricing`; without pricing cost is `null` and the cost budget is off, and setting one without pricing is a config error.

---

## 11. Evaluation [M2.7]

Data: `tests/fixtures/corpus/` (about 10 short synthetic documents) and `eval/datasets/fixture.jsonl` (about 30 rows `{id, question, gold_doc_keys, answerable}`, 6 unanswerable, 3 injection rows with a canary). **Offline** `rag eval run` (fakes) checks plumbing and metric code: `hit_rate@k`, `mrr`, `citation_validity`. **Live** `rag eval run --live` gates `hit_rate@5 >= 0.80` and `citation_validity == 1.00` and reports `abstain_rate`, `injection_resistance`, cost, p95 latency. Deferred: faithfulness judge, baselines, chunk-size sweep. Every wrong-answer bug adds a fixture row.

---

## 12. Testing strategy

Tiers: unit, contract (`ChunkStore` suite per backend), integration and CLI (fakes, real Chroma in `tmp_path`), spike, live (`@pytest.mark.live`), static (ruff, mypy, coverage >= 85%). Only spike and live need network or keys. CI runs the project tests on Python 3.11 and 3.12.

**Doubles** (`tests/fakes.py`). `GenericFakeChatModel.with_structured_output` raises `NotImplementedError` (S4), so we write `ScriptedChatModel(BaseChatModel)` whose `with_structured_output(schema)` returns a runnable popping queued Pydantic objects or raising queued exceptions; `DeterministicFakeEmbedding` comes from `langchain_core.embeddings.fake`; plus `InstrumentedStore` (peak concurrent `search`), `FlakyStore`, and `FakeClock` (`advance(s)`, used as `Deadline`'s clock so deadline tests never sleep). Concurrency tests inject `sleep` and use barriers.

**Failure inputs** (offline). The first table says what must happen; the second names the proving tests. Rows tagged **[M2]** belong to that milestone's tasks.

| # | Failure input | Expected |
|---|---|---|
| F1 | 0-byte `.txt` / `.pdf`; truncated or garbage PDF | `EMPTY_DOCUMENT` / `PDF_CORRUPT`; run continues |
| F2 | Scanned (image-only) PDF; encrypted PDF | `PDF_NO_TEXT` with page count and hint; `PDF_ENCRYPTED` |
| F3 | Binary `.txt`; non-UTF-8 text | `UNSUPPORTED_FORMAT`; `ENCODING_ERROR` |
| F4 | Unknown extension | `fail` → `UNSUPPORTED_FORMAT` with the supported list. [M2] `text_fallback` accepts text, rejects binary |
| F5 | Any-format plugin | Adapter wraps a fake `BaseLoader`; config plugin loads. [M2] `unstructured` test skipped without the extra |
| F6 | HF missing field, dataset not found, auth required | typed codes |
| F7 | Bad config: overlap >= size, size 0, N=0 or 17, unknown key, secret key, `agent_timeout_s` above `request_timeout_s`, soft deadline without room for the synthesizer, bad collection name | `CONFIG_INVALID`, exit 2, field named |
| F8 | Path outside `allowed_roots` typed on the CLI; source overlapping `data_dir` either way | Named path is trusted and ingests; symlink escape and any `data_dir` overlap rejected; the default `data_dir` and `allowed_roots` do not overlap |
| F9 | Provider 429; provider 401 | Retry then success, or agent `failed` when attempts are exhausted; no retry on 401 |
| F10 | Agent crash; agent timeout; all agents fail | Siblings kept (`AGENT_CRASH`, `timeout`, `degraded`); `ALL_AGENTS_FAILED`, no invented answer |
| F11 | Budget hit inside an agent | `BUDGET_EXCEEDED`, not `ALL_AGENTS_FAILED` |
| F12 | Dispatcher error; synthesizer error | Dispatcher falls back to one task. Synthesizer error with chunks collected returns the extractive fallback; with none, `UPSTREAM_MODEL_ERROR` |
| F13 | Request deadline with N=1 and slow agents | Pending agents cancelled; no timeout caused by queueing |
| F14 | **Soft deadline** passes while agents are still queued or running | Unstarted agents end `skipped`; the synthesizer runs on what exists; `degraded=true`, `soft_deadline_hit=true`, citations resolve; nothing collected → `REQUEST_TIMEOUT` |
| F15 | **Hard deadline** with a stuck synthesizer, a synthesizer exception, or `BudgetExceeded` in the synthesizer | Extractive fallback: `status=extractive_fallback`, `answer_mode=extractive`, top chunks with sources as citations, **no provider call**, `usage` still reports the calls already made; with no chunks, the original error code; with `extractive_fallback: false`, the original error code |
| F16 | Startup check | Soft-deadline room is an error; a pre-synthesis worst case above the soft deadline is a warning that says what it cannot bound |
| F17 | Embedding model or space changed | `EMBEDDING_MISMATCH`, nothing written |
| F18 | Crash after upsert, before stale-chunk delete; re-ingest of an unchanged corpus | Next run converges with no duplicates; second run makes zero embedding calls and zero writes |
| F19 | Empty store; one long line; emoji | Abstains; split within size, no broken characters |

| # | Task | Tests |
|---|---|---|
| F1 | M1.4 | `test_text_loader_empty_file`, `test_pdf_empty_file`, `test_pdf_corrupt_truncated` |
| F2 | M1.4 | `test_pdf_scanned_no_text`, `test_pdf_encrypted` |
| F3 | M1.4 | `test_text_loader_rejects_binary_with_txt_extension`, `test_text_loader_bad_encoding` |
| F4 | M1.4 | `test_unknown_policy_fail` |
| F4 | M2.4 | `test_unknown_policy_text_fallback_accepts_text`, `test_unknown_policy_text_fallback_rejects_binary` |
| F5 | M1.6 | `test_langchain_adapter_e2e_ingest`, `test_config_plugin_loaded` |
| F5 | M2.4 | `test_unstructured_policy_when_installed` |
| F6 | M1.5 | `test_hf_missing_field`, `test_hf_dataset_not_found`, `test_hf_auth_required` |
| F7 | M1.1 | `test_chunk_overlap_must_be_less_than_size`, `test_chunk_size_bounds`, `test_max_concurrent_agents_bounds`, `test_unknown_key_rejected`, `test_request_timeout_ge_agent_timeout`, `test_soft_deadline_must_leave_room_for_synthesizer`, `test_collection_name_rule` |
| F8 | M1.3, M1.8 | `test_named_path_containing_or_inside_data_dir_rejected`, `test_default_data_dir_and_allowed_roots_do_not_overlap`, `test_cli_named_path_outside_allowed_roots_ingests` |
| F9 | M1.2, M1.10 | `test_no_retry_on_auth_error`, `test_e2e_provider_rate_limit_retry_then_success`, `test_e2e_provider_rate_limit_exhausted_marks_failed` |
| F10 | M1.10 | `test_agent_crash_is_isolated_from_siblings`, `test_e2e_one_agent_timeout_others_succeed`, `test_all_agents_failed_raises_error` |
| F11 | M1.10 | `test_budget_exceeded_in_agent_surfaces_as_budget_error` |
| F12 | M1.10 | `test_dispatcher_llm_error_falls_back_to_single_task`, `test_synthesizer_error_with_chunks_returns_extractive_fallback`, `test_synthesizer_error_with_no_chunks_is_upstream_model_error` |
| F13 | M1.10 | `test_request_deadline_cancels_pending_agents`, `test_n1_slow_agents_do_not_trip_timeouts` |
| F14 | M1.10 | `test_soft_deadline_skips_unstarted_agents_and_synthesizes_degraded`, `test_soft_deadline_with_no_evidence_raises_request_timeout`, `test_sufficient_run_under_soft_deadline_is_not_degraded` |
| F15 | M1.9, M1.10 | `test_extractive_answer_is_pure_and_cites_every_excerpt`, `test_hard_deadline_returns_extractive_fallback_with_usage`, `test_hard_deadline_without_chunks_raises_request_timeout`, `test_budget_exceeded_in_synthesizer_returns_extractive_fallback`, `test_extractive_fallback_makes_no_provider_call`, `test_extractive_fallback_disabled_raises_original_error` |
| F16 | M1.1 | `test_startup_warns_when_pre_synthesis_worst_case_exceeds_soft_deadline`, `test_startup_message_states_unbounded_waits` |
| F17 | M1.7, M1.8 | `test_distance_space_mismatch_detected`, `test_collection_metadata_roundtrips_embedding_model` |
| F18 | M1.8 | `test_crash_between_upsert_and_stale_delete_converges`, `test_ingest_then_reingest_is_noop` |
| F19 | M1.3, M1.10 | `test_no_separator_single_long_line_still_splits`, `test_unicode_emoji_not_broken`, `test_e2e_empty_store_abstains` |

---

## 13. Architecture decision records

Convention (none existed): `docs/adr/NNNN-title.md` with Status, Context, Decision, Alternatives, Consequences (the records below are condensed; M1.11 expands them into files). Four records; other decisions live in this document.

**ADR-001: `StateGraph` with `Send` fan-out, bounded agents, `max_concurrency` as the per-query cap.** One graph; the dispatcher route returns `Send` objects; workers append to a reduced `agent_results`. Agents are pipelines with no tools; per-step `asyncio.timeout` (after the gate permit), in-node retries, no node-level timeout, no checkpointer. *Alternatives:* one node with `asyncio.gather` (hides agents from traces); a prebuilt tool-calling supervisor (LLM-controlled flow, unbounded cost, larger injection surface); `RetryPolicy` alone (§4.5 note). *Consequences:* explicit, testable graph; a raising branch discards its super-step, so workers return failure results; `max_concurrency` throttling is observed (S1a) not documented, so a test guards it and a per-query semaphore is the fallback; multi-hop questions rely on the [M2.2] rewrite loop.

**ADR-002: Own loader interface, deterministic IDs, SQLite manifest.** The current LangChain docs say the classic `langchain-community` PDF, text and JSON loaders should not be used for new work, and we need uniform limits, typed errors and idempotent re-ingest. `DocumentLoader` returns `RawDocument`; built-ins use `pypdf`, `python-docx`, `beautifulsoup4`, stdlib and `datasets`; `LangChainLoaderAdapter` and config plugins cover the rest; content-derived chunk IDs plus a manifest with `source_json` give skip, replace, delete, prune, gc. *Alternatives:* `UnstructuredLoader` or Docling for everything (heavy system dependencies); LangChain's `index()` with `RecordManager` (API not checked; we also need per-document fingerprints and listing). *Consequences:* about 8 small loaders and about 300 lines of manifest logic that we own and test.

**ADR-003: Chroma as default store behind our own `ChunkStore`, used through the `chromadb` client with precomputed vectors.** Chroma persistent, cosine, one collection (comparison with Qdrant in §6.6); zero-ops start, one writing process. **There is no LangChain `VectorStore` or retriever in this design.** The real reason is the **ungated embed call**: `langchain-chroma`'s `Chroma` embeds documents and queries itself, which would put an embedding provider call inside the store, outside `guarded_call` (no provider gate, no budget check, no per-step timeout, no usage accounting). The raw-distance by-vector score (spike S2b) is a smaller extra point; `clamp(1 - d)` is trivial. *Alternatives:* (1) keep `langchain-chroma` and pass it an `Embeddings` wrapper that routes through `guarded_call`: it works and keeps the `VectorStore` and retriever interfaces and automatic upsert batching, but hides gate, budget and timeout inside a sync-or-async callback chain and still needs the score fix; rejected for transparency, revisit if we want LangChain retrievers; (2) a Qdrant server (deferred, §6.6). *Consequences:* the adapter owns what the library used to hide: filter translation (`{}` → none, several keys → `$and`), upsert and delete slicing by `client.get_max_batch_size()` (5461), the collection-name rule, and reading the space from `collection.configuration`; each is covered by a contract test (M1.7). Switching stores means implementing `ChunkStore` and running `rag ingest --reindex`; LangChain still supplies models, embeddings, splitters, documents and loaders, and LangGraph runs the graph.

**ADR-004: Thin vertical slice first; degrade gracefully instead of discarding paid work.** *Context:* the repo owner found the plan too large for a first milestone and objected that a hard timeout threw away every earlier LLM call. *Decision:* Milestone 1 ships ingest (text/Markdown, PDF, HF), the dispatcher with `max_concurrency`, one agent type and the synthesizer, without provider gate, rewrite loop, config fingerprints, SQLite manifest or lock; each heavy feature has a build trigger (§1.2). A soft deadline synthesizes from the evidence collected; the hard deadline and a failing synthesizer return an extractive fallback built from `RunContext.progress`, a plain list that survives graph cancellation. *Alternatives:* a LangGraph checkpointer to recover state after cancellation (adds persistence and a dependency surface for one list); per-node timeouts (count queue wait, S1b). *Consequences:* one more result mode (`answer_mode`, `deadline_hit`) to document and test; extractive text is excerpts, not an answer (R10); M1 trades manifest-level change detection for a database-free ingest (R11); predictive rewrite skipping waits for evidence (M3).

---

## 14. Repository layout

Files marked **[M2]** are created by the Milestone 2 task named in §15; everything else is Milestone 1.

```
langchain-chatboot/
├── README.md (exists)  pyproject.toml  uv.lock  .env.example  .gitignore  .github/workflows/ci.yml
├── config/config.example.yaml     eval/datasets/fixture.jsonl [M2.7]
├── docs/{PLAN.md,MILESTONE2.md,README.md,SPIKE_RESULTS.md}   docs/reviews/REVIEW{1,2,3}.md   docs/adr/{0001,0002,0003,0004}-*.md
├── spikes/{README.md,run_all.sh,spike_*.py}
├── src/agentic_rag/
│   ├── __init__.py  errors.py  types.py  llm.py  runtime.py  app.py  cli.py
│   ├── config/{schema,loading}.py
│   ├── ingestion/{ids,splitting,registry,security,pipeline}.py   ingestion/manifest.py [M2.3]
│   ├── ingestion/loaders/{base,text,pdf,hf_dataset,langchain_adapter}.py
│   ├── ingestion/loaders/{docx,html,csv_,json_,unstructured_fallback}.py [M2.4]
│   ├── store/{base,chroma}.py
│   ├── graph/{state,schemas,prompts,planning,routing,build,run}.py
│   ├── graph/nodes/{dispatcher,retrieval_agent,aggregate,synthesizer}.py   graph/nodes/{grader,rewriter}.py [M2.2]
│   ├── observability/logging.py   observability/tracing.py [M2.6]
│   └── eval/{runner,metrics}.py [M2.7]
└── tests/{fakes.py,conftest.py,fixtures/,unit/,contract/,integration/,cli/,live/}
```

Layering (`test_layers_do_not_import_upward`): a package may import only packages **earlier** in this order: `errors`, `types`, `config`, `observability`, `runtime`, `llm`, `store`, `ingestion`, `graph`, `app`, `eval`, `cli`. So `runtime` may use `config`, `errors`, `types`, `observability`; `llm` may use `config`, `errors`; `ingestion` and `store` receive embeddings and the gate by injection (they may import `runtime`, not `llm`); `graph` imports `store`, `runtime`, `llm` types and `observability`; `eval` drives `RagApp`; only `cli` imports `eval` and `app`.

---

## 15. Phased task breakdown

Dependency order. "Done" = the listed tests pass and ruff and mypy are clean for touched modules. A task also owns the tests of the §9 and §12 rows whose Task column names it ("+rows" below); only tests that are not in those tables are spelled out here. Versions are pinned to the spike set (§16.2) with next-major upper bounds. **Milestone 1 is a complete, shippable slice; no M1 task depends on an M2 task.**

# Milestone 1: thin vertical slice

**Milestone acceptance (all must hold before M2 starts):**
1. `rag ingest tests/fixtures/corpus --chunk-size 500 --chunk-overlap 50` ingests the Markdown, text and PDF fixtures with the default config; a second run makes zero embedding calls and zero store writes (G6).
2. `rag ingest --hf ORG/NAME --hf-limit 200` works through the real `datasets` iterable API in the contract test (fake `load_dataset_fn` over `Dataset.from_dict(...).to_iterable_dataset()`); one real small public dataset is checked in the live tier.
3. `rag query` returns an answer with citations that resolve to stored chunks, for N = 1 and N = 4, and peak concurrent agents never exceeds N for N in {1, 2, 4, 8}.
4. The soft-deadline and hard-deadline tests (F14, F15) pass with the pass criteria in M1.10.
5. All non-live tests pass offline on Python 3.11 and 3.12 in CI; `test_every_section9_test_exists` is green for the M1 rows.

### M1.0 Skeleton, CI, errors, shared types

Files: `pyproject.toml`, `.gitignore`, `.env.example`, `README.md` (extend the existing file with a quick-start stub), `.github/workflows/ci.yml`, `src/agentic_rag/{__init__,errors,types}.py`, `tests/conftest.py`, `tests/fakes.py`.
- Deps: the packages of §16.2 with `>=` lower bounds and next-major upper bounds (`chromadb>=1.5,<2`, not `langchain-chroma`), plus `pyyaml`, `typer`, `structlog`. Extras: `openai` (`langchain-openai>=1.8`), `anthropic`, `local-embeddings` (`langchain-huggingface>=1.3`), `spikes` (`langchain-chroma`). Dev: `pytest`, `pytest-asyncio`, `pytest-cov`, `ruff`, `mypy`, `reportlab`, `pip-audit`. [M2] adds `filelock`, `beautifulsoup4`, `tiktoken`.
- `errors.py`: `RagError(Exception)` with `code: ClassVar[str]`, `__init__(message, *, details=None)`, `to_payload()`; one subclass per code of §8 (including `BudgetExceeded`, `UpstreamModelError`); `ERROR_CODES`. `types.py`: the shared types of §8, §4.4.
- CI: Python 3.11 and 3.12; `uv sync`, ruff, mypy, `pytest -m "not live" --cov --cov-fail-under=85`, `pip-audit`; a `spikes` job runs `uv run --extra spikes spikes/run_all.sh out/` and fails on a non-zero exit.
- Tests: `test_package_imports`, `test_layers_do_not_import_upward`, `test_error_payload_shape`, `test_every_documented_code_exists`. Acceptance: CI green on 3.11 and 3.12; the spike job reproduces the S1a, S1b, S1c and S3 lines of `docs/SPIKE_RESULTS.md` on the locked versions. **M1.7 and M1.10 do not start until it does**; a failing item needs an ADR amendment first.

### M1.1 Configuration

Files: `config/schema.py`, `config/loading.py`, `config/config.example.yaml` (the M1 keys of §7.2). `AppConfig(BaseSettings)` with `extra="forbid"`; `validate_chunking(c)`; `effective_chunking(cfg, run: ChunkingOverrides | None) -> ChunkingSection`; `validate_runtime(cfg) -> list[str]` (§5.4 errors raise `CONFIG_INVALID`, warnings are returned); `load_config(path=None, *, cli_overrides=None, env=None) -> AppConfig`; `redacted_dump(cfg) -> dict`.
Tests, `tests/unit/test_config.py`: `test_example_config_validates`, `test_chunk_overlap_max_half_of_size`, `test_run_value_beats_base`, `test_embedding_timeout_fits_step_timeout_and_no_client_retries`, `test_filter_keys_must_be_whitelisted`, `test_data_dir_and_allowed_roots_must_not_overlap_either_way`, `test_every_config_field_is_referenced`; loading: `test_env_overrides_yaml`, `test_cli_overrides_env`, `test_secret_value_pattern_rejected`, `test_missing_config_file_uses_defaults`, `test_env_json_list_parsed`, `test_config_show_redacts_secrets`; +rows F7, F16, X6 (config part).
Acceptance: every rule of §6.2 and §7.3 that exists in M1 has a failing-input test; `details.field` is the dotted path; `RAG_AGENTS__MAX_CONCURRENT_AGENTS=8` gives 8; a YAML `openai_api_key:` fails naming the key, never echoing the value. **Startup-check pass criteria:** with defaults `validate_runtime` returns no warning (70.5 s <= 100 s); with `agent_max_attempts=4, agent_timeout_s=20` it returns a warning containing "other queries"; with `soft_deadline_s=150` it raises `CONFIG_INVALID` naming `limits.soft_deadline_s`.

### M1.2 Model factory, runtime, logging

Files: `llm.py` (`ChatModelSet` with `dispatcher`, `synthesizer`; `build_chat_models(cfg)` via `init_chat_model(spec.model, temperature=, max_tokens=, timeout=, max_retries=)`; `build_embeddings(cfg)` via `init_embeddings`), `runtime.py` (`UsageTracker`, `Deadline`, `RunContext`, `guarded_call`, `run_with_policy`, `is_transient`, all as in §5.2 and §5.5; `gates=None` in M1), `observability/logging.py` (`configure_logging(cfg)`, `question_sha8(q)`; structlog fields `ts, level, event, request_id, node, task_id, attempt, latency_ms, status, error_code`).
Tests: `test_each_role_gets_its_own_spec`, `test_missing_provider_package_gives_config_invalid_with_install_hint`, `test_usage_tracker_sums_across_parallel_calls`, `test_budget_rechecked_after_gate_permit`, `test_embedding_tokens_estimated_and_counted`, `test_callback_exception_does_not_break_call`, `test_guarded_call_timeout_raises_timeout_error`, `test_deadline_soft_and_hard_with_fake_clock`, `test_run_with_policy_success_first_try`, `test_retries_transient_then_succeeds`, `test_timeout_marks_timeout_after_attempts`, `test_backoff_schedule_and_jitter_bounds`, `test_cancellation_propagates_not_retried`, `test_budget_exceeded_propagates`, `test_is_transient_classification`, `test_logs_are_json_with_request_id`; +rows X5 (`test_budget_exceeded_raises_before_next_call`), F9 (`test_no_retry_on_auth_error`).
Acceptance: no network; the missing-extra error names the extra; `run_with_policy` uses an injected `sleep`, no real waiting; `estimated_cost_usd` is always `null` in M1.

### M1.3 IDs, path security, splitting

Files: `ingestion/ids.py` (§6.3), `ingestion/security.py` (`ensure_data_dir(path)` creating mode 0700, `resolve_under_roots(raw, roots, *, follow_symlinks) -> Path`, `check_no_overlap(data_dir, roots)`), `ingestion/splitting.py` (`split_document(doc, *, doc_id, chunking, max_chunks) -> list[Chunk]` with `RecursiveCharacterTextSplitter`).
Tests: `test_doc_id_stable`, `test_chunk_id_changes_with_text`, `test_chunk_ids_deterministic_across_runs`, `test_recursive_respects_chunk_size`, `test_overlap_applied`, `test_too_many_chunks_error`, `test_page_locator_copied_to_chunks`; +rows X2, X8 (`test_data_dir_permissions_0700`), F8 (path and overlap tests), F19 (splitting tests).
Acceptance: no chunk exceeds `chunk_size` on any fixture; chunks never span pages; `start_index` is present.

### M1.4 Loaders A: text/Markdown, PDF, registry

Files: `ingestion/loaders/{base,text,pdf}.py`, `ingestion/registry.py`, `tests/fixtures/make_fixtures.py` (good, image-only, encrypted, truncated and empty PDFs; text and Markdown files; a PNG named `.pdf`).
Tests: `test_markdown_stays_raw`, `test_pdf_text_pages`, `test_pdf_encrypted_with_password_env`, `test_resolve_by_extension`, `test_resolve_by_explicit_loader`; +rows F1, F2, F3, F4 (M1), X3 (`test_pdf_too_many_pages`, `test_extension_content_mismatch_fails`).
Acceptance: pages are 1-based in chunk metadata; stable `doc_key`s; only typed `RagError`s escape a loader; the unknown-extension error lists the supported extensions.

### M1.5 Hugging Face dataset loader (second ingest step)

Files: `ingestion/loaders/hf_dataset.py`: `HuggingFaceDatasetLoader(load_dataset_fn=None)`, `load(source, limits)`, `validate_hf_dataset_id(s) -> str`.
Tests: `test_hf_split_must_be_a_name`, `test_hf_max_rows_uses_take`, `test_hf_skip_rows`, `test_hf_real_iterable_dataset_contract`, `test_hf_id_field_makes_stable_doc_keys`; +rows X4, F6.
Acceptance: a 200-row dataset ingests twice and the second run is a no-op (after M1.8); `--hf-limit` uses `.take()`, never slice syntax.

### M1.6 Any other format: plugins and the LangChain adapter

Files: `ingestion/loaders/langchain_adapter.py` (`LangChainLoaderAdapter(name, extensions, factory)`), plugin loading in `registry.py` (`ingest.plugins: ["pkg.mod:Class"]`).
Tests: `test_plugin_must_implement_protocol`; +row F5. Acceptance: a fake `BaseLoader` for an `.xyz` extension ingests end to end and its chunks are searchable.

### M1.7 Chroma store

Files: `store/base.py` (`ChunkStore`, §6.6), `store/chroma.py` (`ChromaChunkStore` over `chromadb`, `build_store(cfg) -> ChunkStore`), `tests/contract/test_chunk_store_contract.py` (parametrised `backends` fixture).
Tests: `test_upsert_idempotent`, `test_upsert_same_id_overwrites_text_and_metadata`, `test_delete_removes`, `test_search_scores_in_unit_interval_sorted_desc`, `test_filter_equality`, `test_filter_empty_and_multi_key` (`{}`, one key and two keys all return results), `test_empty_store_search_returns_empty`, `test_space_is_cosine`, `test_space_read_from_configuration`, `test_search_does_not_block_event_loop`, `test_store_never_calls_an_embedding_function` (the collection is built with an embedding function that raises), `test_upsert_larger_than_max_batch_size` (monkeypatch `get_max_batch_size` to 50 and upsert 120 chunks, plus one slow real run of 5,500 tiny chunks), `test_existing_ids_returns_subset`, `test_ids_for_doc_returns_only_that_document`; +row F17.
Acceptance: `score = clamp(1 - distance, 0, 1)`; the store takes only vectors; filters and batch slicing as in §6.6.

### M1.8 Ingestion pipeline, `rag ingest`, minimal `RagApp`

Files: `ingestion/pipeline.py` (§6.5) with the file walker, `app.py` (`RagApp.build(cfg, *, embeddings=None, chat_models=None, store=None)`, `ingest`), `cli.py` (`ingest`, `config show|validate`).
Tests, `tests/integration/test_pipeline.py`: `test_edited_doc_replaces_stale_chunks`, `test_chunk_size_change_replaces_chunks_without_duplicates`, `test_continue_on_error_collects_failures`, `test_embedding_batches_span_documents` (200 one-chunk documents with `embed_batch_size=64` make 4 embedding calls), `test_store_calls_do_not_block_event_loop`, `test_reset_recreates_collection`; +rows X3 (`test_file_too_large_rejected_before_read`: the walker stats each file and raises `FILE_TOO_LARGE` before any loader opens it; `test_loader_timeout_reports_failure`), X5 (`test_run_limits_abort_before_embedding`), X8 (`test_embedding_mismatch_blocks_run`), F18. CLI, `tests/cli/`: `test_cli_ingest_flags_override_config`, `test_cli_invalid_overlap_exit_2`, `test_cli_ingest_partial_exit_3`, `test_cli_config_validate_ok_and_fail`, `test_cli_hf_flags_build_source`, `test_cli_ingest_without_path_uses_allowed_roots`, `test_cli_ingest_data_inbox_matches_no_path_route`; +row F8 (`test_cli_named_path_outside_allowed_roots_ingests`).
Acceptance: milestone criterion 1; report counts equal store counts; `rag ingest ./data/inbox` and `rag ingest` (no path) ingest the same documents.

### M1.9 Graph pure parts: state, schemas, prompts, planning, extractive answer

Files: `graph/state.py` (§4.4), `graph/schemas.py` (`SubQuestion`, `DispatchPlan`, `AnswerOut`), `graph/prompts.py` (`render_sources(chunks, snippet_chars) -> str` with escaped fences; `DISPATCH_SYSTEM`, `SYNTH_SYSTEM`, each declaring sources as data), `graph/planning.py`:
```python
def normalize_plan(raw, *, question: str, round: int, max_subquestions: int, already_asked: Sequence[str]) -> list[AgentTask]: ...
def merge_context(results: Sequence[AgentResult], *, max_chunks: int, max_tokens: int) -> list[RetrievedChunk]: ...   # round-robin across tasks, then score order, dedupe by chunk_id, stable
def extractive_answer(chunks: Sequence[RetrievedChunk], *, max_chunks: int, snippet_chars: int = 300) -> tuple[str, list[Citation]]: ...
```
Tests: `test_normalize_plan_dedupes_and_trims`, `test_normalize_plan_empty_falls_back_to_question`, `test_normalize_plan_drops_already_asked`, `test_merge_round_robin_then_score_order`, `test_merge_dedupes_and_orders_stably`, `test_merge_respects_chunk_and_token_caps`, `test_sources_are_fenced_and_numbered`; +rows X1 (prompt tests), X5 (`test_normalize_plan_caps_subquestions`), F15 (`test_extractive_answer_is_pure_and_cites_every_excerpt`).
Acceptance: pure functions with no I/O. **Extractive pass criterion:** for 8 input chunks and `max_chunks=5` it returns exactly 5 numbered excerpts `[1]..[5]` in `merge_context` order, each with source and page, `citations[i].chunk_id` is the chunk of excerpt `i+1`, the same input gives the same output, and nothing imports a provider package.

### M1.10 Graph nodes, assembly, run, deadlines

Files: `graph/nodes/{dispatcher,retrieval_agent,aggregate,synthesizer}.py`, `graph/routing.py`, `graph/build.py` (`GraphDeps`, `build_graph(cfg, deps) -> CompiledStateGraph` via `StateGraph(RagState, context_schema=RunContext, input_schema=RagInput, output_schema=RagOutput)`, `add_conditional_edges("dispatcher", route_after_plan, ["retrieval_agent"])`, **no node `timeout=`**), `graph/run.py` (§5.5: `run_query`, `to_query_result`, `extractive_result`). `retrieval_agent_node(task: AgentTaskInput, runtime)` embeds once via `guarded_call`, keeps the vector across retries, searches under `asyncio.timeout(agent_timeout_s)`, all inside `run_with_policy`; it returns `skipped` when `deadline.soft_passed()` and appends its `AgentResult` to `ctx.progress`.
Tests, `test_graph_e2e.py`: `test_dispatcher_uses_normalised_plan`, `test_dispatcher_passthrough_makes_no_llm_call`, `test_agent_result_never_raises`, `test_search_timeout_retry_does_not_re_embed`, `test_agent_top_k_from_query_overrides_config`, `test_aggregate_all_failed_flag`, `test_degraded_flag_sticky`, `test_synth_abstains_without_evidence_no_llm_call`, `test_require_citations_downgrades_to_insufficient`, `test_e2e_answer_with_citations`, `test_graph_mermaid_contains_node_names`, `test_recursion_backstop_maps_to_loop_limit_exceeded`; +rows X1, X6 (`test_logs_never_contain_chunk_text_at_info`), F9, F10, F11, F12, F19 (`test_e2e_empty_store_abstains`). Concurrency, `test_concurrency.py`: `test_peak_concurrency_never_exceeds_n[1,2,4,8]` (counter at node entry and exit, no semaphore in the node), `test_n1_runs_agents_serially`, `test_n1_and_n4_return_same_context_with_deterministic_fakes`, `test_request_max_agents_cannot_exceed_config_cap`; +row F13.
Deadline tests, `test_deadlines.py` (rows F14 and F15; the soft-deadline tests use `FakeClock` and never sleep; the hard-deadline tests use `request_timeout_s=0.3` with a helper that builds the config without `validate_runtime`, because 0.3 s breaks the §5.4 room rule on purpose):
- `test_soft_deadline_skips_unstarted_agents_and_synthesizes_degraded`: N=1, M=4, `soft_deadline_s=100`, the fake store's `search` advances the `FakeClock` by 40 s (embedding by 0), and "passed" means elapsed >= soft. **Pass:** the first 3 agents end `ok` (the third starts at 80 s and ends at 120 s), the 4th ends `skipped`; the synthesizer is called once on those chunks; `degraded` and `soft_deadline_hit` are true; every citation resolves to a collected chunk.
- `test_soft_deadline_with_no_evidence_raises_request_timeout`: the clock is past the soft deadline when the first agent starts. **Pass:** `REQUEST_TIMEOUT` with `details.phase == "soft_deadline"`, no synthesizer call.
- `test_sufficient_run_under_soft_deadline_is_not_degraded`. **Pass:** `degraded` and `soft_deadline_hit` are false.
- `test_hard_deadline_returns_extractive_fallback_with_usage`: the fake synthesizer sleeps 5 s. **Pass:** result within 1 s wall time, `status == "extractive_fallback"`, `answer_mode == "extractive"`, `deadline_hit == "hard"`, `degraded`, 1 to 5 citations that resolve, `usage.llm_calls` equal to the fake provider's call counter at that moment (dispatcher plus embeddings).
- `test_hard_deadline_without_chunks_raises_request_timeout`. **Pass:** `REQUEST_TIMEOUT`.
- `test_synthesizer_error_with_chunks_returns_extractive_fallback` and `test_synthesizer_error_with_no_chunks_is_upstream_model_error`.
- `test_budget_exceeded_in_synthesizer_returns_extractive_fallback`. **Pass:** extractive result and the provider-call counter is unchanged by building it.
- `test_extractive_fallback_makes_no_provider_call` (counters on the fake chat model and embeddings do not move) and `test_extractive_fallback_disabled_raises_original_error`.
Acceptance: milestone criteria 3 and 4; with M=6 and a 50 ms store the observed peak is `min(N, 6)` and never above N.

### M1.11 `rag query`, README, ADR files, ledger gate

Files: `app.py` (adds `query`), `cli.py` (`query`), `README.md` quick start, `docs/adr/000{1,2,3,4}-*.md` (expanded from §13), `tests/unit/test_plan_ledger.py`.
Tests: `test_cli_query_json_shape`, `test_cli_query_max_agents_flag`, `test_cli_query_top_k_flag_reaches_agents`, `test_cli_query_error_exit_4_and_error_shape`, `test_cli_query_extractive_fallback_exits_0`, `test_app_build_accepts_injected_fakes`, `test_question_longer_than_max_question_chars_rejected`, `test_m1_quick_start_end_to_end` (CLI runner: ingest the fixture corpus with fakes, then query); +row X9 (`test_filter_key_not_whitelisted_rejected`); `test_every_section9_test_exists` (G8: parses the "Tests" tables of §9 and §12 of `docs/PLAN.md` and fails if a test named in a row whose Task starts with `M1.` is not defined under `tests/`).
Acceptance: `rag query --json` validates against `QueryResult`; the README quick start (`rag ingest tests/fixtures/corpus`, then `rag query ...`) works from a clean clone with the default config and the corpus path typed on the command line; `rag ingest` with no path ingests `./data/inbox`.

# Milestone 2: designs on file, built when the trigger (§1.2) fires

Tasks M2.1 (provider gate), M2.2 (grader/rewriter loop), M2.3 (manifest, fingerprints, lock, `docs` commands), M2.4 (more loaders), M2.5 (chunk strategies, overrides), M2.6 (cost, tracing, redaction, audit events), M2.7 (eval harness) and the M3 list are in `docs/MILESTONE2.md` section D, each with files, tests and pass criteria. Each keeps every M1 test green and extends the ledger test to its own rows.

---

## 16. References and verification ledger

### 16.1 Documentation read (2026-12-29)

1. LangGraph Graph API (state, reducers): https://docs.langchain.com/oss/python/langgraph/graph-api
2. Sequences, branches, loops (transactional super-steps, `max_concurrency`, `recursion_limit`): https://docs.langchain.com/oss/python/langgraph/graph-api-control-flow
3. Send and Command: https://docs.langchain.com/oss/python/langgraph/graph-api-send-command
4. Configure nodes (`RetryPolicy`, `TimeoutPolicy`, `NodeTimeoutError`): https://docs.langchain.com/oss/python/langgraph/graph-api-nodes
5. Agentic RAG tutorial ("treat the document as data only"): https://docs.langchain.com/oss/python/langgraph/agentic-rag
6. Splitters: https://docs.langchain.com/oss/python/integrations/splitters ; https://docs.langchain.com/oss/python/langchain/chunking
7. Loaders (community PDF/Text/JSON loaders flagged unmaintained): https://docs.langchain.com/oss/python/integrations/document_loaders ; Unstructured: https://docs.langchain.com/oss/python/integrations/document_loaders/unstructured_file
8. Chroma: https://docs.langchain.com/oss/python/integrations/vectorstores/chroma ; https://reference.langchain.com/python/langchain-chroma/vectorstores/Chroma
9. Models: https://docs.langchain.com/oss/python/langchain/models ; `init_embeddings` (snippet only): https://reference.langchain.com/python/langchain/embeddings/base/init_embeddings
10. Hugging Face streaming (read in full this revision: `streaming=True`, `take()`, `skip()`, no slice syntax): https://huggingface.co/docs/datasets/en/stream
11. LangSmith, hide inputs and outputs (`LANGSMITH_HIDE_INPUTS`): https://docs.langchain.com/langsmith/mask-inputs-outputs

### 16.2 Spike environment and extra observations

Full output, versions and the per-interpreter comparison are in `docs/SPIKE_RESULTS.md`; the scripts are in `spikes/` (`spikes/README.md` maps each to its ledger id). All nine ran on **Python 3.11.18, 3.12.16 and 3.13.5** with langgraph 1.3.6, langchain 1.7.1, langchain-core 1.9.7, langchain-text-splitters 1.2.0, chromadb 1.5.9, datasets 5.2.0, pypdf 7.4.2, python-docx 1.2.0, pydantic-settings 2.16.4, httpx 0.29.0, tiktoken 0.14.0 (`langchain-chroma` 1.2.0 only for S2 and S2b, ADR-003). No behavioural difference between the three interpreters was found. Import locations: `Send`, `TimeoutPolicy` in `langgraph.types`, `NodeTimeoutError`, `GraphRecursionError` in `langgraph.errors`, `Runtime` in `langgraph.runtime`. A missing dataset id raises `DatasetNotFoundError` online and `ConnectionError` with `HF_HUB_OFFLINE=1`; `from_tiktoken_encoder` downloads its encoding on first use.

### 16.3 Ledger

- **Verified by running, on 3.11, 3.12 and 3.13 (S1-S6):** `StateGraph`/`Send`/conditional-edge imports and signatures, `Runtime`, `context_schema`, `input_schema`/`output_schema`, `ainvoke(context=)`, `draw_mermaid`; `max_concurrency` throttling `Send` and node timeouts counting queue wait (both observed on langgraph 1.3.6; the docs state neither); super-step count (S1e: minimum `recursion_limit` is `4R+6` for R = 0, 1, 2, 5, also measured by review 2 on 3.14); Chroma overwrite, delete, filter, `where` forms, batch limit, collection-name rule and silent space behaviour, both through `langchain-chroma` (S2) and directly through `chromadb` with precomputed vectors (S2b, S2c); HF `take`/`skip`, slice failure and the local-path hazard; splitters, markdown headers, fakes, pypdf and python-docx errors, YAML settings precedence, callback `raise_error` semantics.
- **Imports verified, real calls unverified:** `init_chat_model`, `init_embeddings`. **Verify at implementation (S7, live, needs keys):** `with_structured_output(PydanticModel)` on real providers, real `usage_metadata`, real rate-limit exception attributes, whether `RetryPolicy` can replace `run_with_policy`.
- **Verify at implementation:** `LANGSMITH_PROJECT` env name (`LANGSMITH_TRACING`, `LANGSMITH_API_KEY` seen in ref 5; `LANGSMITH_HIDE_INPUTS` in ref 11) [M2.6].
- **Not run or not verified (optional or deferred):** Python 3.14 (reviewer only), `UnstructuredLoader`, httpx IP pinning, Qdrant capabilities, the real Hugging Face Hub beyond a missing-id lookup, the rendered look of the Mermaid diagrams (they parse, per review 3).

---

## 17. Risks, decisions and open questions

| # | Risk (likelihood / impact) | Mitigation |
|---|---|---|
| R1 | LangChain/LangGraph APIs change again (high / medium) | Version ranges and lockfile; our own interfaces (`ChunkStore`, `DocumentLoader`, `llm.py`); the `spikes` CI job re-runs the spike scripts, weekly against latest |
| R2 | `max_concurrency` stops throttling `Send` (low / medium) | Guard test `test_peak_concurrency_never_exceeds_n`; per-query semaphore fallback |
| R3 | Cost: M1 makes at least 2 chat calls per query (dispatcher, synthesizer) plus embeddings; the M2 loop adds 2 per rewrite round (high / medium) | Token budget, `passthrough`, small models for non-synthesis roles; cost budget [M2.6] |
| R4 | Thread-based loader timeouts cannot kill a stuck parser (medium / medium) | Size and page caps; failure reported, run continues; process isolation deferred |
| R5 | Grader inconsistency [M2.2] (medium / medium) | Loop cap, duplicate filter, deterministic floor, grader-error fallback |
| R6 | Prompt injection partly succeeds (medium / medium) | Defence in depth (§9); no tools, so the worst case is manipulated answer text; live injection rows |
| R7 | Chroma single-writer and scale limits (low / medium) | Documented single writer; lock [M2.3]; contract tests ready for Qdrant |
| R8 | Per-page chunking cuts context at page breaks (medium / low) | Accepted; revisit with eval data |
| R9 | Provider outage or model deprecation (medium / high) | Retries, clear errors, model IDs only in config; extractive fallback when a provider fails mid-query |
| R10 | The extractive fallback is excerpts, not an answer (medium / low) | It is labelled (`answer_mode=extractive`, `degraded`), cites its sources and costs nothing; the soft deadline keeps it rare |
| R11 | M1 has no manifest: changes that do not alter chunk text (loader options) are not detected, and two concurrent ingests are unsupported (medium / low) | Documented; `rag ingest --reset`; triggers for M2.3 in §1.2 |

### 17.1 Decisions (to be recorded from the repo owner's answers)

Answers go in the "Recorded answer" column in a follow-up commit; "Default until answered" is what the plan assumes and what Milestone 1 builds.

| # | Decision | Gates | Default until answered | Recorded answer |
|---|---|---|---|---|
| D1 | Default chat and embedding provider (hosted OpenAI, another hosted provider, or a local stack) | M1.2 default models, API-key docs, `local-embeddings` extra | OpenAI chat and embeddings (A2, A3); `init_chat_model` keeps it a config change | (not yet answered) |
| D2 | Scanned PDFs: is OCR required? | M2.4 follow-up (an OCR loader); not M1 | No: scanned PDFs fail with `PDF_NO_TEXT` and a hint | (not yet answered) |
| D3 | HTTP API: wanted soon, with per-user auth? | M3; not M1 | No: library and CLI only; contract reserved in §8 | (not yet answered) |
| D4 | May document text be sent to third-party LLM and embedding providers? | Whether local models become mandatory in M1.2 and when PII redaction (X7) moves up | Yes, with the risk documented in the README (X7) | (not yet answered) |

### 17.2 Other open questions

None of these blocks Milestone 1; each says what it tunes.
1. Expected corpus size and largest file? Sets the `ingest.*` limit defaults (plan assumes up to 500k chunks and 50 MiB files) and the M2.3 trigger.
2. Is multi-turn chat needed? The plan is single-turn.
3. Which Hugging Face datasets first, and are any private (`HF_TOKEN`)? Affects the M1.5 live test and the pinned revision.
4. Is URL fetching needed? It stays deferred with the SSRF notes in §1.2.
5. Licence and repo conventions? Acceptable cost per query and per ingest run (sets real `limits.*` and the M2.6 trigger)?

---

## Appendix A. Review finding ids

Review findings are cited in this plan as `R<round>-<id>`. The records are in `docs/reviews/` (`REVIEW1.md` section 2 "Findings", `REVIEW2.md` section 4, `REVIEW3.md` section 4). Review ids restart each round, hence the prefix.

| Id | Finding (short) | Resolution in this plan |
|---|---|---|
| R1-B1 | Node-level timeout contradicted crash isolation | No node `TimeoutPolicy` (S1b), §5.2 |
| R1-B2 | Secret-key regex rejected the shipped example | Whole-name rule plus value patterns, §7.1 |
| R1-M1 | "N agents" is per request, not per process | Per-query `max_concurrency`, §5.1; process-wide gate [M2.1] |
| R1-M2 | Gate wait sat inside the attempt timeout | Timeout starts after the permit, §5.2, §5.6 |
| R1-M3 | CLI ingest and a service would write the same files | Single writer documented; lock [M2.3], §6.6 |
| R1-M4 | Fingerprints incomplete | `config_fingerprint` [M2.3], §6.4 |
| R1-M5 | Chunk override precedence undefined | Precedence and unit-change rule, §6.2 (overrides [M2.5]) |
| R1-M6 | Grading path underspecified | `local_grading` off by default, relevant-chunk floor [M2.2], §4 |
| R1-M7 | Budgets weaker than claimed | Explicit budgets in `guarded_call`, §10 |
| R1-M8 | HF loader took an arbitrary dataset string | Id validation, `.take()`, §6.1.1 |
| R1-M9 | Over-engineering | Cut line, §1.2 (tightened into milestones after the PR review) |
| R1-M10 | No early spike | `spikes/`, `docs/SPIKE_RESULTS.md`, gate in M1.0 |
| R1-M11 | Disaster-recovery claim unbacked | `source_json` and `--reindex` [M2.3], §6.6 |
| R1-m1..m22 | Minor findings | Listed in `REVIEW1.md`; resolved in the sections they name. **R1-m19** (retry duplication): `run_with_policy` kept, §4.5 |
| R2-MJ1 | Provider-gate ownership contradictory | `guarded_call` is the single owner, §5.2, §5.6 |
| R2-MJ2 | Default `allowed_roots` contradicted the quick start | A path typed on the CLI is trusted, §6.1 |
| R2-MJ3 | Observability and hardening had no owning task | M1.2 (logging), M2.6 (tracing, audit), ledger test in M1.11 |
| R3-M1 | Chroma rejects `where={}` and multi-key filters | Filter translation, §6.6, M1.7 |
| R3-M2 | Chroma batch limit of 5461 | Sliced upserts and deletes, §6.6, M1.7 |
| R3-M3 | Worst-case check did not cover the critical path | Restated again after the PR review (soft-deadline comparison, gate term), §5.4, §5.6 |
| R3-M4 | `data_dir` overlap rule contradicted the defaults | Symmetric rule, defaults `./.rag_data` and `./data/inbox`, §6.1 |
| R3-M5 | Task order and layering | §14 layering, §15 order (M1 tasks depend only on earlier M1 tasks) |
