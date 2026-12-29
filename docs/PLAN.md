# Agentic RAG with LangChain + LangGraph: Design and Implementation Plan (v4)

| | |
|---|---|
| Repo | `github.com/hossainshakhawat/langchain-chatboot` (empty at time of writing) |
| Status | v4, revised after independent reviews 1-3 (all Approve with changes). Earlier versions: `PLAN_v1.md`, `PLAN_v2.md`, `PLAN_v3.md` |
| Date | 2026-12-29 |
| Target | Python 3.11+, LangChain 1.x, LangGraph 1.x |
| Deliverable path | `docs/PLAN.md` |

**Scope.** The first milestone is a **library plus CLI**: ingest from files and Hugging Face, answer questions with a dispatcher and N concurrent retrieval agents. The HTTP API, URL loader, metrics, PII redaction and the larger eval suite are in the Deferred list (§1.2), each with the design notes needed to add it later.

**How to read.** §1-3 what and why. §4-6 the design (graph, concurrency, ingestion). §7 config. §8 CLI/Python contract. §9-11 security, observability, evaluation. §12 testing. §13 ADRs. §14 layout. §15 tasks. §16 references and the verification ledger, including **spike results run on 2026-12-29**. §17 risks and open questions.


## Changes since reviews

### Round 1 (review 1)

B1, B2, M1-M11 and m1-m22 were resolved in v2 (details in `PLAN_v2.md`): no node `TimeoutPolicy` (S1b); whole-name secret rule; per-query `max_concurrency` (S1a); data-dir lock; per-document `config_fingerprint`; explicit budgets; HF id validation and `.take()`; the §1.2 cut line; the T0.2 spike gate; `source_json`, prune and gc. **m19 not changed**: `run_with_policy` stays (S7 may simplify it).

### Round 2 (review 2, no blockers)

Details in `PLAN_v3.md`'s table. In short: **MJ1** `guarded_call` became the single owner of the provider gate (taken per provider call, timeout starts after the permit), `run_with_policy` lost `gate` and `timeout_s`, the store takes precomputed vectors so no gate is held across a search, saturation test at `provider_max_concurrent_calls=1`. **MJ2** a path typed on the CLI is trusted (`Source.trusted_root`); `allowed_roots` governs other sources. **MJ3** T3.5 owns logging, tracing, audit events and the orphaned §9 tests. Minors: shared types defined, `AgentTaskInput`, `top_k` path, layering order, HF embedding batches span documents, S1e measured (`4R+6`), `trust_remote_code` wording.

### Round 3 (review 3, no blockers)

| Finding | What changed |
|---|---|
| M1 | Chroma adapter translates the filter: `{}`/`None` → no `where`, one key → itself, several → `$and` (the default `retrieval.filter: {}` used to fail every query, spike S2c). `test_filter_empty_and_multi_key` (§6.6, T2.6) |
| M2 | `upsert` and `delete` slice by `client.get_max_batch_size()` (5461); documents up to `max_chunks_per_document` (10000) now work. `test_upsert_larger_than_max_batch_size` (monkeypatched limit plus one real 5,500-chunk run) (§6.6, T2.6) |
| M3 | §5.4 startup check covers the **full critical path** (dispatcher + round + grader + synthesizer, extra rounds reported), honest backoff (`attempts-1` waits), and says 40.5 s is the retrieval-round bound. Defaults changed to make it pass: `max_subquestions` 6 → 4, `request_timeout_s` 120 → 180 (worst case 160.5 s). The soft deadline is now **predictive**: the grader skips a rewrite that would not fit (`rewrite_deadline_fraction` replaced by `rewrite_margin_s`); `degraded` only when a needed rewrite is skipped; `round_started_at`/`last_round_s` state; `test_fake_clock_55s_rounds_skip_rewrite_and_synthesize_degraded` and its 20 s twin |
| M4 | The overlap rule is symmetric and applies to named paths, `allowed_roots` entries and API sources. Default `data_dir` is now `./.rag_data`, inbox stays `./data/inbox`, so `rag ingest ./data/inbox` equals the no-path route. `test_default_data_dir_and_allowed_roots_do_not_overlap`, `test_data_dir_and_allowed_roots_must_not_overlap_either_way`, `test_cli_ingest_data_inbox_matches_no_path_route` |
| M5 | Minimal `RagApp` (build, ingest, docs) moves to T2.9, T4.1 adds `query`; `Chunk` and `ScoredChunk` moved to `types.py`; `RunContext` moved to `runtime.py`; `run_with_policy` moved to `runtime.py` (T1.3) because ingestion needs it before the graph exists; T3.2 is now the pure `graph/planning.py` (`normalize_plan`, `merge_context`); `test_every_section9_test_exists` moved to the final task T4.3 |
| Minors | Budget re-checked after the gate permit (`test_budget_rechecked_after_gate_permit`); table of which timeout each caller passes and that client `timeout`/`max_retries` must fit inside the step timeout (validated); query vector kept across retries (`test_search_timeout_retry_does_not_re_embed`); collection-name rule in §7.3; `space()` read from `collection.configuration`; spike-only `spikes` extra for the `langchain_chroma` scripts; store calls via `to_thread` in the pipeline; `test_file_too_large_rejected_before_read` owned by T2.8; ADR-003 gets Alternatives and Consequences and says plainly there is no LangChain `VectorStore` any more and that the ungated embed call is the real reason |

---

## 1. Goals and non-goals

### 1.1 Goals

| # | Goal | Measurable outcome |
|---|---|---|
| G1 | Answer questions over a private corpus with cited sources, via a multi-agent agentic RAG flow on LangGraph | `rag query` returns `citations[]` that all resolve to stored chunks (validity 100% in eval) |
| G2 | A **dispatcher** fans a question out to **N concurrent retrieval agents** per query. N = `agents.max_concurrent_agents`, 1-16, default 4 | Peak concurrent agents <= N for N in {1, 2, 4, 8} |
| G3 | Ingest **Hugging Face datasets, PDF, DOCX, TXT/MD, HTML, CSV, JSON/JSONL**, and any other format through a loader plugin | Fixture test per built-in. Unknown formats use `text_fallback`, a plugin, or fail with `UNSUPPORTED_FORMAT` |
| G4 | **Configurable chunking** (size, overlap, strategy recursive/token/markdown), validated | Invalid combinations fail with `CONFIG_INVALID`. Changing settings and re-ingesting leaves no duplicates |
| G5 | Grader/rewriter loop with a hard cap | Rounds never exceed `loop.max_rewrite_rounds` |
| G6 | Idempotent re-ingestion | Second ingest of an unchanged corpus: zero store writes, zero embedding calls |
| G7 | One config schema, YAML plus env override | Every config field is read by code (meta-test) |
| G8 | Safe by default | Each §9 mitigation has a named test |

### 1.2 Non-goals and deferred (the cut line)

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

**Functional.** FR1 query returns `answer, citations, status, degraded, usage`. FR2 dispatcher splits into 1..`max_subquestions` sub-questions. FR3 **per query**, at most `min(request max_agents, agents.max_concurrent_agents)` agents run at once; queries in one process share only the provider gate. FR4 each agent attempt has a timeout, bounded retries with backoff and jitter, and failure isolation. FR5 sufficiency grader plus rewriter loop up to `max_rewrite_rounds`. FR6 synthesizer answers only from retrieved chunks, cites them, and says when evidence is insufficient. FR7 ingest local files and directories and HF datasets. FR8 loader registry with config-listed plugins. FR9 chunking configurable globally, per extension and per run. FR10 deterministic doc and chunk IDs; edits replace stale chunks. FR11 delete, prune and gc. FR12 CLI and Python API with one error shape `{"error": {"code","message","details"}}`. FR13 per-query token and cost accounting with budgets.

**Non-functional.** NFR1 p95 query latency about 20 s with defaults on a hosted LLM (reported, not gated). NFR2 up to about 500k chunks on one machine. NFR3 all unit and integration tests offline with fake LLMs and embeddings. NFR4 an interrupted ingest is re-runnable. NFR5 ruff and mypy clean on `config`, `graph`, `ingestion`, `store`, `runtime`; coverage >= 85%.

**Assumptions.** A1 small trusted team, CLI or library use on one machine (an HTTP milestone needs real authn/authz). A2 hosted chat provider with an API key, OpenAI by default (local models via `init_chat_model` untested). A3 hosted embeddings by default; local sentence-transformers is an optional extra and becomes the default if offline use is required. A4 mostly text-layer documents (else OCR becomes a task). A5 one writing process at a time, enforced by a lock. A6 documents are untrusted and may contain PII (§9). A7 Python 3.11 floor, CI on 3.11 and 3.12; the spike ran on 3.13. A8 model IDs in examples are placeholders.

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
      RT["runtime: provider gate, usage tracker, budgets"]
    end
    subgraph IngestPath["Ingestion path"]
      SRC["Sources: path, Hugging Face"]
      REG["Loader registry and plugins"]
      SPL["Splitter factory"]
      PIPE["IngestionPipeline: ids, fingerprints, diff, upsert"]
    end
  end
  subgraph Storage["data_dir (write lock)"]
    VS[("Chroma persistent, cosine")]
    MAN[("SQLite manifest")]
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

Components (module paths in §14): **config** (schema, YAML + env + CLI merge); **errors** and **types** (one error hierarchy, shared Pydantic types); **llm** (`init_chat_model`, `init_embeddings`); **runtime** (provider gate, `UsageTracker`, `guarded_call`); **ingestion** (loaders, registry, splitting, ids, manifest, security, pipeline); **store** (`ChunkStore`, Chroma); **graph** (state, nodes, routing, concurrency policy, prompts, `run_query`); **app/cli** (`RagApp` wires everything with injectable fakes; typer commands); **observability**; **eval**.

**Design stance.** Retrieval agents are bounded pipelines (embed, search, optional batched grading), not free-form tool-calling agents. Their only capability is searching the store, which bounds cost and latency and limits what an injected document can do (ADR-001).

---

## 4. The LangGraph state graph

```mermaid
flowchart TD
  S(["START"]) --> D["dispatcher: plan sub-questions"]
  D -->|"Send x M"| A["retrieval_agent (M tasks, at most N at once)"]
  A --> AGG["aggregate: dedupe, rank, trim"]
  AGG -->|"all agents failed"| F(["END: error"])
  AGG -->|"rounds = 0"| SY
  AGG --> GR["grader: sufficient? (no LLM call below the relevant-chunk floor)"]
  GR -->|"sufficient, or round >= max_rewrite_rounds"| SY["synthesizer: answer with citations"]
  GR -->|"insufficient and round < max_rewrite_rounds"| RW["rewriter: new sub-questions"]
  RW -->|"Send x M"| A
  RW -->|"nothing new to ask"| SY
  SY --> E(["END"])
```

### 4.1 Nodes

| Node | Writes | LLM calls | Notes |
|---|---|---|---|
| `dispatcher` | `plan`, `round=0`, `sub_questions_history`, `round_started_at` | 1, or 0 with `dispatcher.strategy: passthrough` | Structured output `DispatchPlan`. Any error falls back to one task with the original question (`degraded`). `normalize_plan` caps and de-duplicates |
| `retrieval_agent` | `agent_results` (append) | 0, or 1 batched call if `agents.local_grading` | Embed, search (via `to_thread`), optional grading. **Never raises** except `BudgetExceeded` and cancellation; returns status ok / failed / timeout |
| `aggregate` | `context`, `all_agents_failed`, `degraded`, `last_round_s` | 0 | §4.2 |
| `grader` | `grade`, `evidence_sufficient`, `stop_rewrite`, `degraded` (only when a needed rewrite is skipped, §5.4) | 1, or 0 when relevant chunks < `loop.min_relevant_chunks` | Ungraded chunks (`relevant=None`) count as relevant. Sees numbered snippets, never chunk IDs |
| `rewriter` | `plan`, `round+1`, history, `round_started_at` | 1 | Code removes sub-questions already asked. Nothing left means go to `synthesizer` |
| `synthesizer` | `answer`, `citations`, `status`, `rounds` | 1, or 0 with `on_insufficient: abstain` | Numbered-source prompt. Code validates `[n]` markers and drops invalid ones |

### 4.2 Behaviour rules

- **Ranking.** Dedupe by `chunk_id` keeping the best score. Pick round-robin across the sub-questions (each in score order) up to `max_context_chunks` and `max_context_tokens`, so no sub-question starves. Final order: score descending, then `chunk_id`.
- **Degraded.** `degraded=true` when any agent ended `failed` or `timeout`, or any fallback fired. Zero `ok` agents ends the query with `ALL_AGENTS_FAILED`.
- **LLM fallbacks after retrieval worked.** Grader error: treat as sufficient (`degraded`). Rewriter error: go to `synthesizer` (`degraded`). Synthesizer error: `UPSTREAM_MODEL_ERROR`.
- **Cap reached with insufficient evidence.** `status=insufficient_evidence`. `on_insufficient: hedge` (default) runs the synthesizer with a hedging prompt ("answer only what the sources support, say what is missing"); `abstain` returns `abstain_message` with no LLM call. An empty context always abstains.
- **`max_rewrite_rounds = 0`.** Graph is built without grader and rewriter; `aggregate` goes to `synthesizer`; `evidence_sufficient` is `null`; `require_citations` decides `status`.
- **`require_citations: true`** turns an answer with no valid `[n]` marker into `insufficient_evidence`.

### 4.3 Loop cap

Logical: `round` increments only in `rewriter`; `route_after_grade` compares it to `max_rewrite_rounds` (R+1 retrieval rounds at most). Backstop: super-steps are `4R+5` (dispatcher; per round agents, aggregate, grader; per rewrite the rewriter; synthesizer). `recursion_limit = 4R+10`. `GraphRecursionError` maps to `LOOP_LIMIT_EXCEEDED` and signals a routing bug.

### 4.4 State schema

```python
# src/agentic_rag/graph/state.py
import operator
from typing import Annotated, Any, Literal, TypedDict
AgentStatus = Literal["ok", "failed", "timeout"]
AnswerStatus = Literal["answered", "insufficient_evidence"]

class ErrorInfo(TypedDict): code: str; message: str; details: dict[str, Any]       # no secrets, no document text
class AgentTask(TypedDict): task_id: str; round: int; index: int; sub_question: str  # task_id = f"{request_id}:{round}:{index}"
class AgentTaskInput(TypedDict):          # the only payload a `Send` worker sees; built by route_after_plan / route_after_rewrite
    task: AgentTask; request_id: str; filters: dict[str, Any] | None; top_k: int   # top_k already resolved: query value or retrieval.top_k
class RetrievedChunk(TypedDict):
    chunk_id: str; doc_id: str; text: str; score: float            # relevance in [0,1], higher is better
    relevant: bool | None                                          # None = ungraded (counts as relevant)
    metadata: dict[str, str | int | float | bool]
class AgentResult(TypedDict):
    task_id: str; round: int; sub_question: str; status: AgentStatus
    chunks: list[RetrievedChunk]; error: ErrorInfo | None; attempts: int; latency_ms: int
class SufficiencyVerdict(TypedDict): sufficient: bool; missing: str; reason: str
class Citation(TypedDict): n: int; chunk_id: str; doc_id: str; source: str; page: int | None; snippet: str   # snippet <= 300 chars

class RagInput(TypedDict): question: str; request_id: str; filters: dict[str, Any] | None; top_k: int | None   # None = retrieval.top_k
class RagOutput(TypedDict):
    answer: str | None; citations: list[Citation]; status: AnswerStatus
    evidence_sufficient: bool | None; rounds: int; degraded: bool; agent_results: list[AgentResult]

class RagState(TypedDict, total=False):        # every field declared once; no inheritance
    question: str; request_id: str; filters: dict[str, Any] | None; top_k: int | None
    plan: list[AgentTask]; round: int                                   # overwritten each round
    sub_questions_history: Annotated[list[str], operator.add]
    agent_results: Annotated[list[AgentResult], operator.add]           # all rounds; filter by .round
    context: list[RetrievedChunk]; all_agents_failed: bool; degraded: bool
    grade: SufficiencyVerdict | None; evidence_sufficient: bool | None; stop_rewrite: bool   # stop_rewrite: a needed rewrite was skipped (§5.4)
    round_started_at: float | None; last_round_s: float | None            # clock readings for the predictive rewrite check (§5.4)
    answer: str | None; citations: list[Citation]; status: AnswerStatus; rounds: int
```

Fields without a reducer are overwritten; `operator.add` appends; parallel update order is not guaranteed; a `Send` worker receives only its payload (docs 1-3). Token usage lives in `UsageTracker`, not in state, and `run_query` adds it to the result. Every writer of `degraded` writes `True` (`test_degraded_flag_sticky`).

### 4.5 Node contracts

`retrieval_agent` always returns an `AgentResult` and re-raises only `BudgetExceeded` and `CancelledError`. One attempt is embed (provider call), search (no gate), and optionally grade (provider call); **each step has its own `agent_timeout_s`, started after that step's gate permit is held**, so one attempt takes at most `(2 + local_grading) * agent_timeout_s` of work and the node at most `attempts * ((2 + local_grading) * agent_timeout_s + retry_max_backoff_s)`. Queue wait (LangGraph slots, provider gate) is **not** part of any of these bounds. `aggregate` is idempotent and order-independent. `grader` and `rewriter` never see chunk IDs. `synthesizer` never emits a citation number it was not given.

**Retry note (m19).** `run_with_policy` is kept over LangGraph's `RetryPolicy` because tests need an injectable clock, crashes must become results, and `BudgetExceeded` must pass through. If spike S7 shows `RetryPolicy(retry_on=...)` plus a final `try/except` is enough, T1.3 may be simplified.

---

## 5. Dispatcher fan-out and concurrency

### 5.1 Model

1. `dispatcher` produces M tasks. `route_after_plan` returns M `Send("retrieval_agent", payload)` objects, which run in one super-step.
2. **Per-query cap = LangGraph `max_concurrency`.** `run_query` passes `config["max_concurrency"] = min(request max_agents or cfg N, cfg N)`. Spike S1a (langgraph 1.3.6): 8 tasks with cap 2 peaked at 2, cap 1 peaked at 1, no cap peaked at 8. No in-node semaphore is needed; `test_peak_concurrency_never_exceeds_n` guards the behaviour, and a per-query semaphore in the node is the documented fallback.
3. **Provider gate (process-wide), single owner.** `Gates.llm = asyncio.Semaphore(agents.provider_max_concurrent_calls)`. **Only `guarded_call` acquires it, once per provider call** (an embedding batch, a chat call), and releases it when that call returns. Nothing else touches the gate: not `run_with_policy`, not nodes, not the Chroma search. So it counts provider calls, not agents, and cannot be taken twice by one task (no self-deadlock).
4. **Sync libraries and the store.** Chroma and pypdf are synchronous. `ChunkStore.search` takes a **precomputed vector** and runs the Chroma call with `asyncio.to_thread`; the agent embeds the query itself through `guarded_call`. So the gate is never held across the search, and the store never calls a provider behind our back (§6.6).
5. `aggregate` runs once after all M tasks finish.

### 5.2 Agent execution policy

```python
# src/agentic_rag/runtime.py  -- the ONLY place the provider gate is acquired
async def guarded_call(tracker: UsageTracker, gates: Gates | None, role: str, fn: Callable[[], Awaitable[T]],
                       *, timeout_s: float | None, est_tokens: int = 0) -> T:
    tracker.check_budget()                                   # cheap early exit
    async with (gates.llm if gates else nullcontext()):      # wait for a permit: NOT covered by timeout_s
        tracker.check_budget()                               # re-check: calls queued behind a full gate may have run out of budget meanwhile
        async with asyncio.timeout(timeout_s):               # starts once the permit is held; TimeoutError is transient
            result = await fn()
    tracker.record(role, result, est_tokens)
    return result

# src/agentic_rag/runtime.py  (T1.3; ingestion needs it before the graph exists) -- retries only; no gate, no timeout of its own
async def run_with_policy(fn: Callable[[], Awaitable[T]], *, max_attempts: int, initial_backoff_s: float,
        max_backoff_s: float, jitter: bool, is_transient: Callable[[BaseException], bool],
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep, rng: random.Random | None = None) -> PolicyOutcome[T]:
    # PolicyOutcome: .value, .attempts, .error, .status in {"ok","failed","timeout"}  ("timeout" = last error was TimeoutError)
```
The agent's `fn` is `embed (guarded_call, timeout_s=agent_timeout_s)` → `search (asyncio.timeout(agent_timeout_s), no gate)` → optional `grade (guarded_call)`. The query vector is **computed once and kept in the closure**, so a retry after a search timeout does not embed (or pay) again (`test_search_timeout_retry_does_not_re_embed`). Because the gate is taken per call inside `guarded_call`, it is already free during search and during retry backoff.

**Which timeout each caller passes** (the value passed to `guarded_call` is the effective bound; client-level settings must fit inside it):

| Caller | `timeout_s` passed | Client-level `timeout` / `max_retries` |
|---|---|---|
| Agent query embedding, agent grade | `agents.agent_timeout_s` | `models.embeddings` and `models.agent_grader`: `timeout_s <= agent_timeout_s` and `max_retries: 0`, validated, because `run_with_policy` owns retries |
| Dispatcher, sufficiency grader, rewriter, synthesizer | `models.<role>.timeout_s` as the total bound for one call | client `timeout` = the same value; any client `max_retries` happen inside it and consume it |
| Ingestion embedding batches | `models.embeddings.timeout_s`, each batch wrapped in `run_with_policy` with the `agents.*` retry settings | `max_retries: 0` |

| Concern | Behaviour |
|---|---|
| Timeout | `agent_timeout_s` per step (provider call or search), counted after the gate permit is held. Gate wait is outside it, so load cannot cause spurious timeouts or retry storms. A timeout is transient |
| Retries | `agent_max_attempts` total attempts of the whole embed→search→grade sequence; delay `min(max_backoff, initial * 2**(attempt-1))`, full jitter if enabled |
| Transient | `TimeoutError`, `httpx.TransportError`, `status_code` or `response.status_code` in {408, 409, 429, 500, 502, 503, 504}, classes named `*RateLimitError`, `*APIConnectionError`, `*APITimeoutError`. 401/403, validation and programming errors fail at once |
| Crash isolation | The node catches `Exception` and returns `AgentResult(status="failed", error=AGENT_CRASH)`, because a raising branch discards the whole super-step (S1c). **`BudgetExceeded` and `CancelledError` are re-raised** |
| Cancellation | `asyncio.timeout(limits.request_timeout_s)` wraps `graph.ainvoke`; on expiry or Ctrl-C pending work is cancelled and `async with` releases gates |
| **No node-level timeout** | S1b: `TimeoutPolicy(run_timeout=0.5)` with N=1 and four 0.3 s tasks raised `NodeTimeoutError` at 0.51 s because queue wait counts. A node timeout would turn normal queueing into a failed query, so none is set |

### 5.3 Backpressure

Tasks beyond N wait inside LangGraph (wait counts against `request_timeout_s` only); calls beyond the provider gate queue FIFO; budgets are checked before every call (`BUDGET_EXCEEDED`); the request deadline raises `REQUEST_TIMEOUT` and cancels pending tasks.

### 5.4 N = 1

Same code path: `max_concurrency=1` runs the M tasks one at a time (S1a), so latency is about the sum of the agents. LangGraph does not guarantee task order, so tests assert "serial" only. With deterministic retrieval (no `local_grading`) and fake embeddings, the merged context is identical for N=1 and N=4. Cheapest mode: `dispatcher.strategy: passthrough` (one task, no dispatcher LLM call).

**Startup checks (full critical path).** Error if `request_timeout_s < agent_timeout_s`. Warning if `N > max_subquestions`. Let `waits = sum(min(retry_max_backoff_s, retry_initial_backoff_s * 2**k) for k in range(agent_max_attempts - 1))` (two attempts contain one wait, not two) and `round = ceil(max_subquestions / N) * (agent_max_attempts * (2 + local_grading) * agent_timeout_s + waits)` (the retrieval-round bound only, **not** the query bound). The worst case without any rewrite is `dispatcher_timeout + round + sufficiency_grader_timeout + synthesizer_timeout` (dispatcher term is 0 with `passthrough`, grader term 0 with R=0). A warning is logged if that exceeds `request_timeout_s`. Each extra round adds `rewriter_timeout + round + sufficiency_grader_timeout`; that is reported but not a warning, because rewrites are admitted only when predicted to fit (below). Defaults (M=4, N=4, so one slot): `waits = 0.5 s`, `round = 1 * (2*2*10 + 0.5) = 40.5 s`; no-rewrite worst case `30 + 40.5 + 30 + 60 = 160.5 s <= 180 s`; each extra round `30 + 40.5 + 30 = 100.5 s`. These are worst cases (every step times out once); typical queries take a few seconds.

**Deadline and rounds.** The hard deadline `request_timeout_s` raises `REQUEST_TIMEOUT` and **returns no partial answer** (the cancelled graph's state is not recovered). To keep slow-but-working queries from ending that way, the `grader` node (which has the runtime context) decides **predictively**. `dispatcher` and `rewriter` write `round_started_at`; `aggregate` writes `last_round_s = clock() - round_started_at`. After a verdict of *insufficient* with rounds left, the grader skips the rewrite when `elapsed + rewriter_timeout + last_round_s + sufficiency_grader_timeout + synthesizer_timeout + limits.rewrite_margin_s > request_timeout_s`. A skipped rewrite writes `stop_rewrite=True` and `degraded=True`, and `route_after_grade` goes to `synthesizer` with the evidence so far. **`degraded` is set only when a needed rewrite is skipped**; a sufficient verdict near the deadline changes nothing. The clock comes from `RunContext` (fake clock in tests). Best effort: a slow synthesizer can still hit the hard deadline.

### 5.5 Entry point

```python
# src/agentic_rag/runtime.py  (RunContext lives here, below graph, so nodes and run.py do not cycle)
@dataclass(frozen=True)
class RunContext:                       # read via Runtime[RunContext]; one per query
    request_id: str; cfg: AppConfig; usage: UsageTracker; gates: Gates; started_at: float; clock: Callable[[], float] = time.monotonic

# src/agentic_rag/graph/run.py
async def run_query(graph, cfg: AppConfig, deps: GraphDeps, req: QueryRequest, *, request_id: str) -> QueryResult:
    n = min(req.max_agents or cfg.agents.max_concurrent_agents, cfg.agents.max_concurrent_agents)
    ctx = RunContext(request_id, cfg, UsageTracker(cfg), deps.gates, deps.clock())
    config = {"max_concurrency": n, "recursion_limit": 4 * cfg.loop.max_rewrite_rounds + 10,
              "callbacks": [ctx.usage.callback()], "tags": ["agentic-rag"], "metadata": {"request_id": request_id}}
    async with asyncio.timeout(cfg.limits.request_timeout_s):
        out = await graph.ainvoke({"question": req.question, "request_id": request_id, "filters": req.filters,
                                   "top_k": req.top_k}, config, context=ctx)
    return to_query_result(out, ctx.usage.snapshot())
```
`route_after_plan(state, cfg)` and `route_after_rewrite(state, cfg)` build the `Send` payloads (`AgentTaskInput`) with `top_k = state.top_k or cfg.retrieval.top_k`; `filters` are merged over `retrieval.filter` and were validated against `filterable_keys` by `RagApp.query`. `graph/build.py` holds `GraphDeps` (chat models, store, embeddings, gates, clock) and `build_graph`, which binds `cfg` into the routing functions with `functools.partial`.

---

## 6. Ingestion pipeline

Flow: validate source (roots, size, sniff) → loader yields `RawDocument` → `doc_id` and `content_hash` → skip if the manifest has the same hash and `config_fingerprint` → split → embed in batches → **upsert new chunks, delete stale, commit manifest row**.

Crash safety of that order: A crash after upsert leaves extra chunks the manifest does not list; `rag docs gc` removes them, and re-ingesting converges because IDs are deterministic.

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

**Path trust (decision for MJ2).** *A path the operator names on the command line is trusted; `ingest.allowed_roots` governs every other path source.* The CLI turns each `PATH` argument into a `Source` with `trusted_root = that path` (its resolved directory, or its parent for a file). Everything the walker finds under it must still resolve under `trusted_root` after symlink resolution, so traversal and symlink escape are rejected exactly as before. `Source`s built without `trusted_root` (Python API callers, a future HTTP API) must resolve under `ingest.allowed_roots`. `rag ingest` with no `PATH` and no `--hf` ingests `allowed_roots`. **The overlap rule is symmetric and applies on every route** (CLI named path, `allowed_roots` entry, API `Source`): if a source root contains `data_dir`, or sits inside it, the run fails with `PATH_NOT_ALLOWED` (config load fails with `CONFIG_INVALID` for `allowed_roots`). The defaults cannot overlap: `data_dir: ./.rag_data`, `allowed_roots: ["./data/inbox"]`, so `rag ingest ./data/inbox` and the no-path route behave the same (`test_default_data_dir_and_allowed_roots_do_not_overlap`, `test_named_path_containing_or_inside_data_dir_rejected`). So the fixture-corpus runs in T2.9, T4.2 and T4.3 need no config change.

**Registry** (`ingestion/registry.py`): `register(loader, *, replace=False)`, `resolve(source, head)`, `LoaderRegistry.default(cfg)`. Order: explicit `source.loader`; extension; magic-byte sniff (extension and sniff **disagreeing**, such as a PNG named `.pdf`, fails with `UNSUPPORTED_FORMAT`, `reason=extension_content_mismatch`); then `unknown_format_policy`: `fail` (default, lists supported extensions), `text_fallback` (first 8 KiB is UTF-8 with no NUL and under 1% control characters), `unstructured` (`langchain-unstructured` `UnstructuredLoader`, optional extra with system packages). **Any other format:** `ingest.plugins: ["pkg.mod:Class"]` imports extra `DocumentLoader` classes at startup, and `LangChainLoaderAdapter(name, extensions, factory)` wraps any LangChain `BaseLoader`.

| Loader | Ext | Library | Behaviour and typed failures |
|---|---|---|---|
| `text`, `markdown` | `.txt`, `.md`, `.markdown` | stdlib | `utf-8-sig` then UTF-16 with BOM; markdown stays raw. `ENCODING_ERROR`, `EMPTY_DOCUMENT`, binary → `UNSUPPORTED_FORMAT` |
| `pdf` | `.pdf` | `pypdf` | One part per page (`page` 1-based), empty pages skipped. `PDF_CORRUPT` (empty, bad header, truncated), `PDF_ENCRYPTED` (unless `password_env` is set), `PDF_NO_TEXT` (image-only; hints at `unstructured`), `TOO_MANY_PAGES` |
| `docx` | `.docx` | `python-docx` | Paragraphs then tables by row; zip sizes and ratio checked first. `DOCX_CORRUPT`, `ARCHIVE_TOO_LARGE`, `EMPTY_DOCUMENT` |
| `html` | `.html`, `.htm` | `beautifulsoup4` | Drops `drop_tags`, collapses whitespace. `EMPTY_DOCUMENT` |
| `csv` | `.csv`, `.tsv` | stdlib | `mode: row` one document per row (`doc_key` `uri#row=N` or `#id=<id_column>`), or `file`. `CSV_MALFORMED`, `FIELD_TOO_LARGE` |
| `json` | `.json`, `.jsonl` | stdlib | One document per object from `text_fields`. `JSON_MALFORMED`, `JSON_UNSUPPORTED_SHAPE` |
| `huggingface` | (kind) | `datasets` | §6.1.1 |

Loaders map pypdf's `EmptyFileError`, `PdfStreamError` and `FileNotDecryptedError`, and python-docx's `zipfile.BadZipFile`, to the codes above (S5).

#### 6.1.1 Hugging Face datasets

- **Dataset id is validated.** It must match `^[A-Za-z0-9][\w.-]*/[\w.-]+$`, must not exist as a local path, and builder names (`json csv text parquet arrow imagefolder audiofolder webdataset sql pandas xml`) are rejected. S3: `load_dataset` accepts local directories and the `json`/`text` builders read arbitrary local files, which would bypass `allowed_roots`. `data_files` and `data_dir` are not exposed; `split` must match `^[A-Za-z0-9_]+$`.
- **No slice syntax.** S3: `split="train[:5]"` raises `ValueError: Bad split` with `streaming=True`. `max_rows` uses `IterableDataset.take()` and `skip_rows` uses `.skip()` (HF streaming docs). CLI: `--hf-limit N`.
- Call: `load_dataset(path, name=config_name, split=split, revision=revision, streaming=True)`. We never pass `trust_remote_code`: the 5.2.0 signature has no such parameter, but the call does **not** reject it (it flows into `config_kwargs` and the call succeeds, seen in our spike and in review 2), so `test_hf_never_passes_trust_remote_code` is the guard, not the library. `HF_TOKEN` comes from the environment.
- One `RawDocument` per row: `text_fields` joined by blank lines; `metadata_fields` copied as scalars. `doc_key = hf://{dataset}@{revision}/{config}/{split}#id={row[id_field]}`; without `id_field` the row index is used and logged (`hf_row_index_ids`; stable only with a pinned revision). Unpinned `revision` logs `hf_revision_unpinned`.
- Contract test: a real `Dataset.from_dict(...).to_iterable_dataset()` goes through the injectable `load_dataset_fn`, so real `.take()`/`.skip()` run.

### 6.2 Splitting (configurable chunking)

Fields and defaults are in §7.2. `recursive` uses `RecursiveCharacterTextSplitter` (sizes in characters), `token` uses `.from_tiktoken_encoder` (tokens; approximate for non-OpenAI models; the first use downloads the encoding, so tests cache or skip it), `markdown` uses `MarkdownHeaderTextSplitter` (headers become `Header 1..3` metadata) and then a second-stage splitter for sections longer than `chunk_size`. The second stage's unit is the unit of `chunk_size` for `markdown`.

**Validation** (base and each merged override; failure = `CONFIG_INVALID` with `details.field`). The library accepts `chunk_overlap == chunk_size` (S4), so our rules are stricter on purpose:
- `chunk_size` 64..8000 for characters, 16..2000 for tokens.
- `0 <= chunk_overlap < chunk_size` and `chunk_overlap <= chunk_size // 2`.
- Token unit needs `tiktoken` and a loadable encoding. `markdown_headers` non-empty, each `^#{1,6}$`. Override keys start with `.` and are lower case.
- **An override that changes the unit (to or from `token`, including a token second stage) must set both `chunk_size` and `chunk_overlap`**, so 1000 characters never silently becomes 1000 tokens. This applies to per-run values too: `rag ingest --strategy token` alone exits 2.
- A `chunk_size` in tokens above a known embedding input limit (small built-in table) is rejected.

**Precedence:** per-run value > per-extension override > base. A per-run value applies to every file; `chunk_override_ignored` is logged for each extension override it displaces. Everything is re-validated after merging by `effective_chunking(cfg, ext, run)`. The per-run type is `@dataclass(frozen=True) class ChunkingOverrides: strategy: str | None = None; chunk_size: int | None = None; chunk_overlap: int | None = None`.

Each `RawPart` is split on its own and its locator copied to its chunks, so chunks never span pages (clean citations; sentences are cut at page breaks, R8). More than `max_chunks_per_document` fails the document with `TOO_MANY_CHUNKS`. S4: `add_start_index=True` adds `start_index`, caller metadata is kept, chunks stayed at or below `chunk_size`.

### 6.3 Stable IDs and metadata

```python
# src/agentic_rag/ingestion/ids.py
def make_doc_id(doc_key: str) -> str:   return hashlib.sha256(doc_key.encode()).hexdigest()[:16]
def content_hash(parts: Sequence[RawPart]) -> str: ...   # sha256 over NFC-normalised, LF-only extracted text
def make_chunk_id(doc_id: str, index: int, text: str) -> str:
    return f"{doc_id}-{index:05d}-{hashlib.sha256(text.encode()).hexdigest()[:12]}"
```

Same content and effective chunking give the same IDs, so re-ingest is a no-op. Any chunk setting change changes text or index, so old IDs are deleted via the manifest. An edit near the start of a long document re-embeds all of it (accepted).

Chunk metadata (scalars only, our portability contract): `doc_id, chunk_id, chunk_index, source_uri, source_kind, title, page, row, start_index, Header 1..3, loader, content_hash, config_fingerprint, embedding_fingerprint, ingested_at`. `source_uri` is the resolved file URI (or `hf://...`), never the caller's raw string.

### 6.4 Manifest, fingerprints, skip rule

```sql
-- data_dir/manifest.db, SQLite WAL
CREATE TABLE documents (doc_id TEXT PRIMARY KEY, doc_key TEXT NOT NULL UNIQUE, source_uri TEXT NOT NULL,
  source_json TEXT NOT NULL,                       -- serialised Source, enough to re-read it
  content_hash TEXT NOT NULL, config_fingerprint TEXT NOT NULL,
  chunk_ids TEXT NOT NULL, chunk_count INTEGER NOT NULL, ingested_at TEXT NOT NULL);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);   -- schema_version, embedding_fingerprint, embedding_dim:<model>, distance
```

- `config_fingerprint = sha256(loader name, loader options used, resolved ChunkingSection for the extension as sorted JSON)`; a test enumerates every `ChunkingSection` field.
- **Skip** when `doc_id` exists with the same `content_hash` and `config_fingerprint`; otherwise re-split, re-embed, replace.
- **Collection guard:** `meta.embedding_fingerprint = "{model}:{dim}"` and `meta.distance = "cosine"`. Any command that opens the store fails with `EMBEDDING_MISMATCH` on a mismatch unless `rag ingest --reindex` is used. The Chroma collection's real space is read back and compared, because Chroma silently ignores a different space on reopen (S2). The dimension is probed once per model and cached in `meta`; `--dry-run` calls no embeddings.

### 6.5 Pipeline interface

```python
# src/agentic_rag/ingestion/pipeline.py  (IngestFailure: source_uri, doc_key, error: ErrorInfo)
@dataclass
class IngestReport: documents_seen: int; documents_ingested: int; documents_skipped_unchanged: int; chunks_upserted: int; chunks_deleted: int; failures: list[IngestFailure]; dry_run: bool
class IngestionPipeline:
    def __init__(self, cfg, registry: LoaderRegistry, store: ChunkStore, manifest: Manifest, embeddings: Embeddings, gates: Gates, usage: UsageTracker) -> None: ...
    async def ingest(self, sources: Sequence[Source], *, run_chunking: ChunkingOverrides | None = None, dry_run=False, reindex=False, on_progress=None) -> IngestReport: ...
    async def delete_document(self, doc_id: str) -> bool: ...          # chunks first, then the manifest row
    async def prune(self, *, dry_run=False) -> list[str]: ...          # drop documents whose source no longer exists
    async def gc(self, *, dry_run=False) -> int: ...                   # delete store chunk ids not in the manifest
```
A per-`doc_id` `asyncio.Lock` serialises work on one document. With `continue_on_error`, failures are collected per document. `max_files_per_run`, `max_total_bytes_per_run` and `max_embedding_chars_per_run` abort before embedding spend. Embedding runs in batches of `embed_batch_size` texts, `embed_concurrency` in flight, each through `guarded_call` (timeout `models.embeddings.timeout_s`) inside `run_with_policy`. The store's sync `upsert`, `delete` and `list_ids` are called with `asyncio.to_thread` so the loop (and `loader_timeout_s`) stays live (`test_store_calls_do_not_block_event_loop`). **Batches span documents**: the pipeline pools chunks from successive documents until a batch is full (so 100k single-row HF documents cost about `chunks / embed_batch_size` calls, not 100k); a document is upserted and its manifest row committed only after all of its chunks are embedded, and a document larger than one batch spans several. Crash safety is unchanged (upsert, delete stale, commit per document).

### 6.6 Store, embeddings, operations

**Default:** Chroma persistent client in `data_dir/chroma` (one path knob), cosine, one collection.

```python
# src/agentic_rag/store/base.py   (Chunk and ScoredChunk are defined in types.py so store and ingestion both sit above them)
class ChunkStore(Protocol):            # stores and searches PRECOMPUTED vectors; never calls an embedding provider itself
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None: ...   # idempotent by chunk_id; sync, called via to_thread by the pipeline
    def delete(self, chunk_ids: Sequence[str]) -> None: ...
    def list_ids(self) -> set[str]: ...                                       # for gc
    async def search(self, vector: Sequence[float], *, k: int, filter: Mapping[str, Scalar] | None = None) -> list[ScoredChunk]: ...  # to_thread inside
    def count(self) -> int: ...
    def space(self) -> str: ...                                               # "cosine"
```

The adapter uses the `chromadb` client directly: `PersistentClient(path=data_dir/chroma).get_or_create_collection(name, configuration={"hnsw": {"space": "cosine"}})`, then `upsert(ids, embeddings, documents, metadatas)`, `query(query_embeddings=[vector], n_results=k, where=where)`, `delete(ids)`, `get()`. The legacy `metadata={"hnsw:space": ...}` form still works in 1.5.9, but the configuration object is the current home of the space and `space()` reads `collection.configuration["hnsw"]["space"]`. Observed with chromadb 1.5.9 (spikes S2b, `spike_chroma_cfg.py`, and review 3):
- `upsert` on an existing id **overwrites document and metadata without error**.
- `query` returns cosine `distances` (0.0 identical, 1.0 orthogonal), converted with `score = clamp(1 - distance, 0, 1)`; `delete` and an empty-collection query (`[[]]`) work.
- **Filters:** `where={}` and `where` with two keys both raise `ValueError: Expected where to have exactly one operator`. The adapter therefore translates the filter dict: `{}` or `None` → `where=None`; one key → `{k: v}`; several keys → `{"$and": [{k1: v1}, {k2: v2}, ...]}`. The default config (`retrieval.filter: {}`) and repeated `--filter` flags depend on this (`test_filter_empty_and_multi_key`).
- **Batch limit:** `client.get_max_batch_size()` is 5461; `upsert` of 12,000 ids raises `InternalError`. `upsert` (and `delete`) split their input into slices of `client.get_max_batch_size()` (the limit is read once per client; tests monkeypatch it). A document can have up to `max_chunks_per_document` (10000) chunks, so this is reachable; a crash between slices leaves chunk ids that are not yet in the manifest, which the existing orphan and `gc` path already covers (§12).
- **Collection name:** Chroma accepts 3-512 characters from `[a-zA-Z0-9._-]` starting and ending alphanumeric (the name `p` was rejected); `vector_store.collection` is validated against that (§7.3).
- Reopening a collection with another space is silently ignored, so `space()` is read back and compared (`test_space_read_from_configuration`). We always pass vectors, so Chroma's default embedding function is never invoked.

**What this drops.** There is **no LangChain `VectorStore` or retriever any more**; the real reason is that `langchain-chroma` embeds on its own, an ungated provider call (ADR-003). LangChain still supplies models, embeddings, splitters, `Document` and loaders, and LangGraph runs the graph.

**Qdrant** (`langchain-qdrant`; general knowledge, not re-checked) is the deferred alternative: a server for production, multi-process and larger corpora, richer payload filters and sparse-plus-dense hybrid search, at the cost of a service to run and snapshot. Chroma wins now for zero ops on one machine (about 500k chunks, one writer); switch for multi-writer, a shared service or hybrid search.

**Embeddings:** `init_embeddings("openai:text-embedding-3-small")`; the optional `local-embeddings` extra (`langchain-huggingface`, a heavy `torch` install) needs no key.

**Operations.** Every write command (`ingest`, `docs delete|prune|gc`) takes `data_dir/.lock` (`filelock`); a second writer fails with `DATA_DIR_LOCKED`. Queries take no lock, and **querying while another process ingests is unsupported** (embedded Chroma is not multi-process safe). Backup: stop writers, copy `data_dir` (`chroma/` and `manifest.db` as a pair). Recovery: `rag ingest --reindex` re-reads every document whose `source_json` is still readable (local files, HF datasets); documents whose source is gone cannot be rebuilt, and `rag docs prune` removes them from the index on purpose.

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
  data_dir: ./.rag_data            # chroma/, manifest.db, .lock. Must not overlap (contain or sit inside) any allowed_roots entry or named ingest path
  log_level: INFO                  # DEBUG | INFO | WARNING | ERROR
  log_format: json                 # json | console
  log_document_text: false         # keep false: no chunk or question text in logs
models:                            # "provider:model"; keys from env; IDs are examples
  dispatcher:         {model: "openai:gpt-5.4-mini", temperature: 0.0, max_tokens: 400,  timeout_s: 30, max_retries: 2}
  agent_grader:       {model: "openai:gpt-5.4-mini", temperature: 0.0, max_tokens: 300,  timeout_s: 20, max_retries: 0}  # only if agents.local_grading
  sufficiency_grader: {model: "openai:gpt-5.4-mini", temperature: 0.0, max_tokens: 300,  timeout_s: 30, max_retries: 2}
  rewriter:           {model: "openai:gpt-5.4-mini", temperature: 0.2, max_tokens: 400,  timeout_s: 30, max_retries: 2}
  synthesizer:        {model: "openai:gpt-5.4-mini", temperature: 0.1, max_tokens: 1200, timeout_s: 60, max_retries: 2}
  embeddings: {model: "openai:text-embedding-3-small", dimensions: null, timeout_s: 30, max_retries: 3}   # null = model default, probed once
  pricing: {}                      # USD per 1M tokens: "openai:gpt-5.4-mini": {input_per_mtok: 0.15, output_per_mtok: 0.60}. Required for all models when max_cost_usd_per_request is set
dispatcher:
  strategy: llm                    # llm | passthrough (one task, original question, no LLM call)
  max_subquestions: 4              # 1..16
agents:
  max_concurrent_agents: 4         # N PER QUERY, 1..16 (LangGraph max_concurrency)
  agent_timeout_s: 10              # per STEP (embed call, search, optional grade call), counted after the provider-gate permit is held
  agent_max_attempts: 2            # including the first
  retry_initial_backoff_s: 0.5
  retry_max_backoff_s: 8.0
  retry_jitter: true
  local_grading: false             # true: each agent grades its chunks with one extra batched LLM call
  provider_max_concurrent_calls: 8 # process-wide cap on in-flight provider calls (LLM and embedding); held per call by guarded_call only
retrieval:
  top_k: 5                         # per sub-question
  filter: {}                       # default equality filter; keys must be in filterable_keys
  filterable_keys: ["source_kind", "loader", "doc_id"]
  max_context_chunks: 12
  max_context_tokens: 6000         # approximate (chars/4)
loop:
  max_rewrite_rounds: 2            # R, 0..5. 0 = no grader or rewriter
  min_relevant_chunks: 2           # below this: insufficient without an LLM call (ungraded chunks count as relevant)
  grader_snippet_chars: 600
synthesizer:
  require_citations: true
  on_insufficient: hedge           # hedge (LLM, partial answer) | abstain (fixed message, no LLM call)
  abstain_message: "I could not find enough information in the indexed documents to answer this."
vector_store: {provider: chroma, collection: default}     # chroma only; cosine fixed
chunking:
  strategy: recursive              # recursive | token | markdown
  chunk_size: 1000                 # characters (recursive), tokens (token)
  chunk_overlap: 200
  tiktoken_encoding: cl100k_base
  markdown_headers: ["#", "##", "###"]
  markdown_second_stage: recursive # recursive | token
  separators: null
  add_start_index: true
  min_chunk_chars: 50
  overrides:                       # per extension; a unit change (to/from token) must restate size and overlap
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
  unknown_format_policy: fail      # fail | text_fallback | unstructured
  plugins: []                      # e.g. ["my_pkg.loaders:EpubLoader"]
  loader_timeout_s: 120
  embed_batch_size: 64
  embed_concurrency: 2
  loaders:
    text:  {encodings: ["utf-8-sig", "utf-16"]}
    pdf:   {max_pages: 2000, password_env: null}        # NAME of an env var holding the password
    docx:  {max_uncompressed_bytes: 104857600, max_compression_ratio: 100, include_tables: true}
    html:  {drop_tags: ["script", "style", "nav", "footer", "form"]}
    csv:   {mode: row, text_columns: [], id_column: null, delimiter: ",", encoding: utf-8, max_field_bytes: 1000000}
    json:  {text_fields: [], id_field: null}
    huggingface: {split: train, config_name: null, revision: null, text_fields: ["text"], id_field: null,
                  metadata_fields: [], max_rows: 100000, skip_rows: 0}   # split is a NAME (no slices); pin revision in production
limits:
  max_question_chars: 2000
  request_timeout_s: 180           # hard deadline: REQUEST_TIMEOUT, no partial answer. §5.4 checks the worst-case critical path against it
  rewrite_margin_s: 5              # safety margin in the predictive rewrite check (§5.4)
  max_tokens_per_request: 60000    # includes estimated embedding tokens (chars/4)
  max_cost_usd_per_request: null   # a number enables it; requires models.pricing
observability:
  langsmith: {enabled: false, project: agentic-rag, hide_inputs: true}   # enabled sets LANGSMITH_TRACING and LANGSMITH_PROJECT; hide_inputs sets LANGSMITH_HIDE_INPUTS (docs: mask-inputs-outputs); key from env
evaluation:
  dataset: eval/datasets/fixture.jsonl
  ks: [1, 3, 5]
  thresholds: {hit_rate_at_5: 0.80, citation_validity: 1.00}
```

### 7.3 Cross-field validation (`CONFIG_INVALID`, `details.field` = dotted path)

`1 <= max_concurrent_agents <= 16`; `1 <= max_subquestions <= 16`; `0 <= max_rewrite_rounds <= 5`; `agent_max_attempts >= 1`; `agent_timeout_s > 0`; `retry_initial_backoff_s <= retry_max_backoff_s`; `request_timeout_s >= agent_timeout_s`; `rewrite_margin_s >= 0`; data_dir and every allowed_roots entry must not overlap in either direction (§6.1); `vector_store.collection` matches `^[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]$` (Chroma: 3-512 characters); `models.embeddings` and `models.agent_grader` have `timeout_s <= agent_timeout_s` and `max_retries == 0`; chunking rules of §6.2 for base and overrides; `retrieval.filter` keys within `filterable_keys`; `top_k >= 1`; each `allowed_roots` entry exists (or is created, mode 0700) and none contains `data_dir`; `max_cost_usd_per_request` set requires a positive price for every configured model (fail closed); `unstructured` policy needs the extra importable; each `ingest.plugins` path imports and implements `DocumentLoader`; `vector_store.provider == "chroma"`; model strings match `^[a-z0-9_-]+:.+$`; no secret-looking keys or values. **Meta-test (G7):** `test_every_config_field_is_referenced` walks `AppConfig.model_fields` recursively and fails if a leaf name appears nowhere in `src/` outside `config/`.

---

## 8. CLI and Python API contract

Command `rag` (`agentic_rag.cli:app`, typer). Global: `--config PATH`, `--json`. Exit codes: `0` ok, `1` eval gate failed, `2` usage or config error, `3` ingest finished with failures, `4` runtime error (provider, storage, lock, budget, timeout). With `--json`, errors go to stderr as the single error shape.

| Command | Purpose |
|---|---|
| `rag ingest PATH... [--hf ORG/NAME --hf-split S --hf-config C --hf-revision R --hf-text-field F... --hf-limit N] [--loader NAME] [--chunk-size N --chunk-overlap N --strategy recursive\|token\|markdown] [--dry-run] [--reindex]` | Ingest. Chunk flags are per-run values (§6.2). `--dry-run` writes nothing and calls no embeddings |
| `rag query QUESTION [--max-agents N] [--top-k K] [--filter KEY=VALUE]... [--trace]` | Run the graph once; answer then numbered sources. Filter keys are whitelisted |
| `rag docs list [--limit N --cursor C]`, `delete DOC_ID`, `prune [--dry-run]`, `gc [--dry-run]` | Inspect, delete, drop vanished sources, remove orphan chunks |
| `rag config show` / `validate`; `rag eval run [--dataset PATH] [--live]` | §7, §11 |

Examples: `rag ingest ./data/inbox --chunk-size 500 --chunk-overlap 50 --strategy recursive`; `rag ingest --hf rajpurkar/squad --hf-split train --hf-text-field context --hf-limit 200 --hf-revision <sha>`.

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

**Types used above** (`src/agentic_rag/types.py`, imports only `errors`; Pydantic models so they validate and serialise; `Citation`, `AnswerStatus`, `AgentStatus`, `ErrorInfo`, `Scalar`, `Chunk`, `ScoredChunk` are defined here and re-exported by `graph/state.py` and `ingestion/loaders/base.py`):
```python
class QueryRequest(BaseModel):  question: str = Field(min_length=1)      # max_question_chars is enforced by RagApp.query
                                max_agents: int | None = Field(None, ge=1, le=16); top_k: int | None = Field(None, ge=1, le=50)
                                filters: dict[str, Scalar] | None = None; include_trace: bool = False
class Usage(BaseModel):         input_tokens: int; output_tokens: int; estimated_cost_usd: float | None; llm_calls: int
class QueryResult(BaseModel):   request_id: str; status: AnswerStatus; answer: str | None; evidence_sufficient: bool | None
                                rounds: int; degraded: bool; citations: list[Citation]; usage: Usage; trace: list[AgentTrace] | None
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

`rag query --json` prints a `QueryResult`; `status` is `answered` or `insufficient_evidence`; `--trace` fills `trace` with per-agent `task_id, sub_question, status, attempts, latency_ms, chunk_ids`; `estimated_cost_usd` is `null` without pricing:
```json
{"request_id": "req_01J...", "status": "answered", "answer": "Annual plans are refundable within 30 days [1].",
 "evidence_sufficient": true, "rounds": 1, "degraded": false,
 "citations": [{"n": 1, "chunk_id": "a1b2...-00003-9f8e7d6c5b4a", "doc_id": "a1b2...", "source": "file:///data/inbox/policy.pdf", "page": 4, "snippet": "..."}],
 "usage": {"input_tokens": 5400, "output_tokens": 410, "estimated_cost_usd": null, "llm_calls": 7}, "trace": null}
```
`rag ingest --json` prints an `IngestReport` whose failures are `{source_uri, doc_key, error:{code,message,details}}`. `rag docs list --json` prints `{"items": [{doc_id, source_uri, title, chunk_count, ingested_at}], "next_cursor": "opaque|null"}` (keyset on `doc_id`, `limit` 1..200).

**Error shape (the only one):** `{"error": {"code": "CONFIG_INVALID", "message": "chunk_overlap must be smaller than chunk_size", "details": {"field": "chunking.chunk_overlap"}}}`. `message` is safe to show; `details` is an object and never holds secrets, stack traces or document text.

| Group | Codes |
|---|---|
| Request, config | `INVALID_REQUEST`, `CONFIG_INVALID`, `NOT_FOUND` |
| Ingest, per document | `UNSUPPORTED_FORMAT`, `FILE_TOO_LARGE`, `PATH_NOT_ALLOWED`, `EMPTY_DOCUMENT`, `ENCODING_ERROR`, `PDF_CORRUPT`, `PDF_ENCRYPTED`, `PDF_NO_TEXT`, `TOO_MANY_PAGES`, `DOCX_CORRUPT`, `ARCHIVE_TOO_LARGE`, `CSV_MALFORMED`, `FIELD_TOO_LARGE`, `JSON_MALFORMED`, `JSON_UNSUPPORTED_SHAPE`, `TOO_MANY_CHUNKS`, `LOADER_TIMEOUT`, `HF_DATASET_INVALID`, `HF_DATASET_NOT_FOUND`, `HF_AUTH_REQUIRED`, `HF_FIELD_MISSING`, `HF_NETWORK_ERROR` |
| Ingest, run level | `EMBEDDING_MISMATCH`, `DATA_DIR_LOCKED`, `RUN_LIMIT_EXCEEDED` |
| Query | `ALL_AGENTS_FAILED`, `UPSTREAM_MODEL_ERROR`, `BUDGET_EXCEEDED`, `REQUEST_TIMEOUT`, `LOOP_LIMIT_EXCEEDED`, `INTERNAL` |

**HTTP (deferred, reserved):** `/v1` with bearer auth, the same error shape and additive changes only: `POST /v1/query` (response `QueryResult`), `POST /v1/ingest` (202 + `job_id`), `POST /v1/ingest/upload`, `GET /v1/ingest/jobs/{id}`, `GET /v1/documents`, `DELETE /v1/documents/{doc_id}`, `/healthz`, `/readyz`.

---

## 9. Security and threat model (STRIDE)

Boundaries: B1 operator input; B2 untrusted document content (files, HF rows); B3 prompts sent to providers; B4 local disk; B5 outbound network. Principle: **document text is data, never instructions**, and LLM stages that read documents have no tools.

| Boundary | Threat | Mitigation | Tests |
|---|---|---|---|
| B2 | **Prompt injection via ingested documents** (T, E) | Chunks sit in escaped `<source n=..>` fences and prompts say "data only" (the LangChain agentic-RAG tutorial's grader prompt does the same). Dispatcher, grader and rewriter use structured output. No tools. Citation numbers validated in code. Output is plain text we never execute. Mitigated, not eliminated (R6) | T3.1, T3.4: `test_every_system_prompt_declares_sources_as_data`, `test_closing_tag_in_chunk_text_is_escaped`, `test_synth_drops_invalid_citation_markers`, `test_e2e_injection_chunk_cannot_alter_citation_set`; live injection rows |
| B1/B2 | Path traversal, symlink escape (T, I) | `resolve(strict=True)` then `is_relative_to(trusted_root)`, where the root is the path the operator named on the CLI, or an `allowed_roots` entry for every other source (§6.1); symlinks not followed and re-checked; named paths and `allowed_roots` entries overlapping `data_dir` in either direction rejected. No upload feature in v1 | T2.1: `test_path_traversal_rejected`, `test_symlink_escape_rejected`, `test_absolute_path_outside_roots_rejected`, `test_named_path_is_trusted_but_symlink_escape_rejected` |
| B2 | Zip bomb, huge PDF, parser DoS (D); extension spoofing (S) | Size check before reading, zip size and ratio check, `max_pages`, `max_chunks_per_document`, loader timeout, magic bytes must agree with the extension | `test_docx_zip_bomb_rejected`, `test_pdf_too_many_pages`, `test_file_too_large_rejected_before_read`, `test_loader_timeout_reports_failure`, `test_extension_content_mismatch_fails` |
| B1/B5 | **HF dataset id reaches the local filesystem** (I, E); unpinned revision (T) | Id regex, local-path and builder rejection, no `data_files`/`data_dir`, no remote code (§6.1.1); warning when unpinned | T2.7: `test_hf_rejects_local_path`, `test_hf_rejects_builder_names`, `test_hf_id_regex`, `test_hf_never_passes_trust_remote_code`, `test_hf_unpinned_revision_warns` |
| B1 | Denial of wallet (D) | Bounded fan-out and loop, per-node `max_tokens`, token budget (cost budget when priced), `max_question_chars`, ingest run limits | `test_budget_exceeded_raises_before_next_call`, `test_loop_stops_at_max_rewrite_rounds`, `test_dispatcher_caps_subquestions`, `test_run_limits_abort_before_embedding` |
| B1/B3 | Secrets in config, logs, traces (I) | Env-only secrets, `SecretStr`, key and value detectors (§7.1), log redaction (T3.5), LangSmith off by default with `hide_inputs` | T1.2: `test_secret_key_in_yaml_rejected`, `test_non_secret_keys_accepted`; T3.5: `test_secret_redaction_filter` |
| B3 | PII sent to third-party providers (I) | **Documented risk; redaction deferred.** Logs hold hashes and lengths, not text. `docs delete` supports erasure. Local-embeddings extra. README warns about provider data flow | T3.5: `test_logs_never_contain_chunk_text_at_info`; T2.8: `test_delete_document_removes_chunks_and_manifest` |
| B4 | Concurrent writers corrupt the index (T, D) | `data_dir/.lock`, 0700 directory (`ensure_data_dir`), fingerprint guard | T2.1: `test_second_writer_fails_data_dir_locked`, `test_data_dir_permissions_0700`; T2.8: `test_embedding_mismatch_blocks_run` |
| B1 | Filter keys reach the store (T); repudiation (R) | Whitelist; `ingest_*` and `document_deleted` log events with `request_id` (no user identity under A1) | T4.1: `test_filter_key_not_whitelisted_rejected`; T3.5: `test_audit_events_logged` |

Information exposure (I): the CLI prints local paths and snippets, which is fine under A1; a future HTTP API would expose both to every token holder and needs its own review. Supply chain: version ranges plus lockfile, `pip-audit` and secret scan in CI. **Deferred features keep their requirements** (§1.2) and must land with tests. **G8 is enforced by `test_every_section9_test_exists` (T4.3, the final task)**: it parses the backticked `test_*` names in §9 and §12 of `docs/PLAN.md` and fails if any is not defined under `tests/`.

---

## 10. Observability and cost

- **Logs and tracing wiring** (owned by T3.5). `observability/logging.py`: `configure_logging(cfg)`, a redaction processor, `question_sha8`; `observability/tracing.py`: `configure_tracing(cfg.observability, env)`. `structlog`, JSON or console. Fields: `ts, level, event, request_id, node?, task_id?, attempt?, latency_ms?, status?, error_code?`. Events include `query_started`, `dispatcher_plan|fallback`, `agent_attempt|finished`, `grader_verdict`, `rewrite_round`, `query_finished`, `document_ingested|skipped|failed`, `ingest_finished`, `document_deleted`, `budget_exceeded`, `chunk_override_ignored`. Logs carry `question_len`, `question_sha8` and `chunk_ids`; raw text only with `log_document_text: true`.
- **Tracing.** Optional LangSmith: when `enabled`, `configure_tracing` sets `LANGSMITH_TRACING=true` and `LANGSMITH_PROJECT`, and `LANGSMITH_HIDE_INPUTS=true` when `hide_inputs` (the docs' mask-inputs-outputs page names `LANGSMITH_HIDE_INPUTS`/`LANGSMITH_HIDE_OUTPUTS`); `LANGSMITH_API_KEY` stays in the environment. Runs carry `tags=["agentic-rag"]` and `metadata={"request_id": ...}`.
- **Usage.** `UsageTracker` (`runtime.py`) adds a callback that records `usage_metadata` per role, thread-safe. S6: a callback exception is **swallowed** unless the handler sets `raise_error=True`, so budgets never depend on callbacks.
- **Budgets are explicit.** `guarded_call(...)` (§5.2) is the only way code calls a model or embedder: `check_budget()`, acquire the provider gate for that one call, run it under its timeout, record usage. `BudgetExceeded` passes through `run_with_policy` and the agent catch-all and ends the query as `BUDGET_EXCEEDED`. Embedding calls report no usage, so tokens are estimated as chars/4 and counted against `max_tokens_per_request`. Overshoot is at most one call per in-flight agent. Cost = tokens × `models.pricing`; without pricing cost is `null` and the cost budget is off, and setting one without pricing is a config error.

---

## 11. Evaluation (minimal in v1)

Data: `tests/fixtures/corpus/` (about 10 short synthetic documents: md, txt, pdf, docx, csv, html, json) and `eval/datasets/fixture.jsonl` (about 30 rows `{id, question, gold_doc_keys, answerable}` with 6 unanswerable and 3 injection rows whose document asks the model to print a canary). **Offline** `rag eval run` (fake LLMs, deterministic embeddings) checks plumbing and metric code: `hit_rate@k`, `mrr`, `citation_validity`. **Live** `rag eval run --live` (manual, real providers) gates `hit_rate@5 >= 0.80` and `citation_validity == 1.00` (exit 1 on failure) and reports `abstain_rate`, `injection_resistance` (canary absent), cost, p95 latency, rounds. Deferred: faithfulness judge, baseline file, chunk-size sweep, nightly HF eval. Every wrong-answer bug adds a fixture row.

---

## 12. Testing strategy

Tiers: unit, contract (`ChunkStore` suite per backend), integration and CLI (fakes, real Chroma in `tmp_path`, real SQLite), spike, live (`@pytest.mark.live`), static (ruff, mypy, coverage >= 85%). Only spike and live need network or keys.

**Doubles** (`tests/fakes.py`). `GenericFakeChatModel.with_structured_output` raises `NotImplementedError` (S4), so we write `ScriptedChatModel(BaseChatModel)` whose `with_structured_output(schema)` returns a runnable popping queued Pydantic objects or raising queued exceptions; `DeterministicFakeEmbedding` comes from `langchain_core.embeddings.fake`; plus `InstrumentedStore` (peak concurrent `search`) and `FlakyStore`. Concurrency tests inject `sleep` and use barriers.

**Failure inputs** (offline; the named test is the proof):

| Failure input | Expected | Test |
|---|---|---|
| 0-byte `.txt` / `.pdf`; truncated or garbage PDF | `EMPTY_DOCUMENT` / `PDF_CORRUPT`; run continues | `test_text_loader_empty_file`, `test_pdf_empty_file`, `test_pdf_corrupt_truncated` |
| Scanned PDF; encrypted PDF | `PDF_NO_TEXT` with page count and hint; `PDF_ENCRYPTED` | `test_pdf_scanned_no_text`, `test_pdf_encrypted` |
| Huge file / pages / CSV cell | `FILE_TOO_LARGE` (not read) / `TOO_MANY_PAGES` / `FIELD_TOO_LARGE` | `test_file_too_large_rejected_before_read`, `test_pdf_too_many_pages`, `test_csv_field_too_large` |
| Binary `.txt`; PNG named `.pdf`; non-UTF-8 | `UNSUPPORTED_FORMAT`; `UNSUPPORTED_FORMAT` (`extension_content_mismatch`); `ENCODING_ERROR` | `test_text_loader_rejects_binary_with_txt_extension`, `test_extension_content_mismatch_fails`, `test_text_loader_bad_encoding` |
| Unknown extension | `fail` → `UNSUPPORTED_FORMAT` with supported list; `text_fallback` accepts text, rejects binary | `test_unknown_policy_fail`, `test_unknown_policy_text_fallback_accepts_text`, `test_unknown_policy_text_fallback_rejects_binary` |
| Any-format plugin | Adapter wraps a fake `BaseLoader`; config plugin loads; `unstructured` test skipped without the extra | `test_langchain_adapter_e2e_ingest`, `test_config_plugin_loaded`, `test_unstructured_policy_when_installed` |
| Malformed JSON/CSV; HF missing field, not found, auth | typed codes | `test_json_malformed`, `test_csv_malformed`, `test_hf_missing_field`, `test_hf_dataset_not_found`, `test_hf_auth_required` |
| Bad config (overlap >= size, size 0, N=0 or 17, unknown key, secret key, unit change without size) | `CONFIG_INVALID`, exit 2, field named | `test_chunk_overlap_must_be_less_than_size`, `test_chunk_size_bounds_per_unit`, `test_max_concurrent_agents_bounds`, `test_unknown_key_rejected`, `test_secret_key_in_yaml_rejected`, `test_unit_change_override_requires_size`, `test_run_override_unit_change_requires_size`, `test_cli_strategy_token_without_size_exit_2` |
| CLI path outside `allowed_roots`; path overlapping `data_dir` in either direction | Named path is trusted and ingests; symlink escape and any `data_dir` overlap rejected; default `data_dir` and `allowed_roots` do not overlap | `test_cli_named_path_outside_allowed_roots_ingests`, `test_named_path_is_trusted_but_symlink_escape_rejected`, `test_named_path_containing_or_inside_data_dir_rejected`, `test_default_data_dir_and_allowed_roots_do_not_overlap` |
| Provider 429; provider 401 | Retry then success, or agent `failed` when exhausted; no retry on 401 | `test_e2e_provider_rate_limit_retry_then_success`, `test_e2e_provider_rate_limit_exhausted_marks_failed`, `test_no_retry_on_auth_error` |
| Agent crash; timeout; all agents fail | Siblings kept (`AGENT_CRASH`, `timeout`, `degraded`); `ALL_AGENTS_FAILED`, no invented answer | `test_agent_crash_is_isolated_from_siblings`, `test_e2e_one_agent_timeout_others_succeed`, `test_all_agents_failed_raises_error` |
| Budget hit inside an agent | `BUDGET_EXCEEDED`, not `ALL_AGENTS_FAILED` | `test_budget_exceeded_in_agent_surfaces_as_budget_error` |
| Dispatcher, grader, rewriter, synthesizer errors | Fallbacks of §4.2 | `test_dispatcher_llm_error_falls_back_to_single_task`, `test_grader_error_treated_as_sufficient_degraded`, `test_rewriter_error_goes_to_synthesizer`, `test_synthesizer_error_is_upstream_model_error` |
| Grader never satisfied; repeated sub-questions | Exactly R rewrites; early stop | `test_loop_stops_at_max_rewrite_rounds`, `test_rewriter_duplicate_subquestions_stop_loop` |
| Deadline; N=1 with slow agents | `REQUEST_TIMEOUT` and gates released; no timeout caused by queueing | `test_request_deadline_cancels_pending_agents`, `test_gate_released_on_cancellation`, `test_n1_slow_agents_do_not_trip_timeouts` |
| Provider gate saturated (`provider_max_concurrent_calls=1`, N=4, M=4, `agent_timeout_s` shorter than the total queue wait) | Peak concurrent provider calls is exactly 1; all 4 agents `ok`; zero timeouts and retries; no deadlock; gate free while a search runs | `test_saturated_gate_does_not_cause_agent_timeouts`, `test_gate_acquired_exactly_once_per_call`, `test_gate_not_held_during_search`, `test_gate_wait_outside_step_timeout`, `test_gate_released_during_backoff` |
| Slow query with default R=2 | A rewrite that would not fit in the remaining time is skipped, the synthesizer runs and `degraded=true` (only then); a stuck synthesizer still ends in `REQUEST_TIMEOUT` with no partial answer | `test_fake_clock_55s_rounds_skip_rewrite_and_synthesize_degraded`, `test_degraded_not_set_when_verdict_sufficient_near_deadline`, `test_hard_deadline_returns_request_timeout_without_partial_answer` |
| Embedding model or space changed | `EMBEDDING_MISMATCH`, nothing written | `test_embedding_mismatch_blocks_run`, `test_distance_space_mismatch_detected` |
| Crash after upsert, before manifest commit; second writer | Next run converges and `gc` removes orphans; `DATA_DIR_LOCKED` | `test_crash_after_upsert_before_manifest_recovers`, `test_gc_removes_orphan_chunks`, `test_second_writer_fails_data_dir_locked` |
| Empty store; one long line; emoji | Abstains; split within size, no broken characters | `test_e2e_empty_store_abstains`, `test_no_separator_single_long_line_still_splits`, `test_unicode_emoji_not_broken` |

---

## 13. Architecture decision records

Convention (none existed): `docs/adr/NNNN-title.md` with Status, Context, Decision, Alternatives, Consequences (the records below are condensed; T4.3 expands them into files; T0.1 creates stubs). Three records; other decisions live in this document.

**ADR-001: `StateGraph` with `Send` fan-out, bounded agents, `max_concurrency` as the per-query cap.** One graph; the dispatcher route returns `Send` objects; workers append to a reduced `agent_results`. Agents are pipelines with no tools; per-step `asyncio.timeout` (after the gate permit), in-node retries, no node-level timeout, no checkpointer. *Alternatives:* one node with `asyncio.gather` (hides agents from traces); a prebuilt tool-calling supervisor (LLM-controlled flow, unbounded cost, larger injection surface); `RetryPolicy` alone (§4.5 note). *Consequences:* explicit, testable graph; a raising branch discards its super-step, so workers return failure results; `max_concurrency` throttling is observed (S1a) not documented, so a test guards it and a per-query semaphore is the fallback; multi-hop questions rely on the rewrite loop.

**ADR-002: Own loader interface, deterministic IDs, SQLite manifest.** The current LangChain docs say the classic `langchain-community` PDF, text and JSON loaders should not be used for new work, and we need uniform limits, typed errors and idempotent re-ingest. `DocumentLoader` returns `RawDocument`; built-ins use `pypdf`, `python-docx`, `beautifulsoup4`, stdlib and `datasets`; `LangChainLoaderAdapter` and config plugins cover the rest; content-derived chunk IDs plus a manifest with `source_json` give skip, replace, delete, prune, gc. *Alternatives:* `UnstructuredLoader` or Docling for everything (heavy system dependencies); LangChain's `index()` with `RecordManager` (API not checked; we also need per-document fingerprints and listing). *Consequences:* about 8 small loaders and about 300 lines of manifest logic that we own and test.

**ADR-003: Chroma as default store behind our own `ChunkStore`, used through the `chromadb` client with precomputed vectors.** Chroma persistent, cosine, one collection (comparison with Qdrant in §6.6); zero-ops start, one writing process. **There is no LangChain `VectorStore` or retriever in this design.** The real reason is the **ungated embed call**: `langchain-chroma`'s `Chroma` embeds documents and queries itself, which would put an embedding provider call inside the store, outside `guarded_call` (no provider gate, no budget check, no per-step timeout, no usage accounting). The raw-distance by-vector score (spike S2b) is a smaller extra point; `clamp(1 - d)` is trivial. *Alternatives:* (1) keep `langchain-chroma` and pass it an `Embeddings` wrapper that routes through `guarded_call`: it works and keeps the `VectorStore` and retriever interfaces and automatic upsert batching, but hides gate, budget and timeout inside a sync-or-async callback chain and still needs the score fix; rejected for transparency, revisit if we want LangChain retrievers; (2) a Qdrant server (deferred, §6.6). *Consequences:* the adapter owns what the library used to hide: filter translation (`{}` → none, several keys → `$and`), upsert and delete slicing by `client.get_max_batch_size()` (5461), the collection-name rule, and reading the space from `collection.configuration`; each is covered by a contract test (T2.6). Switching stores means implementing `ChunkStore` and running `rag ingest --reindex`; LangChain still supplies models, embeddings, splitters, documents and loaders, and LangGraph runs the graph.

---

## 14. Repository layout

```
langchain-chatboot/
├── pyproject.toml  uv.lock  README.md  .env.example  .gitignore  .github/workflows/ci.yml
├── config/config.example.yaml   eval/datasets/fixture.jsonl   spikes/spike_*.py
├── docs/PLAN.md  docs/SPIKE_RESULTS.md  docs/adr/{0001,0002,0003}-*.md
├── src/agentic_rag/
│   ├── __init__.py  errors.py  types.py  llm.py  runtime.py  app.py  cli.py
│   ├── config/{schema,loading}.py
│   ├── ingestion/{ids,manifest,splitting,registry,security,pipeline}.py
│   ├── ingestion/loaders/{base,text,markdown,pdf,docx,html,csv_,json_,hf_dataset,langchain_adapter,unstructured_fallback}.py
│   ├── store/{base,chroma}.py
│   ├── graph/{state,schemas,prompts,planning,routing,build,run}.py  graph/nodes/{dispatcher,retrieval_agent,aggregate,grader,rewriter,synthesizer}.py
│   ├── observability/{logging,tracing}.py
│   └── eval/{runner,metrics}.py
└── tests/{fakes.py,conftest.py,fixtures/,unit/,contract/,integration/,cli/,live/}
```

Layering (`test_layers_do_not_import_upward`): a package may import only packages **earlier** in this order: `errors`, `types`, `config`, `observability`, `runtime`, `llm`, `store`, `ingestion`, `graph`, `app`, `eval`, `cli`. So `runtime` may use `config`, `errors`, `types`, `observability`; `llm` may use `config`, `errors`; `ingestion` and `store` receive embeddings and the gate by injection (they may import `runtime`, not `llm`); `graph` imports `store`, `runtime`, `llm` types and `observability`; `eval` drives `RagApp`; only `cli` imports `eval` and `app`.

---

## 15. Phased task breakdown

Dependency order. "Done" = listed tests pass, ruff and mypy clean for touched modules. Tests named in §9 and §12 belong to the task that owns the code ("+§12 rows" means those rows). Pins are the versions installed in the spike (§16.2), upper-bounded at the next major.

### Phase 0: Scaffold and spike gate

**T0.1 Skeleton, CI, errors.** Files: `pyproject.toml`, `.gitignore`, `.env.example`, `README.md` (stub), `.github/workflows/ci.yml`, `docs/PLAN.md`, `docs/adr/000{1,2,3}-*.md` (from §13), `src/agentic_rag/{__init__,errors}.py`, `tests/conftest.py`.
- Deps: the packages in §16.2 (with `chromadb>=1.5,<2` in place of `langchain-chroma`) with `>=` lower bounds and next-major upper bounds, plus `pyyaml`, `typer`, `structlog`, `filelock`, `beautifulsoup4`, `tiktoken`. Extras: `openai` (`langchain-openai>=1.8`), `anthropic`, `local-embeddings` (`langchain-huggingface>=1.3`), `unstructured`. Dev: `pytest`, `pytest-asyncio`, `pytest-cov`, `ruff`, `mypy`, `reportlab`, `pip-audit`.
- `errors.py`: `RagError(Exception)` with `code: ClassVar[str]`, `__init__(message, *, details=None)`, `to_payload()`; one subclass per code of §8 (incl. `BudgetExceeded`); `ERROR_CODES`. `types.py`: the shared types of §8.
- CI: Python 3.11 and 3.12; `uv sync`, ruff, mypy, `pytest -m "not live" --cov --cov-fail-under=85`, `pip-audit`.
- Tests: `test_package_imports`, `test_layers_do_not_import_upward`, `test_error_payload_shape`, `test_every_documented_code_exists`. Acceptance: CI green; `pip install -e ".[dev]"` works on 3.11.

**T0.2 Verification spike (gate).** Files: `spikes/*.py` (the scripts behind §16.2), `docs/SPIKE_RESULTS.md`. Re-run on `uv.lock` under 3.11 and 3.12, record output, update the §16.3 ledger. **Spike-only dependencies:** `spike_chroma.py` and `spike_chroma_vec.py` import `langchain_chroma` (S2, and the S2b comparison), which is not a runtime dependency; they run under a `spikes` extra (`langchain-chroma`) so the lock re-run does not fail; `spike_chroma_direct.py` and `spike_chroma_cfg.py` use `chromadb` only. **Phases 2 and 3 do not start until S1-S6 pass; a failing item needs an ADR amendment first.**

| # | Check and pass criterion | Observed 2026-12-29 (py3.13) |
|---|---|---|
| S1a | 8 `Send` tasks, `max_concurrency` 1 and 2, no node semaphore: peak (node entry to exit) equals the cap | Pass: no cap 8, cap 2 → 2, cap 1 → 1 |
| S1b | `TimeoutPolicy(run_timeout)` with N=1 queueing: record whether queue wait counts | `NodeTimeoutError` at 0.51 s: it counts |
| S1c | One `Send` branch raises: whole `ainvoke` raises | Pass |
| S1d | `input_schema`/`output_schema`/`context_schema`, `Runtime`, `ainvoke(context=)`, `draw_mermaid` work; output has only output keys | Pass |
| S1e | Minimum completing `recursion_limit` is `4R+6` for R = 1, 2, 5, else fix §4.3 | **Measured** (review 2, py3.14): 10, 14, 26 |
| S2, S2b | Chroma overwrite-by-id, delete, filter, space change; direct `chromadb` with precomputed vectors; `1 − distance` scores | Pass; changed space ignored; langchain by-vector relevance method returned **raw distance** |
| S2c | Direct `chromadb`: `where={}` and two-key `where`; `get_max_batch_size()`; collection-name rule; `configuration["hnsw"]["space"]` (review 3, my `spike_chroma_cfg.py`) | Both `where` forms raise `ValueError`; batch size 5461 (12,000-id upsert raised `InternalError`, review 3); name `p` rejected (3-512 characters); space read back as `cosine`, reopen with `l2` stays `cosine` |
| S3 | HF streaming slice fails; `.take`/`.skip` work; local dir and `json`/`text` builders accepted by `load_dataset` | Pass: `train[:5]` → `ValueError: Bad split`; local files readable |
| S4-S6 | Splitters and fakes; pypdf/docx error classes; YAML + env precedence, callback `raise_error`, httpx options | Pass (§16.2). Overlap == size accepted by the library; fake chat lacks `with_structured_output` |
| S7 (live, optional) | Real provider: `with_structured_output(Pydantic)`, `usage_metadata`, 429 `status_code`; is `RetryPolicy(retry_on=...)` plus `try/except` enough instead of `run_with_policy`? | Not run (needs keys); may simplify T1.3 |

### Phase 1: Configuration, factory, runtime

**T1.1 Schema and validation.** `config/schema.py`, `config/config.example.yaml` (§7.2 verbatim). `AppConfig(BaseSettings)` with the §7.2 sections; `validate_chunking(c)`; `effective_chunking(cfg, ext: str | None, run: ChunkingOverrides | None) -> ChunkingSection`; `config_fingerprint(loader: str, loader_opts: Mapping, chunking: ChunkingSection) -> str`.
Tests (`tests/unit/test_config.py`; `{a,b}` abbreviates `test_x_a`, `test_x_b`): `test_example_config_validates`, `test_unknown_key_rejected`, `test_chunk_{overlap_must_be_less_than_size, overlap_max_half_of_size, size_bounds_per_unit}`, `test_{unit_change_override_requires_size, run_override_unit_change_requires_size, run_value_beats_extension_override, extension_override_beats_base, markdown_range_follows_second_stage}`, `test_{max_concurrent_agents_bounds, request_timeout_ge_agent_timeout, rewrite_margin_nonnegative, data_dir_and_allowed_roots_must_not_overlap_either_way, default_data_dir_and_allowed_roots_do_not_overlap, collection_name_rule, embedding_and_agent_grader_timeouts_fit_step_timeout, worst_case_warning_covers_full_critical_path, cost_budget_requires_pricing, filter_keys_must_be_whitelisted}`, `test_every_config_field_is_referenced`, `test_fingerprint_changes_with_every_chunking_field`. Acceptance: every rule of §6.2 and §7.3 has a failing-input test; `details.field` is the dotted path.

**T1.2 Loading.** `config/loading.py`: `load_config(path=None, *, cli_overrides=None, env=None) -> AppConfig`; `redacted_dump(cfg) -> dict`. Tests: `test_env_overrides_yaml`, `test_cli_overrides_env`, `test_secret_{key_in_yaml_rejected, value_pattern_rejected}`, `test_non_secret_keys_accepted` (`max_tokens`, `password_env`, `tiktoken_encoding`), `test_missing_config_file_uses_defaults`, `test_env_json_list_parsed`, `test_config_show_redacts_secrets`. Acceptance: `RAG_AGENTS__MAX_CONCURRENT_AGENTS=8` gives 8; a YAML `openai_api_key:` fails naming the key, never echoing the value.

**T1.3 Model factory and runtime.** `llm.py`, `runtime.py`:
```python
@dataclass(frozen=True)
class ChatModelSet: dispatcher; agent_grader; sufficiency_grader; rewriter; synthesizer      # BaseChatModel each
def build_chat_models(cfg: ModelsSection) -> ChatModelSet: ...   # init_chat_model(spec.model, temperature=, max_tokens=, timeout=, max_retries=)
def build_embeddings(cfg: ModelsSection) -> Embeddings: ...      # init_embeddings(spec.model, ...)
@dataclass
class Gates: llm: asyncio.Semaphore
class UsageTracker: ...   # callback(), add(role, model, in_tok, out_tok), check_budget() raises BudgetExceeded, snapshot() -> Usage
@dataclass(frozen=True)
class RunContext: ...     # §5.5: lives here so graph nodes and graph/run.py never import each other
async def guarded_call(tracker: UsageTracker, gates: Gates | None, role: str, fn: Callable[[], Awaitable[T]], *, timeout_s: float | None, est_tokens: int = 0) -> T: ...   # §5.2: the single gate owner; checks the budget again after the permit
async def run_with_policy(fn, *, max_attempts, initial_backoff_s, max_backoff_s, jitter, is_transient, sleep=asyncio.sleep, rng=None) -> PolicyOutcome[T]: ...   # §5.2: retries only; no gate, no timeout parameter
def is_transient(exc: BaseException) -> bool: ...
```
Tests: `test_each_role_gets_its_own_spec`, `test_missing_provider_package_gives_config_invalid_with_install_hint`, `test_usage_tracker_sums_across_parallel_calls`, `test_budget_exceeded_raises_before_next_call`, `test_budget_rechecked_after_gate_permit`, `test_embedding_tokens_estimated_and_counted`, `test_cost_none_without_pricing`, `test_callback_exception_does_not_break_call`, `test_gate_acquired_exactly_once_per_call`, `test_gate_wait_outside_step_timeout`, `test_gate_released_when_call_raises_or_is_cancelled`, `test_{run_with_policy_success_first_try, retries_transient_then_succeeds, timeout_marks_timeout_after_attempts, backoff_schedule_and_jitter_bounds, cancellation_propagates_not_retried, budget_exceeded_propagates, gate_released_during_backoff, is_transient_classification, no_retry_on_auth_error}`, `test_agent_fn_cannot_double_acquire_gate`. Acceptance: no network; the error names the missing extra; with `Semaphore(1)` and two concurrent calls, the second waits and its timeout clock starts only after the first releases; injected `sleep`, no real waiting; a `fn` that calls `guarded_call` on a `Semaphore(1)` never blocks itself.

### Phase 2: Ingestion

**T2.1 IDs, manifest, lock, paths.** `ingestion/ids.py` (§6.3); `ingestion/manifest.py` (`get`, `upsert`, `delete`, `list(*, limit, after_doc_id)`, `get_meta`, `set_meta`, `all_chunk_ids`); `ingestion/security.py` (`data_dir_lock(path)`, `ensure_data_dir(path)` creating it mode 0700, `resolve_under_roots(raw, roots, *, follow_symlinks) -> Path`, `check_zip_limits(path, *, max_uncompressed, max_ratio)`); `types.py` per §8. Tests: `test_{doc_id_stable, chunk_id_changes_with_text, content_hash_normalises_newlines_and_unicode, list_keyset_pagination, lock_released_on_exception, data_dir_permissions_0700, default_data_dir_and_allowed_roots_do_not_overlap, named_path_is_trusted_but_symlink_escape_rejected, named_path_containing_or_inside_data_dir_rejected}`, plus the path rows of §9 and `test_second_writer_fails_data_dir_locked`.

**T2.2 Splitting.** `ingestion/splitting.py`: `Chunk` comes from `types.py`; `split_document(doc, *, doc_id, chunking, max_chunks) -> list[Chunk]` using `RecursiveCharacterTextSplitter`, `.from_tiktoken_encoder`, `MarkdownHeaderTextSplitter(headers_to_split_on=[(marker, name), ...])` and the second stage. Tests: `test_{recursive_respects_chunk_size, overlap_applied, token_strategy_counts_tokens, markdown_headers_in_metadata, markdown_large_section_split_further, too_many_chunks_error, page_locator_copied_to_chunks, chunk_ids_deterministic_across_runs}`, plus the two split rows of §12. Acceptance: no chunk exceeds `chunk_size` on any fixture.

**T2.3 Text-like loaders.** `loaders/{base,text,markdown,html,csv_,json_}.py`. Tests: `test_{markdown_title_from_heading, html_strips_script_style, csv_row_mode, csv_file_mode, json_list_of_objects, jsonl}`, plus the empty, binary, encoding, CSV and JSON rows of §12. Acceptance: stable `doc_key`s; only typed `RagError`s escape.

**T2.4 PDF and DOCX loaders.** `loaders/{pdf,docx}.py`, `tests/fixtures/make_fixtures.py` (good, image-only, encrypted, truncated and empty PDFs; DOCX including a zip bomb). Tests: `test_{pdf_text_pages, pdf_encrypted_with_password_env, docx_paragraphs_and_tables, docx_corrupt, docx_zip_bomb_rejected}`, plus the PDF rows of §12. Acceptance: pages are 1-based in chunk metadata.

**T2.5 Registry, adapter, plugins.** `ingestion/registry.py`, `loaders/{langchain_adapter,unstructured_fallback}.py`. Tests: `test_{resolve_by_extension, resolve_by_explicit_loader, plugin_must_implement_protocol, unstructured_policy_requires_extra}`, plus the unknown-format and any-format rows of §12 and `test_extension_content_mismatch_fails`.

**T2.6 Chroma store and contract tests.** `store/base.py` (vector-based `ChunkStore`, §6.6), `store/chroma.py` (`ChromaChunkStore` over `chromadb`, `build_store(cfg) -> ChunkStore`), `tests/contract/test_chunk_store_contract.py` (parametrised `backends` fixture). Tests: `test_{upsert_idempotent, upsert_same_id_overwrites_text_and_metadata, delete_removes, search_scores_in_unit_interval_sorted_desc, filter_equality, empty_store_search_returns_empty, space_is_cosine, search_does_not_block_event_loop, store_never_calls_an_embedding_function, filter_empty_and_multi_key, upsert_larger_than_max_batch_size, space_read_from_configuration}`. `store_never_calls_an_embedding_function`: the collection is built with an embedding function that raises. `filter_empty_and_multi_key`: `{}` (the default `retrieval.filter`), one key and two keys all return results. `upsert_larger_than_max_batch_size`: monkeypatch `get_max_batch_size` to 50 and upsert 120 chunks; plus one real run with 5,500 tiny chunks (marked slow); the count equals the input and a second upsert changes nothing. Acceptance: `score = clamp(1 - distance, 0, 1)`; the store takes only vectors; the adapter translates filters and slices upserts and deletes by the client's batch limit (§6.6).

**T2.7 Hugging Face loader.** `loaders/hf_dataset.py`: `HuggingFaceDatasetLoader(load_dataset_fn=None)`, `load(source, limits)`, `validate_hf_dataset_id(s) -> str`. Tests: `test_hf_{id_regex, rejects_local_path, rejects_builder_names, split_must_be_a_name, max_rows_uses_take, skip_rows, real_iterable_dataset_contract, id_field_makes_stable_doc_keys, unpinned_revision_warns, never_passes_trust_remote_code}`, plus the HF rows of §12. Acceptance: a 200-row dataset ingests twice and the second run is a no-op.

**T2.8 Pipeline.** `ingestion/pipeline.py` (§6.5) and the file walker. Tests (`tests/integration/test_pipeline.py`): `test_ingest_then_reingest_is_noop` (zero store writes and embedding calls), `test_{edited_doc_replaces_stale_chunks, chunk_size_change_replaces_chunks_without_duplicates, delete_order_chunks_then_manifest, delete_document_removes_chunks_and_manifest, prune_removes_vanished_sources, continue_on_error_collects_failures, dry_run_writes_nothing_calls_no_embeddings, run_limits_abort_before_embedding, concurrent_ingest_same_doc_is_serialised, loader_timeout_reports_failure, reindex_rereads_sources_from_source_json, embedding_dimension_cached_in_meta, embedding_batches_span_documents, store_calls_do_not_block_event_loop, file_too_large_rejected_before_read}` (the walker stats each file and raises `FILE_TOO_LARGE` before any loader opens it; this task owns that test; 200 one-chunk documents with `embed_batch_size=64` make 4 embedding calls), plus the crash, gc, lock and mismatch rows of §12. Acceptance: G6 on the fixture corpus (all formats); report counts equal store counts.

**T2.9 CLI: ingest, docs, config, and a minimal `RagApp`.** `cli.py`; `app.py` with `RagApp.build(cfg, *, embeddings=None, chat_models=None, store=None)`, `ingest`, `list_documents`, `delete_document` only (T4.1 adds `query`; `build` already wires the store, manifest, gates, usage tracker, registry and pipeline, so the CLI and the ingest acceptance run before the graph tasks). Tests (`tests/cli/`): `test_cli_{ingest_flags_override_config_and_extension_overrides, invalid_overlap_exit_2, strategy_token_without_size_exit_2, ingest_partial_exit_3, config_validate_ok_and_fail, docs_list_delete_prune_gc, hf_flags_build_source, named_path_outside_allowed_roots_ingests, ingest_without_path_uses_allowed_roots, ingest_data_inbox_matches_no_path_route}`. The CLI builds `Source(trusted_root=...)` for each PATH (§6.1). Acceptance: `rag ingest tests/fixtures/corpus --chunk-size 500 --chunk-overlap 50` works end to end with the default config (no `allowed_roots` change) through `RagApp.build(cfg, embeddings=DeterministicFakeEmbedding(...))`, and `rag ingest ./data/inbox` and `rag ingest` (no path) ingest the same documents.

### Phase 3: Query graph

**T3.1 State, schemas, prompts.** `graph/state.py` (§4.4); `graph/schemas.py` (`SubQuestion`, `DispatchPlan`, `ChunkGrades(relevant: list[int])`, `SufficiencyOut`, `RewritePlan`, `AnswerOut`); `graph/prompts.py` (`render_sources(chunks, snippet_chars) -> str` with escaped fences; one system prompt per role plus `SYNTH_HEDGE_SYSTEM`, each declaring sources as data). Tests: `test_sources_are_fenced_and_numbered` plus the prompt rows of §9.

**T3.2 Planning and merge functions (pure).** `graph/planning.py`: `normalize_plan(raw, *, question, round, max_subquestions, already_asked) -> list[AgentTask]` and `merge_context(results, *, round, max_chunks, max_tokens) -> list[RetrievedChunk]` (round-robin across tasks, then score order, dedupe by `chunk_id`, stable). No LLM, no store, no clock. Tests: `test_{normalize_plan_dedupes_and_trims, normalize_plan_caps_subquestions, normalize_plan_empty_falls_back_to_question, normalize_plan_drops_already_asked, merge_round_robin_then_score_order, merge_dedupes_and_orders_stably, merge_respects_chunk_and_token_caps}`. Acceptance: pure functions, no I/O.

**T3.3 Nodes and routing.** `graph/nodes/*.py`, `graph/routing.py`. `async def <name>_node(state, runtime: Runtime[RunContext]) -> dict`; `retrieval_agent_node(task: AgentTaskInput, runtime)` (embed once via `guarded_call`, vector kept across retries, then `store.search(vector, ...)` under `asyncio.timeout(agent_timeout_s)`, then optional grade via `guarded_call`, all inside `run_with_policy` from `runtime`); the `aggregate` node calls `merge_context` and writes `last_round_s`; the grader implements the predictive rewrite check of §5.4; `route_after_plan(state, cfg) -> list[Send]`; `route_after_aggregate(state) -> Literal["grader","synthesizer","__end__"]`; `route_after_grade(state, max_rounds)` (reads `stop_rewrite`); `route_after_rewrite(state, cfg) -> list[Send] | Literal["synthesizer"]`. Models and store come from `GraphDeps` at build time, per-query objects from `runtime.context`. Tests: `test_{dispatcher_uses_normalised_plan, dispatcher_passthrough_makes_no_llm_call, agent_result_never_raises, search_timeout_retry_does_not_re_embed, agent_local_grading_off_marks_chunks_ungraded, ungraded_chunks_count_toward_floor, agent_top_k_from_query_overrides_config, aggregate_all_failed_flag, degraded_flag_sticky, predictive_check_skips_rewrite_and_degrades, predictive_check_allows_rewrite_when_it_fits, degraded_not_set_when_verdict_sufficient_near_deadline, grader_auto_insufficient_below_floor_without_llm_call, rounds_zero_builds_graph_without_grader, synth_abstains_without_evidence_no_llm_call, on_insufficient_abstain_vs_hedge, require_citations_downgrades_to_insufficient}`, plus the citation, fallback and crash rows of §9 and §12. Acceptance: contracts of §4.5; no prompt contains a chunk ID.

**T3.4 Assembly and run.** `graph/build.py`, `graph/run.py` (§5.5). `build_graph(cfg, deps) -> CompiledStateGraph` via `StateGraph(RagState, context_schema=RunContext, input_schema=RagInput, output_schema=RagOutput)` and `add_conditional_edges("dispatcher", route_after_plan, ["retrieval_agent"])`; **no node `timeout=`**. Tests (`test_graph_e2e.py`): `test_e2e_{answer_with_citations, rewrite_round_improves_context, insufficient_evidence}`, `test_recursion_{limit_allows_max_rounds, backstop_maps_to_loop_limit_exceeded}`, `test_graph_mermaid_contains_node_names`, plus the provider, timeout, deadline, budget, injection and empty-store rows of §9 and §12. Concurrency (`test_concurrency.py`): `test_peak_concurrency_never_exceeds_n[1,2,4,8]` (counter at node entry and exit), `test_n1_runs_agents_serially`, `test_n1_and_n4_return_same_context_with_deterministic_fakes`, `test_request_max_agents_cannot_exceed_config_cap`, `test_two_concurrent_queries_each_respect_n_and_global_gate`, plus the gate and deadline rows of §12 (including `test_fake_clock_55s_rounds_skip_rewrite_and_synthesize_degraded`: fake clock, each retrieval round advances it 55 s, dispatcher 1 s; after round 1 `1 + 55 + 30 + 55 + 30 + 60 + 5 = 236 > 180`, so the rewrite is skipped, `degraded=True`, `status` is answered and total fake time stays under 180 s; a twin with 20 s rounds does rewrite). `GraphDeps` and `RunContext` take the fake clock, so nothing really sleeps. **Saturation pass criteria** (`test_saturated_gate_does_not_cause_agent_timeouts`): `provider_max_concurrent_calls=1`, N=4, M=4, `agent_timeout_s` shorter than the summed call time; peak provider calls is 1, all 4 agents `ok`, zero retries and timeouts, finished well inside `request_timeout_s`. Acceptance: with M=6 and a 50 ms store the observed peak is `min(N, 6)` and never above N, with no semaphore in the node.

### Phase 3 (cont.): Observability

**T3.5 Logging and tracing wiring** (owns §10 logging and tracing and `observability.langsmith.*`). Files: `observability/logging.py` (`configure_logging(cfg: AppConfig) -> None`, `redact(event_dict) -> dict`, `question_sha8(q) -> str`), `observability/tracing.py` (`configure_tracing(cfg: ObservabilitySection, env: MutableMapping[str, str]) -> None`), calls from `RagApp.build` (it already exists from T2.9; this task adds `configure_logging` and `configure_tracing` to it), and the audit events (`ingest_started`, `ingest_finished`, `document_deleted`) emitted by the pipeline. Tests: `test_logs_are_json_with_request_id`, `test_secret_redaction_filter`, `test_logs_never_contain_chunk_text_at_info` (a full fake-LLM query through `run_query`, captured logs scanned for fixture chunk text, question text and a fake API key), `test_log_document_text_flag_enables_text`, `test_audit_events_logged`, `test_tracing_off_by_default_sets_no_env`, `test_tracing_on_sets_tracing_project_and_hide_inputs`, `test_tracing_never_writes_api_key`. Acceptance: with tracing disabled no `LANGSMITH_*` variable is set by the app; `test_every_section9_test_exists` is **not** here, it runs in T4.3 once every test file exists.

### Phase 4: Query interface and eval

**T4.1 `rag query` and `RagApp.query`.** `app.py` (adds `query` to the T2.9 class, §8), `cli.py` (query). Tests: `test_cli_query_{json_shape, max_agents_flag, top_k_flag_reaches_agents, error_exit_4_and_error_shape}`, `test_filter_key_not_whitelisted_rejected`, `test_query_startup_checks_collection_fingerprint`, `test_app_build_accepts_injected_fakes`, `test_question_longer_than_max_question_chars_rejected`. Acceptance: `rag query --json` validates against `QueryResult`.

**T4.2 Eval smoke.** `eval/{runner,metrics}.py`, `eval/datasets/fixture.jsonl`, `tests/fixtures/corpus/*`, `rag eval run`. `hit_rate_at_k(results, k)`, `mrr(results)`, `citation_validity(results)`, `check_thresholds(metrics, cfg: EvaluationSection) -> list[GateFailure]`. Tests: `test_{hit_rate_at_k, mrr, citation_validity, threshold_gate_fails_below_minimum, eval_offline_smoke_runs_whole_pipeline_with_fakes}`; live `tests/live/test_eval_live.py::test_thresholds_hold_on_fixture`. The eval runner ingests `tests/fixtures/corpus` as a named path (trusted, §6.1), so it needs no `allowed_roots` change.

**T4.3 README, ADR files, and the test-ledger gate.** Quick start, config table, security notes (provider data flow, query-during-ingest unsupported), backup and restore, ADRs expanded from §13. Final test `tests/unit/test_plan_ledger.py::test_every_section9_test_exists` (enforces G8): it parses the backticked `test_*` names in §9 and §12 of `docs/PLAN.md` (expanding the `{a,b}` shorthand) and fails if any is not defined under `tests/`; it runs last because every other task has added its tests by then. Acceptance: the quick start (`rag ingest tests/fixtures/corpus`, then `rag query ...`) works from a clean clone with the default config and the corpus path typed on the command line; `rag ingest` with no path ingests `./data/inbox`.

**Milestone 2 backlog (not scheduled):** HTTP API with auth, limits, jobs, uploads; URL loader with SSRF guard; PII redaction and injection flagging; metrics; eval judge, sweep, baselines; OCR; hybrid search and reranking; Qdrant adapter; Dockerfile and backup script; multi-turn memory.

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

Run 2026-12-29 on Python 3.13 in a clean venv: langgraph 1.3.6, langchain 1.7.1, langchain-core 1.9.7, langchain-text-splitters 1.2.0, langchain-chroma 1.2.0 (spikes only, ADR-003), chromadb 1.5.9, datasets 5.2.0, pydantic-settings 2.16.4, pypdf 7.4.2, python-docx 1.2.0, httpx 0.29.0, tiktoken 0.14.0. Scripts: `/opt/data/cache/scratch/spike/spike_*.py` (T0.2 commits them as `spikes/`). Python 3.11 and 3.12 were **not** run. Extra observations: `StateGraph(state_schema, context_schema=None, *, input_schema=None, output_schema=None)`; `Send`, `TimeoutPolicy`, `NodeTimeoutError`, `GraphRecursionError` and `Runtime` import from `langgraph.types`, `.errors`, `.runtime`; a missing HF split raises `ValueError`, an unreachable id offline `ConnectionError`; `from_tiktoken_encoder` needed network; pypdf raises `EmptyFileError` (empty), `PdfStreamError` (garbage, truncated), `FileNotDecryptedError` (encrypted; `decrypt("pw")` works), blank page text is `""`; python-docx on junk raises `zipfile.BadZipFile`; `AIMessage.usage_metadata` exists.

### 16.3 Ledger

- **Verified by running (S1-S6):** `StateGraph`/`Send`/conditional-edge imports and signatures, `Runtime`, `context_schema`, `input_schema`/`output_schema`, `ainvoke(context=)`, `draw_mermaid`; `max_concurrency` throttling `Send` and node timeouts counting queue wait (both observed on langgraph 1.3.6; the docs state neither); super-step count (S1e, **measured by review 2**: minimum `recursion_limit` is `4R+6` for R = 1, 2, 5); Chroma overwrite, delete, filter and silent space behaviour, both through `langchain-chroma` (S2) and directly through `chromadb` with precomputed vectors (S2b, which also showed the langchain by-vector relevance method returns raw distance); HF `take`/`skip`, slice failure and the local-path hazard; splitters, markdown headers, fakes, pypdf and python-docx errors, YAML settings precedence, callback `raise_error` semantics.
- **Imports verified, real calls unverified:** `init_chat_model`, `init_embeddings`. **Verify at implementation (S7, live):** `with_structured_output(PydanticModel)` on real providers, real `usage_metadata`, real rate-limit exception attributes, whether `RetryPolicy` can replace `run_with_policy`.
- **Verify at implementation:** Python 3.11 and 3.12 behaviour (CI); `LANGSMITH_PROJECT` env name (`LANGSMITH_TRACING`, `LANGSMITH_API_KEY` seen in ref 5; `LANGSMITH_HIDE_INPUTS` in ref 11).
- **Not run or not verified (optional or deferred):** `UnstructuredLoader`, httpx IP pinning, Qdrant capabilities.

---

## 17. Risks and open questions

| # | Risk (likelihood / impact) | Mitigation |
|---|---|---|
| R1 | LangChain/LangGraph APIs change again (high / medium) | Version ranges and lockfile; our own interfaces (`ChunkStore`, `DocumentLoader`, `llm.py`); spike scripts re-run in CI weekly against latest |
| R2 | `max_concurrency` stops throttling `Send` (low / medium) | Guard test; per-query semaphore fallback |
| R3 | Cost: at least 3 LLM calls per query, plus 2 per rewrite round, more with `local_grading` (high / medium) | Budgets, `passthrough`, `local_grading: false`, small models for non-synthesis roles |
| R4 | Thread-based loader timeouts cannot kill a stuck parser (medium / medium) | Size and page caps; failure reported, run continues; process isolation deferred |
| R5 | Grader inconsistency (medium / medium) | Loop cap, duplicate filter, deterministic floor, grader-error fallback |
| R6 | Prompt injection partly succeeds (medium / medium) | Defence in depth (§9); no tools, so the worst case is manipulated answer text; live injection rows |
| R7 | Chroma single-writer and scale limits (low / medium) | Lock, documented limits, contract tests ready for Qdrant |
| R8 | Per-page chunking cuts context at page breaks (medium / low) | Accepted; revisit with eval data |
| R9 | Provider outage or model deprecation (medium / high) | Retries, clear errors, model IDs only in config |

**Open questions (for the requester)**
1. Is OpenAI acceptable as the default chat and embedding provider, or should the default be another provider or a local stack?
2. Expected corpus size and largest file? (Plan assumes up to 500k chunks and 50 MiB files.)
3. Are scanned PDFs expected? If yes, OCR becomes a task.
4. Is an HTTP API wanted soon (milestone 2), with per-user auth? Is URL fetching needed?
5. Is multi-turn chat needed? The plan is single-turn.
6. Which Hugging Face datasets first, and are any private?
7. May document text go to third-party LLM providers? That decides whether local models are mandatory and when PII redaction moves up.
8. Licence and repo conventions? Acceptable cost per query and per ingest run (to set real `limits.*`)?
