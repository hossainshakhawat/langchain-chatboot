# Agent design

**Purpose.** The design of the agents inside the system: dispatcher, retrieval agents, the M2 grader and rewriter, and the synthesizer; the LangGraph state graph and its state; fan-out to N concurrent agents (N = 1 included), concurrency control, timeouts, deadlines and the extractive fallback, tolerant parsers, degraded modes and agent-level tests.

**See also:** [STATUS](STATUS.md) · [PLAN](PLAN.md) · [TECH_STACK](TECH_STACK.md) · [PROCESS](PROCESS.md)

Agents here are **bounded pipelines, not free-form tool-calling agents**: a retrieval agent only embeds and searches, the LLM stages that read documents have no tools, and every step has a timeout and a retry budget ([AD1](TECH_STACK.md#decisions)). Requirements and the M1 task list are in [PLAN](PLAN.md); configuration keys named below are in [Configuration](TECH_STACK.md#configuration); failure rows (F9-F15, F19, F22) are in [Testing strategy](PROCESS.md#testing-strategy).

## State graph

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

### Nodes

| Node | Writes | LLM calls | Notes |
|---|---|---|---|
| `dispatcher` | `plan`, `round=0`, `sub_questions_history` | 1, or 0 with `strategy: passthrough` | Asks for structured output `DispatchPlan`; **tolerant parsing:** on a parse or schema error `parse_dispatch_plan` tries the raw text (JSON object or array in prose or fences, numbered or bulleted lines); only then one task with the original question (`degraded`). `normalize_plan` caps and de-duplicates |
| `retrieval_agent` | `agent_results` (append), `RunContext.progress` | 0 | Embed, search (via `to_thread`). **Never raises** except `BudgetExceeded` and cancellation; returns `ok`, `failed`, `timeout`, or `skipped` when the soft deadline passed before a step started |
| `aggregate` | `context`, `all_agents_failed`, `degraded` | 0 | Rules in [Behaviour rules](#behaviour-rules) |
| `grader` [M2.2] | `grade`, `evidence_sufficient`, `stop_rewrite` | 1, or 0 below `min_relevant_chunks` | Sees numbered snippets, never chunk IDs |
| `rewriter` [M2.2] | `plan`, `round+1`, history | 1 | Code drops sub-questions already asked; nothing left → `synthesizer` |
| `synthesizer` | `answer`, `citations`, `status`, `rounds`, `soft_deadline_hit`, `answer_mode` | 1, or 0 with an empty context | Numbered-source prompt: the sources sit in one `<sources>` data block (chunk text and the question are both escaped, so neither can close it or forge a second block), the system prompt states the instruction hierarchy and a short reminder follows the sources; code validates `[n]` markers and drops invalid ones, and strips `<source>` tags, `file://` URLs and the local paths of the sources it was given that the model copied into its answer (best effort; a URL route or a path it was not shown stays; paths stay in the structured `citations`, and the extractive fallback prints each excerpt's source URI by design); raises `UpstreamModelError` on failure ([Deadlines](#deadlines)). A small model that ignores the citation format yields `insufficient_evidence` under `require_citations` (RK12) |

### Behaviour rules

- **Ranking.** Dedupe by `chunk_id` keeping the best score; pick round-robin across sub-questions (each in score order) up to `max_context_chunks` and `max_context_tokens`, so none starves; final order score descending, then `chunk_id`.
- **Insufficient evidence.** `status=insufficient_evidence`. `on_insufficient: hedge` (default) and `abstain` behave the same in M1, which has no grader: every `insufficient_evidence` result carries `abstain_message` and no citations, never the model's own text (the hedging prompt is declared and unused until M2.2 gives `hedge` a meaning); an empty context abstains with no model call. `require_citations: true` turns an answer with no valid `[n]` marker into `insufficient_evidence`. **An answer that is only citation markers and punctuation (`[1]`, `[1] [2]`) says nothing:** it becomes `insufficient_evidence` with the fixed abstain message and `degraded=true`, whatever `require_citations` is. **The model refuses with `NOT_FOUND`:** the synthesizer prompt asks for the single word `NOT_FOUND` when the sources do not state the answer to this exact question; code maps a reply that is only that word to `insufficient_evidence` with the fixed abstain message (punctuation, emphasis and trailing `[n]` markers around it are allowed, and copied `<source>` tags are stripped first; a sentence that merely starts with `NOT_FOUND` is an answer; `degraded` unchanged: an honest refusal is not a failure). This only helps when the model complies, and it cannot catch a near-miss (a value from a similar passage about another subject): that needs the M2.2 grader.
- **`max_rewrite_rounds = 0` (the only M1 value):** the graph is built without grader and rewriter; `evidence_sufficient` is `null`.
- **Degraded flags and fallbacks:** see [Degraded modes](#degraded-modes); `degraded=true` whenever any agent ended `failed`, `timeout` or `skipped`, or any fallback fired.

### Loop cap (M2)

`round` increments only in `rewriter`; `route_after_grade` compares it to `max_rewrite_rounds`. Backstop: `recursion_limit = 4R+10`; S1e measured the minimum completing limit as `4R+6` for R = 0, 1, 2, 5. `GraphRecursionError` maps to `LOOP_LIMIT_EXCEEDED` and signals a routing bug. M1 (R = 0): limit 10.

### State schema

```python
# graph/state.py   (shared types live in types.py; see CLI and HTTP contract (TECH_STACK.md))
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

Fields without a reducer are overwritten; `operator.add` appends; parallel update order is not guaranteed; a `Send` worker receives only its payload (refs 1-3). Token usage lives in `UsageTracker`, not in state.

### Node contracts

`retrieval_agent` always returns an `AgentResult`. One attempt is embed (model call) then search; **each step has its own `agent_timeout_s`**, so a node takes at most `attempts * 2 * agent_timeout_s + waits` of work (`waits` in Deadlines); queue wait is **not** part of that bound. `grader` and `rewriter` never see chunk IDs; `synthesizer` never emits a citation number it was not given. **Retry note (R1-m19):** `run_with_policy` is kept over LangGraph's `RetryPolicy` because tests need an injectable clock, crashes must become results, and `BudgetExceeded` must pass through; if live check S7 shows `RetryPolicy(retry_on=...)` plus a final `try/except` is enough, M1.2 may be simplified.

## Concurrency

### Fan-out

1. `dispatcher` produces M tasks (1..`max_subquestions`); `route_after_plan` returns M `Send("retrieval_agent", AgentTaskInput)` objects that run in one super-step, with `top_k` and `filters` merged over config (filter keys validated by `RagApp.query`).
2. **Per-query cap = LangGraph `max_concurrency`** (core requirement, M1): `run_query` passes `config["max_concurrency"] = min(request max_agents or cfg N, cfg N)`; S1a measured peaks of 2, 1 and 8 for caps 2, 1 and none. The docs do not state this throttling, so it is **observed, not documented**: `peak_concurrency_never_exceeds_n` guards it and a per-query semaphore is the fallback (RK2).
3. **Model-server gate [M2.1].** M1 has none: a query is bounded by N, M, per-step timeouts and the token budget, the CLI runs one query per process and `rag serve` runs queries one at a time (`api.max_concurrent_queries: 1`; a second request gets `BUSY`, so waiting never counts against a deadline); `guarded_call` already takes a `gates` parameter, so M2 adds the gate without touching callers (A.1).
4. **Sync libraries.** Chroma and pypdf are synchronous. `ChunkStore.search` takes a **precomputed vector** and runs in `asyncio.to_thread`; the agent embeds the query itself through `guarded_call`, so the store never calls a model behind our back ([Store](TECH_STACK.md#store)).

### Execution policy

```python
# runtime.py
async def guarded_call(tracker, gates: Gates | None, role: str, fn, *, timeout_s: float | None, est_tokens: int = 0) -> T:
    tracker.check_budget()                                   # cheap early exit: used >= max leaves no budget to start a call
    async with (gates.llm if gates else nullcontext()):      # M1: gates is None. M2: the permit wait is NOT covered by timeout_s
        tracker.check_budget()                               # re-check after the permit
        async with asyncio.timeout(timeout_s): result = await fn()     # TimeoutError is transient
    tracker.record(role, result, est_tokens); return result
async def run_with_policy(fn, *, max_attempts, initial_backoff_s, max_backoff_s, jitter, is_transient, sleep=asyncio.sleep, rng=None) -> PolicyOutcome[T]
    # retries only: no gate, no timeout of its own; PolicyOutcome.status in {"ok", "failed", "timeout"}
```

The agent's `fn` is `embed (guarded_call, timeout_s=agent_timeout_s)` then `search (asyncio.timeout(agent_timeout_s))`; the query vector is kept in the closure, so a retry after a search timeout does not embed (or pay) again.
- **Timeouts by caller.** The value given to `guarded_call` is the effective bound, so client settings must fit inside it: agent embedding uses `agent_timeout_s` with `models.embeddings.timeout_s <= agent_timeout_s` and `max_retries: 0` (validated; `run_with_policy` owns retries); dispatcher and synthesizer use `models.roles.<role>.timeout_s`; ingestion embedding batches use `models.embeddings.timeout_s`.
- **Retries.** `agent_max_attempts` total attempts of the embed-then-search sequence; delay `min(max_backoff, initial * 2**(attempt-1))`, full jitter if enabled. **Transient errors:** `TimeoutError`, `httpx.TransportError` (including connection refused while a local server starts), `status_code` in {408, 409, 429, 500, 502, 503, 504}, classes named `*RateLimitError`, `*APIConnectionError`, `*APITimeoutError`; 401/403, model-not-found, validation and programming errors fail at once.
- **Crash isolation.** The node catches `Exception` and returns `AgentResult(status="failed", error=AGENT_CRASH)`, because a raising branch discards the whole super-step (S1c). `BudgetExceeded` and `CancelledError` are re-raised.
- **No node-level timeout (R1-B1).** A node timeout error raised inside a `Send` branch fails the whole `ainvoke` (S1c) and would discard crash isolation, so every step is bounded by its own `asyncio.timeout` inside the node and failures are returned as results. Whether queue wait counts against a node timeout is version-dependent (S1b was not reproduced on langgraph 1.3.6); the design does not rely on either behaviour.

### Backpressure

Tasks beyond N wait inside LangGraph (the wait counts against the request deadlines only); budgets are checked before every call; the soft deadline stops new work and the hard deadline cancels pending tasks. [M2] Calls beyond the gate queue FIFO.

### N = 1

**N = 1.** Same code path: `max_concurrency=1` runs the M tasks one at a time (S1a), so latency is about the sum of the agents; tests assert "serial" only, and with deterministic retrieval the merged context is identical for N=1 and N=4. Cheapest mode: `dispatcher.strategy: passthrough`.

### Deadlines

**Soft deadline (`limits.soft_deadline_s`, default 240): "synthesize now".** `RunContext.deadline.soft_passed()` is read at step boundaries with an injected clock.
1. A `retrieval_agent` that has not started a step when the soft deadline has passed returns `status="skipped"` without calling anything. Running steps finish, so the overrun is at most one `agent_timeout_s`.
2. What was collected goes to the synthesizer, with `timeout = min(models.roles.synthesizer.timeout_s, hard_remaining - 1)`. The result has `degraded=true`, `soft_deadline_hit=true` and normal citations. [M2.2] The grader and rewriter are skipped and no new round starts.
3. If nothing was collected the query ends with `REQUEST_TIMEOUT` (`details.phase = "soft_deadline"`).

**Hard deadline (`limits.request_timeout_s`, default 420): extractive fallback, not an empty error.** `run_query` wraps `graph.ainvoke` in `asyncio.timeout(request_timeout_s)`. Cancelling the graph discards its state, so every finished `AgentResult` is also appended to `RunContext.progress`, a plain list owned by the query (`RunContext` lives in `runtime.py`, below `graph`, so nodes and `run.py` do not import each other). When `run_query` catches `TimeoutError`, `BudgetExceeded` or `UpstreamModelError` (a failing or stuck synthesizer) and `progress` holds chunks, it returns an **extractive fallback** instead of raising:
- `status="extractive_fallback"`, `answer_mode="extractive"`, `degraded=true`, `deadline_hit="hard"` for a timeout.
- `answer` is the top `limits.extractive_max_chunks` merged chunks (default 5) as numbered excerpts with source and page, built by the pure `extractive_answer(chunks, max_chunks)`; `citations` are those chunks. **No model call, no network.** `usage` is the tracker snapshot, so calls already paid for stay visible.
- With no chunks the original error is raised; `limits.extractive_fallback: false` does the same. Programming errors (`INTERNAL`) are never masked.

### Startup checks

**Startup checks** (`validate_runtime(cfg)`, run by `rag config validate` and `RagApp.build`):
- Error: `request_timeout_s < agent_timeout_s`.
- Error: `soft_deadline_s + agent_timeout_s + models.roles.synthesizer.timeout_s > request_timeout_s`: this budgets **one synthesizer attempt** after the soft deadline, not its retries (`agent_max_attempts` times), so a slow synthesis with retries can still hit the hard deadline and return the extractive fallback. Defaults: 240 + 30 + 120 = 390 <= 420.
- Warning: `N > max_subquestions`.
- Warning: the **pre-synthesis worst case** exceeds `soft_deadline_s`. With `waits = sum(min(retry_max_backoff_s, retry_initial_backoff_s * 2**k) for k in range(agent_max_attempts - 1))`, M1 computes `dispatcher_timeout + ceil(M/N) * (agent_max_attempts * 2 * agent_timeout_s + waits)` (the dispatcher term is 0 with `passthrough`). Defaults: `60 + 1 * (2*2*30 + 0.5) = 180.5 s <= 240 s`.
- **What the check does not bound (PR-2):** waiting caused by other queries (none inside one M1 process; another process on the same model server can still cause it), and local-server stalls (model loading, GPU contention). It bounds this query's own steps, not the query, and the warning text says so; those cases are what the soft and hard deadlines are for. The gate-aware version is in A.1.
- **Local-latency defaults (A9).** The defaults are sized for an 8B-class model on one GPU: step timeout 30 s, dispatcher 60 s, synthesizer 120 s, soft deadline 240 s, hard 420 s. A slower machine must raise `models.*.timeout_s`, `agent_timeout_s` and the two deadlines together; the startup check rejects an inconsistent set and the live smoke test (M1.11) measures real latencies. Slow models make the soft and hard deadlines, and so the extractive fallback, fire more often (RK10); `dispatcher.strategy: passthrough` saves one slow call per query.

## Tolerant parsers

Small local models return malformed output more often (RK12). The **dispatcher** asks for structured output `DispatchPlan`; on a parse or schema error `parse_dispatch_plan` (M1.9) tries the raw text (JSON object or array in prose or fences, then numbered or bulleted lines) and only then falls back to one task with the original question. The **grader** verdict parser [M2.2] accepts JSON or a yes/no keyword; an unparseable verdict counts as sufficient. The **synthesizer** is validated in code: invalid `[n]` markers are dropped, and with `require_citations` an answer without a valid marker becomes `insufficient_evidence`. All of these set `degraded`.

## Degraded modes

| Situation | Behaviour | Visible as |
|---|---|---|
| Dispatcher error or unparseable plan | tolerant parse, then one task with the original question | `degraded` |
| An agent fails, times out or is skipped | siblings are kept | `degraded`, `agent_results[].status` (a timed-out step has `error.code=UPSTREAM_MODEL_ERROR`; only its span says `TIMEOUT`, see [Telemetry](#telemetry-optional-monitoring)) |
| Every agent failed | `ALL_AGENTS_FAILED` (`REQUEST_TIMEOUT` when the soft deadline skipped them all) | error |
| Soft deadline passed | unstarted agents `skipped`; synthesize from what was collected | `degraded`, `soft_deadline_hit`, `deadline_hit=soft` |
| Hard deadline, synthesizer failure, or `BudgetExceeded` in the synthesizer (before its call, because the budget was already spent (used >= max), or because its own call used more than the maximum (used > max; exactly the maximum keeps the answer)), with chunks | extractive fallback, no model call | `status=extractive_fallback`, `answer_mode=extractive`, `deadline_hit` |
| Same, with no chunks, or `extractive_fallback: false` | the original error | error |
| Insufficient evidence | M1: always the fixed `abstain_message` (no model text, no citations); [M2.2] `hedge` runs the hedging prompt | `status=insufficient_evidence` |
| [M2.2] Grader or rewriter error | treat as sufficient, or go to the synthesizer | `degraded` |

Slow local models reach the soft and hard deadlines more often, so the extractive fallback matters more than it would with a hosted model (RK10).

## Telemetry (optional monitoring)

The graph, the nodes and `guarded_call` report to a `Telemetry` facade (`observability/telemetry.py`) reached through a `ContextVar`: `RagApp.query` and `RagApp.ingest` set it, and with monitoring off it is a shared no-op, so no node asks "is Langfuse on". Layering: `observability` sits between `config` and `runtime` (see the layering test), imports no SDK, and the adapter (`observability/langfuse_backend.py`) is imported only when `observability.langfuse.enabled`. Spans (one trace per query or ingest run; names and fields in the [README](../README.md#observability-optional-monitor-the-agents-in-a-self-hosted-langfuse)):

| Span | Where | Fields set |
|---|---|---|
| `rag.query` | `graph/run.py: run_query` (root); a request refused before the graph (`app.py: RagApp.query`) opens the same root with only `request_id`, `question_chars` and `error_code` | `request_id`, `question_chars`; at the end `status`, `answer_mode`, `degraded`, `deadline_hit`, `rounds`, `citations`, `answer_chars`, token and call totals; on failure `error_code` |
| `rag.startup` | `app.py: RagApp.build`, only when the store cannot be opened after the telemetry was built (for example `EMBEDDING_MISMATCH`) | `error_code` |
| `dispatcher` | the node | `planned_tasks`, `plan_degraded` |
| `retrieval_agent` (retriever) | one per `Send` task, concurrent, each its own child | `task_id`, `status`, `attempts`, `latency_ms`, `hits`, `top_score`, `error_code`; a `failed` or `timeout` agent is also level `ERROR` with its code as text. **The span's code is not always the task result's code:** for a timed-out step (embed or search) the span's `error_code` is `TIMEOUT` (as on its `embed` child), while the `AgentResult.error.code`, the `agent_finished` log line and the `error_codes` in the `ALL_AGENTS_FAILED` details keep the classified public code `UPSTREAM_MODEL_ERROR`, which does not change; correlate them by `status=timeout` and `task_id` (the log line carries the same `task_id` and `status`). Other failures show the classified code (`AGENT_CRASH`) on the span and everywhere else, and the child then shows the exception class as `error_type`; an agent stopped by the budget has `status=failed`, `error_code=BUDGET_EXCEEDED` |
| `aggregate`, `synthesizer` | the nodes | agent counts, `context_chunks`, `deadline_hit`; `status`, `answer_mode`, `citations`, `degraded` |
| `llm.dispatcher`, `llm.synthesizer`, `embed` | `runtime.guarded_call`, once per attempt, so a retry is a second span | `role`, `model`, `provider`, `timeout_s`, tokens (`tokens_estimated` when the server reported none); `error_code` is `BUDGET_EXCEEDED`, `TIMEOUT`, `CANCELLED` or the exception class |
| `rag.ingest` | `RagApp.ingest` | `request_id` (also in the report and on every log line of the run), document and chunk counts, `failures`, `failures_<CODE>`, `reset`; level `WARNING` with the text `documents_failed` when any document failed (exit code 3) |

A span records an exception's **code or class name, never its message** (messages can hold text), sets its level to `ERROR` with the code (or `exception`) as a short status text, and re-raises it unchanged; the root `rag.query` is `WARNING` with `extractive_fallback`, `degraded` or `child_error` when the run is degraded or a descendant failed; cancellation (the hard deadline) closes every open span with `CANCELLED`. The usage numbers on the spans come from the same `UsageTracker.record` that feeds `QueryResult.usage`, so the two always agree. Failures of the monitoring itself never reach the request: they are counted (`GET /health`, `observability`) and the request result is identical with monitoring off, on or broken (tests in [PROCESS](PROCESS.md#observability-testing-rules)). `RagApp.close()` flushes with a timeout; the CLI calls it after `query` and `ingest`.

## Agent-level tests

Failure rows F9-F15, F19 and F22 are in the matrix in [Testing strategy](PROCESS.md#testing-strategy); the pure parts are tested in M1.9 and the nodes in M1.10 ([Task breakdown](PLAN.md#task-breakdown)). The tests that need the agent design to read:

**Concurrency tests (M1.10).** `peak_concurrency_never_exceeds_n[1,2,4,8]` (counter at node entry and exit, no semaphore in the node), N=1 serial, N=1 and N=4 same context with deterministic fakes, request `max_agents` capped by config

**M1.10 deadline tests** (rows F14, F15). Soft-deadline tests use `FakeClock` and never sleep. Hard-deadline tests use real short timeouts and a config built without `validate_runtime`, because they break the room rule on purpose.

- `soft_deadline_skips_unstarted_agents_and_synthesizes_degraded`: config N=1, M=4, `soft_deadline_s=100`, `agent_timeout_s=10`, `request_timeout_s=180`, synthesizer `timeout_s=60` (valid: 100 + 10 + 60 <= 180); each fake `search` advances the clock 40 s. **Pass:** agents 1-3 end `ok` (the third starts at 80 s), agent 4 `skipped`; the synthesizer runs once on those chunks; `degraded` and `soft_deadline_hit` true; every citation resolves.
- `soft_deadline_with_no_evidence_raises_request_timeout`: same config; the clock is past the soft deadline when the first agent starts. **Pass:** `REQUEST_TIMEOUT`, `details.phase == "soft_deadline"`, no synthesizer call.
- `hard_deadline_returns_extractive_fallback_with_usage`: config `request_timeout_s=0.3`, `soft_deadline_s=0.2`, `agent_timeout_s=0.1`; the fake synthesizer sleeps 5 s. **Pass:** result within 1 s, `status == "extractive_fallback"`, `answer_mode == "extractive"`, `deadline_hit == "hard"`, 1 to 5 resolving citations, `usage.llm_calls` equal to the fake call counter at that moment.
- No chunks, synthesizer error, `BudgetExceeded` in the synthesizer, or `extractive_fallback: false`. **Pass:** an extractive result with call counters unchanged by building it, or the original error code (F12, F15).
