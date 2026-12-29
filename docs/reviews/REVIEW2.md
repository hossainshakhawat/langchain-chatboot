> **Historical record.** Independent design review 2 of an earlier draft of `docs/PLAN.md`, v2 (about 85 KB). Finding ids in this file: MJ1-MJ3 and minors; the plan cites them as `R2-<id>` (Appendix A of the plan). The reviewer worked in a scratch environment: local paths and the file names of earlier drafts were replaced by placeholders (`<reviewer scratch>`, "the first draft", "the previous draft"); nothing else is edited, and line counts or sizes quoted below refer to those earlier drafts.

# Review 2: Agentic RAG plan v2 (PLAN.md, 829 lines / 85 KB)

Reviewer: Architecture Design Reviewer. PLAN.md, the first draft and GitHub were not touched. I used a scratch venv and scripts under `<reviewer scratch>/rev2venv` and `<reviewer scratch>/rev2mm`.

## Verdict: APPROVE WITH CHANGES

- No blockers remain.
- B1, B2 and M1-M11 are resolved in the text, with one caveat. The M2 fix (gate outside the timeout) conflicts with the `guarded_call` design in §10 (MJ1 below).
- The scope cut dropped no user requirement.
- Three majors remain. All are small text or task edits, not redesigns.
- The headline spike claims reproduce independently, and both Mermaid diagrams parse by machine.

## 1. Independent re-runs

| Check | How | Result vs plan |
|---|---|---|
| S1a: `max_concurrency` throttles `Send` | Re-ran `spike_langgraph.py` in a fresh venv: langgraph 1.3.6, langchain-core 1.9.7, Python 3.14 (the architect used 3.13) | **Matches exactly.** No cap gives peak 8. `max_concurrency` 2 gives 2. `max_concurrency` 1 gives 1. Semaphore 3 alone gives 3. `max_concurrency` 2 plus semaphore 3 gives 2. `input_schema`, `output_schema`, `context_schema`, `Runtime`, `ainvoke(context=)`, `draw_mermaid` and the `CompiledStateGraph` import all work. |
| S1b: node `TimeoutPolicy` counts queue wait | Same script (N=1, four 0.3 s tasks, `run_timeout=0.5`) | **Matches.** `NodeTimeoutError` at 0.50 s (plan says 0.51 s). B1's premise is real, and removing the node timeout is the right fix. |
| S1c: raising `Send` branch aborts the whole `ainvoke` | Same script | **Matches.** `RuntimeError boom` propagates and there are no partial results. |
| S3: HF streaming and slice syntax | Re-ran `spike_hf.py` offline with `datasets` 5.2.0 | **Matches.** `train[:5]` with `streaming=True` gives `ValueError: Bad split`. The same slice works without streaming. `.take()` and `.skip().take()` work. A local directory loads, and the `json` and `text` builders read arbitrary local files, so the local-path hazard behind M8 is real. This confirms my v1 inference. |
| S1e: super-step count (plan says "Not measured") | New script `rev2mm/s1e.py`: plan topology, stub nodes, M=3, binary-searched `recursion_limit` | **Plan's formula holds.** Minimum limit that completes is 10, 14 and 26 for R=1, 2 and 5. That is `4R+6`, so steps are `4R+5` and the limit must exceed the step count by 1. The plan's `4R+10` leaves 4 spare. The T0.2 ledger can mark S1e as measured. |
| Mermaid | `mermaid@11.x` `mermaid.parse()` under jsdom on both fenced blocks, with a negative control | **Both parse** (`flowchart-v2`). The control (`A[ -->`) fails as expected. |

Small accuracy note: §6.1.1 says `trust_remote_code` is "not in the 5.2.0 signature". That is true, but my run shows the kwarg is accepted silently (it flows into `config_kwargs`, and the call returned a row). The guard test `test_hf_never_passes_trust_remote_code` therefore matters, and the wording should not suggest the library would reject it.

## 2. Resolution of review-1 findings (checked in the text, not the table)

| # | Status | Evidence and residual |
|---|---|---|
| B1 | **Resolved** | §5.2 has no node `timeout=`. T3.4 says "no node `timeout=`". Tests `test_n1_slow_agents_do_not_trip_timeouts` and `test_saturated_gate_does_not_cause_agent_timeouts` exist. The §4.5 contract excludes queue wait. |
| B2 | **Resolved** | §7.1 uses a whole-name regex `^(.+_)?(api_?key\|secret\|password\|passwd\|token\|access_key\|private_key)$` plus a value-pattern rule. I traced every example key by hand: `max_tokens*`, `max_context_tokens`, `tiktoken_encoding` and `password_env` pass. `openai_api_key`, `token`, `password` and `api_key` are rejected. Positive and negative tests exist (`test_non_secret_keys_accepted`, `test_secret_*`). |
| M1 | **Resolved** | FR3, G2 and the config comment all say "per query". The cap is LangGraph `max_concurrency` (verified above). The provider gate is the process-wide bound. Tests count at node entry and exit, and a two-query test exists. The per-query semaphore fallback is documented. |
| M2 | **Partly resolved, see MJ1** | §5.2 puts the gate outside `asyncio.timeout` and releases it during backoff. §10's `guarded_call` then also acquires the same gate. |
| M3 | Resolved | `data_dir/.lock` via `filelock`, `DATA_DIR_LOCKED`, and a test. Query-during-ingest is explicitly unsupported (a documented limitation, acceptable under A1). |
| M4 | Resolved | `config_fingerprint` covers the loader name, loader options and the resolved per-extension `ChunkingSection`. A test enumerates every field. PII is deferred, so the privacy hole is gone. |
| M5 | Resolved | §6.2 states the precedence: per-run > per-extension > base. A unit change must restate size and overlap. Tests exist. The shipped config no longer defeats the CLI flag silently, because `chunk_override_ignored` is logged. |
| M6 | Resolved | `local_grading` defaults to false and `None` counts as relevant. `degraded` replaces `min_successful_agents`, and no stale reference remains. §4.2 defines the cap behaviour (`hedge` or `abstain`). R=0 builds a graph without grader or rewriter. `test_every_config_field_is_referenced` enforces G7. |
| M7 | Resolved except for the interaction in MJ1 | `guarded_call` calls `check_budget()` explicitly. `BudgetExceeded` is re-raised through `run_with_policy` and the agent catch-all. Pricing fails closed. Embedding tokens are estimated. The S6 spike confirms callbacks swallow exceptions. |
| M8 | Resolved | The id regex, local-path and builder rejection, `.take()`/`.skip()` and `--hf-limit` are all in. A real-library contract test (`test_hf_real_iterable_dataset_contract`) exists. S3 reproduces. |
| M9 | Resolved, requirements intact | See §3. 133 KB went down to 85 KB. The deferred notes keep the SSRF, HTTP and PII designs. |
| M10 | Resolved with one gap | T0.2 is a gate before Phases 2 and 3, and a real spike ran. The gate says S1-S6 must pass, but S1e is "Not measured". I measured it (above). Record it in the plan. |
| M11 | Resolved | `source_json`, `docs prune`, `docs gc`, delete order (chunks, then manifest) and a `--reindex` limited to re-readable sources are in §6.4-6.6. Tests are listed in T2.8. |
| Minors m1-m22 | Mostly resolved | Of the minors, m19 is intentionally unchanged (ADR note plus S7). m11-m13 are deferred with notes. Remaining small items are in section 5. |

## 3. Scope cut: no user requirement lost

| Requirement | Where it lives now |
|---|---|
| Dispatcher | §4.1, §4.2, `normalize_plan`, fallback to a single task, `passthrough` strategy. Tests in T3.3. |
| Configurable concurrent agents, including N=1 | `agents.max_concurrent_agents` 1-16, per-query `--max-agents`, and `run_query` passing `max_concurrency=min(...)`. §5.4 covers N=1 and tests assert serial execution and the same context for N=1 and N=4. The cap is proven by node entry/exit counters for N in {1,2,4,8} with no semaphore in the node. |
| HF datasets | §6.1.1 and T2.7. CLI `--hf*` flags and `ingest.loaders.huggingface`. |
| PDF | §6.1 with five typed failures, T2.4, and fixtures for image-only, encrypted and truncated files. |
| Other formats | txt, md, docx, html, csv, json/jsonl, plus `LangChainLoaderAdapter`, config `plugins`, `text_fallback` and `unstructured`. e2e adapter, plugin and conditional `unstructured` tests exist. |
| Chunk size, overlap and strategy, validated | §6.2, §7.3, T1.1. Global, per-extension and per-run (`--chunk-size`, `--chunk-overlap`, `--strategy`). Strategy-aware bounds, an overlap rule stricter than the library (S4), and a unit-change rule. |

## 4. Remaining findings

### Blockers
None.

### Major

**MJ1. Provider-gate ownership is contradictory: either a self-deadlock or a regression of the M2 fix.**
- *Where:* §5.2 `run_with_policy(gate=...)` ("per attempt: `async with gate:` `async with asyncio.timeout`"), §10 `guarded_call` ("check_budget(), acquire `gates.llm`, call, record usage", "the only way nodes call a model or embedder"), T1.3 and T3.2 signatures.
- *Why it matters:* An agent attempt does embed, search and optional grade. There are two readings, and both are broken:
  - If the agent passes `gate=gates.llm` to `run_with_policy` and its `fn` calls `guarded_call`, the same non-reentrant `asyncio.Semaphore` is taken twice. When `provider_max_concurrent_calls` is reached, every holder waits for a second permit and the query deadlocks until `request_timeout_s`. The gate would also be held across the Chroma `to_thread` search, so it would count agents rather than provider calls.
  - If the agent passes `gate=None`, the gate wait happens inside `guarded_call`, inside `asyncio.timeout(agent_timeout_s)`. That is the load-induced spurious timeout and retry storm M2 was meant to remove.
  - `test_saturated_gate_does_not_cause_agent_timeouts` would catch it, but only after the design is chosen.
- *Fix:* Pick one owner.
  - Suggested: `guarded_call` is the only gate holder, per call.
  - `run_with_policy` loses its `gate` parameter.
  - The per-attempt timeout then covers only work after gate acquisition. Put a timeout inside `guarded_call` for the provider call, and have the attempt deadline cover non-provider work (search).
  - Alternatively, keep `run_with_policy(gate=...)` and make `guarded_call` gate-free for agents.
  - State the choice in §5.2 and §10, and add `test_gate_acquired_exactly_once_per_call` and a saturation test at `provider_max_concurrent_calls=1`.

**MJ2. The default `allowed_roots` contradicts the plan's own acceptance runs and quick start.**
- *Where:* §7.2 `allowed_roots: ["./data/inbox"]`, §6.1 and §9 (paths must resolve under a root), T2.9 acceptance (`rag ingest tests/fixtures/corpus --chunk-size 500 ...`), T4.2 (eval ingests `tests/fixtures/corpus`), T4.3 acceptance ("quick start works from a clean clone with the fixture corpus").
- *Why it matters:* As written, these runs fail with `PATH_NOT_ALLOWED`. Three acceptance criteria cannot pass without an unstated config change.
- *Fix:* Either state that tests and the quick start pass `--config` or `RAG_INGEST__ALLOWED_ROOTS` pointing at the fixtures, or say that explicitly named CLI path arguments are implicitly trusted (operator input under A1) while globs inside them stay root-checked. Add one test for whichever is chosen.

**MJ3. Cutting the observability and hardening tasks left tests and code with no owning task.**
- *Where:* §14 (`observability/logging.py`), §10 (logging, LangSmith wiring), §9, and §15, which now stops at T4.3.
- *Why it matters:*
  - No task builds `observability/logging.py`. The structlog configuration, redaction filter, `question_sha8` and audit events have no owner. The same goes for the LangSmith switch (`LANGSMITH_TRACING`, `hide_inputs`) and the 0700 `data_dir` permission.
  - §15 says tests named in §9 and §12 "belong to the task that owns the code". These §9 tests have no owner: `test_secret_redaction_filter`, `test_logs_never_contain_chunk_text_at_info`, `test_audit_events_logged`, `test_data_dir_permissions_0700`.
  - G8 ("each §9 mitigation has a named test") therefore cannot be met by the task list.
  - `observability.langsmith.*` config fields would fail the plan's own `test_every_config_field_is_referenced` meta-test.
- *Fix:* Add a small task (for example "T3.5 Logging and tracing wiring"). It should cover `observability/logging.py`, a `configure_tracing` function inside `app.py` or `runtime.py`, and `data_dir` permissions. List those tests under it. Or drop `langsmith.*` from the schema and the layout. Reconcile the layout entry either way.

### Minor
- **Undefined types.** `QueryRequest`, `QueryResult`, `Page`, `DocumentView` and `ChunkingOverrides` (defined only by signature in T1.1) are used but never defined in §4-§8. T3.3 uses `AgentTaskInput`, while §4.4 defines `AgentTask`. Define these or alias them.
- **`top_k` has no path into the graph.** `rag query --top-k` and `RagApp.query(top_k=)` exist, but `RagInput` and `RunContext` carry no `top_k`. `RunContext.cfg` could carry a per-query copy, but the plan does not say so.
- **Unit-change test gap.** Only `test_unit_change_override_requires_size` covers the unit-change rule. A per-run `--strategy token` without a size has no test.
- **Test-name drift.** §9 lists `test_filter_key_not_whitelisted_rejected` while T4.1 has `filter_whitelist`. §9 lists `test_delete_document_removes_chunks_and_manifest` while T2.8 has `delete_order_chunks_then_manifest`. `test_every_documented_code_exists` is in T0.1 and `test_http_status_mapping...` is gone, which is fine because there is no HTTP layer.
- **Layering rule.** The rule omits `llm` (graph imports it) and `eval`, and it does not say whether `ingestion` may import `llm`.
- **Request deadline vs rounds.** The §5.4 worst-case warning covers one round of agents. With default R=2 and `request_timeout_s: 120`, a degraded-but-slow query ends in `REQUEST_TIMEOUT` with no partial answer. Say so, or warn on the multi-round worst case.
- **HF ingest throughput.** Each HF row is one document, and `max_rows` defaults to 100,000. The plan does not say whether embedding batches span documents. If they are per document, 100k rows means 100k embedding calls. Specify cross-document batching.
- **Ledger.** Mark S1e as measured (I measured `4R+5` steps, so the minimum limit is `4R+6`). Python 3.11 and 3.12 are still unrun. The T0.2 gate covers them, which is fine.
- **README/§1.2 consistency.** G7 and G8 are tied to meta-tests that only check name occurrences ("leaf name appears somewhere in `src/` outside `config/`"). That is weak but acceptable as a smoke net.

## 5. What I did not check
- Python 3.11 and 3.12 behaviour, and the real provider paths (S7): `with_structured_output`, real `usage_metadata`, the 429 exception shape. Nothing was run against live LLMs, and I did not run the other spike scripts (`spike_chroma`, `spike_pdf`, `spike_misc`).
- I accepted the architect's S2 (Chroma), S4, S5 and S6 results without re-running them.
- Mermaid was parsed with `mermaid.parse` under jsdom, not rendered with `mmdc`. Layout and legibility were not inspected.
- HF behaviour against the real Hub (private datasets, auth, network errors).
- Prompt text quality (the plan names prompts but does not include them), and cost and latency numbers (NFR1 is reported only).
- GitHub and the target repository (not touched, per instructions).
