> **Historical record.** Independent design review 1 of an earlier draft of `docs/PLAN.md`, v1 (about 133 KB). Finding ids in this file: B1, B2, M1-M11, m1-m22; the plan cites them as `R1-<id>` (Appendix A of the plan). The reviewer worked in a scratch environment: local paths and the file names of earlier drafts were replaced by placeholders (`<reviewer scratch>`, "the first draft", "the previous draft"); nothing else is edited, and line counts or sizes quoted below refer to those earlier drafts.

# Independent design review: Agentic RAG plan (LangChain + LangGraph)

Reviewer role: Architecture Design Reviewer. Target: `PLAN.md` (1705 lines, 133 KB, read in full). PLAN.md was not edited and GitHub was not touched.

## Verdict: APPROVE WITH CHANGES

The core design is sound and unusually well specified. It has a Send fan-out dispatcher, a documented two-layer concurrency cap, a bounded rewrite loop, and typed ingestion failures. Every user requirement has a concrete home. Two defects make a stated invariant or acceptance criterion impossible as written (B1, B2). About ten majors are specification gaps that would bite during implementation. A fixed plan would also be much smaller: the plan is roughly 2x the size the stated requirements need (see M9).

## 1. Requirements coverage

| User requirement | Where | Verdict |
|---|---|---|
| Dispatcher | §5 (`dispatcher`, `normalize_plan`, `route_after_plan`), §6.1, FR2 | Covered. Fallback to a single task on LLM failure. Caps at `max_subquestions`. |
| Configurable concurrent agents | `agents.max_concurrent_agents` 1..64, per-request `max_agents`, §6.1, §6.5, G2 | Covered, with caveats M1 and M2. |
| N=1 | §6.4: same code path, one semaphore slot, `passthrough` option | Covered. The index-order claim is unsafe (m10). The ceiling can break N=1 (B1). |
| Proof the cap holds | `InstrumentedStore`, `test_peak_concurrency_never_exceeds_n[1,2,4,8]`, acceptance "peak == min(N,6)" | Partly. It measures `search` only, cannot tell layer 1 from layer 2, and is per-request only (M1). |
| HF datasets | §7.2.1, T3.1 | Covered, with a security gap and a likely-invalid canonical example (M8). |
| PDF | `pypdf` loader with per-page locators and 5 typed failures, T2.4 | Covered, strong. |
| Other formats | txt, md, docx, html, csv, json/jsonl, plus `LangChainLoaderAdapter`, entry points, `text_fallback`, `unstructured` extra | Covered for the 7 built-ins. "Any other format" really means the optional `unstructured` extra, which has only a "requires extra" test and no fixture test. Add a tiny e2e adapter test (m21). |
| `chunk_size` / overlap / strategy, validated | §7.3 rules, §8.3, T1.1 tests, `--chunk-size` / `--strategy` flags, API per-job override | Validation is strong. Precedence and fingerprints are not (M4, M5). |

## 2. Findings

### Blockers

**B1. §6.2 "Hard ceiling" node timeout contradicts crash isolation and the semaphore design.**
- *Where:* §6.2 (hard ceiling row), §5.5, §6.3, T4.4 (`add_node(..., timeout=TimeoutPolicy(run_timeout=ceiling))`), ADR-007.
- *Why it matters:*
  - The semaphore is acquired inside the node. All M Send tasks start together, so queue wait counts toward `run_timeout`.
  - The ceiling is `attempts*(timeout+backoff)+5`, which is 61 s by default. At N=1 with M=6 and 20 s agents, the sixth task waits about 100 s, so LangGraph raises `NodeTimeoutError`.
  - Waits on `llm_gate` under multi-request load do the same.
  - A raise inside a super-step is transactional (confirmed in the docs). It discards all siblings' results and ends in a 500.
  - This breaks the plan's own guarantees: "agent timeout starts after slot acquired" and "never raises".
  - Doc check: the timeout applies per attempt, raises `NodeTimeoutError`, and is async-only on `langgraph>=1.2`.
- *Fix:* Drop the node-level `TimeoutPolicy`. `asyncio.timeout(request_timeout_s)` plus the in-node `run_with_policy` already bound everything. Alternatively set the ceiling to `ceil(M/N) * per_task_worst + slack`. Add `test_n1_slow_agents_do_not_trip_ceiling`. Also fix the §5.5 contract "returns in at most attempts*(timeout+backoff)", which excludes queue wait.

**B2. The §8.1 secret-key regex rejects the shipped example config.**
- *Where:* §8.1 `(?i)(api[_-]?key|token|secret|password)`, against the §8.2 example, G7, T1.1 `test_example_config_validates`, T1.2.
- *Why it matters:* The example config contains keys that match the rule, so the stated acceptance cannot pass. The matches are `max_tokens` (x6 models), `max_tokens_per_request`, `max_context_tokens`, `tiktoken_encoding` and `password_env`.
- *Fix:* Match full key names, not substrings. For example, reject keys that equal or end in `api_key`, `secret`, `password` or `token` after a delimiter, with an explicit allow-list (`max_*tokens*`, `*_env`, `tiktoken_encoding`). Alternatively reject by secret-looking values (`sk-…`). Add both a positive test (`max_tokens`, `password_env` accepted) and a negative test (`openai_api_key`, `password`).

### Major

**M1. "N concurrent agents" is a per-request cap, not a process cap.**
- *Where:* §6.1 step 3, §6.5 (`asyncio.Semaphore(n)` per request), FR3, G2.
- *Why it matters:* With `max_inflight_requests: 8` and N=4, up to 32 agents run at once. Only `llm_gate` bounds the providers. A user who sets "4 concurrent agents" will not get that.
- *Fix:* State the semantics in FR3, G2 and the config comment. Either add `agents.global_max_concurrent_agents` as a shared semaphore, or rename the knob to `max_concurrent_agents_per_request`. Add a two-request concurrency test.
- *Proof of the cap:* Instrument at the node entry and exit, not only `store.search`. Add a variant with the LangGraph `max_concurrency` key removed. Add another with the semaphore stubbed to unlimited to show layer 1 alone. Otherwise a passing test can mean either layer works.

**M2. `llm_gate` wait sits inside the per-attempt timeout.**
- *Where:* §6.1 step 4, §6.2.
- *Why it matters:* Under load the gate wait eats `agent_timeout_s`. Spurious timeouts trigger retries, and retries add more gated calls (a retry storm).
- *Fix:* Acquire the gate outside the timeout region and time only the provider call. Or give `run_with_policy` a `pre_acquire` hook. Add a test where the gate is saturated and agents still succeed.

**M3. CLI ingest and `rag serve` are separate processes writing the same Chroma and SQLite files.**
- *Where:* §14 ("single worker is required"), §9 (`rag ingest`, `rag docs delete`), §7.6, A5.
- *Why it matters:*
  - The plan says only one process may write, but the documented workflow is `rag ingest` from the CLI while the server may be running.
  - Embedded Chroma is not multi-process safe, and the server's in-memory index would not see the new chunks anyway.
- *Fix:* Add a `data_dir/.lock` (file lock) that CLI write commands take. When a server holds it, refuse with a clear error, or have the CLI call `POST /v1/ingest`. Document "restart serve after CLI ingest" if that is the chosen route. Add a test.

**M4. Fingerprints are incomplete, so G4 and G6 can silently fail.**
- *Where:* §7.4 (`splitter_fingerprint` = strategy, size, overlap, encoding, separators), skip rule, T2.2 `test_fingerprint_changes_with_each_setting`.
- *Why it matters:*
  - The fingerprint omits `markdown_headers`, `markdown_second_stage`, `min_chunk_chars` and `add_start_index`.
  - It omits the per-extension *effective* chunking, and the skip rule ignores `pii_redaction`, `injection_scan` and loader options.
  - Turning PII redaction on after the first ingest would leave unredacted chunks indexed. That is a privacy defect.
- *Fix:* Fingerprint the resolved `ChunkingSection` for that document's extension. Add an `ingest_fingerprint` covering `pii_redaction`, `injection_scan` and the loader options used. Say whether `content_hash` is pre- or post-redaction (it is currently ambiguous). Extend the test to enumerate every field.

**M5. Chunking override precedence is undefined, and the shipped config defeats the canonical example.**
- *Where:* §7.3 (`overrides`), §8.2 (`.md`: 800/100, `.csv`: 500/0), §9 canonical `rag ingest ./data/inbox --chunk-size 500 --chunk-overlap 50`, §10 per-job `chunking`, T2.8.
- *Why it matters:*
  - Does a CLI or API `--chunk-size` override a per-extension override? If not, `.md` files silently stay at 800.
  - An override that switches the strategy to `token` inherits the char-denominated 1000 and silently changes units.
- *Fix:* State the precedence: CLI/API job value > per-extension override > base config. Or make CLI flags apply to the base and warn when an extension override wins. Require `chunk_size` when an override changes `strategy` to or from `token`. Add tests for each case. Also say which range applies to `markdown` (it follows `markdown_second_stage`).

**M6. `local_grading=false`, `min_relevant_chunks` and the rest of the grading path are underspecified.**
- *Where:* §5.2 (`relevant: None`), grader row, `loop.min_relevant_chunks`, R3 mitigation, §6.2 min-success row.
- *Why it matters:*
  - With local grading off, every chunk has `relevant=None`. The auto-insufficient floor can then never be met, so every query burns all rewrite rounds. R3 sells `local_grading:false` as the cost lever, so the plan contradicts itself.
  - `agents.min_successful_agents` is described as "degraded" but nothing reads it: no state field, no node contract, no test. That violates G7 ("every knob read and tested").
  - When the grader says insufficient at the cap, §15.2 says "abstention or best effort" with no rule.
  - With `max_rewrite_rounds=0`, a sufficiency-grader LLM call still runs, and its result is unused.
- *Fix:*
  - Treat `None` as "relevant" for the floor count.
  - Either drop `min_successful_agents` or define "degraded" (a `degraded: bool` in the output, a log field and a test).
  - Define the synthesizer behaviour at the cap: answer from the best context with a hedge, or abstain.
  - Skip the grader when R=0, or document why not.
  - Add a meta-test that fails when any `AppConfig` field is not referenced outside the schema, so G7 is enforced rather than claimed.

**M7. Budget and cost controls are weaker than the plan claims.**
- *Where:* §12.3, `models.pricing` (0.0 in the example), `limits.max_cost_usd_per_request`, §11.2 denial-of-wallet row, §6.2 crash-isolation row.
- *Why it matters:*
  - Pricing defaults to 0.0, so the cost budget is a silent no-op while the config advertises $0.50.
  - LangChain callback handlers swallow exceptions unless `raise_error=True`, so "raise BudgetExceeded from the callback" may not stop anything.
  - The agent's catch-all converts `BudgetExceeded` to an `AGENT_CRASH` result. The client then gets 502 `ALL_AGENTS_FAILED` instead of 429, and `test_budget_429` cannot be satisfied through the agent path.
  - Embedding spend is not counted in the per-request budget.
- *Fix:* Check the budget explicitly in the node wrappers before each call (not via a callback). Re-raise `BudgetExceeded` from `run_with_policy` after releasing semaphores. Have `aggregate` raise it. Fail closed: if `max_cost_usd_per_request > 0` and the pricing for a configured model is missing, fail validation. Include embedding tokens, or document their exclusion.

**M8. HF loader: arbitrary `dataset` string, plus a likely-invalid canonical example.**
- *Where:* §7.2.1, §9 (`--hf-split "train[:200]"`), §10 (`"split": "train[:500]"`), T3.1, §11.2 B5.
- *Why it matters:*
  - `datasets.load_dataset(path)` accepts local directories and generic builders (`json`, `csv`, `text`). An API caller who can pass `dataset` reaches the local filesystem outside `allowed_roots`. That is a path-traversal bypass.
  - The loader uses `streaming=True` together with split-slice syntax `train[:N]`. The HF streaming docs (spot-checked) show `.take()` / `.skip()` for slicing and say nothing about slice syntax. I believe it fails on streaming datasets but did not run it.
  - The stubbed `load_dataset` test would hide the failure.
- *Fix:*
  - Validate `dataset` against `^[A-Za-z0-9][\w.-]*/[\w.-]+$` (optionally an allow-list). Reject existing local paths and builder names.
  - Replace slice syntax with a `max_rows` or `--hf-limit` option implemented via `.take()`. Restrict `split` to a name.
  - Add one real-library contract test against a tiny local-Parquet-backed `IterableDataset`. It must not reuse the stubbed `load_dataset`.

**M9. Scope and over-engineering: the plan builds a product around a spec that asked for a design.**
- *Where:* the whole plan. The user asked for a dispatcher, configurable concurrency, HF/PDF/any-format ingestion and configurable chunking. See the table in section 3.
- *Why it matters:* More surface means more of the issues above. Each cut-line item removes tests, a module and an attack surface. Everything cut or deferred below is a real feature the plan already designs, so the plan loses detail but no requirement.
- *Fix:* Add an explicit MVP cut line (suggested in section 3) and move the rest into the deferred backlog the plan already has.

**M10. No early verification spike for the ~20 "verify at implementation" items.**
- *Where:* §19.2 (20 occurrences), T0.1 to T4.4.
- *Why it matters:*
  - The plan has no literal TBDs, but several unverified items gate the headline requirement:
    - `max_concurrency` on Send
    - `ainvoke(context=)` and `Runtime`
    - `input_schema` / `output_schema` kwargs
    - Chroma overwrite-on-existing-id
    - `UsageTracker` callback hook
    - httpx SNI pinning
  - The plan discovers them in T2.6, T3.2 and T4.4, which is late and may force redesign.
- *Fix:* Add **T0.3 verification spike**: a throwaway script or test per ledger row marked "verify", run against the pinned lockfile, with results recorded back into §19.2. Do it before Phase 2.

**M11. Disaster-recovery claim ("index can always be rebuilt with `rag ingest --reindex`") is not backed by the data model.**
- *Where:* §7.4 (manifest schema), §14, §7.4 embedding guard.
- *Why it matters:*
  - The manifest stores `source_uri`, not the `Source` spec or options. For HF rows, URLs and uploads (the quarantine dir lifetime is unspecified) it cannot re-read the source.
  - Files removed from the inbox are never pruned, so the index drifts from the corpus.
  - A crash after upsert for a new doc leaves orphan chunks that nothing reconciles unless that file is re-ingested.
- *Fix:* Store `source_json` per document. Define the upload retention rule. Add `rag docs prune` (manifest rows whose source no longer exists) and `rag docs gc` (store IDs not in the manifest). State plainly that `--reindex` covers only re-readable sources. Specify the delete order as chunks first, then the manifest row.

### Minor

- **m1. Loop math (§5.3).** "One round is 5 super-steps" double-counts the rewriter. Actual super-steps are `4R+5` (R=2 gives 13, limit 21). The backstop is loose but harmless. Fix the wording, or tighten it to `4R+5+2`.
- **m2. State schema (§5.4).** `RagState(RagInput, RagOutput)` redefines `agent_results` with `Annotated`. mypy flags the TypedDict field override, and NFR6 demands mypy-clean `graph`. `usage` and `errors` are in `RagOutput` but no node writes them: `errors` has no reducer and `usage` is injected outside the graph. Fix: declare the output fields in one place, drop `usage` from `RagOutput`, and add an `errors` reducer or remove it.
- **m3. Layering and layout.**
  - The rule says `graph` may import only `store/config/errors/llm`, but `RunContext` holds `UsageTracker` (`observability`).
  - `ingestion` uses the same `llm_gate`, which is defined in `GraphDeps` (graph, T4.4). That is both a layering violation and a task-order violation, because T2.7 precedes T4.4.
  - `bootstrap.py`, `observability/tracing.py` and `api/jobs.py` appear in tasks but not (or inconsistently) in §17.
  - §6.5 puts `run_query` in `build.py` while T4.4 puts it in `run.py`.
  - Fix: move `llm_gate` and `UsageTracker` to a neutral module (`runtime.py`), allow `observability` in the layering rule, and reconcile the file lists.
- **m4. Aggregate ordering (§5.2, §5.4).** The sort key `(task index, -score, chunk_id)` trims to `max_context_chunks` by sub-question index, so later sub-questions lose chunks regardless of score. `-score` also raises `TypeError` for MMR (`None`). Fix: rank globally by score (round-robin across sub-questions), then order for stability, and define `None` handling.
- **m5. Distance handling (§7.6, §8.2).** `1 - distance` is valid only for cosine, yet `l2` and `ip` are offered. Cosine similarity can be negative, but the contract test asserts [0,1]. The Chroma space is fixed at collection creation, so changing `distance` later is silently ignored. Fix: cosine only in v1 (cut `l2`/`ip`), clamp, and put distance in the collection fingerprint.
- **m6. Sync libraries in async nodes.** `langchain-chroma` and `pypdf` calls are synchronous, but `ChunkStore.search` is declared `async`. Specify `asyncio.to_thread` (or the library's async wrappers). Otherwise the event loop blocks, `asyncio.timeout` cannot fire, and "N concurrent" degrades to serial. Note that CPU-bound parsing in threads under one uvicorn worker will also add query latency during jobs.
- **m7. Degraded-LLM fallbacks.** The dispatcher has a fallback, but grader/rewriter/synthesizer failures give `UPSTREAM_MODEL_ERROR` after retrieval already succeeded. Suggested: grader error leads to "sufficient", rewriter error leads to "go to synthesizer", synthesizer error is a 502.
- **m8. N range.** `max_concurrent_agents` allows 64 but `max_subquestions` is capped at 16, so N>16 has no effect. Cap N at the sub-question cap, or document it.
- **m9. Profiles are vestigial.** In v1 every profile must have `collection == vector_store.collection`, so profiles differ only in `top_k` / `filter`. Dispatcher "profile assignment" is mostly ceremony. Consider cutting to one profile and keeping the field reserved.
- **m10. N=1 ordering (§6.4, T4.4).** `test_n1_runs_agents_serially_in_index_order` asserts a scheduling order LangGraph does not guarantee (the docs say parallel update order is not guaranteed). Assert "serially" only. "Same context for N=1 and N=4" holds only with `local_grading=false` or deterministic fakes.
- **m11. Jobs.** The job state `cancelled` has no endpoint or CLI path. Job concurrency and queue depth are unbounded (any holder of the token can queue thousands). Add `max_queued_jobs` and a single worker, or remove `cancelled`.
- **m12. Rate limit key.** One shared token means a per-token bucket is a global bucket, and the audit "client id (hash of token)" identifies nobody. Key on `(token, remote addr)`, or admit the limitation (A1).
- **m13. httpx `trust_env`.** The URL fetcher inherits `HTTP(S)_PROXY` by default, which breaks IP pinning and routes around the SSRF checks. Set `trust_env=False` and add a test.
- **m14. Test-only env hook in prod code.** `RAG_TEST_FAKE_EMBEDDINGS=1` "honoured only under pytest" is a footgun. Use dependency injection (`build_app_deps(embeddings=...)`) instead.
- **m15. Embedding probe vs "0 embedding calls" (§7.6, T2.7).** The startup probe to learn the dimension is itself an embedding call. Cache the dimension in `meta` keyed by model, or set `dimensions` explicitly. Query-time startup should also check the collection fingerprint (§11 B4 mentions "at startup", but only the ingest test exists).
- **m16. Duplicate path knobs.** `app.data_dir`, `vector_store.persist_directory` and `ingest.allowed_roots` can overlap. Add the validation rule that `allowed_roots` must not contain `data_dir`, and derive Chroma's directory from `data_dir`.
- **m17. Query `filters`.** Arbitrary metadata keys are passed into Chroma `where`. Whitelist filterable keys.
- **m18. Default timeouts.** `request_timeout_s: 60` is below the worst case: dispatcher 30 s x3, agents, grader, rewriter, synthesizer 60 s. NFR1 (p95 under 20 s) has no test or gate (`p95_latency_s` is "reported" only). Only a log warning guards this.
- **m19. Retry duplication.** `run_with_policy` re-implements what LangGraph's `RetryPolicy` + `timeout` offer. This is a reasoned choice (ADR-007) but costs ~10 tests. A leaner version is `asyncio.timeout` + `RetryPolicy(retry_on=is_transient)` + try/except at the end, if the verification spike shows it is sufficient.
- **m20. Diagram vs prose.** §5.1 shows the grader after every aggregate, but the grader skips the LLM when below the floor. Add this note to the diagram label for consistency. All four Mermaid diagrams are otherwise consistent with their prose.
- **m21. "Any format" test.** Add one e2e test through `LangChainLoaderAdapter` with a fake `BaseLoader` to prove the plugin path, and one conditional (skipped if the extra is missing) test for `unstructured`.
- **m22. Doc exposure.** `GET /v1/config` and citations return internal paths and snippets to any token holder. This is acceptable under A1, but should be stated in §11.

## 3. Over-engineering: what to cut or defer

The simplest design meeting the user's requirements is: CLI + Python API, 7 loaders + adapter, one profile, one grader, retry/timeout/semaphore, Chroma behind `ChunkStore`, Pydantic config, structured logs. Suggested cut line:

| Item | Suggestion | Why |
|---|---|---|
| HTTP API (§10, T5.2, T5.3), auth, rate limit, jobs, uploads, `/v1/documents`, `/v1/config` | Defer to a phase after the CLI MVP | Not asked for. It is about 40% of the security table and the whole job/manifest-jobs surface. |
| URL loader + SSRF guard (T3.2, ~10 tests) | Defer | The plan's own open question 4 says the same. It is off by default. HF and files are the stated needs. |
| Per-agent `local_grading` LLM call | Default `false` or drop | It is a second grader per sub-question; M LLM calls on top of the sufficiency grader (R3). |
| Agent profiles, MMR, `score_threshold`, `l2`/`ip` distance | Cut or reserve | They share one collection in v1 (m5, m9). |
| Prometheus metrics, `tracing.py` | Defer / drop | LangSmith works from env vars alone. Keep structured logs. |
| Eval sweep, baselines, nightly HF eval, judge (Phase 7) | Defer, keep a minimal hit-rate and citation-validity smoke test | G9 is not a user requirement. `rag eval sweep` is nice evidence for chunk-size tuning, but not v1. |
| PII regex redaction, injection `drop` mode | Defer | The plan itself says the scan is "best effort, not relied upon". |
| Entry-point plugin discovery | Defer, keep the adapter | The adapter already answers "any other format". |
| 8 ADR files, `schema_version` migrations, Docker + backup script + test | Trim to 3 ADRs, Dockerfile only | There are no migrations yet. The backup script needs the lock work in M3 first. |

Effect: roughly Phases 0, 1, 2 (minus PII), 3.1, 4, a thin T5.1, and a smoke eval. Add the rest as follow-on milestones.

## 4. Correctness of LangGraph claims

Spot-checked against the live docs (read 2026-12-29):

| Claim | Check | Result |
|---|---|---|
| Parallel super-step is transactional; a raising branch discards all of that super-step's updates | Build sequences, branches, loops, "Exception handling" | **Confirmed.** Also confirms that parallel update order is not guaranteed. |
| `max_concurrency` is a top-level config key, not under `configurable` | Same page, "Set max concurrency" | **Confirmed.** The page does not say it throttles Send tasks. The plan's hedge (semaphore is the guarantee) is correct and honest. |
| Send returned from a conditional edge, with the worker receiving only the payload | Use Send and Command | **Confirmed**, including the `add_conditional_edges(node, fn, ["worker"])` third argument. |
| Node `timeout=`, `TimeoutPolicy(run_timeout=...)`, async-only, `>=1.2`, `NodeTimeoutError` | Configure nodes | **Confirmed.** It applies per attempt and raises. This confirms the problem in B1. |
| HF streaming | HF "Stream" page | `streaming=True` is confirmed. The page shows `.take()` / `.skip()`. Slice syntax in `split=` is not documented. M8 stays an inference. |

- **Loop caps.** Logical cap (`round` increments only in the rewriter, `route_after_grade` compares) is correct. R=2 gives 3 retrieval rounds and 2 rewrites, matching the text. The backstop is correct but loose (m1).
- **Ledger contradictions.** None found. The ledger honestly marks the risky items as "verify". The one place the body contradicts the docs the ledger cites is the "hard ceiling only fires on a bug" statement (B1).
- **PyPI version pins.** Not verified. The PyPI JSON fetch returned empty. The fictional-looking versions (langgraph 1.3.6, etc.) are taken on trust.

## 5. Mermaid diagrams

Four diagrams (§3.1, §5.1, §7.1, §11.1). I could not run a mermaid CLI or a browser parse: execution tools were blocked in this unattended session, and `mmdc` is not installed. I checked them by hand:
- Every label with punctuation is quoted.
- Stadium `(["..."])`, cylinder `[("...")]` and diamond `{"..."}` shapes are well formed.
- Edge labels are quoted (including `>=`).
- Subgraphs are closed.
- No node ID collides with a reserved word (`end`).

I expect all four to parse. This is reasoned, not machine-verified.

## 6. Security (STRIDE) assessment

Strong overall: path roots with `resolve(strict=True)`, magic-byte sniff, zip-bomb check, delimiter escaping, citation validation in code, secrets env-only, and an SSRF design with IP pinning and a redirect re-check. Remaining gaps:
- HF `dataset` local-path escape (M8).
- Budget not enforced as claimed (M7).
- PII redaction fingerprint gap (M4).
- Multi-process data-dir tampering and corruption (M3).
- `trust_env` proxy bypass (m13).
- Rate limit and audit identity under one shared token (m12).
- Unbounded job queue (m11).
- Filterable-key whitelist (m17).
- Prompt injection is only mitigated. The plan says so honestly (R6) and keeps agents tool-less, which is the right control.

## 7. Tasks: order, testability, TBDs

- A grep finds no TBD/TODO/FIXME. The plan has 20 "verify at implementation" notes (M10).
- Task order is mostly sound, but T2.7 depends on `llm_gate` from T4.4 (m3), and T2.8 exposes `--hf` flags before T3.1 exists.
- Every task lists named tests and acceptance criteria, which is good.
- Tests exist for nearly every §11 and §15.2 row. The exceptions are the knobs in M6, the multi-request cap in M1, and the real-library HF test in M8.
- No effort or timeline estimates. No MVP milestone (M9).

## 8. What I did not check

- Mermaid by machine (see §5).
- PyPI version numbers, Python 3.11/3.12 compatibility of the pins, and the `datasets`, `pypdf`, `python-docx` and `chromadb` APIs.
- `init_chat_model` / `init_embeddings`, `with_structured_output`, the Chroma `add_documents` overwrite behaviour, LangSmith env names and the callback `raise_error` behaviour (stated from knowledge, not re-read).
- Whether `max_concurrency` throttles Send tasks. The docs are silent, which is exactly why the spike is needed.
- HF slice syntax on streaming datasets (inferred from docs, not executed).
- Any code execution. This is a design review, and execution tools were unavailable in this session.
- Cost and latency numbers (NFR1), the eval design's statistical adequacy, and the quality of the proposed prompts (not written in the plan).
- Licensing and the repository contents on GitHub (not touched, per instructions).
