# Milestone 2 designs

Companion to `docs/PLAN.md`. Milestone 1 (the thin vertical slice, `PLAN.md` §15) is complete without anything in this file. Each section here is **built when its trigger fires** (`PLAN.md` §1.2); until then it is a design on file, not a commitment. Section numbers `§n` refer to `PLAN.md`. Task ids `M2.x` are the ones used in `PLAN.md` tags such as `[M2.1]`.

## A. Provider gate and the gate-aware startup bound (task M2.1, replaces nothing in M1)

`Gates.llm = asyncio.Semaphore(P)`, `P = agents.provider_max_concurrent_calls`. **Only `guarded_call` acquires it, once per provider call** (an embedding batch, a chat call). Nothing else touches it: not `run_with_policy`, not nodes, not the Chroma search. So it counts provider calls, not agents, and cannot be taken twice by one task. The wait for a permit is outside the step timeout; the gate is free during searches and retry backoff.

**Why the M1 bound is not enough with a gate.** Calls queue FIFO behind P permits, and a waiting call has not started its timeout, so a bound that assumes no waiting understates latency. With `Q = agents.expected_concurrent_queries` (default 1), `N_eff = min(N, M)`, `lg = 1 if local_grading else 0`, `T = agent_timeout_s`:

```
calls_ahead = Q * N_eff * (1 + lg) - 1                    # provider calls that can queue ahead of one agent call
gate_wait   = (calls_ahead // P) * T                      # each full wave of P calls ahead may hold the permits for a whole step
round       = ceil(M / N) * (attempts * ((1 + lg) * (T + gate_wait) + T) + waits)      # + T for the ungated search step
single_wait = (((Q - 1) * N_eff * (1 + lg)) // P) * T     # dispatcher and synthesizer wait only for other queries
pre_synthesis_worst_case = dispatcher_timeout + single_wait + round + (per extra round: grader + rewriter + round)
```

Defaults (P=8, N=4, M=4, Q=1, lg=0, attempts=2): `gate_wait=0`, `round = 2 * (10 + 10) + 0.5 = 40.5 s`. With P=1: `gate_wait=30`, `round = 2 * (10 + 30 + 10) + 0.5 = 100.5 s`, so the check warns, with a message that names the gate ("provider_max_concurrent_calls=1 can add up to 30 s per agent step"). **The bound covers this query plus the declared Q.** With more concurrent queries than Q, or provider-side throttling, waits are unbounded and the soft and hard deadlines take over (§5.4).

## B. Manifest, fingerprints and write lock (task M2.3, replaces the store-only skip of §6.4)

```sql
-- data_dir/manifest.db, SQLite WAL
CREATE TABLE documents (doc_id TEXT PRIMARY KEY, doc_key TEXT NOT NULL UNIQUE, source_uri TEXT NOT NULL,
  source_json TEXT NOT NULL,                       -- serialised Source, enough to re-read it
  content_hash TEXT NOT NULL, config_fingerprint TEXT NOT NULL,
  chunk_ids TEXT NOT NULL, chunk_count INTEGER NOT NULL, ingested_at TEXT NOT NULL);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);   -- schema_version, embedding_fingerprint, embedding_dim:<model>, distance
```
`config_fingerprint = sha256(loader name, loader options used, resolved ChunkingSection as sorted JSON)`; a test enumerates every `ChunkingSection` field. **Skip** when `doc_id` exists with the same `content_hash` and `config_fingerprint`; otherwise re-split, re-embed, replace. The manifest replaces the store lookup, adds `rag docs list|delete|prune|gc`, `--dry-run`, `--reindex` (re-reads every document whose `source_json` is still readable) and the `data_dir/.lock` write lock (`DATA_DIR_LOCKED`).

## C. Test rows for Milestone 2

Same format as the "Failure inputs" tables of §12; the ledger test (M1.11) is extended to these rows by the task that builds them.

| # | Failure input | Expected |
|---|---|---|
| F20 | Provider gate saturated (`provider_max_concurrent_calls=1`, N=4, M=4, `agent_timeout_s` shorter than the total queue wait) | Peak concurrent provider calls is exactly 1; all 4 agents `ok`; zero timeouts and retries; no deadlock; gate free while a search runs |
| F21 | Startup bound with a small gate | The gate term is added and a separate warning names the gate |
| F22 | Grader never satisfied; repeated sub-questions; slow rounds | Exactly R rewrites; early stop; no new round after the soft deadline |
| F23 | Malformed JSON/CSV; huge CSV cell; DOCX corrupt; two writers; crash with a manifest | typed codes; `DATA_DIR_LOCKED`; `gc` removes orphans |

| # | Task | Tests |
|---|---|---|
| F20 | M2.1 | `test_saturated_gate_does_not_cause_agent_timeouts`, `test_gate_acquired_exactly_once_per_call`, `test_gate_not_held_during_search`, `test_gate_wait_outside_step_timeout`, `test_gate_released_during_backoff`, `test_gate_released_on_cancellation` |
| F21 | M2.1 | `test_startup_bound_includes_gate_wait`, `test_startup_bound_gate_term_zero_when_pool_is_large`, `test_startup_warns_when_gate_wait_pushes_path_past_soft_deadline` |
| F22 | M2.2 | `test_loop_stops_at_max_rewrite_rounds`, `test_rewriter_duplicate_subquestions_stop_loop`, `test_no_rewrite_round_after_soft_deadline_synthesizes_degraded` |
| F23 | M2.3, M2.4 | `test_json_malformed`, `test_csv_malformed`, `test_csv_field_too_large`, `test_docx_corrupt`, `test_crash_after_upsert_before_manifest_recovers`, `test_gc_removes_orphan_chunks` |

## D. Tasks

Each M2 task adds config keys (§7.2 `[M2]`), the tests of its §9/§12 rows and the ones listed here, and must keep every M1 test green. Each also extends the ledger test to its own rows.

**M2.1 Provider gate and gate-aware bound.** Files: `runtime.py` (`Gates`, `gates.llm` wiring), config `agents.provider_max_concurrent_calls` and `agents.expected_concurrent_queries`, the gate term of `validate_runtime` (§5.6). Tests: rows F20, F21; `test_agent_fn_cannot_double_acquire_gate`, `test_gate_released_when_call_raises_or_is_cancelled`, `test_two_concurrent_queries_each_respect_n_and_global_gate`. **Saturation pass criterion** (`test_saturated_gate_does_not_cause_agent_timeouts`): `provider_max_concurrent_calls=1`, N=4, M=4, `agent_timeout_s` shorter than the summed call time; peak provider calls is 1, all 4 agents `ok`, zero retries and timeouts, finished inside `request_timeout_s`. **Bound pass criterion** (`test_startup_bound_includes_gate_wait`): P=1, N=4, M=4, Q=1 gives `gate_wait = 30 s` and a pre-synthesis worst case of 130.5 s, with a warning that names the gate; with P=8 the gate term is 0 and the M1 result is unchanged.

**M2.2 Grader/rewriter loop.** Files: `graph/nodes/{grader,rewriter}.py`, `graph/schemas.py` (`ChunkGrades`, `SufficiencyOut`, `RewritePlan`), `route_after_aggregate`, `route_after_grade(state, max_rounds)`, `route_after_rewrite`, the `loop` config, models `agent_grader`, `sufficiency_grader`, `rewriter`, `agents.local_grading`, the state fields of §4.4. After the soft deadline the grader writes `stop_rewrite=True` and no new round starts (`degraded` only when a needed rewrite is skipped). `recursion_limit = 4R+10`. Tests: row F22; `test_grader_auto_insufficient_below_floor_without_llm_call`, `test_ungraded_chunks_count_toward_floor`, `test_agent_local_grading_off_marks_chunks_ungraded`, `test_grader_error_treated_as_sufficient_degraded`, `test_rewriter_error_goes_to_synthesizer`, `test_rounds_zero_builds_graph_without_grader`, `test_e2e_rewrite_round_improves_context`, `test_recursion_limit_allows_max_rounds`, `test_on_insufficient_abstain_vs_hedge`, `test_degraded_not_set_when_verdict_sufficient_near_deadline`.

**M2.3 Manifest, fingerprints, write lock, docs commands.** Files: `ingestion/manifest.py`, `config_fingerprint`, `data_dir_lock` in `security.py`, manifest-based skip, `--dry-run`, `--reindex`, `prune`, `gc` and a per-document lock in `pipeline.py`, `cli.py` (`docs list|delete|prune|gc`). Tests: rows X7, X8 (lock), F23 (manifest crash, gc); `test_fingerprint_changes_with_every_chunking_field`, `test_list_keyset_pagination`, `test_lock_released_on_exception`, `test_delete_order_chunks_then_manifest`, `test_prune_removes_vanished_sources`, `test_dry_run_writes_nothing_calls_no_embeddings`, `test_concurrent_ingest_same_doc_is_serialised`, `test_reindex_rereads_sources_from_source_json`, `test_embedding_dimension_cached_in_meta`, `test_cli_docs_list_delete_prune_gc`. Acceptance: M1's zero-call re-ingest is preserved and loader or chunk option changes are now detected.

**M2.4 More loaders.** Files: `loaders/{docx,html,csv_,json_,unstructured_fallback}.py`, `check_zip_limits`, `unknown_format_policy: text_fallback | unstructured`. Tests: rows X3 (`test_docx_zip_bomb_rejected`), F4, F5, F23; `test_docx_paragraphs_and_tables`, `test_html_strips_script_style`, `test_csv_row_mode`, `test_csv_file_mode`, `test_json_list_of_objects`, `test_jsonl`, `test_unstructured_policy_requires_extra`.

**M2.5 Chunk strategies and overrides.** Files: `splitting.py` (`token`, `markdown` and its second stage), `effective_chunking(cfg, ext, run)`, `chunking.overrides`, `--strategy`. Tests: `test_token_strategy_counts_tokens`, `test_markdown_headers_in_metadata`, `test_markdown_large_section_split_further`, `test_unit_change_override_requires_size`, `test_run_override_unit_change_requires_size`, `test_cli_strategy_token_without_size_exit_2`, `test_extension_override_beats_base`, `test_run_value_beats_extension_override`, `test_markdown_range_follows_second_stage`.

**M2.6 Cost, tracing, redaction, audit events.** Files: `observability/tracing.py` (`configure_tracing(cfg, env)`), redaction processor, audit events, `models.pricing`, `limits.max_cost_usd_per_request`. Tests: rows X6 (M2), X9 (M2); `test_cost_none_without_pricing`, `test_cost_budget_requires_pricing`, `test_log_document_text_flag_enables_text`, `test_tracing_on_sets_tracing_project_and_hide_inputs`.

**M2.7 Eval harness.** Files: `eval/{runner,metrics}.py`, `eval/datasets/fixture.jsonl`, `rag eval run`. Tests: `test_hit_rate_at_k`, `test_mrr`, `test_citation_validity`, `test_threshold_gate_fails_below_minimum`, `test_eval_offline_smoke_runs_whole_pipeline_with_fakes`; live `tests/live/test_eval_live.py::test_thresholds_hold_on_fixture`.

**M3 (not scheduled):** predictive rewrite skipping; HTTP API with auth, limits, jobs, uploads; URL loader with SSRF guard; PII redaction and injection flagging; metrics; eval judge, sweep, baselines; OCR; hybrid search and reranking; Qdrant adapter; Dockerfile and backup script; multi-turn memory.
