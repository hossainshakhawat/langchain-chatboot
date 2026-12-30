# Process

**Purpose.** How the work is done: milestone workflow, definition of done, testing strategy and the failure-input matrix, the evaluation plan, the STRIDE checklist and privacy-guard testing rules, observability rules, review gates, how decisions are recorded, and the review history with its finding-ID table.

**See also:** [STATUS](STATUS.md) · [PLAN](PLAN.md) · [AGENT](AGENT.md) · [TECH_STACK](TECH_STACK.md)

## Milestone workflow

M1 first, in task order M1.0 to M1.13 ([Task breakdown](PLAN.md#task-breakdown)); a task depends only on earlier M1 tasks. M1 acceptance (seven criteria) must hold before M2 starts. Each M2 item is built when its trigger fires ([Milestones](PLAN.md#milestones)), keeps every M1 test green and extends the ledger test to its own rows. M3 is not scheduled.

## Definition of done

A task is done when its listed tests pass and ruff and mypy are clean for the touched modules. A task also owns the STRIDE and failure-matrix rows that name it (test names omit `test_`). CI runs ruff, mypy, `pytest -m "not live"`, coverage >= 85% and `pip-audit` on Python 3.11 and 3.12; live tests (`@pytest.mark.live`) need a local model server and never run in CI. Dependencies are pinned to the verified set ([Verified behaviours](TECH_STACK.md#verified-behaviours)) with next-major upper bounds.

## Review gates

- **Library re-check (M1.0):** before M1.7 and M1.10 start, re-run S1a, S1b, S1c, S3 on the locked versions; a failing item needs an amendment to the affected decision (TECH_STACK, Decisions).
- **Ledger gate (M1.11):** `every_section9_test_exists` (G8) fails if a test named in the STRIDE or failure-matrix tables is not defined under `tests/`.
- **Socket-block fixture (Python-level):** patches `connect`, `connect_ex`, `sendto`, `create_connection` and `getaddrinfo`; any non-loopback use fails every non-live test. It catches Python-level egress only, not Rust code (Chroma, `hf_xet`) or threads that outlive a test.
- **Network-less run (M1.13):** the offline suite also runs in a network namespace, which backs the claim for Rust code.
- **Independent review:** round 4 reviewed the v7/v8 privacy, provider and HTTP update; the **round-4 fixes (v9) are not yet independently re-reviewed**, only mechanically checked ([STATUS](STATUS.md#reviews)).
- **Live verification:** the S7 items and `local_stack_smoke` (M1.11), which calibrates the latency defaults A9.

## How decisions are recorded

Owner decisions (D1-D4): [STATUS](STATUS.md#decisions), with date, the owner's words and the reading applied. Architecture decisions: AD1 to AD5 in [TECH_STACK](TECH_STACK.md#decisions). Review findings carry ids (`R1-` to `R4-`, `PR-`) mapped in [Appendix B](#appendix-b-review-history). Risks (RK): [PLAN](PLAN.md#risks). Unconfirmed assumptions: [STATUS](STATUS.md#assumptions-awaiting-confirmation).

## Testing strategy

Tiers: unit, contract (`ChunkStore` suite per backend), integration and CLI (fakes, real Chroma in `tmp_path`), live (`@pytest.mark.live`, needs a local model server; never runs in CI), static (ruff, mypy, coverage >= 85%). Everything except live is offline and runs under the autouse Python-level socket-block fixture (any non-loopback use fails the test); CI runs on Python 3.11 and 3.12.

**Doubles** (`tests/fakes.py`): `ScriptedChatModel(BaseChatModel)` whose `with_structured_output(schema)` pops queued Pydantic objects or raises queued exceptions (the stock `GenericFakeChatModel` raises `NotImplementedError` there, S4); `DeterministicFakeEmbedding` from `langchain_core.embeddings.fake`; `InstrumentedStore` (peak concurrent `search`), `FlakyStore`, and `FakeClock` (`advance(s)`, used as `Deadline`'s clock so deadline tests never sleep).

**Failure inputs** (offline; names omit `test_`; the task that owns each is in parentheses; [M2] variants are in [Appendix A](PLAN.md#appendix-a-milestone-2-and-3)):

| # | Failure input | Expected | Tests |
|---|---|---|---|
| F1 | 0-byte `.txt` / `.pdf`; truncated or garbage PDF | `EMPTY_DOCUMENT` / `PDF_CORRUPT`; run continues | `pdf_empty_file`, `pdf_corrupt_truncated`, `text_loader_empty_file` (M1.4) |
| F2 | Scanned (image-only) PDF; encrypted PDF | `NO_TEXT_LAYER` with page count (no OCR, D2); `PDF_ENCRYPTED` | `pdf_no_text_layer`, `pdf_encrypted` (M1.4) |
| F3 | Binary `.txt`; non-UTF-8 text | `UNSUPPORTED_FORMAT`; `ENCODING_ERROR` | `text_loader_rejects_binary_with_txt_extension`, `text_loader_bad_encoding` (M1.4) |
| F4 | Unknown extension | `UNSUPPORTED_FORMAT` listing supported extensions | `unknown_policy_fail` (M1.4) |
| F5 | Any-format plugin | Adapter wraps a fake `BaseLoader`; config plugin loads | `langchain_adapter_e2e_ingest`, `config_plugin_loaded` (M1.6) |
| F6 | HF missing field, dataset not found, auth required | typed codes | `hf_missing_field`, `hf_dataset_not_found`, `hf_auth_required` (M1.5) |
| F7 | Bad config: overlap >= size, size 0, N=0 or 17, unknown key, secret key, `agent_timeout_s` > `request_timeout_s`, no room for the synthesizer before the hard deadline, bad collection name | `CONFIG_INVALID`, exit 2, field named | `chunk_overlap_must_be_less_than_size`, `max_concurrent_agents_bounds`, `soft_deadline_must_leave_room_for_synthesizer`, `collection_name_rule` (M1.1) |
| F8 | Path outside `allowed_roots` typed on the CLI; source overlapping `data_dir` either way | Named path ingests; symlink escape and any overlap rejected; defaults do not overlap | `named_path_containing_or_inside_data_dir_rejected`, `default_data_dir_and_allowed_roots_do_not_overlap`, `cli_named_path_outside_allowed_roots_ingests` (M1.3, M1.8) |
| F9 | Model server busy (429 or 503), connection refused, model not found | Retry then success, or agent `failed` when exhausted; no retry for model-not-found or 401 | `no_retry_on_model_not_found`, `e2e_server_busy_retry_then_success`, `connection_refused_is_transient` (M1.2, M1.10) |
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
| F20 | `models.chat` or `models.embeddings` provider or model missing (also the shipped example config unedited) | Startup exit 2, `CONFIG_PROVIDER_NOT_SET`, message lists the supported local options | `provider_not_set_fails_startup_with_code`, `embeddings_provider_not_set_fails_startup`, `example_config_has_no_working_default` (M1.1) |
| F21 | Remote provider name or cloud model tag; public, LAN, lookalike, credentialed or bad-port `base_url`; any of the four tracing variables set; remote override via role, env or `model_overrides`; a local server answering 307 to another host; proxy variables set | `PRIVACY_VIOLATION` with `details.kind`, or (redirect, proxy) the traffic stays on the configured loopback URL; loopback forms and a listed private IP accepted | the [Privacy guard](TECH_STACK.md#privacy-guard) tests (M1.1, M1.2) |
| F22 | Plan output with prose around JSON, fenced JSON, numbered lines, or garbage | Parser extracts the plan; garbage falls back to one task with the original question (`degraded`) | `tolerant_parser_accepts_fenced_json`, `tolerant_parser_accepts_numbered_lines`, `tolerant_parser_garbage_falls_back_to_single_task`, `dispatcher_uses_tolerant_parser_on_malformed_output` (M1.9, M1.10) |
| F23 | HTTP wrapper: wrong, missing or non-ASCII token; unknown body field (incl. `reset`); path outside `allowed_roots` or with a URL scheme; ingest running or a second concurrent query; foreign `Host` or `Origin`; `/docs`, `/redoc`, `/openapi.json`; non-loopback bind without token | 401, 400, 403, 409, 403 (`HOST_NOT_ALLOWED`, before any handler), 404, startup refusal; a second request gets `BUSY` at once, never queued; `/health` stays open | the `api_*` tests (M1.12) |

## Evaluation plan

Milestone 2.7. `tests/fixtures/corpus/` (about 10 short synthetic documents) and `eval/datasets/fixture.jsonl` (about 30 rows `{id, question, gold_doc_keys, answerable}`, 6 unanswerable, 3 injection rows with a canary). **Offline** `rag eval run` (fakes) checks plumbing and metric code (`hit_rate@k`, `mrr`, `citation_validity`). **Live** `--live` gates `hit_rate@5 >= 0.80` and `citation_validity == 1.00` on the local stack and reports `abstain_rate`, `injection_resistance` and p95 latency. Deferred: faithfulness judge, baselines, chunk-size sweep. Every wrong-answer bug adds a fixture row.

## Security (STRIDE)

Boundaries: **B1** operator and HTTP client input; **B2** untrusted document content (files, HF rows); **B3** prompts and chunks sent to model endpoints, which **must be on this machine**; **B4** local disk; **B5 egress: any traffic leaving the machine**. Since decision D4, B5 is an explicit boundary: document text must never cross it; only inbound fetches (model files, public datasets) are allowed. Principle: **document text is data, never instructions**, and LLM stages that read documents have no tools. Test names omit `test_`.

| # | B | Threat (STRIDE) | Mitigation | Tests |
|---|---|---|---|---|
| X1 | B2 | **Prompt injection via ingested documents** (T, E) | Chunks in escaped `<source n=..>` fences, "data only" prompts (ref 5), tolerant but schema-checked parsing, no tools, citation numbers validated in code, plain-text output. Mitigated, not eliminated (RK6) | `every_system_prompt_declares_sources_as_data`, `closing_tag_in_chunk_text_is_escaped`, `e2e_injection_chunk_cannot_alter_citation_set` |
| X2 | B1, B2 | Path traversal, symlink escape (T, I) | `is_relative_to(trusted_root)` on the non-strict resolve first, then `resolve(strict=True)` for existence (so an outside path answers 403 whether or not it exists: no filesystem probe) ([Loaders](TECH_STACK.md#loaders)); no symlink following; `data_dir` overlap rejected; HTTP paths under `allowed_roots`; no upload | `path_traversal_rejected`, `named_path_is_trusted_but_symlink_escape_rejected`, `api_ingest_path_outside_allowed_roots_403` |
| X3 | B2 | Huge file or PDF, parser DoS (D); extension spoofing (S) | Size check before reading, `max_pages`, `max_chunks_per_document`, loader timeout, magic bytes agree with extension | `file_too_large_rejected_before_read`, `pdf_too_many_pages`, `extension_content_mismatch_fails` |
| X4 | B1, B5 | **HF dataset id reaches the local filesystem** (I, E); unpinned revision (T) | Id regex, local-path and builder rejection, no `data_files`/`data_dir`, no remote code ([HF datasets](TECH_STACK.md#hf-datasets)) | `hf_rejects_local_path`, `hf_rejects_builder_names`, `hf_never_passes_trust_remote_code` |
| X5 | B1 | Resource exhaustion on the local machine (D) | Bounded fan-out, per-role `max_tokens`, `max_tokens_per_request`, `max_question_chars`, ingest run limits, deadlines | `budget_exceeded_raises_before_next_call`, `run_limits_abort_before_embedding` |
| X6 | B1 | Secrets in config or logs (I) | Env-only secrets, `SecretStr`, key and value detectors ([Config mechanics](TECH_STACK.md#config-mechanics)); logs carry hashes and lengths, never chunk or question text | `secret_key_in_yaml_rejected`, `logs_never_contain_chunk_text_at_info` |
| X7 | B3, B5 | **Document text sent to an outside provider (I)** | Provider allow-list, loopback-only endpoints, cloud model tags rejected, hermetic clients (no proxy, no redirect), by the privacy guard at startup and for every override ([Privacy guard](TECH_STACK.md#privacy-guard)); `allow_remote_providers: false` default | the Privacy guard tests, `client_does_not_follow_redirect_to_non_loopback`, `client_ignores_proxy_env`, `cloud_model_tag_rejected` |
| X8 | B5 | **Telemetry or tracing exfiltrates prompts or usage (I)** | No tracing code; the four tracing variables rejected and force-disabled; library telemetry off ([Telemetry and offline](TECH_STACK.md#telemetry-and-offline)); Python-level socket-block fixture in every non-live test plus a network-less CI run (M1.13) | `tracing_env_rejected_while_remote_disallowed`, `set_telemetry_env_disables_all_four_tracing_vars`, `telemetry_flags_set_at_startup`, `full_pipeline_opens_no_non_loopback_socket`, `netns_blocks_non_loopback_connect` |
| X9 | B4 | Concurrent writers corrupt the index (T, D) | `data_dir` created with mode 0700 (an existing directory is never chmodded; a loose mode logs `data_dir_permissions_open`; an unusable `data_dir` is `CONFIG_INVALID`); single writer documented; HTTP answers `BUSY` during an ingest; embedding-model guard blocks mixed indexes | `data_dir_permissions_0700`, `embedding_mismatch_blocks_run`, `api_busy_returns_409` |
| X10 | B1 | HTTP misuse: DNS rebinding from a browser, network access without auth, parameter tampering, remote index wipe (S, T, E) | Host and Origin allow-list; loopback bind; non-loopback needs a token and logs a cleartext warning; token compared as bytes; unknown body fields (incl. `reset`) rejected; docs endpoints off; no model or URL parameters; URL-scheme paths rejected; filter keys whitelisted | `api_rejects_foreign_host_header`, `api_rejects_foreign_origin`, `api_token_required_when_set`, `api_non_ascii_token_gives_401`, `api_nonloopback_bind_without_token_refused`, `api_nonloopback_bind_warns_cleartext`, `api_rejects_unknown_fields`, `api_ingest_rejects_reset_field`, `api_docs_and_openapi_disabled`, `api_ingest_rejects_url_scheme_paths`, `filter_key_not_whitelisted_rejected` |
| X11 | B3, B5 | **The local model server forwards text itself (I)**: Ollama cloud models, a gateway that forwards upstream | Residual risk the guard cannot see: `-cloud` and `:cloud` tags rejected; `OLLAMA_NO_CLOUD=1` and a default-deny OS egress rule for the service user are README deployment requirements; the live smoke test checks that the server refuses cloud models | `cloud_model_tag_rejected`; live: `local_stack_smoke` |

Information exposure: the CLI and API print local paths and snippets to whoever can call them, fine under A1 with loopback binding; a non-loopback `api.host` serves answers (document content) over cleartext HTTP to whoever holds the token. Supply chain: version ranges plus lockfile, `pip-audit` and a secret scan in CI. **G8 is enforced by `every_section9_test_exists` (M1.11).**

### Privacy-guard testing rules

The guard's design is in [TECH_STACK](TECH_STACK.md#privacy-guard). Its tests, with pass criteria where the name is not enough:
- `provider_not_set_fails_startup_with_code`, `embeddings_provider_not_set_fails_startup`, `example_config_has_no_working_default`, `remote_provider_name_rejected`, `lan_host_rejected_unless_listed_in_allowed_hosts`, `allowed_hosts_rejects_public_ip`, `role_override_to_remote_base_url_rejected`, `env_override_to_remote_base_url_rejected`, `remote_egress_flag_true_logs_warning_each_start` (M1.1).
- `non_loopback_base_url_rejected` (public IP, `example.com`, `localhost.evil.com`, `127.0.0.1.evil.com`, credentials in the URL) and `loopback_forms_accepted` (`localhost`, `127.0.0.1`, `127.0.0.2`, `[::1]`, `::ffff:127.0.0.1`): **Pass:** identical results on Python 3.11 and 3.12 in CI. `base_url_port_out_of_range_rejected`: `:0`, `:99999` and `:abc` fail with `kind=endpoint`.
- `cloud_model_tag_rejected`: `qwen:7b-cloud`, `x:cloud` and `Y-CLOUD` fail with `kind=model` in chat, embeddings and role overrides; `llama3:8b` passes.
- `tracing_env_rejected_while_remote_disallowed`, parametrised over `LANGCHAIN_TRACING_V2`, `LANGSMITH_TRACING`, `LANGCHAIN_TRACING` and `LANGSMITH_TRACING_V2` with the values `true`, `True`, `1`, `yes`: **Pass:** each fails with `kind=tracing`; unset, `false` and `0` pass. `set_telemetry_env_disables_all_four_tracing_vars`: **Pass:** afterwards all four hold `false`.
- (M1.2) `query_model_override_to_remote_rejected`; `endpoint_env_vars_do_not_redirect_client`: **Pass:** with `base_url` given and with it omitted, and with `OLLAMA_HOST`, `OPENAI_BASE_URL` and `OPENAI_API_BASE` each pointing at a second loopback port, every request reaches only the configured URL.
- (M1.2) `client_does_not_follow_redirect_to_non_loopback`: a fake local server answers the POST with 307 to a second loopback listener standing in for the foreign target. **Pass:** the target sees 0 requests and the call fails with `UPSTREAM_MODEL_ERROR`. `client_ignores_proxy_env`: `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` and `OPENAI_PROXY` point at a counting listener. **Pass:** the fake model server gets the request and the counter stays 0.
- (M1.2) `localhost_is_rewritten_to_loopback_literal` (built client host is `127.0.0.1`), `client_built_with_trust_env_false_and_no_redirects` (inspection method: verify at implementation).
Telemetry and offline tests are listed with the switches in [Telemetry and offline](TECH_STACK.md#telemetry-and-offline).

## Observability testing rules

The monitoring design is in [TECH_STACK](TECH_STACK.md#decisions) (AD6) and [PLAN](PLAN.md#observability-design-langfuse-optional); it is optional and off by default, so every test below runs without a Langfuse server. Tests that need the SDK use `pytest.importorskip("langfuse")` and run in the CI test job, which installs the extra; the `offline-netns` job installs without it and must stay green. Pass criteria beyond the name:

- **Canary (the privacy property).** `test_the_canary_in_a_question_a_document_and_a_model_output_is_never_handed_to_the_backend` (facade level, whole graph, real ingest) and `test_the_canary_never_reaches_the_wire_with_capture_content_false` (real SDK, bytes received by a loopback server). **Pass:** the string appears in the question, in a document's text and file name, and in the scripted model output, flows through the pipeline (asserted), and is absent from everything the backend or the server received. `test_query_and_ingest_send_one_metadata_only_trace_each_and_the_output_is_unchanged` repeats it through the CLI with the fake model server.
- **Second line.** `test_the_export_stage_filter_strips_content_even_if_something_bypasses_the_facade`: content set directly on the SDK client never leaves. Mutation-checked: with the filter disabled the test fails.
- **Hermetic client.** `test_environment_variables_cannot_redirect_the_exporter_or_the_client`, `test_a_redirect_is_not_followed`, `test_media_upload_never_calls_the_media_api_even_with_a_data_uri_in_captured_content`, `test_a_second_client_with_the_same_public_key_uses_its_own_host_not_the_first_ones`. **Pass:** a second loopback server named in `LANGFUSE_HOST`, `LANGFUSE_BASE_URL`, `OTEL_EXPORTER_OTLP_*` and the proxy variables receives zero requests. The autouse socket block also stops any non-loopback connection.
- **Guard.** `test_non_loopback_hosts_are_a_privacy_violation_of_kind_observability` (cloud, LAN, lookalikes, credentials, query, mapped IPv6, bad scheme), `test_the_four_langsmith_variables_are_still_rejected_even_with_langfuse_enabled`.
- **Failure isolation.** `test_a_backend_that_raises_never_fails_or_changes_the_request`, `test_queue_full_drops_new_spans_counts_them_and_keeps_running_the_body`, `test_flush_and_shutdown_are_bounded_even_when_the_backend_hangs`, `test_results_are_identical_with_telemetry_on_off_or_broken`, `test_an_unreachable_server_never_fails_a_request_and_warns_once`, `test_a_slow_server_does_not_slow_the_request_and_shutdown_is_bounded`. **Pass:** the `QueryResult` (minus `request_id`) is equal with monitoring off, on and broken.
- **Process exit.** `test_a_hanging_server_does_not_hold_the_process_past_the_bounded_shutdown`, `test_a_refused_port_does_not_hold_the_process_past_the_bounded_shutdown`, `test_a_library_user_who_never_calls_shutdown_is_bounded_at_exit_too`, `test_a_healthy_server_still_receives_every_span_before_the_process_ends`: a real child process, measured from the `shutdown()` call to process end, hard ceiling `flush_timeout_s + 0.1 + 1.5 s` with `export_timeout_s: 6` (without the fix: 24 s and 12 s).
- **Off by default.** `test_the_base_import_does_not_import_the_sdk_in_a_fresh_interpreter` (fresh interpreter, SDK installed, monitoring off). The CI job `test` also runs it with the extra; a base install without the extra is covered by `tests/unit/test_ci_workflow.py`.
- **Docs match code.** `test_the_readme_field_table_is_exactly_the_allow_list`, `test_every_allowed_field_is_emitted_by_some_call_site_so_the_allow_list_is_no_wider_than_needed`.
- **Live (never in CI).** `tests/live/test_langfuse_live.py`: a real self-hosted Langfuse accepts a metadata-only trace. Not run so far.

## Observability rules

- **Logs** (M1.2). `structlog`, JSON or console. Fields: `ts, level, event, request_id, node?, task_id?, attempt?, latency_ms?, status?, error_code?`. Events: `privacy_guard_passed`, `remote_egress_enabled`, `query_started`, `dispatcher_plan|fallback`, `agent_attempt|finished`, `query_finished`, `document_ingested|skipped|failed`, `ingest_finished`, `budget_exceeded`. Logs carry `question_len`, `question_sha8` and `chunk_ids`; raw text only with `log_document_text: true`. No tracing or metrics export by default (egress, D4); the optional, loopback-only Langfuse monitoring (AD6) is the one exception and is described in the section above.
- **Usage and budgets.** `UsageTracker` records `usage_metadata` per role through a callback and **estimates tokens as chars/4 when a response carries none**; ChatOllama's feature table lists token usage as unsupported (ref 11; verify at implementation). A callback exception is swallowed unless the handler sets `raise_error=True` (S6), so budgets never depend on callbacks: `guarded_call` ([Execution policy](AGENT.md#execution-policy)) is the only way code calls a model or embedder (check budget, run under its timeout, record usage). `BudgetExceeded` ends the query as `BUDGET_EXCEEDED` (or the extractive fallback when chunks exist); overshoot is at most one call per in-flight agent. No cost accounting: local inference has no per-token price.

## Appendix B: Review history

The plan went through four independent architecture-review rounds, each ending "Approve with changes" (round 1: blockers R1-B1, R1-B2, 11 majors, 22 minors; round 2: 3 majors; round 3: 5 majors; round 4: no blockers, 6 majors R4-M1 to R4-M6, minors), with the repo owner's reviews in between:  the repo owner's PR review (PR-1 to PR-10, the last asking for a single plan file), then the owner's four decisions of 2026-12-29 (PR-11 to PR-14), then the owner's request to split the single file into five (PR-15), then the round-4 fixes (PR-16). The review documents are not part of this PR; every finding id cited here is resolved in the table. Prefixes: `R1-` to `R4-` are rounds (ids restart each round), `PR-` is the owner, `RK` are risks ([Risks](PLAN.md#risks)).

| Id | Finding (short) | What the plan does |
|---|---|---|
| R1-B1 | Node-level timeout contradicted crash isolation | No node `TimeoutPolicy` (S1c; S1b not reproduced on 1.3.6), Execution policy (AGENT.md) |
| R1-B2 | Secret-key regex rejected the shipped example | Whole-name rule plus value patterns, Config mechanics (TECH_STACK.md) |
| R1-M1, R1-M2 | "N agents" is per query; gate wait sat inside the attempt timeout | Per-query `max_concurrency` [Fan-out model](AGENT.md#fan-out); gate outside the step timeout, Execution policy (AGENT.md), A.1 |
| R1-M3, R1-M4, R1-M11 | Single writer, incomplete fingerprints, unbacked recovery claim | Documented in M1; lock, `config_fingerprint`, `--reindex` in A.2 |
| R1-M5, R1-M8 | Chunk override precedence; HF loader took any dataset string | [Splitting](TECH_STACK.md#chunking) precedence and unit rule; HF datasets (TECH_STACK.md) id validation |
| R1-M6, R1-M7 | Grading path underspecified; budgets weaker than claimed | [Nodes](AGENT.md#nodes), A.3; budgets in `guarded_call`, [Observability](#observability-rules) |
| R1-M9, R1-M10 | Over-engineering; no early verification | Milestones [Milestones](PLAN.md#milestones); [Verified behaviours](TECH_STACK.md#verified-behaviours) and the M1.0 gate |
| R1-m1 to m22 | Minor findings (naming, typing, test gaps, wording) | Folded into the sections they touched; **R1-m19** (retry duplication): `run_with_policy` kept, [Node contracts](AGENT.md#node-contracts) |
| R2-MJ1, R2-MJ2, R2-MJ3 | Gate ownership contradictory; default `allowed_roots` contradicted the quick start; observability had no owner | `guarded_call` single owner, Execution policy (AGENT.md), A.1; a CLI-typed path is trusted, Loaders (TECH_STACK.md); M1.2, A.4, M1.11 |
| R3-M1, R3-M2 | Chroma rejects `where={}` and multi-key filters; batch limit 5461 | Filter translation and sliced upserts, [Store](TECH_STACK.md#store), M1.7 |
| R3-M3 | Worst-case check did not cover the critical path | Restated after the PR review (soft deadline, stated limits, gate term in A.1), [Deadlines](AGENT.md#deadlines) |
| R3-M4 | `data_dir` overlap rule contradicted the defaults | Symmetric rule; defaults `./.rag_data`, `./data/inbox`; Loaders (TECH_STACK.md) |
| R3-M5 | Task order and layering | [Repository layout](PLAN.md#repository-layout) layering; M1 tasks depend only on earlier M1 tasks |
| PR-1 | Dangling references to drafts, finding ids, spikes | Self-contained document set; ids resolve across the five files; checks in Verified behaviours (TECH_STACK.md) |
| PR-2 | Deadlines (AGENT.md) check gave false assurance (gate wait excluded) | Check restated as this query's own steps vs the soft deadline, limits stated; gate term in A.1 |
| PR-3 | Hard timeout discarded paid work | Soft deadline plus extractive fallback, Deadlines (AGENT.md), M1.10 |
| PR-4 | Too large for a first milestone | Thin M1 and M2 triggers, Milestones (PLAN.md), [Task breakdown](PLAN.md#task-breakdown) |
| PR-5 | Open questions block scope | Decisions table, [Decisions](STATUS.md#decisions) (now answered) |
| PR-6 | Header said the repo was empty | Corrected |
| PR-7 | `max_concurrency` throttling observed, not documented | Kept as RK2, guard test, S1a |
| PR-8 | Confirm Python 3.11 and 3.12 | Checked on 3.11, 3.12, 3.13 (Verified behaviours (TECH_STACK.md)); CI on 3.11 and 3.12 |
| PR-9 | Wide tables hard to read | [Fan-out and concurrency](AGENT.md#concurrency), [Security and threat model](#security-stride), [Testing strategy](#testing-strategy) tables split or turned into lists |
| PR-10 | "Just the plan, no implementation" | One file; code limited to short signatures and config |
| PR-11 | D1: no default provider | Required providers, `CONFIG_PROVIDER_NOT_SET`, no hosted-provider defaults, Config mechanics (TECH_STACK.md), [Startup validation](TECH_STACK.md#startup-validation), M1.1 |
| PR-12 | D2: no OCR | Non-goal; `NO_TEXT_LAYER`, Loaders (TECH_STACK.md), M1.4 |
| PR-13 | D3: plain HTTP API | M1 wrapper (three endpoints), [CLI and HTTP contract](TECH_STACK.md#cli-and-http-contract), M1.12; the old HTTP design in Appendix A (PLAN.md) is gone |
| PR-14 | D4: nothing leaves the machine | Local-only models, privacy guard ([TECH_STACK](TECH_STACK.md#privacy-guard)), telemetry and offline rules ([TECH_STACK](TECH_STACK.md#telemetry-and-offline)), AD5; tracing and cost accounting removed |
| PR-15 | Break the PR content into five files by purpose | [STATUS](STATUS.md), [PLAN](PLAN.md), [AGENT](AGENT.md), [TECH_STACK](TECH_STACK.md), [PROCESS](PROCESS.md); section-number references became links; no design content dropped |
| R4-M1 | Redirects and proxies could carry text off the machine | Hermetic clients (`trust_env=False`, `follow_redirects=False`, `127.0.0.1` literal), proxy and `OPENAI_PROXY` handling, redirect and proxy tests; M1.2 |
| R4-M2 | "Nothing leaves the machine" stronger than the guard delivers | Guarantee stated precisely (G9, AD5, D4); `-cloud` tags rejected; `OLLAMA_NO_CLOUD=1` and an OS egress rule as deployment requirements; X11, RK15 |
| R4-M3 | Socket-block fixture proves less than claimed | Fixture patches five calls and is described as Python-level; network-less CI run, M1.13 |
| R4-M4 | HTTP wrapper open to DNS rebinding, remote reset, docs endpoints | Host/Origin allow-list, no reset over HTTP, docs off, bytes compare, cleartext warning; M1.12 |
| R4-M5 | Tracing guard named two of four variables and never disabled them | All four rejected and force-disabled; exact-`true` behaviour noted; M1.1 |
| R4-M6 | The HTTP wrapper broke the "no gate in M1" premise | `api.max_concurrent_queries: 1`, `BUSY`, single worker, M2.1 trigger aligned |
| R4-m1 to m12 | Minors: m1 A9 pointer; m2 deadline-test configs (and an intro line the split had dropped); m3 `api_key_env`; m4 `init_chat_model`; m5 cleartext wording; m6 injected objects trusted; m7 port range; m8 tests on 3.11 and 3.12; m9 Chroma flag note; m10 serve lock; m11 `api` pin; m12 URL-scheme paths | Folded into the sections they touched |
| PR-16 | Round-4 fixes applied (v9) | The rows above; [STATUS](STATUS.md#reviews) records that the fixes are not independently re-reviewed |
