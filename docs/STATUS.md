# Status

**Purpose.** The living status page: current version and date, the owner's recorded decisions, assumptions awaiting confirmation, which reviews are done, what is verified and what is not, milestone progress, open risks and next steps. Update this file, not the design files, when only the status changes.

**See also:** [PLAN](PLAN.md) · [AGENT](AGENT.md) · [TECH_STACK](TECH_STACK.md) · [PROCESS](PROCESS.md)

## Current version

| | |
|---|---|
| Version | v9: round-4 review fixes applied to the five-file set ([Appendix B](PROCESS.md#appendix-b-review-history), PR-16); v8 was the five-file split (PR-15) |
| Repository | `github.com/hossainshakhawat/langchain-chatboot`: the design documents plus the Milestone 1 implementation (PR #2) |
| Date | 2026-12-29 |
| Code built | Milestone 1 (M1.0 to M1.13), see [Milestone progress](#milestone-progress) |

## Decisions

All four were **answered by the repo owner on 2026-12-29**. Where the owner's words were short, the "Reading" column states how this plan interprets them; the reading is mine, not the owner's.

| # | Decision | Owner's answer | Reading applied in this plan | Lands in |
|---|---|---|---|---|
| D1 | Default chat and embedding provider | **None.** There must be no default provider; if it is not set the system must fail at startup with a clear error | `models.chat` and `models.embeddings` `provider` and `model` are required, error `CONFIG_PROVIDER_NOT_SET` lists the local options, the example config has only commented placeholders, no hosted-provider default remains | [Config mechanics](TECH_STACK.md#config-mechanics), [Startup validation](TECH_STACK.md#startup-validation), M1.1, PR-11 |
| D2 | Scanned PDFs / OCR | **Not needed** | Non-goal; image-only PDFs fail with `NO_TEXT_LAYER` and the page count | [Goals](PLAN.md#goals), [Loaders](TECH_STACK.md#loaders), M1.4, PR-12 |
| D3 | HTTP API | **"Just a plain API, no over-engineering"** | M1 wrapper with `GET /health`, `POST /query`, `POST /ingest` (server-side paths under `allowed_roots` only, no upload, no HF over HTTP), loopback bind, optional single static bearer token, the same error shape; no pagination, CRUD, streaming, multi-user auth or rate limiting | [CLI and HTTP contract](TECH_STACK.md#cli-and-http-contract), M1.12, PR-13 |
| D4 | Send document text to outside providers? | **No.** Nothing may leave the machine; LLM and embeddings must be local (e.g. Ollama or another local server, local sentence-transformers) | Local-only providers, privacy guard on by default, remote tracing and telemetry off and rejected, no cost accounting; Hub or registry downloads bring data in but send no document text out. **Guarantee, precisely:** this application never sends text to a non-loopback endpoint; a local model server that forwards by itself (cloud models, gateways) is outside the guard and is covered by deployment requirements (`OLLAMA_NO_CLOUD=1`, an OS egress rule) | [Security and threat model](PROCESS.md#security-stride), AD5, PR-14 |

## Assumptions awaiting confirmation

These are my readings, not the owner's words; none is confirmed yet.

1. **LAN model hosts are rejected by default** (the text would leave the machine); a box you own can be allowed by listing its exact private IP in `privacy.allowed_hosts`.
2. Inbound downloads (model files, public datasets, `ollama pull`) are acceptable under D4; `privacy.offline: true` forbids even those after the first fetch.
3. `privacy.allow_remote_providers` exists but is **unsupported** and defaults to false; it can be deleted for a hard guarantee.
4. The A9 latency defaults (step 30 s, dispatcher 60 s, synthesizer 120 s, soft 240 s, hard 420 s) are guesses for an 8B-class model on one GPU; the M1.11 smoke test replaces them with measurements.
5. FastAPI plus uvicorn, and the provider names `ollama`, `openai_compatible`, `huggingface_local`, are my choices.
6. The deployment requirements `OLLAMA_NO_CLOUD=1` and a default-deny OS egress rule for the service user belong in the README; I treat them as acceptable operator duties (round 4, R4-M2).
7. `rag serve` runs one query at a time and answers a second request with `BUSY` instead of queueing it (R4-M6); the advisory serve lock makes the CLI refuse while the server runs.

### Other open questions

None of these blocks M1.

Expected corpus size and largest file (sets the `ingest.*` limits and the M2.3 trigger); which local model server and models you will run (sets A9 and the README); multi-turn chat (the plan is single-turn); which Hugging Face datasets first, and whether any are private (`HF_TOKEN`).

## Reviews

| Review | Outcome |
|---|---|
| Architecture review round 1 | done: approve with changes (blockers R1-B1, R1-B2; 11 majors; 22 minors), incorporated |
| Architecture review round 2 | done: approve with changes (3 majors), incorporated |
| Architecture review round 3 | done: approve with changes (5 majors), incorporated |
| Repo owner's PR review | done: PR-1 to PR-10 answered ([Appendix B](PROCESS.md#appendix-b-review-history)) |
| Owner decisions D1-D4 | incorporated in v7 (PR-11 to PR-14) |
| **Architecture review round 4** (five-file set v8; the first independent look at the privacy, provider, HTTP and latency additions) | **done**: approve with changes, no blockers, six majors: R4-M1 redirects and proxies, R4-M2 the "nothing leaves the machine" wording and servers that forward, R4-M3 the socket-block fixture, R4-M4 HTTP wrapper hardening, R4-M5 the four tracing variables, R4-M6 concurrent queries; minors R4-m1 to m12. All applied in v9 (PR-16) |
| **Round-4 fixes (v9)** | **NOT independently re-reviewed.** Only mechanical checks were run (links, anchors, ids, fences, Mermaid parse, identifier preservation) |

## Verified and unverified

- **Verified by running** (2026-12-29, Python 3.11.18, 3.12.16, 3.13.5): S1a to S1e, S2 to S2c, S3, S4 to S6. Both Mermaid blocks parse (`mermaid.parse` under jsdom); not viewed rendered.
- **Re-checked at implementation (M1.0 gate, langgraph 1.3.6; Python 3.12.16 and, by the architect review, 3.11):** S1a and S1c reproduce (cap 2 → peak 2; a raising `Send` branch fails the whole `ainvoke`). **S1b did not reproduce** (not reproduced on 1.3.6, 3.11 and 3.12): with N=1 and four 0.3 s tasks, `TimeoutPolicy(run_timeout=0.5)` finished in about 1.2 s with no `NodeTimeoutError`, so queue wait did not count against the node timeout on these versions; a node that really runs longer than the policy still raises. The earlier S1b row was therefore wrong or version-dependent. The decision of no node-level timeout is unchanged: it rests on S1c (a node timeout error would fail the whole query and discard crash isolation), and the code bounds each step with `asyncio.timeout` instead. `tests/contract/test_library_recheck.py` asserts only what the design relies on; the amendment is recorded in [TECH_STACK](TECH_STACK.md#decisions) (AD1).
- **Verified by the round-4 reviewer** (Python 3.14 only): client env-var and redirect behaviour, proxy handling, `OPENAI_PROXY`, `HF_DATASETS_OFFLINE`, the Chroma switches, the four tracing variables, the URL rules. Detail in the [ledger](TECH_STACK.md#ledger).
- **Read in docs, not run:** ChatOllama features; HF offline and telemetry variables; Ollama cloud models and `OLLAMA_NO_CLOUD`.
- **Langfuse monitoring (AD6), verified by running** (2026-12-30; `langfuse` 5.4.0; tests on Python 3.11 and 3.12, the probe on 3.12): the SDK's network behaviour with an explicit host, own exporter and own client (rows L1 to L10 in the [verified behaviours](TECH_STACK.md#verified-behaviours)); that a canary in a question, a document and a model output never reaches a loopback fake server with `capture_content: false`; that an unreachable, slow, redirecting or 500-returning server changes no result and no exit code; that the base import does not import the SDK. **Not verified:** the integration has not been run against a real Langfuse server (the live test exists and has not been run), so whether Langfuse accepts and renders these spans is unconfirmed; the Langfuse server's own outbound traffic is documented by the vendor (README, "Deployment requirements for the Langfuse server": usage telemetry to `eu.posthog.com`, an update check to `langfuse.com`, image pulls through `docker.langfuse.com`) but **not observed or enforced by this repository**; SDK versions other than 5.4.0, Python 3.13 and a `langfuse` newer than the lock file are untested.
- **Unverified (verify at implementation):** all local-model calls (S7); the exact client arguments for `trust_env` and `follow_redirects`; whether Chroma 1.5.9 or `hf_xet` send telemetry by default (not observable in the reviewer's 4 s probe; the M1.13 probe is meant to answer it); tiktoken and `TIKTOKEN_CACHE_DIR`; FastAPI and uvicorn behaviour including Host handling and the disabled docs URLs; the Ollama cloud-tag naming rule; the A9 latency numbers (guesses for an 8B-class model on one GPU); Windows and macOS. Table and ledger: [TECH_STACK](TECH_STACK.md#references).

## Milestone progress

| Milestone | State |
|---|---|
| Milestone 1 | **implemented** (tasks M1.0 to M1.13 are committed on `feat/agentic-rag-m1`, reviewed in PR #2 and three architect and three QA rounds). The non-live suite passes on Python 3.11 and 3.12, with ruff and mypy clean. **Not executed (release gates):** any run against a real local model server (`local_stack_smoke`, the S7 checks, A9 latency numbers). **Executed on GitHub (run 52626646148):** lint, types and tests on 3.11 and 3.12, and the `offline-netns` job, all passed; the `Dependency audit` step failed on both test jobs and has been reworked (runtime lockfile only, eight waived advisories); `pip-audit` has not yet gone green until that change runs. Known limitations: [below](#known-limitations-m1) |
| Milestone 2 | designs on file for M2.1 to M2.7 ([Appendix A](PLAN.md#appendix-a-milestone-2-and-3)); no trigger has fired |
| Optional Langfuse monitoring (AD6, [design](PLAN.md#observability-design-langfuse-optional)) | **implemented** on branch `feat/langfuse-observability` (tasks O1 to O7): config and guard, facade with allow-list redaction and failure isolation, hermetic SDK adapter (optional extra `observability`), graph, model-call and ingest instrumentation, CLI, HTTP, README and CI. Off by default. **Open gates:** no run against a real Langfuse server (`tests/live/test_langfuse_live.py` has not been run); the Langfuse server's own outbound traffic is vendor-documented but not observed or enforced here (a default-deny egress rule and `TELEMETRY_ENABLED=false` are deployment requirements, see README); the CI run of the new steps (extra in the matrix, the base-install import check, the audit of the extra) has not yet happened on GitHub |
| Milestone 3 | not scheduled |

## Known limitations (M1)

Found by the architect and QA reviews of the M1 implementation and deliberately left as they are. Each entry says what happens and the recommended fix. B3 and B4 come from the first QA round (finding IDs B3 and B4); the QA reports are not part of this repository.

- **Langfuse monitoring has a bounded cost when the server is down.** Spans wait in a queue of at most `observability.langfuse.queue_size` entries (default 1000) and the rest are dropped and counted; span creation is in-process and never waits on the network, a slow server keeps the exporter thread busy until `export_timeout_s`, and the **process exit is bounded** by `flush_timeout_s` (typically, see the timing outliers below; the facade abandons the exporter when its bounded shutdown ends; measured by the process-exit tests and the QA harness). Counters are in `GET /health`. A **failed batch is not retried by us** (the SDK's exporter may retry within its timeout), so traces from a down period are lost. Recommended fix if that matters: a local buffer, which would also need the same allow-list.
- **Langfuse private SDK attribute.** The adapter uses `LangfuseResourceManager._instances` to avoid reusing a client with another host; recheck it when the `langfuse` pin moves.
- **Langfuse exit timing outliers (observed, not explained).** QA's round-2 timing runs (`e2e_timing.py`, refused port) showed 3 outliers of up to 1.7 s over the documented exit bound in 43 runs, and none in 30 more runs (`e2e_timing_rep.py`). The cause was not found and it was not reproduced here; the documented exit bound (the README says "typically") is the usual time, not a hard guarantee under a loaded machine.
- **Span durations do not include process start-up or the final flush (QA issue #17).** The `rag.query` root covers the query body only, so it is shorter than the wall time of `rag query` (QA: median 5.3 s shorter). Two measurements, on a busy 2-CPU machine with monitoring off, are kept apart: three queries rejected at once took 5.0, 7.1 and 7.7 s from the start of the command to its exit (a total, not split into start-up, store open and exit), and `rag --help`, which runs no query, took 9.8 s once (one sample; the only figure that isolates start-up). Neither is the time before processing began, so the gap is attributed to process start-up (imports, store open) by reasoning from these, not measured piece by piece; it is not tracing. Fixing it would mean measuring the process, not the request, and was not done. Embedding spans carry `tokens_estimated=true` (characters / 4) because the embedding endpoint reports no counts. Both are described in the README, section Timing.
- **Late reports are attributed in order.** A report that arrives after spans were written off (stalled exporter, flush, exit) is applied to the oldest written-off spans first, because the exporter sends oldest first. If the SDK swallowed an early batch and a later batch is reported, the two can swap places in the `spans_dropped` / `spans_exported` split; the total (exported + failed + dropped + pending = started) is always right. Write-offs older than four reconcile bounds are never revised.
- **`usage.llm_calls` counts only completed calls.** Attempts that time out or fail are not counted, so `usage` can show fewer calls than the model server received (QA B3), although AGENT.md and PROCESS F15 say usage shows calls already paid for. Fix: record the call (and an estimated token count) when an attempt starts in `guarded_call`.
- **`allowed_hosts` accepts RFC 5737 documentation addresses** (192.0.2.x, 198.51.100.x, 203.0.113.x) when the owner lists them, because Python treats them as private (QA B4). Public addresses are still refused. Fix: reject the documentation ranges explicitly, or document that the list is owner-trusted.
- **`HuggingFaceEmbeddings` loads lazily in the request path.** The first query builds the model, which blocks the event loop and, with `privacy.offline: false`, can reach the Hub for a missing model. Recommended: run once to download, then set `privacy.offline: true`; the fix is to warm the model at `rag serve` start.
- **`Host: 0.0.0.0` is the only accepted non-loopback Host when `api.host` is `0.0.0.0`** (the loopback forms `localhost`, `127.0.0.1` and `[::1]` are also accepted). A LAN client that uses the machine's real address gets 403, so a non-loopback bind is awkward (it stays safe). Proper fix: an explicit `api.allowed_hosts` list.
- **A role's `timeout_s` overrides the chat timeout.** `RoleOverride.timeout_s` defaults to 120 and always wins over `models.chat.timeout_s`, so a chat-level value is silently ignored for the dispatcher and synthesizer. Fix: default it to `None` and inherit from `models.chat`.
- **The soft-deadline check budgets one synthesizer attempt, not its retries.** `soft + agent + synthesizer <= hard` holds for one attempt, but the synthesizer retries `agent_max_attempts` times, so a slow synthesis can hit the hard deadline and return the extractive fallback (safe, but not "always fits"). Fix: budget `agent_max_attempts` attempts, or clip the retries to the hard remainder.
- **`--reset` can still leave an empty index when a failure only shows up after the wipe.** Paths, roots, run limits, the `--loader` name, HF id and HF options are validated first (audited: these are all the run inputs). What cannot be known up front: Hub-side failures with `--hf` (dataset not found, auth, network), the embedding server being unreachable or failing, and `ingest.max_embedding_chars_per_run`, which depends on the chunked text. Fix: load and embed into a new collection, then swap.

- **Unanswerable questions can still be answered with a near-miss value (QA issue #6).** A small model sometimes answers from a passage about a similar subject (another station, another price list). Measured on the golden set (offline, from the QA run records, no model calls): the best retrieval score of the 10 must-abstain questions spans 0.42 to 0.79, and the lowest best score among the answerable ones is 0.47 (median 0.71), so a score floor does not separate them. A rule that every number in the answer must occur in the cited sources would have fired on 7 of the 55 answered questions of the first QA run: 5 correct answers (the model cites a neighbouring chunk) and 2 wrong ones, so it was not adopted. M1 therefore only asks the model to refuse with `NOT_FOUND` (see [AGENT](AGENT.md#behaviour-rules)). The real fix is the M2.2 sufficiency grader with an eval set (M2.7): grade whether the retrieved snippets state the answer for the same subject before the synthesizer runs, abstain below the relevant-chunk floor, and measure abstention precision on the unanswerable rows. Not built here (M2 is deferred).
- **Waived advisory: `chromadb` 1.5.9 (PYSEC-2026-311, PYSEC-2026-3813, PYSEC-2026-3814, PYSEC-2026-3815).** All four describe the Chroma *server* (HTTP API, auth providers, tenants, `trust_remote_code` on the server endpoint). This project uses only the embedded `PersistentClient` and never starts or contacts a Chroma server, so they do not apply. No fixed release exists. CI waives exactly these IDs, each with a reason; remove the waiver when a fixed release exists, and re-run `pip-audit` regularly (new advisories are not waived).
- **Waived advisory: `orjson` 3.13.0 (PYSEC-2026-4403, PYSEC-2026-4404, PYSEC-2026-4405, PYSEC-2026-4406).** Memory-safety and hash-collision issues in `orjson.loads`/`dumps`. `orjson` is only a transitive dependency of `chromadb`; this project never imports it. Whether `chromadb` calls the affected functions on attacker-influenced data is **unverified** (reachability not checked). No fixed release exists. Remove the waiver when a fixed release exists, and re-run `pip-audit` regularly.
- **Not audited: `pillow` 13.0.0 (CVE-2026-137940).** It comes only from `reportlab` in the dev group (the tests generate PDFs), not from the runtime closure, so the CI audit exports the runtime lockfile without the dev group and the advisory does not appear. The dev environment still contains it.

### Release gates

- **`offline-netns`: executed and passed** on a GitHub-hosted Ubuntu runner (GitHub Actions run 52626646148, job `offline-netns`): the suite ran with no network, and the negative control confirmed the namespace has no route out. The telemetry probe step is `continue-on-error`, so its result is a finding, not a gate; **the owner did not read its output**, so whether Chroma or `hf_xet` tried to phone home with the flags unset is still unrecorded. User namespaces remain blocked in the development and review sandboxes.
- **Lint, types and tests passed on both Pythons (3.11 and 3.12)** in the same run. The only failure was the `Dependency audit` step on both test jobs: it audited the project itself (not on the index) and the dev group. The step now audits the exported runtime lockfile with eight waived advisories (see the entries above). `pip-audit` is a CI step and now **passes on both Pythons** ("No known vulnerabilities found, 13 ignored", reported by the owner after pushing `39c3e26`).
- **`Secret scan` step: has not yet gone green.** After the audit it failed in CI on both Pythons with exit 1 and no printed output (the old inline check only set the exit code); locally the identical command reports nothing. The cause is unconfirmed: the suspected `.git/config` `extraheader` written by `actions/checkout` is not reported by `detect-secrets` 1.5.0 here (neither a short nor a 76-character made-up header), although a keyword-style value in `.git/config` is. The step now excludes `.git/` (`(^|/)\.git/`, which does not match `.github/`), and `scripts/check_secret_scan.py` prints each finding's file, line and type (never the value or its hash) and exits 1, so the next CI run names the file if it fails again.
- No run against a real local model server (Ollama or an OpenAI-compatible one) has been executed: the `local_stack_smoke` live test, the A9 latency calibration, structured-output quality on a small model, and the check that the server refuses cloud models are all open. Everything model-facing ran against fakes, a fake Ollama-protocol server and a QA-owned fake server. These have not been executed.

## Open risks

All risks stay open until code exists ([PLAN](PLAN.md#risks)). Highest rated now: RK1, RK3, RK10 and RK12 (likelihood high); RK9, RK13, RK14 and RK15 (impact high). RK13 (a library phoning home), RK15 (a local server that forwards text) and RK12 (malformed small-model output) come from the local-only decision; the round-4 fixes for them are the first thing a re-review should look at.

## Next steps

1. Review and merge PR #2 (Milestone 1). Push this branch and check that the `Secret scan` step goes green on both Pythons on GitHub (the failure it reports, if any, is now listed as file, line and type); open the `offline-netns` telemetry probe output and record the result here (the owner has not read it yet).
2. When a local model server is available, run the S7 checks and the `local_stack_smoke` test (A9 numbers, cloud models refused).
3. Answer the open questions that size the limits (corpus size, which local model server and models), and confirm or correct the seven assumptions above.
4. Decide which of the [known limitations](#known-limitations-m1) to fix first (warm `HuggingFaceEmbeddings` at serve start, count failed attempts in `usage`, `api.allowed_hosts`, role `timeout_s` inheritance), then plan Milestone 2 (the triggers are in [PLAN](PLAN.md#milestones)).
