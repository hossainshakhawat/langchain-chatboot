# langchain-chatboot: local-only agentic RAG

Answer questions over a private corpus with cited sources. A LangGraph dispatcher fans each question out to N
concurrent retrieval agents; a synthesizer answers only from what they retrieved and cites it. Everything runs on one
machine: **this application sends no document text off the machine.**

- Ingest text/Markdown, PDF (text layer only, no OCR) and Hugging Face datasets; any other format through a LangChain
  loader adapter or a plugin.
- Local models only: Ollama, a local OpenAI-compatible server, or in-process sentence-transformers. There is
  **no default provider**: until `models.chat` and `models.embeddings` name one, startup fails with
  `CONFIG_PROVIDER_NOT_SET`.
- A library (`RagApp`), a CLI (`rag`) and a plain HTTP wrapper over the same functions.

Design documents: [docs/PLAN.md](docs/PLAN.md), [docs/AGENT.md](docs/AGENT.md), [docs/TECH_STACK.md](docs/TECH_STACK.md),
[docs/PROCESS.md](docs/PROCESS.md), [docs/STATUS.md](docs/STATUS.md); decisions in [TECH_STACK](docs/TECH_STACK.md#decisions).

## Deployment requirements (read before you point it at private documents)

The privacy guard controls what *this application* connects to. It cannot see what a local model server does with the
text, so these are **your** duties:

1. Run Ollama with `OLLAMA_NO_CLOUD=1` (cloud models are served through the same local API; the guard also rejects
   `-cloud` and `:cloud` model tags). If you use an OpenAI-compatible gateway, make sure it does not forward upstream.
2. Apply a **default-deny** outbound OS firewall rule for the user that runs the model server and this application,
   with a temporary exception for one-time downloads (`ollama pull`, first use of a sentence-transformers model,
   public Hugging Face datasets). Those downloads bring data in; no document text is sent out.
3. A non-loopback `api.host` serves answers (document content) over **cleartext** HTTP to whoever holds the token.
   Keep the default `127.0.0.1` unless you front it with TLS yourself.
4. Embedded Chroma is not multi-process safe: run one `rag serve` per `data_dir`, and do not query while another
   process ingests.

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra ollama            # or: --extra openai-compatible, --extra local-embeddings, --extra api
```

1. **Start a local model server first** and pull a chat model and an embedding model, for example with Ollama:
   `ollama pull <chat-model>` and `ollama pull <embedding-model>`.
2. Create your config. The example ships with commented placeholders and **fails validation until you fill in the
   `REQUIRED` lines**:

   ```bash
   cp config/config.example.yaml config/config.yaml    # gitignored; edit provider and model for chat and embeddings
   uv run rag config validate
   ```

3. Ingest and ask:

   ```bash
   uv run rag ingest tests/fixtures/corpus --chunk-size 500 --chunk-overlap 50
   uv run rag query "What temperature must the main bearing stay below?"
   uv run rag query "alarm thresholds" --max-agents 2 --top-k 3 --filter loader=pdf --trace
   uv run rag --json query "..."
   ```

   A second `rag ingest` of an unchanged corpus makes zero embedding calls and zero store writes. Every ingest run has a
   `request_id`: it is in the JSON report (also the HTTP response), at the end of the human summary line, on every log
   line of the run (`ingest_started`, `document_ingested|skipped|failed`, `ingest_finished`) and on the monitoring
   trace, so a run can be found by the id the command printed. A path you type on
   the command line is trusted; paths from `ingest.allowed_roots` (default `./data/inbox`, used when you give no PATH)
   and over HTTP are confined to those roots. `data_dir` (default `./.rag_data`) must not overlap any ingest path.

Hugging Face datasets: `uv run rag ingest --hf ORG/NAME --hf-split train --hf-text-field text --hf-limit 200
--hf-revision <sha>`. Pin a revision: without one, row keys are only stable by index.

Exit codes: `0` ok, `2` usage, config or privacy error, `3` ingest finished with failures, `4` runtime error (model
server, storage, budget, timeout). With `--json`, errors go to stderr as `{"error": {"code", "message", "details"}}`.
A degraded answer (deadline hit, failed agents, extractive fallback) still exits `0`: read `degraded`, `status` and
`deadline_hit`.

## Configuration

One schema, YAML plus `RAG_*` environment overrides (`RAG_AGENTS__MAX_CONCURRENT_AGENTS=8`, lists and maps as JSON).
Secrets are environment-only and never in YAML. Defaults are sized for an 8B-class model on one GPU: on a slower
machine raise `models.*.timeout_s`, `agents.agent_timeout_s` and the two deadlines together (`rag config validate`
rejects an inconsistent set and warns when a query's own steps could outlast the soft deadline).

`privacy.offline: true` forbids even inbound Hub traffic; leave it `false` until your models and datasets are cached.

## Observability (optional): monitor the agents in a self-hosted Langfuse

Off by default. Nothing is imported, connected or sent until `observability.langfuse.enabled: true`. When it is on,
each `rag query` / `POST /query` is one trace (the graph run, each node, each model call with latency, retries and
token usage) and each ingest run is one trace (counts only). **The same rule as the model endpoints applies: the
Langfuse host must be on this machine** (loopback, or an exact private IP you listed in `privacy.allowed_hosts`);
Langfuse Cloud or any other host fails startup with `PRIVACY_VIOLATION` (`kind: observability`) unless
`privacy.allow_remote_providers` is true (the unsupported, logged escape hatch). LangSmith stays rejected.

**What is sent (metadata only, by default).** Structure (trace, span names, parent/child), the fields below and nothing
else. **What is never sent unless you set `capture_content: true`:** the question, prompts, model outputs, document
text, source names and file paths. `capture_content: true` is **accepted only with a loopback host** (`127.0.0.0/8` or
`::1`): with a listed LAN IP, or with `privacy.allow_remote_providers` and a remote host, startup fails with
`PRIVACY_VIOLATION` (`kind: observability`, `details.field: observability.langfuse.capture_content`); the remote
hatch can send span **metadata** to a remote host (logged), never content. Enabling it logs
`langfuse_content_capture_enabled` at WARNING. With it on, the metadata fields stay the same. One redaction layer (`observability/telemetry.py`) allows only the keys below with values of the
stated shape (anything else is dropped and counted), and a second filter in the SDK adapter removes every other
attribute, and the model name, token usage, level, status text and type unless their value has the expected shape (a model name,
`input`/`output` counts, an SDK level, a status text that is one of this code's known status strings or error codes (anything else, including a lowercase word or an unknown code, is dropped), one of the four observation types), before a batch leaves the process. The only values that are not from the table are fixed by this code, not by
your environment: the Langfuse environment is always `default` (`LANGFUSE_TRACING_ENVIRONMENT` is dropped), no release
or version is sent (`LANGFUSE_RELEASE` and the CI/commit variables the SDK looks for are dropped), and the OTLP resource
carries only `service.name=agentic-rag` (`OTEL_RESOURCE_ATTRIBUTES` and `OTEL_SERVICE_NAME` are not read). Ingest spans never carry content, whatever the setting.

Shapes: `id` 4-32 hex characters that cannot be read as a number (request ids are 12 characters and start with a letter `a` to `f`, so a server that decodes string values as JSON cannot turn `965152243e52` into a float; an id that parses as a number is dropped and counted); `task` like `r0-1`; `enum` lowercase letters, digits, `_` (at most 32); `code` an
upper-case error code; `name` a short model or exception class name (letters, digits, `_ . : / @ + -`); `count` an
integer >= 0; `number` a finite number >= 0; `flag` true or false.

| Field | Shape | Meaning |
|---|---|---|
| `request_id` | id | the query's or ingest run's id (the same as `QueryResult.request_id`) |
| `task_id` | task | the retrieval task (`r<round>-<index>`) |
| `role` | enum | `dispatcher`, `synthesizer` or `embed` |
| `provider` | enum | the configured provider (`ollama`, `openai_compatible`, `huggingface_local`) |
| `status` | enum | answer status or agent status (`answered`, `ok`, `failed`, ...) |
| `answer_mode` | enum | `llm` or `extractive` |
| `deadline_hit` | enum | `none`, `soft` or `hard` |
| `error_code` | code | a `RagError` code, `TIMEOUT` or `CANCELLED` (never the message) |
| `error_type` | name | the class name of an unexpected exception (never its message) |
| `model` | name | the configured model name |
| `attempts` | count | tries of a retrieval agent |
| `hits` | count | chunks a retrieval agent returned |
| `context_chunks` | count | chunks in the synthesizer's context |
| `citations` | count | citations in the answer |
| `planned_tasks` | count | sub-questions the dispatcher planned |
| `agents_total` | count | retrieval agents in this round |
| `agents_ok` | count | agents that ended `ok` |
| `agents_failed` | count | agents that ended `failed` |
| `agents_skipped` | count | agents skipped by the soft deadline |
| `agents_timeout` | count | agents that timed out |
| `rounds` | count | rewrite rounds (0 in M1) |
| `input_tokens` | count | input tokens of a call or the whole query (estimated when the server reports none) |
| `output_tokens` | count | output tokens, same rule |
| `llm_calls` | count | completed model calls in the query |
| `question_chars` | count | length of the question (the text itself is not sent) |
| `answer_chars` | count | length of the answer |
| `documents_seen` | count | ingest: documents found |
| `documents_ingested` | count | ingest: documents written |
| `documents_skipped` | count | ingest: documents unchanged |
| `chunks_upserted` | count | ingest: chunks written |
| `chunks_deleted` | count | ingest: stale chunks removed |
| `failures` | count | ingest: documents that failed |
| `failures_<CODE>` | count | ingest: failures per error code, such as `failures_NO_TEXT_LAYER` |
| `latency_ms` | number | a retrieval agent's latency |
| `top_score` | number | best similarity score of an agent's hits |
| `timeout_s` | number | the timeout that applied to a model call |
| `degraded` | flag | the result is degraded |
| `plan_degraded` | flag | the dispatcher fell back to the original question |
| `tokens_estimated` | flag | token counts were estimated (chars / 4), not reported by the server |
| `reset` | flag | ingest ran with `--reset` |

Span names: `rag.query`, `dispatcher`, `retrieval_agent` (a Langfuse *retriever*), `aggregate`, `synthesizer`,
`llm.dispatcher` / `llm.synthesizer` (Langfuse *generations*, with model and token usage), `embed` (an *embedding*),
`rag.ingest`, `rag.startup`.

**Rejected requests.** A query that `RagApp.query` refuses before the graph runs (`INVALID_REQUEST` from its own checks,
such as a blank or over-long question or a filter key that is not allowed, or a model override the privacy guard
rejects) leaves one `rag.query` root span in error with its `error_code`, the request id and the
question length, nothing else, and a `query_rejected` log line with the same id. This covers only what happens inside
`RagApp.query`, after the HTTP layer has parsed and validated the request: a body the HTTP layer already refuses
(`POST /query` with invalid JSON, a body that is too large, an unknown field, or a value out of range such as
`top_k: 0`) is also answered `INVALID_REQUEST` (400) but never reaches `RagApp.query`, so it leaves no span and no
`query_rejected` line. A store that cannot be opened after
the monitoring client exists (`EMBEDDING_MISMATCH`, an unusable store) leaves one `rag.startup` root with its
`error_code`. **Deliberately not traced:** anything that fails before the monitoring client is built (configuration
errors, `PRIVACY_VIOLATION` including a rejected Langfuse host, an unusable `data_dir`): the privacy guard decides
whether a monitoring host may be contacted at all, so a refusal by the guard must not open a connection of its own.

**Level and status text.** The root `rag.query` is `WARNING` with the text `extractive_fallback` or `degraded` when the
result is degraded, and `WARNING` with `child_error` when a span below it failed but the run was not marked otherwise
(a model call that failed and was then retried successfully); it is `ERROR` with the error code when the query
raises. A failed span is `ERROR` with its error code as text (`BUDGET_EXCEEDED`, `TIMEOUT`, `CANCELLED`, a `RagError`
code) or the word `exception` (the class name is in `error_type`). A `retrieval_agent` that ended `failed` or `timeout`
is `ERROR` too. **Its `error_code` is `TIMEOUT` for a timed-out step (embed or search), as on its `embed` child, and that is
the span only:** the task result (`trace[].error.code`), the `agent_finished` log line and the `error_codes` in the
`ALL_AGENTS_FAILED` details keep the classified public code `UPSTREAM_MODEL_ERROR`, which is unchanged. The span's
`status=timeout` and `task_id` match the `status` and `task_id` on that log line, which is how to correlate them. Other
failures carry the same classified code everywhere (`AGENT_CRASH`); an agent stopped by the token budget has
`status=failed` and `error_code=BUDGET_EXCEEDED`.
The text is always one of this code's own status strings (`degraded`, `extractive_fallback`, `documents_failed`, `child_error`, `exception`) or one of its known error codes, never
a message. Each retry is logged as `retry_scheduled` with the request id of its query or ingest run, the attempt, the error code and class (never the message).
An honest refusal (`NOT_FOUND`, empty context) is not a warning.

**Timing.** A span's duration is the time spent inside that step of the running process. The `rag.query` root starts
when the query body starts, so it is shorter than the wall time of `rag query` on the command line: starting the
process (imports), opening the store and flushing the trace happen outside it. Two measurements were recorded here, on
a busy 2-CPU machine with monitoring off, and they are different things. Three queries that were rejected at once took
5.0, 7.1 and 7.7 s from the start of the command to its exit: that is the total, and it was not split into start-up,
store open and exit. Separately, `rag --help`, which runs no query at all, took 9.8 s once (a single sample); it is
the only figure here that isolates start-up, and it shows that process start-up alone can take several seconds on this
machine. Neither number is the time before processing began. An embedding call is recorded with `tokens_estimated=true` (characters / 4) because the local embedding endpoint
reports no token counts; chat calls carry the counts the server reported. The root's `input_tokens` and
`output_tokens` are the sum of its children's.

**Failure isolation.** Langfuse down, slow, full or misconfigured never fails or changes a query or an ingest, and
span creation never waits on the network. Spans are handed to a background exporter; at most `queue_size` are in
flight and the rest are dropped and counted; export errors are counted and logged once. **Exit is bounded:** a
command that is still waiting for the server when it finishes (`rag query`, `rag ingest`) waits at most
`flush_timeout_s` (+ about 0.1 s) and then abandons the rest: every later export fails at once and is counted, and
no OpenTelemetry exit hook is left to join the exporter thread. Measured with the QA harness against a hanging
server and a refused port, with `export_timeout_s: 30` and `flush_timeout_s: 2`: the command takes about 2.3 s
longer than with monitoring off (it took 18 to 33 s longer before this was fixed). Typically: **the time without
monitoring + `flush_timeout_s` + about 0.2 s**, whatever `export_timeout_s` and `queue_size` are. This is the usual
time, not a guarantee: in QA's timing runs against a refused port, 3 of 43 exits took up to 1.7 s longer than this
(none in 30 further runs), and the cause is not known. **A slow but working
server costs spans at exit:** a command that ends while spans are still queued waits at most `flush_timeout_s`, and
whatever has not been sent by then is abandoned and lost (with a server that takes 0.5 s per request, QA saw 256 of
1500 spans exported at `flush_timeout_s: 2`). Those spans are counted in `spans_dropped` in the `observability_summary`
line (not left as `pending`), so exported + failed + dropped + pending always equals the spans started (a span refused
because the queue is full counts as started and as dropped; the children of a refused span are not created and are
not counted). Raise
`flush_timeout_s` if you prefer to wait for them. The counters (`spans_dropped`,
`export_failures`, `errors`, `redacted_fields`, `flush_timeouts`, `pending`, ...) and the flags `enabled` and
`capture_content` are in `GET /health` under `observability` **only when monitoring is on** (with monitoring off the
key is absent, so `/health` does not reveal the setting; numbers and flags only) and in the `observability_summary` log line at shutdown. Startup
fails only for **config** errors: a host the guard rejects, a missing or malformed key variable, a bad value, or the
SDK not installed. An unreachable server is not a startup error.

**Run Langfuse locally** (from the Langfuse self-hosting docs for Docker Compose, checked 2026-12-30; look at the
current page before you copy anything): needs git, openssl, Docker with Compose, about 4 cores, 16 GiB of memory and
100 GiB of disk for the whole stack.

```bash
git clone https://github.com/langfuse/langfuse.git && cd langfuse
# create .env with random secrets: use the script on https://langfuse.com/self-hosting/deployment/docker-compose
# edit docker-compose.yml so the web port is published on loopback only:  "127.0.0.1:3000:3000"
# (the default mapping "3000:3000" publishes it on every interface; the same for MinIO "9090:9000")
# REQUIRED for this project (see "Deployment requirements" below), on langfuse-web AND langfuse-worker:
#   TELEMETRY_ENABLED=false
# and, on langfuse-web, after you have created your own user (the next step):
#   AUTH_DISABLE_SIGNUP=true
docker compose up -d
curl -sf http://127.0.0.1:3000/api/public/health      # {"status":"OK",...} after 2 to 3 minutes
```

Open `http://127.0.0.1:3000`, sign up, create an organization and a project, and copy the project's API keys. Or
pre-create them with the `LANGFUSE_INIT_*` variables (headless initialization, see the docs). **Then set
`AUTH_DISABLE_SIGNUP=true` and restart:** the Langfuse docs describe it as "Set to `true` to disable sign up for new
users. Only existing users can sign in." Until then anyone who can reach the port can create an account. (The docs
do not say whether headless initialization works with sign-up already disabled, so create the user first.) Put the **keys in
environment variables, never in a file**:

```bash
uv sync --inexact --extra observability
export LANGFUSE_PUBLIC_KEY=...   # the variable NAMES are configurable: observability.langfuse.public_key_env / secret_key_env
export LANGFUSE_SECRET_KEY=...
```

`uv sync` is exact: without `--inexact` it removes every extra you did not name (a dry run against an environment with
the `api` and `ollama` extras lists `fastapi`, `starlette`, `ollama` and `langchain-ollama` for removal). With
`--inexact` the extras you already installed stay; or repeat all the `--extra` flags you use.

```yaml
observability:
  langfuse: {enabled: true, host: "http://127.0.0.1:3000", capture_content: false, sample_rate: 1.0}
```

`rag config validate` checks the host and the key formats (it does not contact the server, and it does not check that the
SDK is installed: startup does, and exits 2 naming `uv sync --inexact --extra observability`). Configuration errors stop
startup with exit code 2 (`CONFIG_INVALID`: a missing host, a missing or malformed key variable, the SDK not
installed); an unreachable or failing server never does.

**Deployment requirements for the Langfuse server.** The application's privacy guard checks the *client* side only:
it cannot see or control what the Langfuse **server** sends. The server is a separate program (several containers)
and its own egress is a deployment requirement, like `OLLAMA_NO_CLOUD=1` for Ollama. What the Langfuse documentation
says (page "Telemetry (self-hosted)", https://langfuse.com/self-hosting/security/telemetry, read 2026-12-30):

- "Langfuse self-hosted sends a small amount of deployment telemetry to Langfuse." The Web container sends it "via
  PostHog Cloud at `eu.posthog.com`", at most every 12 hours. It lists aggregated values (version, `eeLicenseKey`
  if set, the ClickHouse version, "Up to 30 email domains from the local `users` table with user counts", counts of
  projects, traces, observations, scores and others) and says Langfuse "does not send raw traces, prompts,
  observations, scores, or dataset contents". That statement is the vendor's; this repository has not checked it.
  Off with `TELEMETRY_ENABLED=false` "on all Langfuse application containers" (Langfuse OSS).
- Update check: when a signed-in user loads the UI, the Web container requests
  `https://langfuse.com/api/latest-releases` with the running version. The docs' way to turn it off is "Block
  outbound traffic from the Web container to `langfuse.com`" (no setting is named).
- Halo (the in-app agent) makes the Worker connect to `https://langfuse.com/api/mcp`, "only when
  `LANGFUSE_IN_APP_AGENT_ENABLED=true`"; keep it unset (the default is off).
- Browsers of the people who open the UI request `img.shields.io`, `static.langfuse.com` and, after sign-up, `langfuse.com`
  (`LANGFUSE_DISABLE_SIGNUP_ONBOARDING=true` skips the newsletter step). These are made by the browser, not by the containers.
- Image pulls: the compose file references `docker.langfuse.com/langfuse/langfuse` and `.../langfuse-worker`;
  "the endpoint is contacted only when you fetch an image" and serves the images from Docker Hub. Pulling "directly
  from Docker Hub" is possible by replacing the image names with `langfuse/...`.
- "Langfuse does not require internet access and runs in air-gapped or restricted-egress environments ... Langfuse
  keeps running when any of these hosts is unreachable; only the related feature is skipped." The list excludes
  "infrastructure you configure yourself" (Postgres, ClickHouse, Redis, blob storage, LLM connections, SSO, SMTP, webhooks).

So: set `TELEMETRY_ENABLED=false`, leave Halo off, pull the images once (or mirror them), then give the Langfuse
containers a **default-deny egress rule** that you test (the mechanism is yours: an internal Docker network or a
firewall rule on the container bridge; note the Langfuse docs warn that "Host firewalls such as ufw don't filter
ports that Docker publishes", which is about inbound ports and shows that Docker bypasses simple host rules).
This is not enforced or tested by this repository.

`LANGFUSE_HOST` and `LANGFUSE_BASE_URL` are ignored (a warning is logged), and so are the proxy variables, every
`OTEL_EXPORTER_OTLP_*` and `OTEL_EXPORTER_OTLP_TRACES_*` variable (endpoint, headers, certificate and client key files,
compression, timeout, protocol: they are removed from the environment only while the exporter is built, then put back),
`OTEL_RESOURCE_ATTRIBUTES` and `OTEL_SERVICE_NAME`; only `observability.langfuse.host` is used. The OpenTelemetry
batch-processor variables (`OTEL_BSP_MAX_QUEUE_SIZE`, `OTEL_BSP_MAX_EXPORT_BATCH_SIZE`, `OTEL_BSP_SCHEDULE_DELAY`,
`OTEL_BSP_EXPORT_TIMEOUT`) are not honoured either: they are removed while the client is built (a small queue size
would drop spans the monitoring had admitted, and a value below the batch size would make the SDK refuse to start);
the queue bound is `observability.langfuse.queue_size`. `LANGFUSE_TRACING_ENABLED`,
`LANGFUSE_DEBUG`, `OTEL_SDK_DISABLED` and `OTEL_TRACES_SAMPLER` cannot switch the export off or turn on verbose SDK
logging: the client is built with an explicit sampler and those three variables forced to `true`, `false` and `false`
only while it is constructed (your environment is restored afterwards). Spans that nobody reports for
`3 x export_timeout_s + 1 s` are reclaimed and counted in `spans_dropped` (with one `langfuse_spans_lost` warning), so
the in-flight counter cannot get stuck and silently end the monitoring of a long-running `rag serve`.

**Verification status.** The adapter was tested against the real Langfuse Python SDK **5.4.0** (Python 3.11 and 3.12)
and a fake HTTP server on loopback that records what it receives. It has not been run against a real Langfuse server:
whether Langfuse accepts these spans and shows them as expected is unconfirmed. An optional live test
(`uv run pytest -m live tests/live/test_langfuse_live.py`, with `RAG_LIVE_LANGFUSE_HOST`, `RAG_LIVE_LANGFUSE_PUBLIC_KEY`
and `RAG_LIVE_LANGFUSE_SECRET_KEY` set) is provided and has not been run. Details: [TECH_STACK](docs/TECH_STACK.md#decisions)
(AD6) and [STATUS](docs/STATUS.md).

## Tests

```bash
uv run pytest -m "not live"        # offline: a socket-block fixture fails any non-loopback connection from Python
uv run pytest -m live              # needs a local model server (RAG_LIVE_CONFIG) or the Hub (RAG_LIVE_HF=1)
uv run ruff check src tests && uv run mypy
```

## Known limits (M1)

No OCR; scanned PDFs fail with `NO_TEXT_LAYER`. No manifest: a change that does not alter chunk text is not detected
until the text changes or you pass `--reset`. No grader/rewriter loop. One writer at a time.

`--reset` validates paths, roots, run limits and Hugging Face id and options before it wipes anything, but Hub-side
failures (dataset not found, auth, network) cannot be known up front: `--reset` with `--hf` can leave an empty index if
the dataset then fails to load. Ingest the local corpus again, or pin and test the dataset first.

**Monitoring and other Langfuse clients in the same process.** While the Langfuse client is built, the application sets
`LANGFUSE_TRACING_ENABLED`, `LANGFUSE_DEBUG`, `OTEL_SDK_DISABLED` and removes the `OTEL_EXPORTER_OTLP_*` and `OTEL_BSP_*` variables from
the process environment (and restores them right after). The CLI and `rag serve` build one client at start, so this only
matters to a library user who embeds the app in a process that builds other Langfuse or OpenTelemetry clients at the
same time: they can see those values for that instant.

More known limitations, each with what happens and the recommended fix, are in
[docs/STATUS.md](docs/STATUS.md#known-limitations-m1): `usage.llm_calls` counts only completed calls, `allowed_hosts`
accepts RFC 5737 documentation addresses, `HuggingFaceEmbeddings` loads lazily on the first query (set
`privacy.offline: true` after the first download), a non-loopback bind accepts only the configured `Host`, role
`timeout_s` overrides the chat timeout, and the soft-deadline check budgets one synthesizer attempt. The offline-netns CI job passed on a GitHub-hosted runner
(GitHub Actions run 52626646148; the telemetry probe step is a finding, not a gate, and its output has not been read),
as did lint, types and tests on both Pythons. The dependency-audit step was the only failure; it now audits the runtime
lockfile with eight documented waivers and passes on both Pythons in CI. The secret-scan step after it has not yet gone
green (cause unconfirmed; it now reports findings by file and line). Any run against a real local
model server has not been executed yet (release gate).
