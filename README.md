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

   A second `rag ingest` of an unchanged corpus makes zero embedding calls and zero store writes. A path you type on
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
