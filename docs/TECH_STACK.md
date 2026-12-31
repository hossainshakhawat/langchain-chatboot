# Tech stack

**Purpose.** The technical choices and contracts: languages and versions, libraries and why, local model and embedding options (no default provider), vector store, loaders and chunking, the full configuration schema and example, the CLI and HTTP contract, privacy settings and library telemetry switches, the decisions, and the verified-behaviours table with its ledger.

**See also:** [STATUS](STATUS.md) · [PLAN](PLAN.md) · [AGENT](AGENT.md) · [PROCESS](PROCESS.md)

## Languages, runtime and libraries

**Python 3.11+** (the floor; `asyncio.timeout` is used throughout), CI on 3.11 and 3.12, behaviour verified on 3.11.18, 3.12.16 and 3.13.5. Versions below are the verified set; the lockfile pins them with next-major upper bounds.

| Library | Role | Why |
|---|---|---|
| `langgraph` 1.x | `StateGraph`, `Send`, `max_concurrency` | the fan-out graph ([AD1](#decisions)) |
| `langchain` 1.x, `langchain-core` | model and embedding classes, `Document`, `BaseLoader`, fake embeddings | interfaces we build on |
| `langchain-text-splitters` | `RecursiveCharacterTextSplitter` | configurable size and overlap |
| `chromadb` >=1.5,<2 (direct) | vector store | zero ops on one machine; no `langchain-chroma` ([AD3](#decisions)) |
| `datasets`, `pypdf` | HF loader, PDF loader | streaming `take()`/`skip()`; text layer only |
| `pydantic`, `pydantic-settings` | config schema, YAML plus env | validation before anything runs |
| `structlog`, `typer`, `httpx` | JSON logs, `rag` CLI, transport errors | `request_id` logs; retry classification |
| `fastapi`, `uvicorn` (extra `api`; verify at implementation) | the HTTP wrapper | three endpoints only |
| `langchain-ollama`, `langchain-openai` (local servers only), `langchain-huggingface` + `sentence-transformers` | provider extras | [Model providers](#model-providers) |
| [M2] `python-docx`, `beautifulsoup4`, `tiktoken`, optional `unstructured` | loaders, token chunking | when the trigger fires |
| `pytest`, `ruff`, `mypy`, `pip-audit` | CI gates | [PROCESS](PROCESS.md#definition-of-done) |

## Model providers

There is **no default provider** (D1): `models.chat` and `models.embeddings` need `provider` and `model`, or startup fails with `CONFIG_PROVIDER_NOT_SET`. All providers are local (D4), with no hosted-provider extras; remote ones are rejected by the [Privacy guard](#privacy-guard).

| Provider | Extra | Use | Notes |
|---|---|---|---|
| `ollama` | `ollama` | chat, embeddings | loopback URL if `base_url` omitted; ChatOllama: structured output yes, token usage no (ref 11), so tokens are estimated |
| `openai_compatible` | `openai-compatible` | chat, embeddings | a server on this machine; `base_url` required; a placeholder key (env-only) |
| `huggingface_local` | `local-embeddings` | embeddings only | in-process; model name or local directory; first use downloads once |

Latency assumptions for local models (A9) are in [PLAN](PLAN.md#requirements).

## Ingestion

**M1 flow:** validate the source → loader yields `RawDocument` → `doc_id` → split → chunk IDs → **skip the document if every chunk ID is already stored** → embed the missing chunks in batches → upsert → delete stale chunks of that `doc_id`. Nothing is deleted before the new chunks are stored and IDs are deterministic, so a crashed run converges on the next run.

### Loaders

Interfaces (`ingestion/loaders/base.py`): `Source(kind: "path" | "huggingface", uri, path, loader, trusted_root, options)`; `LoaderLimits(max_file_bytes, max_text_chars_per_document, max_pages, timeout_s)`; `RawPart(text, locator)` with locator `{"page": n}` or `{"row": n}`; `RawDocument(doc_key, title, parts, metadata)`; and `DocumentLoader` (a `Protocol` with `name`, `extensions`, `sniff(head: bytes) -> bool` on the first 8 KiB, and `load(source, limits) -> Iterator[RawDocument]`).

Loaders are sync generators run with `asyncio.to_thread` under `loader_timeout_s` (a stuck parser thread cannot be killed, RK4).

**Path trust (R2-MJ2).** *A path the operator names on the command line is trusted; `ingest.allowed_roots` governs every other path source.* The CLI turns each `PATH` into a `Source` with `trusted_root` = its resolved directory (parent for a file, taken from the path as typed, not from where a typed symlink points); everything the walker finds must still resolve under it after symlink resolution, so traversal and symlink escape are rejected. A typed file that is a symlink to somewhere outside its own directory is therefore `PATH_NOT_ALLOWED` ("symlink escapes root", one failure in the report, nothing read), the same code the link gets inside a directory; a typed directory link is still followed. `Source`s without `trusted_root` (Python API, HTTP `/ingest`) must resolve under `allowed_roots`; `rag ingest` with no `PATH` and no `--hf` ingests `allowed_roots`. **The overlap rule is symmetric and applies on every route (R3-M4):** a source root that contains `data_dir`, or sits inside it, fails with `PATH_NOT_ALLOWED` (`CONFIG_INVALID` for `allowed_roots`). The defaults cannot overlap (`data_dir: ./.rag_data`, `allowed_roots: ["./data/inbox"]`), so `rag ingest ./data/inbox` and the no-path route behave the same.

**Registry.** Order: explicit `source.loader`; extension; magic-byte sniff (extension and sniff **disagreeing**, such as a PNG named `.pdf`, fails with `UNSUPPORTED_FORMAT`, `reason=extension_content_mismatch`); then `unknown_format_policy: fail` (lists the supported extensions). **Any other format:** `ingest.plugins: ["pkg.mod:Class"]` imports extra `DocumentLoader` classes, and `LangChainLoaderAdapter(name, extensions, factory)` wraps any LangChain `BaseLoader` (M1.6).

| Loader | Ext | Library | Behaviour and typed failures |
|---|---|---|---|
| `text` (also Markdown) | `.txt`, `.md`, `.markdown` | stdlib | `utf-8-sig` then UTF-16 with BOM; Markdown stays raw. `ENCODING_ERROR`, `EMPTY_DOCUMENT`, binary → `UNSUPPORTED_FORMAT` |
| `pdf` | `.pdf` | `pypdf` | One part per page (1-based), empty pages skipped. `PDF_CORRUPT` (empty, bad header, truncated), `PDF_ENCRYPTED` (unless `password_env` is set), **`NO_TEXT_LAYER`** (every page empty: image-only or scanned; **no OCR, D2**; `details.pages`; the message says OCR is out of scope), `TOO_MANY_PAGES` |
| `huggingface` | (kind) | `datasets` | [HF datasets](#hf-datasets) |

[M2.4] adds `docx`, `html`, `csv`/`tsv`, `json`/`jsonl` loaders (A.4). Loaders map pypdf's `EmptyFileError`, `PdfStreamError` and `FileNotDecryptedError` (S5) to the codes above.

#### HF datasets

- **Dataset id is validated:** `^[A-Za-z0-9][\w.-]*/[\w.-]+$`, not an existing local path, and builder names (`json csv text parquet arrow imagefolder audiofolder webdataset sql pandas xml`) are rejected, because `load_dataset` accepts local directories and its `json`/`text` builders read arbitrary local files, bypassing `allowed_roots` (S3). `data_files` and `data_dir` are not exposed; `split` must match `^[A-Za-z0-9_]+$`.
- **No slice syntax:** `split="train[:5]"` raises `ValueError: Bad split` with `streaming=True` (S3). `max_rows` uses `IterableDataset.take()`, `skip_rows` uses `.skip()` (ref 10). CLI: `--hf-limit N`.
- Call: `load_dataset(path, name=config_name, split=split, revision=revision, streaming=True)`. We never pass `trust_remote_code`; the library does **not** reject it (S3), so `hf_never_passes_trust_remote_code` is the guard. `HF_TOKEN` comes from the environment.
- One `RawDocument` per row: `text_fields` joined by blank lines; `metadata_fields` copied as scalars; `doc_key = hf://{dataset}@{revision}/{config}/{split}#id={row[id_field]}` (without `id_field` the row index, stable only with a pinned revision; `hf_revision_unpinned` warns). A repeated key within one run (duplicate `id_field` values) fails every later row as a per-document `DUPLICATE_DOCUMENT_KEY` and keeps the first, because two rows with one `doc_id` would let the second row's stale-chunk cleanup delete the first row's chunks. **Network (D4):** the Hub is contacted to fetch rows, which brings data in and sends no document text out; `streaming: true` reads the Hub on every ingest, `streaming: false` caches a copy so later runs work with `privacy.offline: true` ([Telemetry and offline](#telemetry-and-offline)).

### Chunking

M1 has one strategy, `recursive` (`RecursiveCharacterTextSplitter`, sizes in characters). [M2.5] adds `token`, `markdown` and per-extension overrides (A.4). **Validation** (`CONFIG_INVALID` with `details.field`). The library accepts `chunk_overlap == chunk_size` (S4), so our rules are stricter: `chunk_size` 64..8000 characters; `0 <= chunk_overlap < chunk_size` and `chunk_overlap <= chunk_size // 2`. **Precedence:** per-run value (`--chunk-size`, `--chunk-overlap`) > base config ([M2.5] per-run > per-extension override > base; an override that changes the unit, characters to tokens, must set both size and overlap). Everything is re-validated after merging by `effective_chunking(cfg, run)`; the per-run type is `ChunkingOverrides(strategy, chunk_size, chunk_overlap)`, all optional.

Each `RawPart` is split on its own and its locator copied to its chunks, so chunks never span pages (clean citations; sentences are cut at page breaks, RK8). More than `max_chunks_per_document` fails the document with `TOO_MANY_CHUNKS`. `add_start_index=True` adds `start_index` and keeps caller metadata (S4).

### Stable IDs

`doc_id = sha256(doc_key)[:16]`; `chunk_id = f"{doc_id}-{index:05d}-{sha256(text)[:12]}"`. Same content and chunking give the same IDs, so re-ingest is a no-op; any chunk setting change changes text or index, so the old IDs are deleted as stale. Chunk metadata (scalars only): `doc_id, chunk_id, chunk_index, source_uri, source_kind, title, page, row, start_index, loader, ingested_at`; `source_uri` is the resolved file URI (or `hf://...`), never the caller's raw string.

### Idempotency

**M1 (no database).** After splitting, `store.existing_ids(chunk_ids)` tells which chunks are stored. All present → the document is skipped (zero embedding calls, zero writes, G6). Otherwise only the missing chunks are embedded and upserted, then `store.ids_for_doc(doc_id) - new_ids` is deleted; this handles edits and chunk-size changes because both change the IDs.
- **Embedding guard:** collection metadata records `embedding_model` and dimension; opening it with another model fails with `EMBEDDING_MISMATCH` unless `rag ingest --reset` (drop and recreate, after the run's paths, roots, limits and HF id have been validated, so a typo never wipes the index). The real distance space is read back and compared, because Chroma silently ignores a different space on reopen (S2).
- **Accepted limits (RK11):** a change that does not alter chunk text (loader options) is not detected until the text changes or `--reset`; no listing, prune or gc; one writer at a time. **[M2.3]** adds a manifest, fingerprints and a write lock (A.2).

### Pipeline

`IngestionPipeline(cfg, registry, store, embeddings, usage).ingest(sources, *, run_chunking=None, reset=False, on_progress=None) -> IngestReport`; the report counts documents seen, ingested and skipped-unchanged, chunks upserted and deleted, and per-document failures. Run-level input errors (a bad path, root, HF id or options, run limits) abort before any write, including before `--reset`, while loader and content problems stay per-document failures inside the report. Embedding batches are small (`embed_batch_size` 32, one in flight) because the model server or GPU is the bottleneck.
With `continue_on_error`, failures are collected per document (`source_uri`, `doc_key`, `error`). `max_files_per_run`, `max_total_bytes_per_run` and `max_embedding_chars_per_run` abort before embedding spend. Embedding runs in batches of `embed_batch_size`, `embed_concurrency` in flight, each through `guarded_call` inside `run_with_policy`; sync store calls run in `asyncio.to_thread`. **Batches span documents:** chunks from successive documents are pooled until a batch is full (100k single-row HF documents cost about `chunks / embed_batch_size` calls, not 100k); a document is upserted only after all its chunks are embedded.

### Store

**Default:** Chroma persistent client in `data_dir/chroma`, cosine, one collection.

```python
class ChunkStore(Protocol):       # stores and searches PRECOMPUTED vectors; never calls an embedding model
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None   # idempotent by chunk_id
    def delete(self, chunk_ids: Sequence[str]) -> None;   def existing_ids(self, chunk_ids) -> set[str];   def ids_for_doc(self, doc_id: str) -> set[str]
    async def search(self, vector: Sequence[float], *, k: int, filter: Mapping[str, Scalar] | None = None) -> list[ScoredChunk]
    def count(self) -> int;  def space(self) -> str;  def reset(self) -> None                # reset: drop and recreate the collection
```

The adapter uses the `chromadb` client directly (`get_or_create_collection(name, configuration={"hnsw": {"space": "cosine"}}, metadata={"embedding_model": ...})`). Observed with chromadb 1.5.9 (S2, S2b, S2c):
- `upsert` on an existing id **overwrites document and metadata without error**; `query` returns cosine `distances`, converted with `score = clamp(1 - distance, 0, 1)`; an empty collection returns `[[]]`; `space()` reads `collection.configuration["hnsw"]["space"]`.
- **Filters (R3-M1):** `where={}` and a two-key `where` both raise `ValueError`. The adapter translates: `{}` or `None` → no `where`; one key → `{k: v}`; several → `{"$and": [...]}`. The default `retrieval.filter: {}` depends on this.
- **Batch limit (R3-M2):** `client.get_max_batch_size()` is 5461 and a 5462-id upsert raises `InternalError`, so `upsert` and `delete` slice by it; a crash between slices leaves orphans that the next run of that document removes.
- **Collection name:** 3-512 characters from `[a-zA-Z0-9._-]`, starting and ending alphanumeric ([Startup validation](#startup-validation)). Vectors are always passed, so Chroma's default embedding function never runs (it would download a model). Telemetry is switched off (Telemetry and offline).

No LangChain `VectorStore` or retriever is used ([AD3](#decisions)); LangChain still supplies models, embeddings, splitters, `Document` and loaders. **Qdrant** (general knowledge, not re-checked) is the deferred alternative for multi-writer, a shared service or hybrid search, at the cost of a server to run; Chroma wins now for zero ops on one machine.

**Embeddings** come from `llm.build_embeddings` ([Configuration](#configuration), [Privacy guard](#privacy-guard)): Ollama, a local OpenAI-compatible server, or in-process sentence-transformers; the vector dimension is recorded in collection metadata ([Idempotency](#idempotency)). **Operations (M1):** one writer at a time; **querying while another process ingests is unsupported** (embedded Chroma is not multi-process safe; the HTTP wrapper answers `BUSY`). Backup: stop writers, copy `data_dir`.

## Configuration

### Config mechanics

- Pydantic models in `config/schema.py`, root `AppConfig(BaseSettings)`, `extra="forbid"` everywhere. Precedence, low to high: defaults, YAML (`--config` or `RAG_CONFIG`, default `./config/config.yaml` if present), environment, CLI flags (S6: YAML 3 with env `RAG_AGENTS__N=8` gave 8; `env_prefix="RAG_"`, `env_nested_delimiter="__"`). Examples: `RAG_AGENTS__MAX_CONCURRENT_AGENTS=8`, `RAG_MODELS__CHAT__PROVIDER=ollama`; lists and maps are JSON strings. Every override route is merged **before** validation, so the privacy guard sees the final value.
- **No default provider.** `models.chat.provider`, `models.chat.model`, `models.embeddings.provider` and `models.embeddings.model` have no default. If one is missing, startup fails (exit 2) with `CONFIG_PROVIDER_NOT_SET`, `details = {field, supported}`, and a message that lists the supported local options, for example: *"models.chat.provider is not set; there is no default provider. Supported local options: ollama, openai_compatible (a server on this machine)."* The shipped example config contains only commented placeholders and fails validation as shipped (`example_config_has_no_working_default`).
- **Secrets are env-only** and held as `SecretStr`: `HF_TOKEN` (only for private datasets or gated models), the API bearer token named by `api.token_env`, and the optional placeholder key a local server may demand (`models.<x>.api_key_env` names the variable). A YAML key is rejected when its lower-cased whole name matches `^(.+_)?(api_?key|secret|password|passwd|token|access_key|private_key)$` and does not end in `_env`; a string value is rejected when it matches `^(sk-|hf_|ghp_|xox[bp]-)[A-Za-z0-9_-]{16,}$`. Errors name the key path, never the value (R1-B2). <!-- pragma: allowlist secret -->
- `rag config show` prints the effective config without secrets; `rag config validate` loads, applies the privacy guard and runs the [Deadlines](AGENT.md#deadlines) checks (exit 0 or 2).

### Example config

```yaml
version: 1
app: {data_dir: ./.rag_data, log_level: INFO, log_format: json, log_document_text: false}   # data_dir must not overlap allowed_roots or a named ingest path
privacy:
  allow_remote_providers: false    # default. false: only loopback endpoints and in-process models are accepted, and tracing is rejected (Privacy guard (TECH_STACK.md))
  allowed_hosts: []                # exact private-network IP literals of a model box you own, e.g. ["192.168.1.20"]; empty = loopback only
  offline: false                   # true: sets HF_HUB_OFFLINE=1 and HF_DATASETS_OFFLINE=1 (models and datasets must already be cached)
models:                            # NO default provider or model: startup fails with CONFIG_PROVIDER_NOT_SET until the next lines are filled in
  chat:
    # provider: ollama             # REQUIRED: ollama | openai_compatible (a server on this machine, base_url required)
    # model: "<chat-model-tag>"    # REQUIRED: a model already pulled or loaded on the local server
    # base_url: "http://127.0.0.1:11434"   # ollama: this loopback URL if omitted; never read from the environment
    # api_key_env: null            # NAME of an env var holding a placeholder key some local servers demand (openai_compatible)
    temperature: 0.0
    timeout_s: 120
    max_retries: 0                 # pinned to 0 (also per role): retries are ours (run_with_policy), not the client's
  embeddings:
    # provider: ollama             # REQUIRED: ollama | openai_compatible | huggingface_local (in-process sentence-transformers)
    # model: "<embedding-model>"   # REQUIRED; huggingface_local also accepts a local directory path
    # base_url: ...                # as above; unused by huggingface_local
    # api_key_env: null            # as above
    timeout_s: 30                  # must be <= agents.agent_timeout_s
    max_retries: 0
  roles:                           # optional per-role overrides of any chat field, including provider and base_url (guarded the same way)
    dispatcher:  {max_tokens: 300, timeout_s: 60}
    synthesizer: {max_tokens: 800, temperature: 0.1, timeout_s: 120}
    # [M2.2] agent_grader (timeout_s <= agent_timeout_s), sufficiency_grader, rewriter
dispatcher: {strategy: llm, max_subquestions: 4}       # llm | passthrough (one task, no LLM call; the safest setting for weak models); 1..16
agents:
  max_concurrent_agents: 4         # N PER QUERY, 1..16 (LangGraph max_concurrency); a local server may serialise requests, so N above its parallelism only queues
  agent_timeout_s: 30              # per STEP (embed call, search; [M2.2] grade call); local-latency default, see A9
  agent_max_attempts: 2            # including the first
  retry_initial_backoff_s: 0.5
  retry_max_backoff_s: 8.0
  retry_jitter: true
  local_grading: false             # [M2.2]
  provider_max_concurrent_calls: 8 # [M2.1] cap P on in-flight model-server calls
  expected_concurrent_queries: 1   # [M2.1] Q in the gate-aware bound
retrieval: {top_k: 5, filter: {}, filterable_keys: ["source_kind", "loader", "doc_id"], max_context_chunks: 12, max_context_tokens: 6000}   # tokens approximate (chars/4)
loop: {max_rewrite_rounds: 2, min_relevant_chunks: 2, grader_snippet_chars: 600}   # M1 accepts only max_rewrite_rounds: 0; the rest is [M2.2]
synthesizer:
  require_citations: true
  on_insufficient: hedge           # hedge | abstain. M1 has no grader: both return the fixed abstain_message and no citations; [M2.2] hedge will run the hedging prompt (LLM, partial answer)
  abstain_message: "I could not find enough information in the indexed documents to answer this."
vector_store: {provider: chroma, collection: default}     # chroma only; cosine fixed; Chroma telemetry is always off (Telemetry and offline (TECH_STACK.md))
chunking:
  strategy: recursive              # recursive (M1) | token | markdown [M2.5]
  chunk_size: 1000                 # characters (recursive), tokens (token)
  chunk_overlap: 200
  separators: null
  add_start_index: true
  min_chunk_chars: 50
  # [M2.5] tiktoken_encoding, markdown_headers, markdown_second_stage, overrides: {".md": {...}} (a unit change must restate size and overlap)
ingest:
  allowed_roots: ["./data/inbox"]  # for path sources NOT named on the command line, for `rag ingest` with no PATH, and for every HTTP /ingest path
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
  embed_batch_size: 32
  embed_concurrency: 1             # one batch in flight: a local model server or GPU is the bottleneck
  loaders:
    text: {encodings: ["utf-8-sig", "utf-16"]}
    pdf: {max_pages: 2000, password_env: null}          # NAME of an env var holding the password; no OCR (D2)
    huggingface: {split: train, config_name: null, revision: null, text_fields: ["text"], id_field: null, metadata_fields: [], max_rows: 100000, skip_rows: 0, streaming: true}   # split is a NAME; streaming: false caches a copy for offline re-ingest (Telemetry and offline (TECH_STACK.md))
    # [M2.4] docx, html, csv, json blocks
limits:
  max_question_chars: 2000
  request_timeout_s: 420           # HARD deadline: extractive fallback if any evidence was collected, else REQUEST_TIMEOUT
  soft_deadline_s: 240             # SOFT deadline: stop starting work, synthesize from what is collected (degraded)
  extractive_fallback: true        # false: raise the original error instead of returning excerpts
  extractive_max_chunks: 5
  max_tokens_per_request: 60000    # estimated tokens (chars/4) when the server reports no usage; checked before every call (a spent budget, used >= max, stops it) and again after the synthesizer's call (the maximum is inclusive: only used > max discards the answer)
api: {host: 127.0.0.1, port: 8080, token_env: null, max_concurrent_queries: 1}   # `rag serve`; token_env = NAME of an env var holding one static bearer token; null = no auth (loopback bind only; Host and Origin are still checked); max_concurrent_queries is 1 in M1: a second concurrent request gets BUSY
observability:                     # optional, off by default (AD6, README: Observability)
  langfuse:
    enabled: false                 # needs the extra: uv sync --inexact --extra observability
    host: null                     # http://127.0.0.1:3000 style; the privacy guard applies the model-endpoint rule (kind: observability)
    public_key_env: LANGFUSE_PUBLIC_KEY   # NAMES of environment variables; the keys never go in a file
    secret_key_env: LANGFUSE_SECRET_KEY
    sample_rate: 1.0               # share of traces sent, decided per trace
    capture_content: false         # false: metadata only; true: prompts, answers, questions, document text too;
                                   # LOOPBACK host only (a listed LAN IP or allow_remote_providers does not change that)
    max_content_chars: 2000        # per captured field
    queue_size: 1000               # spans admitted but not yet exported (10..2048); more are dropped and counted
    export_timeout_s: 3            # one export request
    flush_timeout_s: 2             # bound on the flush at shutdown
evaluation: {dataset: eval/datasets/fixture.jsonl, ks: [1, 3, 5], thresholds: {hit_rate_at_5: 0.80, citation_validity: 1.00}}   # [M2.7]
```

### Startup validation

Errors are `CONFIG_INVALID` unless another code is named; `details.field` is the dotted path.

Order: parse and merge → **required providers** (`CONFIG_PROVIDER_NOT_SET`) → **privacy guard** (`PRIVACY_VIOLATION`, Privacy guard) → telemetry environment (Telemetry and offline) → the rules below → the Deadlines (AGENT.md) runtime checks.

`1 <= max_concurrent_agents <= 16`; `1 <= max_subquestions <= 16`; `max_rewrite_rounds == 0` in M1 (`0..5` with [M2.2]); `agent_max_attempts >= 1`; `retry_initial_backoff_s <= retry_max_backoff_s`; `request_timeout_s >= agent_timeout_s`; `soft_deadline_s + agent_timeout_s + roles.synthesizer.timeout_s <= request_timeout_s`; `extractive_max_chunks >= 1`; `models.embeddings.timeout_s <= agent_timeout_s` and `max_retries == 0` (also [M2.2] `agent_grader`); `openai_compatible` requires `base_url`; `huggingface_local` is accepted for embeddings only; `data_dir` and every `allowed_roots` entry must not overlap in either direction; `vector_store.collection` matches `^[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]$`; chunking rules of [Splitting](#chunking); `retrieval.filter` keys within `filterable_keys`; each `ingest.plugins` path implements `DocumentLoader`; `api.host` that is not loopback requires `api.token_env` to name a non-empty variable and logs a cleartext-HTTP warning at start; `api.max_concurrent_queries == 1` in M1; no model name (any role) ends in `-cloud` or `:cloud` (`PRIVACY_VIOLATION`, `kind=model`); no secret-looking keys or values. The M1 schema contains exactly the keys not tagged `[M2*]`; a tagged key in an M1 config fails as an unknown key. **Meta-test (G7):** `every_config_field_is_referenced` fails if a config leaf name appears nowhere in `src/` outside `config/`.

## CLI and HTTP contract

Command `rag` (`agentic_rag.cli:app`, typer). Global: `--config PATH`, `--json`. Exit codes: `0` ok, `1` eval gate failed, `2` usage, config or privacy error, `3` ingest finished with failures, `4` runtime error (model server, storage, budget, timeout). With `--json`, errors go to stderr as the single error shape.

| Command | Purpose |
|---|---|
| `rag ingest PATH... [--hf ORG/NAME --hf-split S --hf-config C --hf-revision R --hf-text-field F... --hf-limit N] [--loader NAME] [--chunk-size N --chunk-overlap N] [--reset]` | Ingest; chunk flags are per-run values (Splitting); `--reset` drops and recreates the collection, but only after the run's input has been validated (paths, roots, run limits, `--loader` name, HF id and options); Hub-side failures cannot be validated up front, so `--reset` with `--hf` can leave an empty index if the dataset then fails to load |
| `rag query QUESTION [--max-agents N] [--top-k K] [--filter KEY=VALUE]... [--trace]` | Run the graph once; answer then numbered sources; filter keys are whitelisted |
| `rag serve [--host H --port P]` | Start the HTTP wrapper (below) |
| `rag config show` / `validate` | Configuration |
| [M2] `rag ingest --strategy/--dry-run/--reindex`, `rag docs ...`, `rag eval run` | [Appendix A](PLAN.md#appendix-a-milestone-2-and-3) |

Examples: `rag ingest ./data/inbox --chunk-size 500 --chunk-overlap 50`; `rag ingest --hf rajpurkar/squad --hf-split train --hf-text-field context --hf-limit 200 --hf-revision <sha>`.

**Python facade** (`app.py`, the single layer the CLI and API wrap): `RagApp.build(cfg, *, embeddings=None, chat_models=None, store=None, telemetry=None)` (the injection point for tests; the config, including providers, is still validated, but injected objects are **trusted** and bypass `check_endpoint`; the CLI and API never inject; `telemetry=None` builds the monitoring from `observability.langfuse`: the shared no-op unless enabled), `app.close()` (flushes and stops monitoring, bounded, never raises; the CLI calls it after `query` and `ingest`, the HTTP lifespan at shutdown), `await app.ingest(sources, **kw) -> IngestReport`, `await app.query(question, *, max_agents=None, top_k=None, filters=None, model_overrides=None) -> QueryResult`. `query` validates question length, `top_k` and `filters` (keys within `retrieval.filterable_keys`, else `INVALID_REQUEST`); `model_overrides` (Python only, same fields as `models.roles.<role>`) goes through the privacy guard before any client is built.

**Shared types** (`types.py`, imports only `errors`): `Scalar`, `ErrorInfo`, `Citation(n, chunk_id, doc_id, source, page, snippet)`, `AgentStatus`, `AnswerStatus`, `RetrievedChunk`, `AgentResult`, `Chunk`, `ScoredChunk`, `ChunkingOverrides`, `Usage(input_tokens, output_tokens, llm_calls)` (`llm_calls` counts chat and embedding calls; tokens are estimated when the server reports none), `QueryRequest`, and `QueryResult(request_id, status, answer, evidence_sufficient, rounds, degraded, citations, usage, trace, answer_mode: llm|extractive, deadline_hit: none|soft|hard)`.

`status` is `answered`, `insufficient_evidence` or `extractive_fallback` (CLI exit 0 for all three; `degraded` and `deadline_hit` say why); `--trace` fills `trace` per agent.

**HTTP wrapper (M1, plain).** `rag serve` runs a small ASGI app (FastAPI plus uvicorn in an optional `api` extra; verify at implementation) that calls the same `RagApp` functions. Nothing else: no pagination, CRUD, streaming, upload, jobs, multi-user auth or rate limiting.

| Endpoint | Request | Response |
|---|---|---|
| `GET /health` | none (never needs the token) | `{"status": "ok"}` after startup checks passed; with `observability.langfuse.enabled` also `"observability": {...}`, the telemetry counters (numbers and flags only: `spans_started`, `spans_exported`, `export_failures`, `spans_dropped`, `traces_sampled_out`, `redacted_fields`, `errors`, `flush_timeouts`, `pending`) |
| `POST /query` | `QueryRequest` JSON (`question`, optional `max_agents`, `top_k`, `filters`, `include_trace`) | `QueryResult` JSON |
| `POST /ingest` | `{"paths": ["data/inbox/a.pdf"], "chunk_size": 500, "chunk_overlap": 50}` (`paths` optional: default is `allowed_roots`; `reset` is CLI-only) | `IngestReport` JSON; per-document failures are inside it with status 200, like CLI exit 3 |

Rules: binds `127.0.0.1` by default (a non-loopback host needs a token and logs a cleartext-HTTP warning at start: answers, i.e. document content, are then served unencrypted to whoever holds the token; [Startup validation](#startup-validation)); one optional static bearer token from `api.token_env`, compared as bytes (`hmac.compare_digest(received.encode(), expected.encode())`, so a non-ASCII header gives 401, not 500), applied to `/query` and `/ingest`; request bodies reject unknown fields (so a client cannot choose models, URLs or providers); `/ingest` takes **server-side paths only**, each resolved like any non-CLI source, i.e. under `ingest.allowed_roots` ([Loaders](#loaders)); **no file upload and no HF dataset ingest over HTTP** (use the CLI); `/ingest` is synchronous, and `/query` and `/ingest` are rejected with `BUSY` (409) while an ingest runs, because querying during an ingest is unsupported ([Store](#store)). **Host and Origin (DNS rebinding):** a middleware accepts only `Host` values `localhost`, `127.0.0.1`, `[::1]` (with or without the port) and the configured `api.host`, and rejects a present `Origin` whose host is not one of them; both fail with `HOST_NOT_ALLOWED` (403) before any handler runs. **No reset over HTTP:** `reset` is rejected as an unknown field; `--reset` is CLI-only. `paths` entries containing a URL scheme (`hf://`, `file://`) are rejected with `INVALID_REQUEST`. **Docs off:** the app is created with `docs_url=None, redoc_url=None, openapi_url=None`, so `/docs`, `/redoc` and `/openapi.json` return 404. **One query at a time:** `api.max_concurrent_queries` is 1 in M1; a second concurrent `/query` or `/ingest` gets `BUSY` (409) at once and is not queued, so waiting never counts against a request's deadlines. `rag serve` runs a single worker process (embedded Chroma is not multi-process safe) and holds the advisory `data_dir/.serve.lock` for its lifetime; CLI `ingest` holds the same exclusive lock for its whole run (released on every exit path), so `rag serve` and a second `ingest` get `DATA_DIR_LOCKED`; CLI `query` refuses with `DATA_DIR_LOCKED` while a live process holds it (a stale lock from a dead pid is ignored). Errors use the single shape with the status mapping below. A request body over 1,000,000 bytes (declared by `Content-Length`, or counted while streaming), or a malformed `Content-Length`, is `INVALID_REQUEST` (400) with `details.max_bytes`.

**HTTP status mapping:** `INVALID_REQUEST`, `CONFIG_INVALID`, `CONFIG_PROVIDER_NOT_SET` and `PRIVACY_VIOLATION` map to 400 (the last three can surface at the first query when a model is built lazily); `UNAUTHORIZED` 401; `HOST_NOT_ALLOWED` and `PATH_NOT_ALLOWED` 403; `NOT_FOUND` 404; `BUSY`, `DATA_DIR_LOCKED` and `EMBEDDING_MISMATCH` 409; `BUDGET_EXCEEDED`, `RUN_LIMIT_EXCEEDED` and the per-document ingest codes that escape only with `continue_on_error: false` (`UNSUPPORTED_FORMAT`, `FILE_TOO_LARGE`, `EMPTY_DOCUMENT`, `ENCODING_ERROR`, `PDF_*`, `NO_TEXT_LAYER`, `TOO_MANY_*`, `DUPLICATE_DOCUMENT_KEY`) 422; `UPSTREAM_MODEL_ERROR` and `ALL_AGENTS_FAILED` 502; `REQUEST_TIMEOUT` and `LOADER_TIMEOUT` 504; `LOOP_LIMIT_EXCEEDED` and `INTERNAL` 500. Any code not in this list (including the CLI-only `HF_*` codes) is answered as 500 `INTERNAL` with a generic message and logged as `api_unmapped_error_code`; a test checks that every documented M1 code is mapped.

**Error shape (the only one):** `{"error": {"code": "CONFIG_PROVIDER_NOT_SET", "message": "...", "details": {"field": "models.chat.provider", "supported": ["ollama", "openai_compatible"]}}}`. `message` is safe to show; `details` is an object and never holds secrets, stack traces or document text. `IngestReport` failures use the same `error` object.

| Group | Codes |
|---|---|
| Request, config, privacy | `INVALID_REQUEST`, `CONFIG_INVALID`, `CONFIG_PROVIDER_NOT_SET`, `PRIVACY_VIOLATION` (`details.kind`: `provider`, `endpoint`, `model`, `tracing`, `observability`), `HOST_NOT_ALLOWED`, `UNAUTHORIZED`, `NOT_FOUND`, `BUSY` |
| Ingest, per document | `UNSUPPORTED_FORMAT`, `FILE_TOO_LARGE`, `PATH_NOT_ALLOWED`, `DUPLICATE_DOCUMENT_KEY`, `EMPTY_DOCUMENT`, `ENCODING_ERROR`, `PDF_CORRUPT`, `PDF_ENCRYPTED`, `NO_TEXT_LAYER`, `TOO_MANY_PAGES`, `TOO_MANY_CHUNKS`, `LOADER_TIMEOUT`, `HF_*` (`DATASET_INVALID`, `DATASET_NOT_FOUND`, `AUTH_REQUIRED`, `FIELD_MISSING`, `NETWORK_ERROR`); [M2.4] `DOCX_CORRUPT`, `ARCHIVE_TOO_LARGE`, `CSV_MALFORMED`, `FIELD_TOO_LARGE`, `JSON_MALFORMED`, `JSON_UNSUPPORTED_SHAPE` |
| Ingest, run level | `EMBEDDING_MISMATCH`, `RUN_LIMIT_EXCEEDED`, `DATA_DIR_LOCKED` (M1: advisory serve lock; M2.3: full write lock) |
| Query | `ALL_AGENTS_FAILED`, `UPSTREAM_MODEL_ERROR`, `BUDGET_EXCEEDED`, `REQUEST_TIMEOUT`, `INTERNAL`; [M2.2] `LOOP_LIMIT_EXCEEDED` |

## Privacy guard

Egress control for decisions D1 and D4. Test rules and pass criteria: [PROCESS](PROCESS.md#privacy-guard-testing-rules).

**What it guarantees, and what it does not (R4-M2).** The guard guarantees that *this application* connects only to loopback model endpoints (or exact private IPs the owner listed), uses only local or in-process providers, builds its clients so that proxies, environment base URLs and redirects cannot move the traffic, and rejects remote tracing. It does **not** control what a local model server does with the text: Ollama can serve cloud models through the same local API, and an `openai_compatible` gateway on loopback can forward upstream. These are **deployment requirements**, stated in the README (M1.11): run Ollama with `OLLAMA_NO_CLOUD=1` (the Ollama docs also name a `disable_ollama_cloud` setting in `server.json`; verify at implementation), and apply a default-deny outbound OS rule for the user that runs the model server and this application, with a temporary exception for the one-time downloads. A non-loopback `api.host` serves answers over cleartext HTTP to whoever holds the token.

`config/privacy.py: check_endpoint(spec, privacy_cfg)` is the only gate. `llm.py` calls it before constructing any client; config loading calls it for every role.
1. **Scope:** `models.chat`, `models.embeddings`, every `models.roles.<role>`, environment overrides (merged first) and `RagApp.query(model_overrides=...)`. HTTP and CLI inputs cannot set providers or URLs.
2. **Providers:** `ollama`, `openai_compatible`, `huggingface_local` (embeddings only). Any other name (`openai`, `anthropic`, ...) fails with `PRIVACY_VIOLATION` (`kind=provider`) unless `allow_remote_providers: true`, which is unsupported: the guard then only logs `remote_egress_enabled` at every start, and the remote path is untested.
3. **Endpoints:** scheme `http`/`https`, no credentials in the URL, port 1-65535, host `localhost` or a loopback IP literal (`127.0.0.0/8`, `::1`; an IPv4-mapped `::ffff:` literal is judged by its embedded IPv4 address in our own code, because `ipaddress` answers differently across Python versions). **No DNS lookups**: every other hostname (`localhost.evil.com`, `127.0.0.1.evil.com`) is rejected, which also removes DNS rebinding. **LAN hosts** (RFC 1918, link-local, ULA) are rejected by default because the text would leave the machine; the owner may allow a box by listing its exact private IP literal in `privacy.allowed_hosts`; public IPs are never accepted. Failure: `PRIVACY_VIOLATION` (`kind=endpoint`).
4. **Hermetic clients (R4-M1).** Every model client is built with an explicit `base_url` (the validated host; `localhost` is replaced by the `127.0.0.1` literal), `trust_env=False` and `follow_redirects=False` (kwargs of `ollama.Client`; `http_client` and `http_async_client` for `ChatOpenAI`; exact arguments: verify at implementation). So `OLLAMA_HOST`, `OPENAI_BASE_URL`, `OPENAI_API_BASE`, `OPENAI_PROXY`, `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` and `NO_PROXY` have no effect on model traffic, and a 307/308 from the local server is not followed. There is no `NO_PROXY` mutation (it did not exempt `[::1]` or `localhost`). Proxy variables in the environment only log a warning; Hub downloads still honour them, which is allowed because they bring data in. Optionally an httpx event hook refuses any request whose host is not the validated one.
5. **Model tags (R4-M2):** a model name ending `-cloud` or `:cloud` (case-insensitive) in any role fails with `PRIVACY_VIOLATION` (`kind=model`); the naming rule is from the Ollama docs (verify at implementation).
6. **Tracing (R4-M5):** LangChain/LangSmith tracing is not built. While `allow_remote_providers` is false, startup fails with `PRIVACY_VIOLATION` (`kind=tracing`) if any of `LANGCHAIN_TRACING_V2`, `LANGSMITH_TRACING`, `LANGCHAIN_TRACING` or `LANGSMITH_TRACING_V2` has a value other than empty, `false` or `0`; `set_telemetry_env` then writes `false` into all four so a later import cannot enable tracing. `langsmith` 0.18.3 enables tracing only for the exact string `true` (round-4 check), but other values are rejected anyway because other versions may differ. These four variables are checked **independently of the Langfuse section** (item 7): enabling Langfuse does not relax them.
7. **Monitoring host (AD6):** `observability.langfuse` is off by default. When enabled, `config/privacy.py: check_observability(cfg)` (called by `enforce_privacy`) applies the item 3 endpoint rule to `observability.langfuse.host` (same URL shape checks, `localhost` rewritten to `127.0.0.1`, no DNS lookups, private IPs only when listed in `privacy.allowed_hosts`). A rejected host is `PRIVACY_VIOLATION` with `kind=observability`; `allow_remote_providers: true` accepts any well-formed http(s) URL without credentials or a query and logs `remote_observability_enabled` (unsupported, as for models). A missing host, an unset or malformed key variable (8-200 characters of `A-Za-z0-9_-`; the value is never echoed or logged), or a key value written into the YAML (the field takes a variable **name**, validated as one) is `CONFIG_INVALID` with `details.field`. The guard never contacts the server. `set_telemetry_env` leaves the Langfuse switch alone and, when enabled, writes `LANGFUSE_MEDIA_UPLOAD_ENABLED=false`. The adapter ignores `LANGFUSE_HOST`, `LANGFUSE_BASE_URL`, the proxy variables and every `OTEL_EXPORTER_OTLP_*` / `OTEL_EXPORTER_OTLP_TRACES_*` variable and every `OTEL_BSP_*` batch-processor variable (the guard warns when the first two are set); see the verified behaviours L1-L15.

## Telemetry and offline

| Library | May contact | Control |
|---|---|---|
| `chromadb` | anonymised product telemetry | `Settings(anonymized_telemetry=False)` on every client plus env `ANONYMIZED_TELEMETRY=False`; a bug report shows settings were once ignored (ref 13), so a test asserts the effective value; the flag is belt and braces (a 4 s probe by the round-4 reviewer saw no default traffic), so the network-less run (M1.13) is the real evidence |
| `huggingface_hub`, `datasets`, `sentence-transformers` | Hub metadata and downloads; usage telemetry | `HF_HUB_DISABLE_TELEMETRY=1` and `DO_NOT_TRACK=1` always; `privacy.offline: true` adds `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` (ref 12; the `datasets` variable: verify at implementation) |
| `tiktoken` (M2.5 only) | downloads an encoding on first use (general knowledge, not checked) | unused in M1 (budgets use chars/4); M2.5 needs a pre-populated `TIKTOKEN_CACHE_DIR` (verify at implementation) |
| LangSmith / LangChain tracing | prompts | not wired; the four tracing variables are rejected and force-disabled ([Privacy guard](#privacy-guard)) |
| Langfuse SDK (optional extra `observability`; AD6) | span metadata to the configured host only; with `capture_content: true` also prompts, answers, questions and document text | off by default and not imported then; host through the guard (item 7); explicit host, own exporter session and `httpx` client (`trust_env=False`, no redirects), own tracer provider, media upload off, so `LANGFUSE_HOST`, `LANGFUSE_BASE_URL`, the `OTEL_EXPORTER_OTLP_*` and `OTEL_EXPORTER_OTLP_TRACES_*` families (removed from the environment while the exporter is built) and proxy variables are not read; metadata allow-list in `observability/telemetry.py` plus an export-stage filter in `observability/langfuse_backend.py`; verified behaviours L1-L10 |
| model clients | only the guarded `base_url` | `trust_env=False`, `follow_redirects=False`, validated host literal; no proxy, no redirect |

`set_telemetry_env(cfg)` runs at startup before these libraries are imported (the HF variables are read at import time, ref 12). **Network is needed once** for installing packages, `ollama pull <model>`, the first use of a sentence-transformers model, and public Hugging Face datasets. This brings data **in**; the Hub learns the dataset or model name, your IP address and, if set, `HF_TOKEN`, but **receives no document text**. With `streaming: true` every ingest reads the Hub; with `streaming: false` the first ingest caches a copy and later runs work offline. **After that everything is offline:** queries, the vector store, local models, the API. Tests: `offline_flag_sets_hf_offline_env`, `hf_non_streaming_uses_select_and_cache`, `telemetry_flags_set_at_startup`, and the autouse `block_non_loopback_sockets` fixture (`full_pipeline_opens_no_non_loopback_socket`: real Chroma, fake models, ingest plus query; Python-level only, since Chroma 1.5.9 and `hf_xet` are Rust, so the network-less run in M1.13 covers them).

## Decisions

Six architecture decisions, each with the decision, why and the consequence. Short IDs AD1 to AD6 (the owner decisions D1 to D4 are in [STATUS](STATUS.md#decisions); do not confuse the two).

**AD1: `StateGraph` with `Send` fan-out, bounded agents, `max_concurrency` as the per-query cap.** Workers append to a reduced `agent_results`; agents have no tools; per-step `asyncio.timeout`, in-node retries, no node-level timeout, no checkpointer. *Alternatives:* one node with `asyncio.gather` (hides agents from traces); a tool-calling supervisor (LLM-controlled flow, larger injection surface). *Consequences:* a raising branch discards its super-step, so workers return failure results; `max_concurrency` throttling is observed (S1a), not documented, so a test guards it (`peak_concurrency_never_exceeds_n`; a per-query semaphore is the fallback). **Node-timeout rationale (S1b, S1c):** the graph sets no node `timeout=` because a raising `Send` branch fails the whole `ainvoke` (S1c, reproduced on langgraph 1.3.6). The S1b spike result (a node timeout counts queue wait) did **not** reproduce on that version (the same graph finished in 1.21 s with no error, while a task that really ran longer than the policy still raised); the design depends on neither behaviour, so `tests/contract/test_library_recheck.py` asserts only that a running node is bounded and must be re-run on every langgraph upgrade. Cancelling queued branches at the hard deadline emits a harmless `arun_with_retry` RuntimeWarning, filtered in `pyproject.toml`; `recursion_limit` is 10.

**AD2: Own loader interface and deterministic IDs; SQLite manifest in M2.** The LangChain docs flag the classic community PDF, text and JSON loaders as unmaintained (ref 7); we need uniform limits, typed errors and idempotent re-ingest. Built-ins use `pypdf`, stdlib and `datasets`; the adapter and plugins cover the rest; content-derived chunk IDs give skip, replace and stale removal without a database. *Alternatives:* `UnstructuredLoader` or Docling (heavy system dependencies); LangChain `index()` with `RecordManager` (not checked). *Consequences:* a document is skipped only when every new chunk id is stored **and** it has no stale chunk, otherwise the missing chunks are embedded and upserted and the stale ones deleted, so a crashed run converges; changes that do not alter chunk text (loader options) are not detected until the text changes or `--reset` (RK11); no listing, prune or gc in M1, one writer at a time. The SQLite manifest is deferred until a second writer, a need to list or erase documents, or about 50k chunks.

**AD3: Chroma behind our own `ChunkStore`, used through `chromadb` with precomputed vectors; no LangChain `VectorStore`.** `langchain-chroma` embeds documents and queries itself, which puts a model call inside the store, outside `guarded_call` (no budget, timeout or usage accounting) and outside the privacy guard's single construction point. *Alternatives:* `langchain-chroma` with an `Embeddings` wrapper routed through `guarded_call`; Qdrant (deferred). *Consequences:* the adapter owns filter translation, upsert slicing, the collection-name rule, the space check and Chroma's telemetry flag, each with a contract test (M1.7). Embedded Chroma is not multi-process safe, so one writer at a time and one `rag serve` per `data_dir`; `embedding_function=None` means Chroma's default model download can never happen.

**AD4: Thin vertical slice first; degrade gracefully instead of discarding work (PR-3, PR-4).** M1 ships ingest, dispatcher, one agent type and synthesizer; each heavy feature has a build trigger ([Milestones](PLAN.md#milestones)). A soft deadline synthesizes from the evidence collected; the hard deadline and a failing synthesizer return an extractive fallback built from `RunContext.progress`, a plain list that survives graph cancellation. *Alternatives:* a LangGraph checkpointer (persistence for one list); per-node timeouts (a raising branch fails the whole query, S1c; the S1b queue-wait claim did not reproduce, see AD1). *Consequences:* `answer_mode` (`llm` or `extractive`) and `deadline_hit` (`none`, `soft`, `hard`) on `QueryResult`; `rounds` is 0; the extractive fallback makes no model call and programming errors (`INTERNAL`) are never masked; extractive text is excerpts, not an answer, and slow local models use it more (RK10).

**AD5: Local-only models behind a privacy guard; no default provider (PR-11, PR-14).** The owner decided that no document text may leave the machine and that no provider is the default. **Guarantee, stated precisely:** this application never sends text to a non-loopback endpoint and never configures remote providers or tracing; what a local model server does with the text (Ollama cloud models, a gateway that forwards upstream) is outside the guard and is handled by deployment requirements. *Decision:* providers are `ollama`, `openai_compatible` (a server on this machine) and `huggingface_local` (embeddings); startup fails with `CONFIG_PROVIDER_NOT_SET` when one is missing; `check_endpoint` validates every provider, URL, model tag and override and rejects anything not loopback (LAN only by exact-IP opt-in), and clients are built hermetically (no proxy, no redirect); remote tracing and telemetry are off and rejected; no tracing, cost or hosted-provider code is built. *Alternatives:* hosted providers behind PII redaction (cannot guarantee no leak; rejected by the owner); an OS egress firewall as the only control (outside this repo, so it cannot replace the guard; a default-deny egress rule for the service user is a documented deployment requirement next to `OLLAMA_NO_CLOUD=1`); no remote client packages at all (stronger, but the guard plus no hosted extras gets most of it). *Consequences:* slower, less reliable small models (tolerant parsers, longer timeouts, passthrough dispatcher, A9, RK12); no cost accounting; `allow_remote_providers: true` stays as an explicit, logged, unsupported escape hatch. `check_endpoint` is the only gate (no DNS lookups; `-cloud` and `:cloud` model tags rejected); clients use an explicit `base_url`, `trust_env=False`, `follow_redirects=False` and `openai_proxy=None`; the four tracing variables are rejected and forced to `false`. Python-level egress is checked by the autouse socket-block fixture; Rust-level code (Chroma, `hf_xet`) by the network-less CI job.

**AD6: Optional Langfuse monitoring through the Langfuse SDK, behind our own facade, a hermetic client and the privacy guard.** *Decision:* agents are monitored in a **self-hosted Langfuse reached on loopback** (span metadata may also go to an exact private IP the owner listed; **content capture is loopback-only, with no exception, not even under `allow_remote_providers`**). It is off by default and an optional extra (`observability`); our code talks to a small `Telemetry` facade (no-op when off), and one adapter builds the SDK client. The host passes through the same guard as model endpoints (`PRIVACY_VIOLATION`, `kind: observability`); spans carry metadata only (an allow-list) unless `capture_content: true`; the SDK client is built with an explicit host, its own exporter session (`trust_env=False`, no redirects), its own `httpx` client and tracer provider, and media upload off, so the SDK's environment variables cannot redirect it (verified, see the ledger). *Why:* the owner's rule (D4) forbids document text leaving the machine, and a monitoring SDK that records prompts by default is a second egress path; a facade with an allow-list makes the guarantee testable at one choke point. *Alternatives:* (1) the SDK's LangChain `CallbackHandler`: rejected, it records node inputs and outputs (state holds the question and chunk text) and can only mask after the fact; (2) our own OTLP/HTTP exporter to Langfuse's OTLP endpoint with no SDK: a smaller dependency surface, kept as the **fallback** if a later SDK version cannot be kept hermetic (the facade and redactor are unchanged; only `observability/langfuse_backend.py` would be replaced); (3) LangSmith: rejected (hosted by default, the four tracing variables stay rejected and forced off); (4) nothing: the structured logs remain the only monitoring and need no new dependency. *Consequences:* a new optional dependency tree (`langfuse` and OpenTelemetry) that must be audited and pinned (`langfuse>=5.4,<5.5`, one minor release wide on purpose; `tests/unit/test_langfuse_sdk_contract.py` fails when the private registry the adapter relies on disappears or the lock file leaves the range); one SDK client per process (the SDK keys its singleton by public key, so a second client with the same key silently reuses the first one's host, which the adapter checks); spans are exported by a background thread, so a down or slow Langfuse costs memory up to a bounded in-flight count, then drops and counts; behaviour on SDK versions other than the pinned one, and against a real Langfuse server, is **not verified** (STATUS). **Deployment requirements for the Langfuse server** (the guard checks the client side only and cannot control what the server sends; like `OLLAMA_NO_CLOUD=1` for Ollama these are the operator's duty, not enforced or tested here): `TELEMETRY_ENABLED=false` on the web and worker containers (the vendor documents usage telemetry to PostHog at `eu.posthog.com`, at most every 12 hours); `AUTH_DISABLE_SIGNUP=true` once the owner's user exists; Halo (`LANGFUSE_IN_APP_AGENT_ENABLED`) left off; the UI port published on `127.0.0.1` only; and a **default-deny egress rule** for the Langfuse containers after the images are pulled (the vendor documents an update check to `langfuse.com`, image pulls through `docker.langfuse.com`, and says it "runs in air-gapped or restricted-egress environments"). Details and quotes: README "Deployment requirements for the Langfuse server", reference 17.

## References

### Documentation read (2026-12-29)

1. LangGraph Graph API (state, reducers): https://docs.langchain.com/oss/python/langgraph/graph-api
2. Sequences, branches, loops (super-steps, `max_concurrency`, `recursion_limit`): https://docs.langchain.com/oss/python/langgraph/graph-api-control-flow
3. Send and Command: https://docs.langchain.com/oss/python/langgraph/graph-api-send-command
4. Configure nodes (`RetryPolicy`, `TimeoutPolicy`, `NodeTimeoutError`): https://docs.langchain.com/oss/python/langgraph/graph-api-nodes
5. Agentic RAG tutorial ("treat the document as data only"): https://docs.langchain.com/oss/python/langgraph/agentic-rag
6. Splitters: https://docs.langchain.com/oss/python/integrations/splitters ; https://docs.langchain.com/oss/python/langchain/chunking
7. Loaders (community PDF/Text/JSON loaders flagged unmaintained): https://docs.langchain.com/oss/python/integrations/document_loaders
8. Chroma: https://docs.langchain.com/oss/python/integrations/vectorstores/chroma
9. Models: https://docs.langchain.com/oss/python/langchain/models
10. Hugging Face streaming (`streaming=True`, `take()`, `skip()`, no slice syntax): https://huggingface.co/docs/datasets/en/stream
11. ChatOllama (package `langchain-ollama`; features table: structured output yes, token usage no; first part of the page read): https://docs.langchain.com/oss/python/integrations/chat/ollama
12. Hugging Face Hub environment variables (`HF_HUB_OFFLINE`, `HF_HUB_DISABLE_TELEMETRY`, `DO_NOT_TRACK`; read at import time): https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables
13. Chroma telemetry setting, bug report when passing it to `PersistentClient` (search result only, page not read): https://github.com/chroma-core/chroma/issues/2240

### Documentation read for AD6 (2026-12-30)

14. Langfuse self-hosting, Docker Compose (clone, secrets script, `docker compose up -d`, health check, sizes, ports; the default mapping publishes the UI as `3000:3000` and MinIO as `9090:9000`, only the worker, the MinIO console and the databases are bound to `127.0.0.1`): https://langfuse.com/self-hosting/deployment/docker-compose
15. Langfuse headless initialization (`LANGFUSE_INIT_*`, keys must start with `pk-lf-` and `sk-lf-`): https://langfuse.com/self-hosting/administration/headless-initialization
16. Langfuse public API (read API uses the secret key as a Bearer token plus a `langfuse-project-id` header; not used by this code): https://langfuse.com/docs/api-and-data-platform/features/public-api
17. Langfuse self-hosting, "Telemetry" (read 2026-12-30; an earlier attempt used a wrong URL and got no content): https://langfuse.com/self-hosting/security/telemetry. It states: usage telemetry from the Web container "via PostHog Cloud at `eu.posthog.com`", off with `TELEMETRY_ENABLED=false`; an update check to `https://langfuse.com/api/latest-releases`; Halo to `https://langfuse.com/api/mcp` only with `LANGFUSE_IN_APP_AGENT_ENABLED=true`; browser requests to `img.shields.io`, `static.langfuse.com` and `langfuse.com`; image pulls through `docker.langfuse.com` (served from Docker Hub); and "Langfuse does not require internet access and runs in air-gapped or restricted-egress environments". Also read: https://langfuse.com/self-hosting/security/authentication-and-sso (`AUTH_DISABLE_SIGNUP`: "Set to `true` to disable sign up for new users. Only existing users can sign in.") and https://langfuse.com/self-hosting/configuration (all application containers get the same variables). The statements are the vendor's; nothing about the server was observed by running it.
18. The `langfuse` 5.4.0 package source (installed in a scratch environment): constructor arguments, `mask_otel_spans`, the singleton registry, the OTLP exporter and its environment variables. PyPI's JSON page could not be read, so "5.4.0 is the newest release" is **not** confirmed; it is the version the lock file resolved on 2026-12-30.

### Verified behaviours

Checked on 2026-12-29 with small throwaway scripts on Linux x86_64 with network access, on **Python 3.11.18, 3.12.16 and 3.13.5**. Versions: langgraph 1.3.6, langchain 1.7.1, langchain-core 1.9.7, langchain-text-splitters 1.2.0, chromadb 1.5.9, datasets 5.2.0, pypdf 7.4.2, python-docx 1.2.0, pydantic-settings 2.16.4, httpx 0.29.0, tiktoken 0.14.0; `langchain-chroma` 1.2.0 only for S2 and S2b. All scripts exited 0 on all three interpreters with identical observations (cosmetic differences only). The scripts are not part of this PR and can be shared on request. They did not touch a local model server, FastAPI or any telemetry setting.

| Id | Claim | Result (same on 3.11, 3.12, 3.13) |
|---|---|---|
| S1a | `max_concurrency` throttles `Send` fan-out (8 tasks, peak counted at node entry and exit) | cap 2 → peak 2, cap 1 → 1, none → 8. **Observed, not documented** (RK2) |
| S1b | A node `TimeoutPolicy` counts queue wait (`run_timeout=0.5`, N=1, four 0.3 s tasks) | Originally `NodeTimeoutError` at 0.50 s; **not reproduced** on langgraph 1.3.6 (Python 3.11 and 3.12: finished in about 1.2 s, no error). Queue-wait behaviour is version-dependent; the design relies on neither (S1c) |
| S1c, S1d | A raising `Send` branch fails the whole `ainvoke`; `input_schema`, `output_schema`, `context_schema`, `Runtime`, `ainvoke(context=)`, `draw_mermaid` work as used | confirmed |
| S1e | Minimum completing `recursion_limit` (stub graph, M=3, R = 0, 1, 2, 5) | 6, 10, 14, 26 = `4R+6` (a reviewer got the same on 3.14) |
| S2, S2b, S2c | Chroma: same-id upsert overwrites; another space on reopen ignored; direct `chromadb` gives cosine distances; `where={}` and a two-key `where` raise `ValueError`; `get_max_batch_size()` 5461, a 5462-id upsert raises `InternalError`; 1-character collection name rejected; `langchain-chroma`'s by-vector relevance returned raw distance | confirmed |
| S3 | HF streaming: `split="train[:5]"` → `ValueError: Bad split`; `.take()`, `.skip()` work; `load_dataset` accepts local directories and `json`/`text` builders; `trust_remote_code=False` not rejected | confirmed (missing-id lookup: 3.13 only) |
| S4, S5, S6 | Splitter keeps metadata, adds `start_index`, accepts `chunk_overlap == chunk_size`; `GenericFakeChatModel.with_structured_output` raises `NotImplementedError`; pypdf `EmptyFileError`, `PdfStreamError`, `FileNotDecryptedError`; YAML-then-env precedence; callback exceptions swallowed unless `raise_error=True` | confirmed |
| S7 | Local model calls: `ChatOllama`, `OllamaEmbeddings`, `ChatOpenAI` with a local `base_url`, `HuggingFaceEmbeddings`, structured output on a small model, usage metadata | **not run** (no local model server) → verify at implementation |
| L1 | Langfuse SDK 5.4.0 built with an explicit host, own exporter, own `httpx` client and own tracer provider contacts nothing at construction | no connection and no DNS lookup until the first export (throwaway probe with socket and `getaddrinfo` hooks; `test_spans_reach_only_the_configured_host_with_the_documented_path_and_auth`) |
| L2 | Only the configured loopback host is contacted; the environment cannot redirect it or add to the request | with `LANGFUSE_HOST`, `LANGFUSE_BASE_URL`, `OTEL_EXPORTER_OTLP_*` and `HTTP(S)_PROXY`/`ALL_PROXY` pointing at a second loopback server, that server received **0** requests; the probe's connect and DNS logs show `127.0.0.1` only (`test_environment_variables_cannot_redirect_the_exporter_or_the_client`). Round-2 architect probe: `OTEL_EXPORTER_OTLP_TRACES_HEADERS` was merged into the request headers (`x-leak2` recorded) and, in the same run of tests, `OTEL_EXPORTER_OTLP_HEADERS`, `_CLIENT_CERTIFICATE` (a file that cannot be opened made every export fail) and `_COMPRESSION` also took effect (both the generic and the `_TRACES_` names); `_CERTIFICATE`, `_CLIENT_KEY`, `_TIMEOUT` (the explicit argument wins), `_ENDPOINT` and `_PROTOCOL` did not in SDK 5.4.0, kept as guards; fixed by building the exporter without any `OTEL_EXPORTER_OTLP_*` variable (`tests/unit/test_langfuse_otlp_env.py`: with the removal disabled, 7 of its 18 tests fail) |
| L3 | A **default-constructed** client is not hermetic | built with keys only (default exporter and `httpx` client) while `LANGFUSE_HOST` named a second server, it sent 3 POSTs to that server. This is why the adapter never lets the SDK read its own host, proxy or exporter settings |
| L4 | Redirects are not followed with `requests.Session(max_redirects=0)` on the OTLP exporter | the SDK logged "Exceeded 0 redirects" and the redirect target received nothing; spans are counted as `export_failures` (`test_a_redirect_is_not_followed`) |
| L5 | Media upload: a `data:` URI in captured input makes the SDK call `POST /api/public/media` by default | with `LANGFUSE_MEDIA_UPLOAD_ENABLED=false` only the trace POST is sent (probe; `test_media_upload_never_calls_the_media_api_even_with_a_data_uri_in_captured_content`). The adapter forces the variable off |
| L6 | The process-wide OpenTelemetry tracer provider is not replaced when the client gets its own provider | identity unchanged before and after (`test_the_process_wide_tracer_provider_is_not_replaced`) |
| L7 | The SDK keeps one client per public key and silently reuses it, with the host of the first | a second client with the same key and another host sent its spans to the first host until the adapter dropped the old instance (`test_a_second_client_with_the_same_public_key_uses_its_own_host_not_the_first_ones`; fails when the reset is removed). Uses a private SDK attribute (`LangfuseResourceManager._instances`), guarded by a `try`; recheck on SDK upgrades |
| L8 | `mask_otel_spans` runs at export and can delete any span attribute; if it raises, the whole batch is dropped | the filter removes input, output and unlisted metadata set by code that bypasses the facade (`test_the_export_stage_filter_strips_content_even_if_something_bypasses_the_facade`; fails when the filter is disabled), and deletes a model name, usage details, level, status text or type whose value is not of the expected shape (`tests/unit/test_langfuse_structural_filter.py` and `tests/unit/test_langfuse_span_level.py`, a canary in the model name and in a usage key set on the SDK client; red before the check). `langfuse.internal.*` flags are kept as they are (booleans the SDK sets itself) |
| L9 | Wire format | OTLP/HTTP protobuf `POST /api/public/otel/v1/traces`, `Authorization: Basic base64(public:secret)`; the secret key is only in that header; the **public** key also travels in the body (instrumentation-scope attribute `public_key`); metadata values are JSON-encoded strings; usage is `{"input": n, "output": n}` |
| L10 | Environment tunables vs explicit arguments | the adapter passes `sample_rate`, `flush_at`, `flush_interval`, `timeout`, `debug` and `tracing_enabled` explicitly. Behaviour shown by a test: `LANGFUSE_SAMPLE_RATE=0` does not drop spans (`test_sdk_environment_tunables_cannot_change_the_batching_or_enable_debug`). Read in the SDK source, not separately tested: an explicit `flush_at` and `flush_interval` win over their variables. **Not overridden by us:** none of the switches below; they are forced while the client is built, see L13. (Before the round-1 review `LANGFUSE_DEBUG=true` and `LANGFUSE_TRACING_ENABLED=false` still reached the SDK; the latter left the in-flight counter stuck, QA B6 and architect M2.) |
| L13 | Environment switches that make the SDK or OpenTelemetry swallow spans unseen | with `LANGFUSE_TRACING_ENABLED=false`, `OTEL_TRACES_SAMPLER=always_off` (or `traceidratio` with arg 0) or `OTEL_SDK_DISABLED=true`, 0 requests were sent while `pending` stayed at `queue_size` and the facade dropped everything else (`tests/unit/test_langfuse_leaks.py`, red before the fix). A raising `mask_otel_spans` makes the SDK drop the batch without calling the exporter ("Masking error ... Dropping export batch", logged by the SDK). Fix: explicit `ALWAYS_ON` sampler, the three variables forced to `true`/`false`/`false` only while the client is constructed (read once, at construction, in the SDK source), and a time-based reconcile in the facade: closed spans nobody reported for `3 x export_timeout_s + 1 s` are counted as `spans_dropped`, with one `langfuse_spans_lost` warning, and admission opens again |
| L11 | A real Langfuse server accepts these spans and renders the trees, usage and levels; behaviour on SDK versions other than 5.4.0 or on Python 3.13; what the self-hosted server itself sends out (the vendor documents it, see reference 17; the guard cannot see it) | **not run / not verified** (only a fake loopback server and the pinned SDK on Python 3.11 and 3.12; `tests/live/test_langfuse_live.py` exists for the first) |
| L14 | Operator environment reaching the wire as attributes | before the fix, with `LANGFUSE_TRACING_ENVIRONMENT`, `LANGFUSE_RELEASE`, `OTEL_RESOURCE_ATTRIBUTES`, `OTEL_SERVICE_NAME` and `GITHUB_SHA`/`RENDER_GIT_COMMIT` set, their values appeared in the exported body as `langfuse.environment`, `langfuse.release`/`langfuse.version` and OTLP resource attributes (QA B3; red tests in `tests/unit/test_langfuse_env_attributes.py`). `GIT_SHA`, `HEROKU_SLUG_COMMIT`, `VERCEL_GIT_COMMIT_SHA` and `COMMIT_ID` did not reach it in SDK 5.4.0 (tested, kept as a guard). Fix: `environment="default"` passed explicitly and the export filter keeps `langfuse.environment` only with that value, `release`/`version` are dropped, and the tracer provider gets `Resource({"service.name": "agentic-rag"})` so the OTEL resource variables are never read |
| L12 | Process exit after a bounded shutdown | the OpenTelemetry `TracerProvider` registers an atexit hook that joins the exporter thread (stack seen by QA: `sdk/trace/__init__.py` `shutdown` → join), so a stalled server held the process for about `batches x export_timeout_s` (24.3 s with a hanging server and 200 spans at `export_timeout_s: 6`; 18 to 33 s at 30 in the QA harness). Fix: the provider is built with `shutdown_on_exit=False`, the facade ends `shutdown()` by calling `abandon()` on the exporter (later exports fail at once and are counted), and registers its own idempotent `atexit` shutdown. After: 2.3 s over the no-monitoring time with `flush_timeout_s: 2`, whatever `export_timeout_s` is (`tests/unit/test_langfuse_process_exit.py`, child processes against a hanging and a refused loopback port) |
| L15 | The SDK's `BatchSpanProcessor` reads `OTEL_BSP_MAX_QUEUE_SIZE` (and the other `OTEL_BSP_*` names) when the client is built | QA: `OTEL_BSP_MAX_QUEUE_SIZE=100` and 300 spans gave 164 exported, 136 pending and the SDK log "Queue full, dropping Span"; a value below the batch size (64) made the constructor raise `ValueError`, so monitoring turned itself off with a `langfuse_unavailable` warning. Reproduced with `tests/unit/test_langfuse_bsp_env.py` (164 exported, 136 dropped before the fix). Fix: the `OTEL_BSP_*` variables are removed while the client is built and put back after; the facade's `queue_size` is the only bound. The schedule delay, batch size and export timeout were already explicit arguments |

Rows L1-L15 were checked on 2026-12-30 with the throwaway probe (Python 3.12 only, loopback servers, `langfuse` 5.4.0) and, where a test is named, by that test on Python 3.11 and 3.12; they are not part of the table's "3.11, 3.12, 3.13" statement.

### Ledger

**Verified by running:** the table above, plus import locations (`Send`, `TimeoutPolicy` in `langgraph.types`; `NodeTimeoutError`, `GraphRecursionError` in `langgraph.errors`; `Runtime` in `langgraph.runtime`). **Read in docs, not run:** `langchain-ollama` provides `ChatOllama` with structured output and no token usage (ref 11); `HF_HUB_OFFLINE`, `HF_HUB_DISABLE_TELEMETRY`, `DO_NOT_TRACK` (ref 12). **Verify at implementation:** `OllamaEmbeddings`, `HuggingFaceEmbeddings` and `ChatOpenAI` constructor arguments (`base_url`, placeholder key); the exact `trust_env` and `follow_redirects` arguments of each client and how to read a built client's URL (private attributes observed: `ChatOllama._client._client.base_url`, `ChatOpenAI.root_client.base_url`); `TIKTOKEN_CACHE_DIR`; FastAPI and uvicorn usage, Host-header handling and the disabled docs URLs; the Ollama cloud-tag naming rule beyond its FAQ page and `OLLAMA_NO_CLOUD`; the S7 items. **Verified by the round-4 reviewer** (Python 3.14 only; `ollama` 0.6.5, `openai` 3.76.1, `langchain-ollama` 1.2.0, `langchain-openai` 1.8.11, `langsmith` 0.18.3; scripts not in the PR): with `base_url` given, `OLLAMA_HOST`, `OPENAI_BASE_URL` and `OPENAI_API_BASE` are ignored, omitted they win; both SDK clients follow redirects by default; proxy variables route loopback traffic and `NO_PROXY=127.0.0.1` did not exempt `[::1]` or `localhost`; `langchain-openai` reads `OPENAI_PROXY`; `datasets` 5.2.0 reads `HF_DATASETS_OFFLINE`; both Chroma switches flip the default True (no default traffic seen in 4 s); tracing turns on for the four variables only for the exact string `true`; the URL rules rejected all 27 tricky URLs tried. **Not run:** Python 3.14, Windows/macOS, `UnstructuredLoader`, Qdrant, Chroma at scale, rendered Mermaid (the diagrams parse).
