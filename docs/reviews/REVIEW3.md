> **Historical record.** Independent design review 3 of an earlier draft of `docs/PLAN.md`, v3 (about 98 KB). Finding ids in this file: M1-M5 and minors; the plan cites them as `R3-<id>` (Appendix A of the plan). The reviewer worked in a scratch environment: local paths and the file names of earlier drafts were replaced by placeholders (`<reviewer scratch>`, "the first draft", "the previous draft"); nothing else is edited, and line counts or sizes quoted below refer to those earlier drafts.

# Review 3 (final): Agentic RAG plan v3 (PLAN.md, 855 lines / 98 KB)

Reviewer: Architecture Design Reviewer. I read the whole of v3 and diffed it against the previous draft (425 diff lines). I did not edit PLAN.md or touch GitHub. Scratch work is in `<reviewer scratch>/rev2venv` (langgraph 1.3.6, chromadb 1.5.9, langchain-chroma 1.2.0, Python 3.14) and `<reviewer scratch>/rev2mm`.

## Verdict: APPROVE WITH CHANGES

- No blockers.
- MJ1, MJ2 and MJ3 are fixed in the text, with small residuals (§1).
- The `chromadb`-direct change is the right direction, but I verified two behaviours the plan's adapter text gets wrong (M1, M2).
- Five majors remain. All are text, test or task edits, not redesigns.
- No user requirement was lost.

## 1. Round-2 findings

| # | Status | Evidence |
|---|---|---|
| MJ1 | **Fixed** | §5.1(3) and §5.2 make `guarded_call` the only gate owner, taken once per call, with the timeout starting after the permit is held. `run_with_policy` has no `gate` and no `timeout` (T3.2). The agent `fn` is embed (`guarded_call`) → search (`asyncio.timeout`, no gate) → optional grade (`guarded_call`), so no re-entrancy. §4.5, §5.2, §10, T1.3, T3.2, T3.3, T3.4 and §12 all agree. `test_gate_acquired_exactly_once_per_call`, `test_agent_fn_cannot_double_acquire_gate`, `test_gate_not_held_during_search` and the saturation criteria (gate=1, N=4, M=4, zero retries) are all present. Residuals are in the minor list (budget check placement, nested client retries). |
| MJ2 | **Fixed in the main text** | `Source.trusted_root`, the CLI sets it for each PATH, and symlink and traversal checks stay relative to that root. §6.1, §7.2, §9, T2.1, T2.9, T4.2, T4.3 and §12 agree, and tests exist. It introduced one new contradiction (M4). |
| MJ3 | **Fixed** | T3.5 owns `observability/logging.py` and `tracing.py`, and lists the four orphaned tests plus `test_every_section9_test_exists`. `ensure_data_dir` and `test_data_dir_permissions_0700` moved to T2.1, and §9 cites the right tasks. `observability.langsmith.*` is now covered by T3.5. |

Scripted cross-checks (`rev2mm/xref.py`):
- Every `§n` reference resolves to a heading.
- There are no leftover `min_successful_agents`, `gate=`, `similarity_search` or T5/T6 references.
- 54 §9/§12 test names appear only through "plus the … rows of §12" delegation, not by name in any task. They map to a row owner by reading, so this is acceptable. The one unclear case is `test_file_too_large_rejected_before_read` (see minor list).

## 2. Re-runs

| Check | Result |
|---|---|
| `spike_chroma_direct.py` (chromadb 1.5.9) | **Reproduces the plan's claims.** Upsert on an existing id overwrites the document, with count 1 and `A2`. Cosine distances are 0.0 and 1.0, so `1 − d` gives 1.0 and 0.0. `where` filtering, `delete`, and an empty-collection query returning `[[]]` all work. Reopening with `l2` is ignored and the collection stays cosine. |
| `spike_chroma_vec.py` (langchain-chroma 1.2.0, embedding function that raises) | **Reproduces.** With precomputed vectors through `_collection.upsert`, `similarity_search_by_vector_with_relevance_scores` returns `[(A2, 0.0), (B, 1.0)]`, which is raw distance, so identical-document scores read 0.0. The plan's S2b claim is true. |
| Mermaid | Both diagrams parse (`mermaid.parse`, flowchart-v2). The negative control fails as expected. v3 did not change them. |

**Extra probes I wrote** (`rev2mm/chroma_probe.py`, `chroma_probe2.py`) found three behaviours the plan's adapter text does not cover (M1, M2). Thread-safety is fine: 8 threads × 50 concurrent queries gave no errors, which supports using `to_thread`.

## 3. Is the langchain-chroma → chromadb change sound?

**Yes in direction, but it needs three more adapter requirements.**
- The ungated provider call inside a store is a real violation of the single-gate and budget invariants. The agent embeds through `guarded_call` and the store takes vectors, which is the cleaner design.
- It is consistent with the rest of the plan:
  - `build_store(cfg)` no longer takes embeddings.
  - The pipeline already owns `embeddings`, `gates` and `usage`.
  - `InstrumentedStore` and `FlakyStore` implement the vector API.
  - T0.1 swaps the dependency.
  - T2.6 adds `test_store_never_calls_an_embedding_function`.
  - The idempotency story is unchanged (content-derived chunk ids, upsert overwrites, verified).
- The second stated reason (by-vector scores are raw distance) is true but weak. The langchain-chroma wrapper has other score paths, and `clamp(1−d)` is trivial. The first reason carries the decision. ADR-003 should say so, and it should record the alternative it dropped: wrapping `Embeddings` in a gated adapter would also have worked.
- What the plan now owns, and what v3 does not cover, is listed in M1, M2 and the minor list: filter translation, upsert batching, and collection-name rules.
- LangChain remains central. It still provides `init_chat_model`, `init_embeddings`, splitters, `Document`, `BaseLoader`, and LangGraph for the whole graph. But there is no LangChain `VectorStore` or retriever any more. ADR-003 should say that plainly (it also lacks the Alternatives section its own convention requires).

## 4. Remaining findings

### Blockers
None.

### Major

**M1. `ChromaChunkStore.search` passes the filter straight to `where`, and Chroma rejects empty and multi-key dicts. The default config triggers it.**
- *Where:* §6.6 (`query(..., where=filter)`), §7.2 (`retrieval.filter: {}`, merged with per-query filters per §5.5), T2.6 (`test_filter_equality` only covers one key).
- *Verified:*
  - `where={}` raises `ValueError: Expected where to have exactly one operator, got {}`.
  - `where={"k":"x","j":1}` raises the same.
  - `where={"$and":[…]}` and `where=None` work.
- *Why it matters:* The default `filter: {}` is merged into every query, so a literal implementation fails every default query with a 502/`INTERNAL`. A CLI call with two `--filter` flags fails too. The old langchain-chroma path had the same pass-through, but S2 only tested one key, so this was never exercised.
- *Fix:* Add the translation to §6.6: empty → `None`, one key → `{k: v}`, several → `{"$and": [...]}`. Add `test_filter_empty_and_multi_key` to the T2.6 contract suite.

**M2. Chroma's batch limit breaks a document with more than 5,461 chunks, and langchain-chroma used to hide that.**
- *Where:* §6.5 ("a document is upserted … only after all of its chunks are embedded"), §7.2 (`max_chunks_per_document: 10000`), §6.6.
- *Verified:* `client.get_max_batch_size()` is 5461. `upsert` of 12,000 ids raises `InternalError: Batch size of 12000 is greater than max batch size of 5461`. `delete` and `get` of 12,000 ids work.
- *Why it matters:* Any document between 5,462 and 10,000 chunks, which the config explicitly allows, fails at upsert time. Because the pipeline upserts per document after embedding, the failure comes after the embedding spend. Dropping langchain-chroma removed the library's automatic batching. A large HF row or a long PDF can hit this.
- *Fix:* In `ChromaChunkStore.upsert`, split by `client.get_max_batch_size()`. Add `test_upsert_larger_than_max_batch_size` (monkeypatch a small limit) to the contract suite. Say in §6.5 that a crash between sub-batches is covered by the existing orphan and gc path.

**M3. The "112 s < 120 s" worst-case check does not show headroom, and the soft deadline does not cover the band it was added for.**
- *Where:* §5.4 (startup check, "Deadline and rounds"), §7.2 (`request_timeout_s: 120`, `rewrite_deadline_fraction: 0.6`).
- *Arithmetic:* The numbers are right as written: ceil(6/4) = 2 slots × 2 attempts × (2 × 10 + 8) = 112. But:
  - It bounds only the retrieval-agent round.
  - It overcounts backoff (two attempts contain one backoff, 0.5 s by default). The true agent-round worst case is about 81 s.
  - It ignores the dispatcher (30 s step, 90 s with its model retries), the grader (30 s), and on a rewrite also the rewriter (30 s) and a second round. Every query also ends with the synthesizer (60 s).
  - With defaults the real critical path can exceed 120 s even before a rewrite. The check compares against `request_timeout_s` as if the round were the whole query, so the warning cannot fire and gives false comfort.
- *Soft deadline:* The grader compares elapsed time against 0.6 × 120 = 72 s, but never estimates how long the next round will take. With dispatch overhead around 10 s and equal rounds of length d, a rewrite starts whenever 10 + d < 72 and finishes around 10 + 2d + rewriter, so it overruns 120 s for d ≈ 47–62 s. That is exactly the "slow but working" band the mechanism is meant to handle.
- *Fix:*
  - Make the startup check the full critical path: dispatcher + one round + grader + synthesizer, then per extra round add rewriter + round + grader. Count backoff as `(attempts−1)` waits. Compare against `request_timeout_s`.
  - Make the soft check predictive: stop when `elapsed + max(previous_round_duration, 0) + rewriter_budget + synth_budget > request_timeout_s`. Keep the fraction as a floor if wanted.
  - Add a test with fake clock rounds of 55 s.
  - Say in §5.4 that 112 s is the retrieval-round bound, not the query bound.

**M4. The new "named path inside `data_dir` is rejected" rule contradicts the shipped example and the default config.**
- *Where:* §6.1 ("A named path that contains `data_dir`, or sits inside it, is rejected"), §8 example (`rag ingest ./data/inbox --chunk-size 500 …`), §7.2 (`data_dir: ./data`, `allowed_roots: ["./data/inbox"]`), T4.3 and T2.9 (`ingest_without_path_uses_allowed_roots`), §7.3 (only checks that a root does not contain `data_dir`).
- *Why it matters:*
  - With defaults, `./data/inbox` sits inside `./data`, so the canonical §8 example fails with `PATH_NOT_ALLOWED`.
  - The same directory is accepted through the no-path route.
  - The default layout also puts the inbox next to `chroma/` and `manifest.db`, which is the overlap the rule exists to prevent.
- *Fix:* Make the rule symmetric and apply it to both routes: reject any overlap, in either direction, between `data_dir` and any named or allowed path. Change the defaults so they cannot overlap (for example `data_dir: ./var/agentic_rag`, inbox `./data/inbox`). Add one config test for the default pair and fix the example if needed.

**M5. Task order and layering have forward references that stop several acceptance criteria from passing in sequence.**
- *Where:*
  - T2.9: "works end to end … through `RagApp.build`", but `app.py` is T4.1.
  - T3.5: `test_every_section9_test_exists` and its acceptance ("no §9 or §12 test name is left without a defining test file"), but T4.1 and T4.2 define §9/§12 tests (`test_filter_key_not_whitelisted_rejected` is a §9 name defined in T4.1). T3.5 also calls `RagApp.build`.
  - §14 layering vs §6.6: `store/base.py` must import `Chunk`, which T2.2 defines in `ingestion/splitting.py`, but `store` ranks before `ingestion` and `test_layers_do_not_import_upward` forbids it.
  - T3.3 nodes read `Runtime[RunContext]`, but `RunContext` is defined in `graph/run.py` (T3.4), which imports `build`, which imports the nodes: a cycle.
- *Fix:*
  - Introduce a minimal `RagApp` (`build` and `ingest`) in T2.9 and extend it in T4.1.
  - Move `test_every_section9_test_exists` to T4.3 (or the last task) and keep T3.5's own tests local.
  - Move `Chunk` and `ScoredChunk` inputs to `types.py`.
  - Move `RunContext` to `graph/state.py` or `runtime.py`.

### Minor
- **Budget check placement.** `guarded_call` calls `check_budget()` before waiting for the gate. Calls queued behind a saturated gate have already passed it, so overshoot can be the queue length rather than "one call per in-flight agent". Check again after acquiring the permit.
- **Nested provider timeouts and retries.** `models.embeddings` (30 s, 3 retries) and `agent_grader` (20 s) exceed the 10 s step timeout, so the step timeout always wins and client retries burn the budget inside the gate. Pass `timeout_s` and `max_retries` consistently, or document that the step timeout is the effective one. The plan also never states what `timeout_s` the dispatcher, grader, rewriter, synthesizer and pipeline embedding calls pass to `guarded_call`.
- **Retry re-embeds.** A search timeout retries the whole embed → search → grade sequence, so the query is embedded again (spend and tokens). Cache the vector across attempts.
- **Soft deadline sets `degraded`.** §5.4 says the grader writes `degraded=True` at the soft deadline; that should apply only when it actually skips a needed rewrite (verdict insufficient).
- **Chroma collection name.** Chroma requires 3–512 characters from `[a-zA-Z0-9._-]` (my probe rejected `p`). Add a rule for `vector_store.collection` to §7.3.
- **`hnsw:space` metadata.** It still works in 1.5.9, but the configuration object now carries the space (`configuration["hnsw"]["space"]`). Read the space from there in `space()` and prefer the `configuration=` argument on creation, with a test.
- **Spike scripts vs dependencies.** `spikes/spike_chroma*.py` import `langchain_chroma`, which T0.1 removes from the dependencies, so the T0.2 lockfile re-run fails for S2/S2b. Keep it in a spike-only extra or rewrite the scripts.
- **Sync store calls in the async pipeline.** `upsert`, `delete` and `list_ids` are sync and block the loop (loader timeouts depend on the loop). Wrap them in `to_thread` or document it.
- **`test_file_too_large_rejected_before_read`** has no clear owner task (T2.3, T2.4 and T2.8 each plausibly own it). Name one.
- **Ledger.** `test_agent_fn_cannot_double_acquire_gate` appears only in a T3.2 acceptance line, not in the §12 rows. Fine for G8, but list it once.
- **ADR-003** has no Alternatives or Consequences sections, unlike the convention in §13. Add them (wrapping `Embeddings` in a gated adapter, plus the loss of the LangChain `VectorStore` interface).

## 5. Requirements still covered

| Requirement | Where |
|---|---|
| Dispatcher | §4.1–§4.2, `normalize_plan`, single-task fallback, `passthrough`. |
| Configurable concurrent agents, N=1 | `agents.max_concurrent_agents` 1..16, per query `--max-agents`, `max_concurrency` (S1a re-run: caps 1 and 2 hold). N=1 same code path (§5.4). Cap test counts at node entry/exit with no semaphore in the node. |
| HF datasets | §6.1.1, T2.7 (id regex, local-path and builder rejection, `.take()`, real-library contract test). |
| PDF and other formats | §6.1 table, adapter, plugins, `text_fallback`, `unstructured`, with tests. |
| Configurable chunking | §6.2 and §7.2: size, overlap, strategy, per-extension overrides, per-run flags, validation, precedence, unit-change rule (and its run-level test). |

## 6. Not checked

- Python 3.11/3.12 behaviour. My runs used 3.14, the architect's used 3.13.
- Live-provider behaviour (S7): structured output, `usage_metadata`, 429 shapes.
- Rendering of the Mermaid diagrams (parse only).
- The real HF Hub.
- Chroma behaviour at scale (500k chunks) and on other platforms.
- The other spikes: PDF, misc, HF, which I re-ran in round 2 or accepted.
- Prompt text.
