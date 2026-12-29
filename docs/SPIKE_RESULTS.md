# Spike results

Real output of the scripts in `spikes/` (see `spikes/README.md`), run on **2026-12-29** on Linux x86_64. Nothing in this file was typed from memory: the sections under "Raw output" were produced by `spikes/run_all.sh`-style runs and pasted by script (progress bars removed, object addresses replaced by `0x...`).

## Environments

Every spike ran on **three interpreters** with the same package pins:

| Python | How it was created |
|---|---|
| **3.11.18** | `uv python install 3.11`, `uv venv`, `uv pip install` of the pins below |
| **3.12.16** | same |
| **3.13.5** | existing venv from the earlier spike round |

| Package | Version | Package | Version |
|---|---|---|---|
| langgraph | 1.3.6 | datasets | 5.2.0 |
| langchain | 1.7.1 | pyarrow | 27.0.0 |
| langchain-core | 1.9.7 | pypdf | 7.4.2 |
| langchain-text-splitters | 1.2.0 | python-docx | 1.2.0 |
| langchain-chroma (spikes extra) | 1.2.0 | pydantic / pydantic-settings | 2.14.4 / 2.16.4 |
| chromadb | 1.5.9 | httpx / tiktoken | 0.29.0 / 0.14.0 |

All nine scripts exited 0 on all three interpreters (27 runs). The network was available, so `spike_misc.py` could download the tiktoken encoding and `spike_hf.py` reached the hub (see the offline note below). Python 3.14 was used only by the independent reviewer (`docs/reviews/REVIEW2.md`, S1e); it is not re-run here.

## Result by ledger id

| Id | Check | Result (identical on 3.11, 3.12, 3.13) |
|---|---|---|
| S1a | `max_concurrency` throttles `Send` | 8 tasks: no cap peak 8; `max_concurrency=2` peak 2; `=1` peak 1; a node semaphore of 3 with cap 2 peak 2. **Observed, not documented by LangGraph**, so the plan keeps a guard test and a fallback (R2) |
| S1b | Node `TimeoutPolicy(run_timeout=0.5)` with N=1 and four 0.3 s tasks | `NodeTimeoutError` at 0.50 s on all three: **queue wait counts**, so the plan sets no node timeout |
| S1c | One `Send` branch raises | the whole `ainvoke` raises (`RuntimeError boom`) |
| S1d | `input_schema`/`output_schema`/`context_schema`, `Runtime`, `ainvoke(context=)`, `draw_mermaid` | all work; output keys are only the output schema's |
| S1e | Minimum completing `recursion_limit` for the plan topology | R = 0, 1, 2, 5 → **6, 10, 14, 26** = `4R+6` on all three (the reviewer measured the same on 3.14) |
| S2 | `langchain-chroma`: same-id upsert, scores, filter, space | overwrite without error (count 1); relevance score is `1 - distance`; reopening with another space is ignored |
| S2b | Precomputed vectors | direct `chromadb`: upsert overwrites, distances `[0.0, 1.0]`, `where` and `delete` work, empty query `[[]]`; `langchain-chroma` by-vector relevance method returned **raw distance** (`A2` scored 0.0) |
| S2c | Filter forms, batch limit, name rule, configuration | `where={}` and a two-key `where` both raise `ValueError: Expected where to have exactly one operator`; `get_max_batch_size()` is **5461** and an upsert of 5462 ids raises `InternalError`, while slices of 5461 succeed (count 5462); a one-character collection name is rejected (3-512 characters); `collection.configuration["hnsw"]["space"]` reads `cosine` and reopening with `l2` stays `cosine` |
| S3 | HF streaming | `split="train[:5]"` with streaming → `ValueError: Bad split`; `.take(5)` and `.skip(2).take(3)` work; local directory and `json`/`text` builders are accepted by `load_dataset` (filesystem reach); `trust_remote_code=False` is **not** rejected; online missing id → `DatasetNotFoundError`; with `HF_HUB_OFFLINE=1` → `ConnectionError` (run once, on 3.13 only) |
| S4 | Splitters and fakes | recursive splitter keeps caller metadata and adds `start_index`; chunks stayed under `chunk_size`; `chunk_overlap == chunk_size` is **accepted** by the library; `MarkdownHeaderTextSplitter` puts headers in metadata; `GenericFakeChatModel.with_structured_output` raises `NotImplementedError`; `DeterministicFakeEmbedding` exists |
| S5 | pypdf and python-docx errors | empty → `EmptyFileError`; garbage and truncated → `PdfStreamError`; encrypted page access → `FileNotDecryptedError` and `decrypt(right pw)` works; blank page text is `""`; junk DOCX → `zipfile.BadZipFile` |
| S6 | Settings, callbacks, httpx | `pydantic-settings` YAML 3, then `RAG_AGENTS__N=8` → 8; a callback exception is swallowed unless `raise_error=True`; `AIMessage.usage_metadata` exists; `httpx.AsyncClient(trust_env=False)` and the `sni_hostname` extension are accepted |
| S7 | Real provider calls | **not run**: needs API keys (`with_structured_output`, `usage_metadata`, 429 shape stay "verify at implementation") |

## Differences between interpreters

Only cosmetic: dict key order in one Chroma metadata print (`spike_chroma.py`: 3.13 prints `{'page': 2, 'k': 'b'}`, 3.11 and 3.12 print `{'k': 'b', 'page': 2}`), object addresses, and HF progress-bar rates. No behavioural difference was found in S1a, S1b, S1c, S1d, S1e, S2, S2b, S2c, S3, S4, S5 or S6.

## Not covered

Python 3.14 and Windows/macOS; live providers (S7); the real Hub beyond a missing-id lookup; `UnstructuredLoader`; httpx IP pinning; Chroma at scale; thread-safety beyond the reviewer's 8-thread probe (`docs/reviews/REVIEW3.md`).

## Raw output

### spike_langgraph on Python 3.13

```
StateGraph.__init__ sig: (self, state_schema: 'type[StateT]', context_schema: 'type[ContextT] | None' = None, *, input_schema: 'type[InputT] | None' = None, output_schema: 'type[OutputT] | None' = None, **kwargs: 'Unpack[DeprecatedKwargs]') -> 'None'
no cap at all: peak=8 results=[0, 1, 2, 3, 4, 5, 6, 7] keys=['peak', 'results']
max_concurrency=2 only (no semaphore): peak=2 results=[0, 1, 2, 3, 4, 5, 6, 7] keys=['peak', 'results']
semaphore=3 only: peak=3 results=[0, 1, 2, 3, 4, 5, 6, 7] keys=['peak', 'results']
max_concurrency=2 + semaphore=3: peak=2 results=[0, 1, 2, 3, 4, 5, 6, 7] keys=['peak', 'results']
max_concurrency=1 only: peak=1 results=[0, 1, 2, 3, 4, 5, 6, 7] keys=['peak', 'results']
TimeoutPolicy sig: (*, run_timeout: 'float | timedelta | None' = None, idle_timeout: 'float | timedelta | None' = None, refresh_on: "Literal['auto', 'heartbeat']" = 'auto') -> None
timeout test: node timeout fired while queued on semaphore (4 tasks x0.3s, N=1, run_timeout=0.5): NodeTimeoutError 0.50s
raising branch -> whole invoke raises: RuntimeError boom
recursion error type OK: GraphRecursionError
3 node executions fit in recursion_limit=4: yes
3 node executions fit in recursion_limit=5: yes
3 node executions fit in recursion_limit=6: yes
draw_mermaid ok, chars: 349
CompiledStateGraph import ok: True
exit=0
```

### spike_langgraph on Python 3.11

```
StateGraph.__init__ sig: (self, state_schema: 'type[StateT]', context_schema: 'type[ContextT] | None' = None, *, input_schema: 'type[InputT] | None' = None, output_schema: 'type[OutputT] | None' = None, **kwargs: 'Unpack[DeprecatedKwargs]') -> 'None'
no cap at all: peak=8 results=[0, 1, 2, 3, 4, 5, 6, 7] keys=['peak', 'results']
max_concurrency=2 only (no semaphore): peak=2 results=[0, 1, 2, 3, 4, 5, 6, 7] keys=['peak', 'results']
semaphore=3 only: peak=3 results=[0, 1, 2, 3, 4, 5, 6, 7] keys=['peak', 'results']
max_concurrency=2 + semaphore=3: peak=2 results=[0, 1, 2, 3, 4, 5, 6, 7] keys=['peak', 'results']
max_concurrency=1 only: peak=1 results=[0, 1, 2, 3, 4, 5, 6, 7] keys=['peak', 'results']
TimeoutPolicy sig: (*, run_timeout: 'float | timedelta | None' = None, idle_timeout: 'float | timedelta | None' = None, refresh_on: "Literal['auto', 'heartbeat']" = 'auto') -> None
timeout test: node timeout fired while queued on semaphore (4 tasks x0.3s, N=1, run_timeout=0.5): NodeTimeoutError 0.50s
raising branch -> whole invoke raises: RuntimeError boom
recursion error type OK: GraphRecursionError
3 node executions fit in recursion_limit=4: yes
3 node executions fit in recursion_limit=5: yes
3 node executions fit in recursion_limit=6: yes
draw_mermaid ok, chars: 349
CompiledStateGraph import ok: True
exit=0
```

### spike_langgraph on Python 3.12

```
StateGraph.__init__ sig: (self, state_schema: 'type[StateT]', context_schema: 'type[ContextT] | None' = None, *, input_schema: 'type[InputT] | None' = None, output_schema: 'type[OutputT] | None' = None, **kwargs: 'Unpack[DeprecatedKwargs]') -> 'None'
no cap at all: peak=8 results=[0, 1, 2, 3, 4, 5, 6, 7] keys=['peak', 'results']
max_concurrency=2 only (no semaphore): peak=2 results=[0, 1, 2, 3, 4, 5, 6, 7] keys=['peak', 'results']
semaphore=3 only: peak=3 results=[0, 1, 2, 3, 4, 5, 6, 7] keys=['peak', 'results']
max_concurrency=2 + semaphore=3: peak=2 results=[0, 1, 2, 3, 4, 5, 6, 7] keys=['peak', 'results']
max_concurrency=1 only: peak=1 results=[0, 1, 2, 3, 4, 5, 6, 7] keys=['peak', 'results']
TimeoutPolicy sig: (*, run_timeout: 'float | timedelta | None' = None, idle_timeout: 'float | timedelta | None' = None, refresh_on: "Literal['auto', 'heartbeat']" = 'auto') -> None
timeout test: node timeout fired while queued on semaphore (4 tasks x0.3s, N=1, run_timeout=0.5): NodeTimeoutError 0.50s
raising branch -> whole invoke raises: RuntimeError boom
recursion error type OK: GraphRecursionError
3 node executions fit in recursion_limit=4: yes
3 node executions fit in recursion_limit=5: yes
3 node executions fit in recursion_limit=6: yes
draw_mermaid ok, chars: 349
CompiledStateGraph import ok: True
exit=0
```

### spike_recursion on Python 3.13

```
R=0: minimum completing recursion_limit=6  (plan formula 4R+6=6, configured 4R+10=10)
R=1: minimum completing recursion_limit=10  (plan formula 4R+6=10, configured 4R+10=14)
R=2: minimum completing recursion_limit=14  (plan formula 4R+6=14, configured 4R+10=18)
R=5: minimum completing recursion_limit=26  (plan formula 4R+6=26, configured 4R+10=30)
exit=0
```

### spike_recursion on Python 3.11

```
R=0: minimum completing recursion_limit=6  (plan formula 4R+6=6, configured 4R+10=10)
R=1: minimum completing recursion_limit=10  (plan formula 4R+6=10, configured 4R+10=14)
R=2: minimum completing recursion_limit=14  (plan formula 4R+6=14, configured 4R+10=18)
R=5: minimum completing recursion_limit=26  (plan formula 4R+6=26, configured 4R+10=30)
exit=0
```

### spike_recursion on Python 3.12

```
R=0: minimum completing recursion_limit=6  (plan formula 4R+6=6, configured 4R+10=10)
R=1: minimum completing recursion_limit=10  (plan formula 4R+6=10, configured 4R+10=14)
R=2: minimum completing recursion_limit=14  (plan formula 4R+6=14, configured 4R+10=18)
R=5: minimum completing recursion_limit=26  (plan formula 4R+6=26, configured 4R+10=30)
exit=0
```

### spike_chroma on Python 3.13

```
add_documents same id: no error; count = 1 | text now: ['alpha CHANGED'] [{'page': 2, 'k': 'b'}]
update_documents: ['alpha UPDATED']
list metadata accepted
similarity_search_with_score (distance, lower=closer): [('alpha UPDATED', 0.0), ('gamma', 0.1152), ('x', 0.1556)]
relevance_scores: [('alpha UPDATED', 1.0), ('gamma', 0.8848), ('x', 0.8444)]
filter equality: ['beta', 'gamma']
after delete count: 3
empty search: []
reopen with different space -> {'hnsw:space': 'cosine'}
mmr ok 2
exit=0
```

### spike_chroma_vec on Python 3.13

```
Chroma methods: ['add_documents', 'add_images', 'add_texts', 'amax_marginal_relevance_search_by_vector', 'asimilarity_search_by_vector', 'embeddings', 'max_marginal_relevance_search_by_vector', 'similarity_search_by_vector', 'similarity_search_by_vector_with_relevance_scores', 'similarity_search_with_vectors']
count 2 ['A2']
by_vector_with_relevance_scores: [('A2', 0.0), ('B', 1.0)]
by_vector filter: ['B']
with_score_by_vector: None
exit=0
```

### spike_chroma_direct on Python 3.13

```
count 2 doc a: ['A2']
query keys: ['distances', 'documents', 'ids', 'included', 'metadatas']
ids [['a', 'b']] distances [[0.0, 1.0]] docs [['A2', 'B']]
score=1-dist: [1.0, 0.0]
filtered ids [['b']]
after delete count 1 ids ['a']
empty query: [[]]
reopen metadata: {'hnsw:space': 'cosine'} | configuration space: {'hnsw': {'space': 'cosine', 'ef_construction': 100, 'ef_search': 100, 'max_neighbors': 16, 'resize_factor': 1.2, 'sync_threshold': 1000}, 'spann': None, 'embedding_function': <chromadb.api.types.DefaultEmbeddingFunction object at 0x...>}
exit=0
```

### spike_chroma_cfg on Python 3.13

```
max_batch_size: 5461
configuration hnsw.space: cosine | metadata: None
distances: [[0.0, 1.0]]
where {} -> ValueError Expected where to have exactly one operator, got {} in query.
where {'k': 'x', 'j': 1} -> ValueError Expected where to have exactly one operator, got {'k': 'x', 'j': 1} in
short name -> InvalidArgumentError Validation error: name: Expected a name containing 3-512 cha
reopen with l2 -> cosine
upsert of 5462 ids in one call -> InternalError: ValueError: Batch size of 5462 is greater than max batch size of 5461
upsert in slices of get_max_batch_size(): count = 5462
exit=0
```

### spike_chroma_cfg on Python 3.11

```
max_batch_size: 5461
configuration hnsw.space: cosine | metadata: None
distances: [[0.0, 1.0]]
where {} -> ValueError Expected where to have exactly one operator, got {} in query.
where {'k': 'x', 'j': 1} -> ValueError Expected where to have exactly one operator, got {'k': 'x', 'j': 1} in
short name -> InvalidArgumentError Validation error: name: Expected a name containing 3-512 cha
reopen with l2 -> cosine
upsert of 5462 ids in one call -> InternalError: ValueError: Batch size of 5462 is greater than max batch size of 5461
upsert in slices of get_max_batch_size(): count = 5462
exit=0
```

### spike_chroma_cfg on Python 3.12

```
max_batch_size: 5461
configuration hnsw.space: cosine | metadata: None
distances: [[0.0, 1.0]]
where {} -> ValueError Expected where to have exactly one operator, got {} in query.
where {'k': 'x', 'j': 1} -> ValueError Expected where to have exactly one operator, got {'k': 'x', 'j': 1} in
short name -> InvalidArgumentError Validation error: name: Expected a name containing 3-512 cha
reopen with l2 -> cosine
upsert of 5462 ids in one call -> InternalError: ValueError: Batch size of 5462 is greater than max batch size of 5461
upsert in slices of get_max_batch_size(): count = 5462
exit=0
```

### spike_hf on Python 3.13

```
datasets 5.2.0
OK   local dir, streaming, split=train -> IterableDataset
FAIL local dir, streaming, split='train[:5]' -> ValueError Bad split: train[:5]. Available splits: ['train']

OK   local dir, NON-streaming, split='train[:5]' -> 5
OK   local dir, streaming, .take(5) -> 5
OK   local dir, streaming, .skip(2).take(3) -> [2, 3, 4]
OK   builder 'json' with data_files (FS access) -> [{'text': 'leak'}]
OK   builder 'text' with data_files -> [{'text': '{"text":"leak"}'}]
OK   trust_remote_code kwarg accepted? -> 1
load_dataset params: ['path', 'name', 'data_dir', 'data_files', 'split', 'cache_dir', 'features', 'download_config', 'download_mode', 'verification_mode', 'keep_in_memory', 'save_infos', 'revision', 'token', 'streaming', 'num_proc', 'storage_options', 'config_kwargs']
FAIL nonexistent hub id offline -> DatasetNotFoundError Dataset 'nonexistent-org/definitely-missing-ds-xyz' doesn't exist on the Hub or cannot be accessed.
FAIL missing split -> ValueError Bad split: validation. Available splits: ['train']
features: {'id': Value('int64'), 'text': Value('string'), 'meta': Value('int64')} | n_shards: 1
exit=0
```

### spike_misc on Python 3.13

```
OK   init_chat_model import -> init_chat_model
OK   init_embeddings import -> init_embeddings
OK   fake chat models -> ['FakeChatModel', 'FakeListChatModel', 'FakeListChatModelError', 'FakeMessagesListChatModel', 'GenericFakeChatModel', 'ParrotFakeChatModel']
OK   fake embeddings -> ['DeterministicFakeEmbedding', 'FakeEmbeddings']
FAIL FakeChat.with_structured_output -> NotImplementedError with_structured_output is not implemented for this model.
recursive: n= 7 max len= 99 meta0= {'page': 3, 'start_index': 0} meta1= {'page': 3, 'start_index': 80}
OK   overlap>=size raises -> <langchain_text_splitters.character.RecursiveCharacterTextSplitter object at 0x...>
OK   from_tiktoken_encoder (needs encoding download?) -> 5
markdown: [('text a', {'Header 1': 'A'}), ('text b', {'Header 1': 'A', 'Header 2': 'B'})]
OK   MarkdownHeaderTextSplitter signature -> (self, headers_to_split_on: 'list[tuple[str, str]]', return_each_line: 'bool' = False, strip_headers: 'bool' = True, custom_header_patterns: 'dict[str, int] | None' = None) -> 'None'
Error in H.on_llm_end callback: RuntimeError('budget')
OK   handler raise_error=False swallows -> hi
Error in H2.on_llm_end callback: RuntimeError('budget')
FAIL handler raise_error=True propagates -> RuntimeError budget
OK   usage_metadata attr on AIMessage -> True
yaml only: 3
env over yaml: 8
OK   httpx version -> 0.29.0
OK   httpx trust_env param -> False
OK   httpx sni_hostname extension supported (docs: request extensions) -> {'sni_hostname': 'example.com'}
exit=0
```

### spike_pdf on Python 3.13

```
RAISES empty bytes -> pypdf.errors.EmptyFileError Cannot read an empty file
invalid pdf header: b'not a'
EOF marker not found
RAISES garbage -> pypdf.errors.PdfStreamError Stream has ended unexpectedly
blank page: pages= 1 text= '' encrypted= False
EOF marker not found
RAISES truncated -> pypdf.errors.PdfStreamError Stream has ended unexpectedly
encrypted flag: True
RAISES encrypted page access w/o password -> pypdf.errors.FileNotDecryptedError File has not been decrypted
decrypt right pw: 2
RAISES docx garbage -> zipfile.BadZipFile File is not a zip file
exit=0
```

### spike_hf.py on Python 3.13 with HF_HUB_OFFLINE=1 (missing-id line only)

```
FAIL nonexistent hub id offline -> ConnectionError Couldn't reach 'nonexistent-org/definitely-missing-ds-xyz' on the Hub (OfflineModeIsEnabled)
```
