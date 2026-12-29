# ADR-0003: Chroma behind our own ChunkStore, used with precomputed vectors

## Status
Accepted (M1.7).

## Context
`langchain-chroma` embeds documents and queries itself. That puts a model call inside the store, outside `guarded_call`
(no budget, timeout or usage accounting) and outside the privacy guard's single construction point.

## Decision
`ChunkStore` stores and searches vectors we compute; it never calls an embedding model. `ChromaChunkStore` uses the
`chromadb` client directly with `embedding_function=None`, so Chroma's default model download can never happen. Cosine
space; `score = clamp(1 - distance, 0, 1)`; the adapter translates filters (none, one key, many keys), slices upserts and
deletes by the client's batch limit, validates the collection name, reads the distance space back on open, checks
the recorded embedding model and vector dimension (`EMBEDDING_MISMATCH`), and disables Chroma telemetry on every client.

## Alternatives
- `langchain-chroma` with an `Embeddings` wrapper routed through `guarded_call`.
- Qdrant: the deferred alternative for multi-writer or hybrid search, at the cost of running a server.

## Consequences
The adapter owns behaviours the library gets wrong or hides, each with a contract test: empty and multi-key filters
raise in Chroma, a batch above 5461 ids raises, a different space on reopen is silently ignored. Embedded Chroma is not
multi-process safe, so one writer at a time and one `rag serve` per `data_dir`.
