# ADR-0002: Own loader interface and deterministic IDs; SQLite manifest deferred to M2

## Status
Accepted (M1.3-M1.8).

## Context
LangChain's documentation flags the classic community PDF, text and JSON loaders as unmaintained. We need uniform size
limits, typed errors, and re-ingest that costs nothing when nothing changed.

## Decision
`DocumentLoader` is our own `Protocol` (`name`, `extensions`, `sniff`, `load`). Built-ins use `pypdf`, the standard
library and `datasets`. Any other format enters through `LangChainLoaderAdapter` (wraps any LangChain `BaseLoader`) or
a config-listed plugin. `doc_id = sha256(doc_key)[:16]`; `chunk_id = <doc_id>-<index:05d>-<sha256(text)[:12]>`.
A document is skipped only when every new chunk id is stored **and** the document has no stale chunk; otherwise the
missing chunks are embedded and upserted, then the stale ones are deleted. A crashed run therefore converges.

## Alternatives
- `UnstructuredLoader` or Docling: heavy system dependencies.
- LangChain `index()` with a `RecordManager`: not evaluated.
- A SQLite manifest in M1: deferred; its trigger is a second writer, a need to list or erase documents, or about
  50k chunks.

## Consequences
Changes that do not alter chunk text (loader options) are not detected until the text changes or `--reset` (RK11).
There is no listing, prune or gc in M1, and only one writer at a time is supported.
