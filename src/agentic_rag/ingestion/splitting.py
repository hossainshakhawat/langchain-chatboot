"""Splitting (TECH_STACK: Chunking). Each part is split on its own, so a chunk never spans pages."""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from agentic_rag.config.schema import ChunkingConfig
from agentic_rag.errors import RagError
from agentic_rag.ingestion.ids import chunk_id, doc_id
from agentic_rag.ingestion.loaders.base import RawDocument
from agentic_rag.types import Chunk, Scalar

RESERVED = frozenset(
    {
        "doc_id",
        "chunk_id",
        "chunk_index",
        "source_uri",
        "source_kind",
        "title",
        "page",
        "row",
        "start_index",
        "loader",
        "ingested_at",
    }
)


def make_splitter(chunking: ChunkingConfig) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        separators=chunking.separators or None,
        chunk_size=chunking.chunk_size,
        chunk_overlap=chunking.chunk_overlap,
        add_start_index=chunking.add_start_index,
        length_function=len,
    )


def split_document(
    doc: RawDocument,
    *,
    chunking: ChunkingConfig,
    source_uri: str,
    source_kind: str,
    loader: str,
    ingested_at: str,
    max_chunks: int,
) -> list[Chunk]:
    splitter = make_splitter(chunking)
    document_id = doc_id(doc.doc_key)
    pieces: list[tuple[str, dict[str, Scalar]]] = []
    for part in doc.parts:
        if not part.text.strip():
            continue
        for piece in splitter.create_documents([part.text]):
            extra: dict[str, Scalar] = {k: v for k, v in part.locator.items() if k in ("page", "row")}
            if "start_index" in piece.metadata:
                extra["start_index"] = int(piece.metadata["start_index"])
            pieces.append((piece.page_content, extra))

    kept = [p for p in pieces if len(p[0]) >= chunking.min_chunk_chars] or pieces
    if len(kept) > max_chunks:
        raise RagError(
            "TOO_MANY_CHUNKS",
            f"The document produces more than {max_chunks} chunks.",
            {"max_chunks_per_document": max_chunks, "doc_key": doc.doc_key},
        )
    chunks: list[Chunk] = []
    for index, (text, extra) in enumerate(kept):
        metadata: dict[str, Scalar] = {k: v for k, v in doc.metadata.items() if k not in RESERVED}
        metadata.update(extra)
        cid = chunk_id(document_id, index, text)
        metadata.update(
            doc_id=document_id,
            chunk_id=cid,
            chunk_index=index,
            source_uri=source_uri,
            source_kind=source_kind,
            title=doc.title,
            loader=loader,
            ingested_at=ingested_at,
        )
        chunks.append(Chunk(chunk_id=cid, doc_id=document_id, text=text, metadata=metadata))
    return chunks
