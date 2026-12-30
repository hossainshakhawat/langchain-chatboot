"""Deterministic document and chunk IDs (TECH_STACK: Stable IDs)."""

from __future__ import annotations

import hashlib


def doc_id(doc_key: str) -> str:
    return hashlib.sha256(doc_key.encode("utf-8")).hexdigest()[:16]


def chunk_id(document_id: str, index: int, text: str) -> str:
    return f"{document_id}-{index:05d}-{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}"
