"""Shared loader helpers."""

from __future__ import annotations

from pathlib import Path

from agentic_rag.errors import RagError
from agentic_rag.ingestion.loaders.base import LoaderLimits, Source


def source_path(source: Source) -> Path:
    if source.path is None:
        raise RagError("INVALID_REQUEST", "A path source needs a path.")
    return source.path


def checked_size(path: Path, limits: LoaderLimits) -> int:
    """File size, checked BEFORE the file is opened for reading."""
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        raise RagError("NOT_FOUND", f"File does not exist: {path.name}", {"path": str(path)}) from None
    except OSError:
        raise RagError("INVALID_REQUEST", f"File cannot be read: {path.name}", {"path": str(path)}) from None
    if size > limits.max_file_bytes:
        raise RagError(
            "FILE_TOO_LARGE",
            f"{path.name} is {size} bytes; the limit is {limits.max_file_bytes}.",
            {"size": size, "max_file_bytes": limits.max_file_bytes},
        )
    return size


def doc_key_for(path: Path) -> str:
    return path.resolve().as_uri()
