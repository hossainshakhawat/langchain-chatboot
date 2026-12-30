"""Loader interfaces (TECH_STACK: Loaders). Pure data and a Protocol; no I/O."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from agentic_rag.types import Scalar


@dataclass(frozen=True)
class Source:
    """Where documents come from. ``trusted_root`` is set only for paths the operator typed on the CLI."""

    kind: Literal["path", "huggingface"]
    uri: str
    path: Path | None = None
    loader: str | None = None
    trusted_root: Path | None = None
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LoaderLimits:
    max_file_bytes: int
    max_text_chars_per_document: int
    max_pages: int
    timeout_s: float


@dataclass(frozen=True)
class RawPart:
    """One page or row of text. ``locator`` is ``{"page": n}`` (1-based) or ``{"row": n}``."""

    text: str
    locator: Mapping[str, int] = field(default_factory=dict)


@dataclass
class RawDocument:
    doc_key: str
    title: str
    parts: list[RawPart]
    metadata: dict[str, Scalar] = field(default_factory=dict)


@runtime_checkable
class DocumentLoader(Protocol):
    name: str
    extensions: tuple[str, ...]

    def sniff(self, head: bytes) -> bool:
        """True when the first 8 KiB look like this loader's format."""
        ...

    def load(self, source: Source, limits: LoaderLimits) -> Iterator[RawDocument]: ...
