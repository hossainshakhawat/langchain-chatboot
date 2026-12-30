"""Wraps any LangChain ``BaseLoader`` as a ``DocumentLoader`` (the path for formats we do not ship)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

from langchain_core.document_loaders import BaseLoader

from agentic_rag.errors import RagError
from agentic_rag.ingestion.loaders.base import LoaderLimits, RawDocument, RawPart, Source
from agentic_rag.ingestion.loaders.common import checked_size, doc_key_for, source_path


class LangChainLoaderAdapter:
    strong_sniff = False

    def __init__(self, name: str, extensions: tuple[str, ...], factory: Callable[[Path], BaseLoader]) -> None:
        self.name = name
        self.extensions = tuple(extensions)
        self._factory = factory

    def sniff(self, head: bytes) -> bool:
        return True  # the extension is the only signal an arbitrary BaseLoader gives us

    def load(self, source: Source, limits: LoaderLimits) -> Iterator[RawDocument]:
        path = source_path(source)
        checked_size(path, limits)
        parts: list[RawPart] = []
        total = 0
        try:
            for document in self._factory(path).lazy_load():
                text = document.page_content.strip()
                if not text:
                    continue
                total += len(text)
                if total > limits.max_text_chars_per_document:
                    raise RagError("FILE_TOO_LARGE", f"{path.name} exceeds the text limit.", {"reason": "text_chars"})
                page = document.metadata.get("page")
                parts.append(RawPart(text, {"page": page} if isinstance(page, int) else {}))
        except RagError:
            raise
        except Exception:  # noqa: BLE001 - third-party loaders raise anything; the message may hold text
            raise RagError(
                "UNSUPPORTED_FORMAT", f"The {self.name} loader failed on {path.name}.", {"reason": "loader_failed"}
            ) from None
        if not parts:
            raise RagError("EMPTY_DOCUMENT", f"{path.name} contains no text.")
        yield RawDocument(doc_key=doc_key_for(path), title=path.name, parts=parts, metadata={})
