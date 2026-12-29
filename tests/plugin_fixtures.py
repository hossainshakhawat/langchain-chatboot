"""Loader plugins used by tests: one hand-written DocumentLoader and one LangChain BaseLoader."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from agentic_rag.ingestion.loaders.base import LoaderLimits, RawDocument, RawPart, Source


class XyzLoader:
    """A config-listed plugin for the made-up ``.xyz`` format: every line is a part."""

    name = "xyz"
    extensions: tuple[str, ...] = (".xyz",)

    def sniff(self, head: bytes) -> bool:
        return head.startswith(b"XYZ:")

    def load(self, source: Source, limits: LoaderLimits) -> Iterator[RawDocument]:
        assert source.path is not None
        lines = source.path.read_text().removeprefix("XYZ:").splitlines()
        yield RawDocument(
            doc_key=source.path.resolve().as_uri(),
            title=source.path.name,
            parts=[RawPart(line, {"row": i}) for i, line in enumerate(lines, start=1) if line.strip()],
        )


class FakeXyzBaseLoader(BaseLoader):
    """A stand-in for any third-party LangChain loader."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def lazy_load(self) -> Iterator[Document]:
        for number, line in enumerate(self.path.read_text().splitlines()):
            if line.strip():
                yield Document(page_content=line, metadata={"page": number, "source": str(self.path)})


class NotALoader:
    """Has no loader interface: must be rejected by plugin validation."""
