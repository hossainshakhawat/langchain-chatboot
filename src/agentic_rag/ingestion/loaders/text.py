"""Text and Markdown loader (stdlib only). Markdown stays raw."""

from __future__ import annotations

import codecs
from collections.abc import Iterator, Sequence

from agentic_rag.errors import RagError
from agentic_rag.ingestion.loaders.base import LoaderLimits, RawDocument, RawPart, Source
from agentic_rag.ingestion.loaders.common import checked_size, doc_key_for, source_path

BOMS = (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)


class TextLoader:
    name = "text"
    extensions: tuple[str, ...] = (".txt", ".md", ".markdown")
    strong_sniff = False  # plain text has no magic bytes: never guess it for unknown extensions

    def __init__(self, encodings: Sequence[str] = ("utf-8-sig", "utf-16")) -> None:
        self.encodings = tuple(encodings)

    def sniff(self, head: bytes) -> bool:
        return head.startswith(BOMS) or b"\x00" not in head

    def _decode(self, data: bytes) -> str:
        for encoding in self.encodings:
            if encoding.lower().replace("_", "-").startswith("utf-16") and not data.startswith(BOMS):
                continue  # UTF-16 without a BOM would decode to garbage rather than fail
            try:
                return data.decode(encoding)
            except (UnicodeDecodeError, LookupError):
                continue
        raise RagError(
            "ENCODING_ERROR",
            "The file is not valid text in any configured encoding.",
            {"encodings": list(self.encodings)},
        )

    def load(self, source: Source, limits: LoaderLimits) -> Iterator[RawDocument]:
        path = source_path(source)
        if checked_size(path, limits) == 0:
            raise RagError("EMPTY_DOCUMENT", f"{path.name} is empty.")
        try:
            data = path.read_bytes()
        except OSError:
            raise RagError("INVALID_REQUEST", f"File cannot be read: {path.name}") from None
        if not self.sniff(data[:8192]):
            raise RagError("UNSUPPORTED_FORMAT", f"{path.name} looks binary, not text.", {"reason": "binary"})
        text = self._decode(data)
        if not text.strip():
            raise RagError("EMPTY_DOCUMENT", f"{path.name} contains no text.")
        if len(text) > limits.max_text_chars_per_document:
            raise RagError(
                "FILE_TOO_LARGE",
                f"{path.name} has {len(text)} characters; the limit is {limits.max_text_chars_per_document}.",
                {"reason": "text_chars", "max_text_chars_per_document": limits.max_text_chars_per_document},
            )
        yield RawDocument(doc_key=doc_key_for(path), title=path.name, parts=[RawPart(text, {})], metadata={})
