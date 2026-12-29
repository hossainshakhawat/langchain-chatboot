"""PDF loader (pypdf). Text layer only: no OCR (decision D2)."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator

from pypdf import PdfReader

from agentic_rag.errors import RagError
from agentic_rag.ingestion.loaders.base import LoaderLimits, RawDocument, RawPart, Source
from agentic_rag.ingestion.loaders.common import checked_size, doc_key_for, source_path

logging.getLogger("pypdf").setLevel(logging.ERROR)


class PdfLoader:
    name = "pdf"
    extensions: tuple[str, ...] = (".pdf",)
    strong_sniff = True

    def __init__(self, password_env: str | None = None) -> None:
        self.password_env = password_env

    def sniff(self, head: bytes) -> bool:
        return b"%PDF-" in head[:1024]

    def load(self, source: Source, limits: LoaderLimits) -> Iterator[RawDocument]:
        path = source_path(source)
        if checked_size(path, limits) == 0:
            raise RagError("PDF_CORRUPT", f"{path.name} is an empty file.", {"reason": "empty"})
        try:
            yield self._read(path.name, source, limits)
        except RagError:
            raise
        except Exception:  # noqa: BLE001 - pypdf raises many types; only typed errors may escape a loader
            raise RagError(
                "PDF_CORRUPT", f"{path.name} could not be parsed as a PDF.", {"reason": "parse_error"}
            ) from None

    def _read(self, name: str, source: Source, limits: LoaderLimits) -> RawDocument:
        path = source_path(source)
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            password = os.environ.get(self.password_env, "") if self.password_env else ""
            if not password or not reader.decrypt(password):
                raise RagError("PDF_ENCRYPTED", f"{name} is encrypted and no valid password is configured.")
        pages = len(reader.pages)
        if pages > limits.max_pages:
            raise RagError(
                "TOO_MANY_PAGES",
                f"{name} has {pages} pages; the limit is {limits.max_pages}.",
                {"pages": pages, "max_pages": limits.max_pages},
            )
        parts: list[RawPart] = []
        total = 0
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            total += len(text)
            if total > limits.max_text_chars_per_document:
                raise RagError(
                    "FILE_TOO_LARGE",
                    f"{name} exceeds {limits.max_text_chars_per_document} characters of text.",
                    {"reason": "text_chars"},
                )
            parts.append(RawPart(text, {"page": number}))
        if not parts:
            raise RagError(
                "NO_TEXT_LAYER",
                f"{name} has {pages} page(s) and no text layer (image-only or scanned). OCR is out of scope.",
                {"pages": pages},
            )
        return RawDocument(doc_key=doc_key_for(path), title=name, parts=parts, metadata={"pages": pages})
