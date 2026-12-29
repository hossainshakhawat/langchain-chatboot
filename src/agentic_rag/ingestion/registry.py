"""Loader registry. Order: explicit name, extension, magic-byte sniff, then the unknown-format policy."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from agentic_rag.config.rules import import_plugin_class
from agentic_rag.config.schema import IngestConfig
from agentic_rag.errors import RagError
from agentic_rag.ingestion.loaders.base import DocumentLoader
from agentic_rag.ingestion.loaders.pdf import PdfLoader
from agentic_rag.ingestion.loaders.text import TextLoader


class LoaderRegistry:
    def __init__(self, loaders: Sequence[DocumentLoader] = ()) -> None:
        self._loaders: list[DocumentLoader] = list(loaders)

    def register(self, loader: DocumentLoader) -> None:
        self._loaders.append(loader)

    def names(self) -> list[str]:
        return [loader.name for loader in self._loaders]

    def supported_extensions(self) -> list[str]:
        return sorted({ext for loader in self._loaders for ext in loader.extensions})

    def _unsupported(self, path: Path, reason: str) -> RagError:
        supported = self.supported_extensions()
        return RagError(
            "UNSUPPORTED_FORMAT",
            f"{path.name}: unsupported format ({reason}). Supported extensions: {', '.join(supported)}.",
            {"reason": reason, "supported": supported},
        )

    def get(self, name: str) -> DocumentLoader | None:
        return next((loader for loader in self._loaders if loader.name == name), None)

    def resolve(self, path: Path, explicit: str | None = None) -> DocumentLoader:
        if explicit:
            loader = self.get(explicit)
            if loader is None:
                raise RagError(
                    "UNSUPPORTED_FORMAT",
                    f"Unknown loader {explicit!r}. Available: {', '.join(self.names())}.",
                    {"reason": "unknown_loader", "supported": self.supported_extensions()},
                )
            return loader
        try:
            with path.open("rb") as handle:
                head = handle.read(8192)
        except FileNotFoundError:
            raise RagError("NOT_FOUND", f"File does not exist: {path.name}", {"path": str(path)}) from None
        except OSError:  # PermissionError and friends: the file is there but this process may not read it
            raise RagError(
                "PATH_NOT_ALLOWED",
                f"Path is not allowed (unreadable file): {path.name}",
                {"reason": "unreadable file", "path": str(path)},
            ) from None
        extension = path.suffix.lower()
        by_extension = next((ld for ld in self._loaders if extension in ld.extensions), None)
        if by_extension is not None:
            if not by_extension.sniff(head):
                raise self._unsupported(path, "extension_content_mismatch")
            return by_extension
        for loader in self._loaders:  # unknown extension: only formats with real magic bytes are recognised
            if getattr(loader, "strong_sniff", False) and loader.sniff(head):
                return loader
        raise self._unsupported(path, "unknown_extension")


def default_registry(cfg: IngestConfig) -> LoaderRegistry:
    registry = LoaderRegistry(
        [
            TextLoader(cfg.loaders.text.encodings),
            PdfLoader(cfg.loaders.pdf.password_env),
        ]
    )
    for plugin in cfg.plugins:  # built-ins win an extension clash: plugins cover everything else
        try:
            registry.register(import_plugin_class(plugin)())
        except RagError:
            raise
        except Exception:  # noqa: BLE001 - a plugin constructor may raise anything
            raise RagError(
                "CONFIG_INVALID", f"Plugin {plugin!r} could not be created.", {"field": "ingest.plugins"}
            ) from None
    return registry
