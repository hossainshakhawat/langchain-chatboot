"""M1.6: any other format (row F5): LangChain adapter and config-listed plugins."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_rag.config.schema import IngestConfig
from agentic_rag.errors import RagError
from agentic_rag.ingestion.loaders.base import DocumentLoader, LoaderLimits, Source
from agentic_rag.ingestion.loaders.langchain_adapter import LangChainLoaderAdapter
from agentic_rag.ingestion.registry import default_registry
from tests.plugin_fixtures import FakeXyzBaseLoader

LIMITS = LoaderLimits(max_file_bytes=10_000, max_text_chars_per_document=10_000, max_pages=10, timeout_s=5)


def make_adapter() -> LangChainLoaderAdapter:
    return LangChainLoaderAdapter("fakexyz", (".xyz",), lambda path: FakeXyzBaseLoader(path))


def test_adapter_wraps_a_base_loader_into_one_raw_document(tmp_path: Path) -> None:
    path = tmp_path / "a.xyz"
    path.write_text("first line\n\nsecond line\n")
    adapter = make_adapter()
    assert isinstance(adapter, DocumentLoader)
    (doc,) = adapter.load(Source(kind="path", uri="x", path=path), LIMITS)
    assert [p.text for p in doc.parts] == ["first line", "second line"]
    assert doc.doc_key == path.resolve().as_uri() and doc.title == "a.xyz"
    assert [p.locator for p in doc.parts] == [{"page": 0}, {"page": 2}]


def test_adapter_empty_output_is_empty_document(tmp_path: Path) -> None:
    path = tmp_path / "a.xyz"
    path.write_text("\n \n")
    with pytest.raises(RagError) as info:
        list(make_adapter().load(Source(kind="path", uri="x", path=path), LIMITS))
    assert info.value.code == "EMPTY_DOCUMENT"


def test_adapter_failures_become_typed_errors_without_leaking_messages(tmp_path: Path) -> None:
    class Exploding(FakeXyzBaseLoader):
        def lazy_load(self):  # type: ignore[no-untyped-def]
            raise RuntimeError("secret internal text")
            yield  # pragma: no cover

    path = tmp_path / "a.xyz"
    path.write_text("x")
    adapter = LangChainLoaderAdapter("boom", (".xyz",), lambda p: Exploding(p))
    with pytest.raises(RagError) as info:
        list(adapter.load(Source(kind="path", uri="x", path=path), LIMITS))
    assert info.value.code == "UNSUPPORTED_FORMAT" and "secret internal text" not in str(info.value.payload())


def test_config_plugin_loaded(tmp_path: Path) -> None:
    cfg = IngestConfig(plugins=["tests.plugin_fixtures:XyzLoader"])
    registry = default_registry(cfg)
    path = tmp_path / "data.xyz"
    path.write_text("XYZ:alpha\nbeta\n")
    loader = registry.resolve(path)
    assert loader.name == "xyz"
    (doc,) = loader.load(Source(kind="path", uri="x", path=path), LIMITS)
    assert [p.text for p in doc.parts] == ["alpha", "beta"]


def test_plugin_that_does_not_implement_the_interface_is_config_invalid() -> None:
    for bad in ("tests.plugin_fixtures:NotALoader", "no.such.module:X", "badformat", "tests.plugin_fixtures:Missing"):
        with pytest.raises(RagError) as info:
            default_registry(IngestConfig(plugins=[bad]))
        assert info.value.code == "CONFIG_INVALID" and info.value.details["field"] == "ingest.plugins"
