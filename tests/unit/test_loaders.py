"""M1.4: text/Markdown and PDF loaders, registry (rows F1-F4, X3)."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from agentic_rag.config.schema import IngestConfig
from agentic_rag.errors import RagError
from agentic_rag.ingestion.loaders.base import DocumentLoader, LoaderLimits, Source
from agentic_rag.ingestion.loaders.pdf import PdfLoader
from agentic_rag.ingestion.loaders.text import TextLoader
from agentic_rag.ingestion.registry import LoaderRegistry, default_registry
from tests import pdf_fixtures as fx

LIMITS = LoaderLimits(max_file_bytes=1_000_000, max_text_chars_per_document=100_000, max_pages=50, timeout_s=30)


def src(path: Path, **kw: object) -> Source:
    return Source(kind="path", uri=path.resolve().as_uri(), path=path, trusted_root=path.parent, **kw)  # type: ignore[arg-type]


def load_one(loader: DocumentLoader, path: Path, limits: LoaderLimits = LIMITS):  # type: ignore[no-untyped-def]
    return list(loader.load(src(path), limits))


def code_of(fn) -> str:  # type: ignore[no-untyped-def]
    with pytest.raises(RagError) as info:
        fn()
    return info.value.code


# ---------------------------------------------------------------- text


def test_text_loader_reads_utf8_and_markdown_stays_raw(tmp_path: Path) -> None:
    md = tmp_path / "n.md"
    md.write_text("# Title\n\nSome *emphasis* and `code`.\n", encoding="utf-8")
    (doc,) = load_one(TextLoader(), md)
    assert doc.parts[0].text == "# Title\n\nSome *emphasis* and `code`.\n"
    assert doc.title == "n.md" and doc.doc_key == md.resolve().as_uri()
    assert doc.parts[0].locator == {}


def test_text_loader_handles_bom_and_utf16(tmp_path: Path) -> None:
    sig = tmp_path / "a.txt"
    sig.write_bytes("héllo wörld".encode("utf-8-sig"))
    assert load_one(TextLoader(), sig)[0].parts[0].text == "héllo wörld"
    u16 = tmp_path / "b.txt"
    u16.write_bytes("héllo utf16".encode("utf-16"))  # includes a BOM
    assert load_one(TextLoader(), u16)[0].parts[0].text == "héllo utf16"


def test_text_loader_empty_file(tmp_path: Path) -> None:
    empty = tmp_path / "e.txt"
    empty.write_bytes(b"")
    assert code_of(lambda: load_one(TextLoader(), empty)) == "EMPTY_DOCUMENT"
    blank = tmp_path / "b.txt"
    blank.write_text("  \n\n ")
    assert code_of(lambda: load_one(TextLoader(), blank)) == "EMPTY_DOCUMENT"


def test_text_loader_rejects_binary_with_txt_extension(tmp_path: Path) -> None:
    binary = tmp_path / "b.txt"
    binary.write_bytes(bytes(range(256)) * 4)
    assert code_of(lambda: load_one(TextLoader(), binary)) == "UNSUPPORTED_FORMAT"


def test_text_loader_bad_encoding(tmp_path: Path) -> None:
    latin = tmp_path / "l.txt"
    latin.write_bytes("café au lait".encode("latin-1"))
    assert code_of(lambda: load_one(TextLoader(), latin)) == "ENCODING_ERROR"


def test_text_loader_enforces_size_limits(tmp_path: Path) -> None:
    big = tmp_path / "big.txt"
    big.write_text("word " * 100)
    tiny = LoaderLimits(max_file_bytes=50, max_text_chars_per_document=100_000, max_pages=5, timeout_s=5)
    assert code_of(lambda: load_one(TextLoader(), big, tiny)) == "FILE_TOO_LARGE"
    few_chars = LoaderLimits(max_file_bytes=10_000, max_text_chars_per_document=20, max_pages=5, timeout_s=5)
    assert code_of(lambda: load_one(TextLoader(), big, few_chars)) == "FILE_TOO_LARGE"


def test_unreadable_file_is_a_permission_style_failure_not_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA R4 N7: a file the process cannot read (mode 000) was reported as NOT_FOUND."""
    import os

    target = tmp_path / "locked.txt"
    target.write_text("hello\n")
    original = Path.open

    def denied(self: Path, *args: object, **kwargs: object) -> object:
        if self.name == "locked.txt":
            raise PermissionError(13, "Permission denied", str(self))
        return original(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "open", denied)
    with pytest.raises(RagError) as simulated:
        registry().resolve(target)
    assert simulated.value.code == "PATH_NOT_ALLOWED" and simulated.value.details["reason"] == "unreadable file"
    monkeypatch.undo()
    with pytest.raises(RagError) as missing:
        registry().resolve(tmp_path / "ghost.txt")
    assert missing.value.code == "NOT_FOUND"
    if os.geteuid() != 0:  # the real thing, where chmod is honoured
        target.chmod(0)
        try:
            with pytest.raises(RagError) as real:
                registry().resolve(target)
        finally:
            target.chmod(0o644)
        assert real.value.code == "PATH_NOT_ALLOWED"


def test_text_loader_only_raises_typed_errors_for_missing_file(tmp_path: Path) -> None:
    assert code_of(lambda: load_one(TextLoader(), tmp_path / "gone.txt")) == "NOT_FOUND"


# ---------------------------------------------------------------- pdf


def test_pdf_pages_are_one_based_and_empty_pages_skipped(tmp_path: Path) -> None:
    path = fx.make_good_pdf(tmp_path / "g.pdf", [["first page text here"], [], ["third page text"]])
    (doc,) = load_one(PdfLoader(), path)
    assert [p.locator for p in doc.parts] == [{"page": 1}, {"page": 3}]
    assert "first page text" in doc.parts[0].text and "third page" in doc.parts[1].text
    assert doc.title == "g.pdf"


def test_pdf_good_fixture_has_three_pages(tmp_path: Path) -> None:
    (doc,) = load_one(PdfLoader(), fx.make_good_pdf(tmp_path / "g.pdf"))
    assert [p.locator["page"] for p in doc.parts] == [1, 2, 3]
    assert "cooling pump" in doc.parts[0].text


def test_pdf_empty_file(tmp_path: Path) -> None:
    assert code_of(lambda: load_one(PdfLoader(), fx.make_empty_file(tmp_path / "e.pdf"))) == "PDF_CORRUPT"


def test_pdf_corrupt_truncated(tmp_path: Path) -> None:
    assert code_of(lambda: load_one(PdfLoader(), fx.make_truncated_pdf(tmp_path / "t.pdf"))) == "PDF_CORRUPT"
    assert code_of(lambda: load_one(PdfLoader(), fx.make_garbage_pdf(tmp_path / "g.pdf"))) == "PDF_CORRUPT"


def test_pdf_no_text_layer(tmp_path: Path) -> None:
    with pytest.raises(RagError) as info:
        load_one(PdfLoader(), fx.make_image_only_pdf(tmp_path / "scan.pdf", pages=3))
    assert info.value.code == "NO_TEXT_LAYER"
    assert info.value.details["pages"] == 3
    assert "OCR" in info.value.message


def test_pdf_encrypted(tmp_path: Path) -> None:
    path = fx.make_encrypted_pdf(tmp_path / "enc.pdf", "fixture-password")
    assert code_of(lambda: load_one(PdfLoader(), path)) == "PDF_ENCRYPTED"


def test_pdf_encrypted_opens_with_password_from_named_env_var(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = fx.make_encrypted_pdf(tmp_path / "enc.pdf", "fixture-password")
    monkeypatch.setenv("PDF_PW_FOR_TEST", "fixture-password")
    (doc,) = load_one(PdfLoader(password_env="PDF_PW_FOR_TEST"), path)
    assert "cooling pump" in doc.parts[0].text
    monkeypatch.setenv("PDF_PW_FOR_TEST", "wrong")
    assert code_of(lambda: load_one(PdfLoader(password_env="PDF_PW_FOR_TEST"), path)) == "PDF_ENCRYPTED"


def test_pdf_too_many_pages(tmp_path: Path) -> None:
    path = fx.make_good_pdf(tmp_path / "g.pdf", [[f"page {i}"] for i in range(6)])
    limits = LoaderLimits(max_file_bytes=1_000_000, max_text_chars_per_document=100_000, max_pages=5, timeout_s=5)
    assert code_of(lambda: load_one(PdfLoader(), path, limits)) == "TOO_MANY_PAGES"


def test_pdf_file_too_large_is_rejected_before_parsing(tmp_path: Path) -> None:
    path = fx.make_good_pdf(tmp_path / "g.pdf")
    limits = LoaderLimits(max_file_bytes=100, max_text_chars_per_document=100_000, max_pages=5, timeout_s=5)
    assert code_of(lambda: load_one(PdfLoader(), path, limits)) == "FILE_TOO_LARGE"


# ---------------------------------------------------------------- registry


def registry() -> LoaderRegistry:
    return default_registry(IngestConfig())


def test_registry_picks_loader_by_extension(tmp_path: Path) -> None:
    reg = registry()
    for name, expected in (("a.txt", "text"), ("a.md", "text"), ("a.markdown", "text"), ("a.PDF", "pdf")):
        path = tmp_path / name
        (fx.make_good_pdf(path) if name.lower().endswith("pdf") else path.write_text("hello world"))
        assert reg.resolve(path).name == expected


def test_explicit_loader_name_wins(tmp_path: Path) -> None:
    path = tmp_path / "notes.dat"
    path.write_text("plain words")
    assert registry().resolve(path, explicit="text").name == "text"
    assert code_of(lambda: registry().resolve(path, explicit="nope")) == "UNSUPPORTED_FORMAT"


def test_unknown_policy_fail(tmp_path: Path) -> None:
    path = tmp_path / "x.xyz"
    path.write_text("whatever")
    with pytest.raises(RagError) as info:
        registry().resolve(path)
    assert info.value.code == "UNSUPPORTED_FORMAT"
    assert ".pdf" in info.value.details["supported"] and ".txt" in info.value.details["supported"]
    assert ".txt" in info.value.message


def test_extension_content_mismatch_fails(tmp_path: Path) -> None:
    with pytest.raises(RagError) as info:
        registry().resolve(fx.make_png_named_pdf(tmp_path / "fake.pdf"))
    assert info.value.code == "UNSUPPORTED_FORMAT"
    assert info.value.details["reason"] == "extension_content_mismatch"


def test_pdf_magic_bytes_without_extension_are_recognised(tmp_path: Path) -> None:
    path = fx.make_good_pdf(tmp_path / "noext")
    assert registry().resolve(path).name == "pdf"


def test_plain_text_with_unknown_extension_is_not_guessed(tmp_path: Path) -> None:
    path = tmp_path / "x.unknown"
    path.write_text("readable text")
    assert code_of(lambda: registry().resolve(path)) == "UNSUPPORTED_FORMAT"


def test_registry_can_register_extra_loaders(tmp_path: Path) -> None:
    class XyzLoader:
        name = "xyz"
        extensions = (".xyz",)

        def sniff(self, head: bytes) -> bool:
            return True

        def load(self, source: Source, limits: LoaderLimits):  # type: ignore[no-untyped-def]
            return iter(())

    reg = registry()
    reg.register(XyzLoader())
    path = tmp_path / "a.xyz"
    path.write_text("x")
    assert reg.resolve(path).name == "xyz"
    assert ".xyz" in reg.supported_extensions()


def test_loaders_satisfy_the_protocol() -> None:
    assert isinstance(TextLoader(), DocumentLoader) and isinstance(PdfLoader(), DocumentLoader)


def test_parsing_does_not_hang_on_tiny_inputs(tmp_path: Path) -> None:
    started = time.monotonic()
    code_of(lambda: load_one(PdfLoader(), fx.make_garbage_pdf(tmp_path / "g.pdf")))
    assert time.monotonic() - started < 5
