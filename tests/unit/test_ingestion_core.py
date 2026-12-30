"""M1.3: stable IDs, path security, splitting (rows X2, X9, F8, F19)."""

from __future__ import annotations

import hashlib
import stat
from pathlib import Path
from typing import Any

import pytest

from agentic_rag.config.schema import ChunkingConfig, IngestConfig
from agentic_rag.errors import RagError
from agentic_rag.ingestion.ids import chunk_id, doc_id
from agentic_rag.ingestion.loaders.base import RawDocument, RawPart
from agentic_rag.ingestion.security import (
    check_no_overlap,
    discover_files,
    ensure_data_dir,
    resolve_under_roots,
)
from agentic_rag.ingestion.splitting import split_document


def code_of(fn) -> str:  # type: ignore[no-untyped-def]
    with pytest.raises(RagError) as info:
        fn()
    return info.value.code


# ---------------------------------------------------------------- ids


def test_doc_id_is_sha256_prefix_of_doc_key() -> None:
    assert doc_id("file:///a.txt") == hashlib.sha256(b"file:///a.txt").hexdigest()[:16]
    assert doc_id("a") != doc_id("b")


def test_chunk_id_format_and_determinism() -> None:
    did = doc_id("k")
    cid = chunk_id(did, 3, "hello")
    assert cid == f"{did}-00003-{hashlib.sha256(b'hello').hexdigest()[:12]}"
    assert cid == chunk_id(did, 3, "hello")
    assert cid != chunk_id(did, 3, "hellp") and cid != chunk_id(did, 4, "hello")


# ---------------------------------------------------------------- data dir and paths


def test_data_dir_permissions_0700(tmp_path: Path) -> None:
    target = tmp_path / "data" / "nested"
    ensure_data_dir(target)
    assert stat.S_IMODE(target.stat().st_mode) == 0o700


def test_existing_data_dir_is_not_chmodded_but_a_loose_mode_is_warned_about(tmp_path: Path) -> None:
    """PR2 review 5: pointing data_dir at a shared directory must not silently change its permissions."""
    import structlog

    target = tmp_path / "d"
    target.mkdir(mode=0o755)
    target.chmod(0o755)
    with structlog.testing.capture_logs() as logs:
        ensure_data_dir(target)
    assert stat.S_IMODE(target.stat().st_mode) == 0o755
    assert any(e["event"] == "data_dir_permissions_open" and e["log_level"] == "warning" for e in logs)
    tight = tmp_path / "t"
    tight.mkdir(mode=0o700)
    with structlog.testing.capture_logs() as quiet:
        ensure_data_dir(tight)
    assert not any(e["event"] == "data_dir_permissions_open" for e in quiet)


def test_unwritable_data_dir_is_config_invalid_not_a_traceback(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    for bad in (blocker / "sub", Path("/proc/x/y")):  # parent is a file / a directory that cannot be created
        with pytest.raises(RagError) as info:
            ensure_data_dir(bad)
        assert info.value.code == "CONFIG_INVALID" and info.value.details["field"] == "app.data_dir"


def test_unreadable_subdirectory_is_a_per_path_failure_not_an_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR2 review 2: iterdir() raising PermissionError used to kill the whole ingest (CLI exit 1, HTTP 500)."""
    root = tmp_path / "root"
    (root / "locked").mkdir(parents=True)
    (root / "ok.txt").write_text("fine\n")
    (root / "locked" / "hidden.txt").write_text("never read\n")
    original = Path.iterdir

    def iterdir(self: Path) -> Any:
        if self.name == "locked":
            raise PermissionError(13, "Permission denied", str(self))
        return original(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    files, failures = discover_files(root, IngestConfig(), trusted_root=root)
    assert [f.name for f in files] == ["ok.txt"]
    assert len(failures) == 1 and failures[0].code == "PATH_NOT_ALLOWED"
    assert failures[0].details["reason"] == "unreadable directory"


@pytest.mark.parametrize("failing", ["stat", "is_dir", "is_file", "resolve"])
def test_any_oserror_on_an_entry_is_a_per_path_failure_and_the_walk_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    """QA R4 N6: a directory with mode 0444 lists fine but stat() of its entries raises PermissionError, which used
    to abort the whole ingest (CLI exit 1, HTTP 500). Simulated because the sandbox may run as root."""
    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    (root / "ok.txt").write_text("fine\n")
    (root / "sub" / "inner.md").write_text("never read\n")
    (root / "later.txt").write_text("also fine\n")
    original = getattr(Path, failing)

    def denied(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "inner.md" or (failing == "resolve" and self.parent.name == "sub"):
            raise PermissionError(13, "Permission denied", str(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, failing, denied)
    files, failures = discover_files(root, IngestConfig(), trusted_root=root)
    assert sorted(f.name for f in files) == ["later.txt", "ok.txt"]
    assert len(failures) == 1 and failures[0].code == "PATH_NOT_ALLOWED"
    assert failures[0].details["reason"] in {"unreadable path", "unreadable directory"}
    assert failures[0].details["path"].endswith("inner.md") or failures[0].details["path"].endswith("sub")


@pytest.mark.skipif(hasattr(__import__("os"), "geteuid") and __import__("os").geteuid() == 0, reason="root ignores chmod")
def test_real_mode_0444_directory_is_a_per_path_failure(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    (root / "ok.txt").write_text("fine\n")
    (root / "sub" / "inner.md").write_text("x\n")
    (root / "sub").chmod(0o444)
    try:
        files, failures = discover_files(root, IngestConfig(), trusted_root=root)
    finally:
        (root / "sub").chmod(0o755)
    assert [f.name for f in files] == ["ok.txt"] and len(failures) == 1


def test_unreadable_top_level_path_is_a_failure_not_an_abort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "root"
    root.mkdir()
    original = Path.is_file

    def denied(self: Path) -> bool:
        if self == root:
            raise PermissionError(13, "Permission denied", str(self))
        return original(self)

    monkeypatch.setattr(Path, "is_file", denied)
    files, failures = discover_files(root, IngestConfig(), trusted_root=root)
    assert files == [] and [f.code for f in failures] == ["PATH_NOT_ALLOWED"]


def test_outside_roots_answer_does_not_depend_on_existence(tmp_path: Path) -> None:
    """PR2 review 3: 403 for an existing outside path but 404 for a missing one is a filesystem probe."""
    root = tmp_path / "root"
    root.mkdir()
    existing = tmp_path / "outside.txt"
    existing.write_text("x")
    codes = {
        code_of(lambda p=p: resolve_under_roots(p, [root]))  # type: ignore[misc]
        for p in (existing, tmp_path / "nope.txt", Path("/etc/passwd"), Path("/etc/nope"), root / ".." / "nope")
    }
    assert codes == {"PATH_NOT_ALLOWED"}
    assert code_of(lambda: resolve_under_roots(root / "missing.txt", [root])) == "NOT_FOUND"  # inside: reported


def test_symlink_inside_the_root_pointing_outside_is_403_even_when_the_target_is_missing(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "dangling").symlink_to(tmp_path / "missing-target")
    (root / "escape").symlink_to(tmp_path)
    assert code_of(lambda: resolve_under_roots(root / "dangling", [root])) == "PATH_NOT_ALLOWED"
    assert code_of(lambda: resolve_under_roots(root / "escape", [root])) == "PATH_NOT_ALLOWED"


def test_path_traversal_rejected(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "outside.txt").write_text("x")
    (root / "ok.txt").write_text("x")
    assert resolve_under_roots(root / "ok.txt", [root]) == (root / "ok.txt").resolve()
    assert code_of(lambda: resolve_under_roots(root / ".." / "outside.txt", [root])) == "PATH_NOT_ALLOWED"
    assert code_of(lambda: resolve_under_roots(tmp_path / "outside.txt", [root])) == "PATH_NOT_ALLOWED"


def test_nul_byte_path_is_a_typed_rejection_not_a_crash(tmp_path: Path) -> None:
    """QA B1: ``resolve`` raises ValueError on an embedded NUL; callers must see PATH_NOT_ALLOWED."""
    root = tmp_path / "root"
    root.mkdir()
    assert code_of(lambda: resolve_under_roots(root / "a\x00b", [root])) == "PATH_NOT_ALLOWED"
    assert code_of(lambda: resolve_under_roots(Path("a\x00b"), [root])) == "PATH_NOT_ALLOWED"


def test_missing_path_is_not_found(tmp_path: Path) -> None:
    assert code_of(lambda: resolve_under_roots(tmp_path / "missing", [tmp_path])) == "NOT_FOUND"


def test_error_details_name_no_file_contents(tmp_path: Path) -> None:
    (tmp_path / "o.txt").write_text("secret")
    with pytest.raises(RagError) as info:
        resolve_under_roots(tmp_path / "o.txt", [tmp_path / "elsewhere"])
    assert "secret" not in str(info.value.payload())


def make_tree(tmp_path: Path) -> tuple[Path, Path]:
    named = tmp_path / "named"
    named.mkdir()
    (named / "a.txt").write_text("a")
    (named / "sub").mkdir()
    (named / "sub" / "b.md").write_text("b")
    (named / ".hidden.txt").write_text("h")
    outside = tmp_path / "outside.txt"
    outside.write_text("o")
    return named, outside


def test_named_path_is_trusted_but_symlink_escape_rejected(tmp_path: Path) -> None:
    named, outside = make_tree(tmp_path)
    (named / "link.txt").symlink_to(outside)
    cfg = IngestConfig(follow_symlinks=True)
    files, failures = discover_files(named, cfg, trusted_root=named)
    assert sorted(p.name for p in files) == ["a.txt", "b.md"]
    assert [f.code for f in failures] == ["PATH_NOT_ALLOWED"]
    # the named directory itself is trusted even though it is not under allowed_roots
    assert resolve_under_roots(named / "a.txt", [named]).name == "a.txt"


def test_symlinks_are_not_followed_by_default(tmp_path: Path) -> None:
    named, outside = make_tree(tmp_path)
    (named / "inner.txt").symlink_to(named / "a.txt")
    (named / "link.txt").symlink_to(outside)
    files, failures = discover_files(named, IngestConfig(), trusted_root=named)
    assert sorted(p.name for p in files) == ["a.txt", "b.md"]
    assert [f.code for f in failures] == ["PATH_NOT_ALLOWED"]  # the escaping link is reported, not read


def test_discovery_applies_globs_and_recursion(tmp_path: Path) -> None:
    named, _ = make_tree(tmp_path)
    flat, _ = discover_files(named, IngestConfig(recursive=False), trusted_root=named)
    assert [p.name for p in flat] == ["a.txt"]
    only_md, _ = discover_files(named, IngestConfig(include_globs=["**/*.md"]), trusted_root=named)
    assert [p.name for p in only_md] == ["b.md"]  # hidden files are excluded by default


def test_discovery_of_a_single_file(tmp_path: Path) -> None:
    named, _ = make_tree(tmp_path)
    files, failures = discover_files(named / "a.txt", IngestConfig(), trusted_root=named)
    assert [p.name for p in files] == ["a.txt"] and failures == []


def test_named_path_containing_or_inside_data_dir_rejected(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "inner").mkdir()
    for source in (tmp_path, data_dir, data_dir / "inner"):
        assert code_of(lambda s=source: check_no_overlap(s, data_dir)) == "PATH_NOT_ALLOWED"  # type: ignore[misc]
    other = tmp_path / "docs"
    other.mkdir()
    check_no_overlap(other, data_dir)


# ---------------------------------------------------------------- splitting


def meta_doc(text: str, *, parts: list[RawPart] | None = None) -> RawDocument:
    return RawDocument(doc_key="file:///d.txt", title="d.txt", parts=parts or [RawPart(text)], metadata={})


def split(doc: RawDocument, size: int = 100, overlap: int = 20, **kw: int) -> list:  # type: ignore[type-arg]
    chunking = ChunkingConfig(chunk_size=size, chunk_overlap=overlap, min_chunk_chars=kw.pop("min_chunk_chars", 0))
    return split_document(
        doc,
        chunking=chunking,
        source_uri="file:///d.txt",
        source_kind="path",
        loader="text",
        ingested_at="2026-12-29T00:00:00+00:00",
        max_chunks=kw.pop("max_chunks", 10_000),
    )


def test_no_chunk_exceeds_chunk_size() -> None:
    text = " ".join(f"word{i}" for i in range(2000))
    chunks = split(meta_doc(text), size=200, overlap=40)
    assert len(chunks) > 10
    assert max(len(c.text) for c in chunks) <= 200


def test_chunks_never_span_pages_and_carry_page_locator() -> None:
    parts = [RawPart("alpha " * 60, {"page": 1}), RawPart("beta " * 60, {"page": 2})]
    chunks = split(meta_doc("", parts=parts), size=100, overlap=10)
    assert {c.metadata["page"] for c in chunks} == {1, 2}
    for c in chunks:
        assert ("alpha" in c.text) != ("beta" in c.text), "a chunk spans two pages"
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_row_locator_and_metadata_are_scalars_without_none() -> None:
    doc = RawDocument("hf://x", "row", [RawPart("some row text " * 10, {"row": 7})], {"label": "pos", "n": 3})
    chunks = split(doc)
    meta = chunks[0].metadata
    assert meta["row"] == 7 and "page" not in meta and meta["label"] == "pos"
    for chunk in chunks:
        assert all(isinstance(v, str | int | float | bool) for v in chunk.metadata.values())
    expected = {"doc_id", "chunk_id", "chunk_index", "source_uri", "source_kind", "title", "loader", "ingested_at"}
    assert expected <= set(meta)


def test_chunk_ids_are_stable_and_text_derived() -> None:
    text = "stable text " * 40
    first, second = split(meta_doc(text)), split(meta_doc(text))
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert first[0].chunk_id == chunk_id(doc_id("file:///d.txt"), 0, first[0].text)
    assert [c.chunk_id for c in split(meta_doc(text + "extra change"))] != [c.chunk_id for c in first]


def test_start_index_recorded_when_enabled() -> None:
    chunks = split(meta_doc("0123456789 " * 30))
    assert chunks[0].metadata["start_index"] == 0
    assert all(isinstance(c.metadata["start_index"], int) for c in chunks)


def test_no_separator_single_long_line_still_splits() -> None:
    chunks = split(meta_doc("x" * 5000), size=100, overlap=10)
    assert len(chunks) >= 50 and max(len(c.text) for c in chunks) <= 100


def test_emoji_text_splits_without_broken_characters() -> None:
    chunks = split(meta_doc("😀" * 1000 + "é" * 500), size=100, overlap=10)
    for c in chunks:
        c.text.encode("utf-8")  # raises on a lone surrogate
        assert len(c.text) <= 100


def test_tiny_fragments_are_dropped_but_a_short_document_is_kept() -> None:
    long_then_tail = "a" * 98 + "\n\n" + "tail"
    kept = split(meta_doc(long_then_tail), size=100, overlap=0, min_chunk_chars=10)
    assert all(len(c.text) >= 10 for c in kept)
    short = split(meta_doc("hi"), size=100, overlap=0, min_chunk_chars=50)
    assert [c.text for c in short] == ["hi"]


def test_too_many_chunks_fails_the_document() -> None:
    assert code_of(lambda: split(meta_doc("word " * 2000), size=100, overlap=0, max_chunks=5)) == "TOO_MANY_CHUNKS"


def test_blank_parts_produce_no_chunks() -> None:
    assert split(meta_doc("", parts=[RawPart("   \n\n  ", {"page": 1})])) == []
