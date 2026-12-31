"""A symlink that leaves its directory gets the same code alone and inside a directory (issue #16)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.cli.test_cli import CORPUS, embed_calls, err, rag, write_config
from tests.fake_server import FakeServer

TEXT = "The kettle is on the second shelf of the pantry cupboard.\n" * 3


def codes(stdout: str) -> list[str]:
    return [f["error"]["code"] for f in json.loads(stdout)["failures"]]


def make(tmp_path: Path, target_name: str) -> tuple[Path, Path, Path]:
    """A directory with a link to a file outside it, the outside file, and a second copy of the link alone."""
    outside = tmp_path / "elsewhere" / target_name
    outside.parent.mkdir()
    outside.write_text(TEXT)
    box = tmp_path / "box"
    box.mkdir()
    link = box / "link_escape.txt"
    link.symlink_to(outside)
    return box, link, outside


@pytest.mark.parametrize("target_name", ["notes.txt", "hostname"])
def test_an_escaping_link_is_path_not_allowed_alone_and_inside_a_directory(tmp_path: Path, target_name: str) -> None:
    """QA: UNSUPPORTED_FORMAT alone (it was judged by the target's name) and PATH_NOT_ALLOWED in a directory."""
    box, link, _ = make(tmp_path, target_name)
    with FakeServer() as server:
        config = write_config(tmp_path, server.url)
        alone = rag(config, "ingest", str(link))
        inside = rag(config, "ingest", str(box))
        assert embed_calls(server) == 0  # nothing was read or embedded
    assert alone.exit_code == inside.exit_code == 3
    assert codes(alone.stdout) == codes(inside.stdout) == ["PATH_NOT_ALLOWED"]
    for result in (alone, inside):
        report: dict[str, Any] = json.loads(result.stdout)
        assert report["documents_ingested"] == 0 and report["chunks_upserted"] == 0


def test_the_failure_names_the_reason_and_not_the_target(tmp_path: Path) -> None:
    box, link, outside = make(tmp_path, "notes.txt")
    with FakeServer() as server:
        alone = rag(write_config(tmp_path, server.url), "ingest", str(link))
    failure = json.loads(alone.stdout)["failures"][0]["error"]
    assert "symlink escapes root" in failure["message"] and "link_escape.txt" in failure["message"]
    assert str(outside) not in failure["message"]


def test_a_link_to_a_file_in_its_own_directory_is_still_ingested_alone(tmp_path: Path) -> None:
    box = tmp_path / "box"
    box.mkdir()
    (box / "real.txt").write_text(TEXT)
    (box / "alias.txt").symlink_to(box / "real.txt")
    with FakeServer() as server:
        result = rag(write_config(tmp_path, server.url), "ingest", str(box / "alias.txt"))
    assert result.exit_code == 0 and json.loads(result.stdout)["documents_ingested"] == 1


def test_a_typed_directory_link_is_still_followed(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (real / "a.txt").write_text(TEXT)
    (tmp_path / "dirlink").symlink_to(real, target_is_directory=True)
    with FakeServer() as server:
        result = rag(write_config(tmp_path, server.url), "ingest", str(tmp_path / "dirlink"))
    assert result.exit_code == 0 and json.loads(result.stdout)["documents_ingested"] == 1


def test_a_plain_typed_file_is_unchanged(tmp_path: Path) -> None:
    (tmp_path / "plain.txt").write_text(TEXT)
    with FakeServer() as server:
        result = rag(write_config(tmp_path, server.url), "ingest", str(tmp_path / "plain.txt"))
    assert result.exit_code == 0 and json.loads(result.stdout)["documents_ingested"] == 1


def test_a_reset_with_a_link_into_data_dir_is_rejected_and_keeps_the_index(tmp_path: Path) -> None:
    """Review: the escape check came before the overlap check, so the link was a per-document failure and --reset
    still wiped the index. The overlap rule applies to a typed link's target too, before anything is reset."""
    with FakeServer() as server:
        config = write_config(tmp_path, server.url)
        assert rag(config, "ingest", str(CORPUS)).exit_code == 0
        embedded = embed_calls(server)
        planted = tmp_path / "data" / "planted.txt"
        planted.write_text(TEXT)
        link = tmp_path / "box" / "into_data.txt"
        link.parent.mkdir()
        link.symlink_to(planted)
        rejected = rag(config, "ingest", str(link), "--reset")
        assert rejected.exit_code == 2 and err(rejected)["code"] == "PATH_NOT_ALLOWED"
        assert "overlaps data_dir" in err(rejected)["message"]
        again = rag(config, "ingest", str(CORPUS))
        assert again.exit_code == 0 and json.loads(again.stdout)["documents_skipped"] == 3
        assert json.loads(again.stdout)["documents_ingested"] == 0
        assert embed_calls(server) == embedded, "the index survived: nothing needed re-embedding"
