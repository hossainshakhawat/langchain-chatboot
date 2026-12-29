"""QA R5 N10: the store (Chroma) opens and creates files in data_dir too; every OSError there is CONFIG_INVALID (exit 2).

Real chmod tests run when the process is not root; the monkeypatched simulations run everywhere and fail for the
right reason (the exception is raised inside ``ChromaChunkStore.__init__``).
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import chromadb
import pytest
import yaml
from typer.testing import CliRunner

from agentic_rag.cli import app
from agentic_rag.errors import RagError
from agentic_rag.store.chroma import ChromaChunkStore
from tests.fakes import config_dict

runner = CliRunner()
CORPUS = Path(__file__).resolve().parents[1] / "fixtures" / "corpus"
EXTRA = {"serve": [], "ingest": [str(CORPUS)], "query": ["anything?"]}


def config_for(tmp_path: Path, data_dir: Path) -> Path:
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(config_dict(app={"data_dir": str(data_dir)})))
    return path


def assert_typed(result: Any, label: str) -> None:
    assert result.exit_code == 2, (label, result.exit_code, result.output, repr(result.exception))
    assert "Traceback" not in result.output, label
    error = json.loads(result.stderr.strip().splitlines()[-1])["error"]
    assert error["code"] == "CONFIG_INVALID" and error["details"]["field"] == "app.data_dir", (label, error)


@pytest.mark.parametrize("command", ["serve", "ingest", "query"])
@pytest.mark.parametrize("failure", ["mkdir", "client_oserror", "client_sqlite", "client_chroma", "collection_oserror"])
def test_simulated_store_failures_are_config_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, failure: str
) -> None:
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: pytest.fail("serve must not start"))
    data_dir = tmp_path / "data"
    real_mkdir = Path.mkdir

    def mkdir(self: Path, *a: Any, **k: Any) -> None:
        if self.name == "chroma":
            raise PermissionError(13, "Permission denied", str(self))
        real_mkdir(self, *a, **k)

    if failure == "mkdir":
        monkeypatch.setattr(Path, "mkdir", mkdir)
    elif failure in {"client_oserror", "client_sqlite", "client_chroma"}:

        def raising(*a: Any, **k: Any) -> Any:
            if failure == "client_oserror":
                raise PermissionError(13, "Permission denied")
            if failure == "client_chroma":
                raise chromadb.errors.InternalError("error returned from database: (code: 14) unable to open database file")
            raise sqlite3.OperationalError("unable to open database file")

        monkeypatch.setattr("agentic_rag.store.chroma.chromadb.PersistentClient", raising)
    else:  # the collection open fails after the client exists
        monkeypatch.setattr(ChromaChunkStore, "_open", lambda self: (_ for _ in ()).throw(OSError(30, "Read-only")))
    result = runner.invoke(app, ["--config", str(config_for(tmp_path, data_dir)), "--json", command, *EXTRA[command]])
    assert_typed(result, f"{command}/{failure}")


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores chmod")
@pytest.mark.parametrize("command", ["serve", "ingest", "query"])
def test_real_mode_0500_data_dir_is_config_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: pytest.fail("serve must not start"))
    data_dir = tmp_path / "d"
    data_dir.mkdir()
    data_dir.chmod(0o500)
    try:
        result = runner.invoke(
            app, ["--config", str(config_for(tmp_path, data_dir)), "--json", command, *EXTRA[command]]
        )
    finally:
        data_dir.chmod(0o700)
    assert_typed(result, f"{command}/real 0500")


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores chmod")
def test_real_read_only_chroma_directory_is_config_invalid_for_query(tmp_path: Path) -> None:
    """The chroma sub-directory exists but cannot be written (a different failure site from the mkdir)."""
    data_dir = tmp_path / "d"
    (data_dir / "chroma").mkdir(parents=True)
    (data_dir / "chroma").chmod(0o500)
    try:
        result = runner.invoke(app, ["--config", str(config_for(tmp_path, data_dir)), "--json", "query", "anything?"])
    finally:
        (data_dir / "chroma").chmod(0o700)
    assert_typed(result, "query/read-only chroma dir")


def test_the_store_constructor_itself_raises_a_typed_error(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(RagError) as info:
        ChromaChunkStore(blocker / "chroma", "docs", embedding_model="m")
    assert info.value.code == "CONFIG_INVALID" and info.value.details["field"] == "app.data_dir"
