"""QA R4 N5: every route that opens or creates data_dir or its lock file gives CONFIG_INVALID (exit 2), never a traceback.

The sandbox may run as root, where chmod does not block anything, so the permission cases are simulated by making
``os.open`` / ``Path.mkdir`` raise, and the real cases use things root cannot get around (a file as data_dir, /proc).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from agentic_rag.cli import app
from agentic_rag.errors import RagError
from agentic_rag.store.lock import ServeLock, check_not_locked
from tests.fakes import config_dict

runner = CliRunner()


def write_config(tmp_path: Path, data_dir: Path | str) -> Path:
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(config_dict(app={"data_dir": str(data_dir)})))
    return path


def bad_data_dirs(tmp_path: Path) -> dict[str, Path | str]:
    a_file = tmp_path / "plainfile"
    a_file.write_text("x")
    link = tmp_path / "linktofile"
    link.symlink_to(a_file)
    return {
        "proc": "/proc/qa_nope/data",
        "regular_file": a_file,
        "symlink_to_file": link,
        "under_a_file": a_file / "data",
    }


def assert_typed(result: Any, label: str) -> None:
    assert result.exit_code == 2, (label, result.exit_code, result.output, repr(result.exception))
    assert "Traceback" not in result.output, label
    error = json.loads(result.stderr.strip().splitlines()[-1])["error"]
    assert error["code"] == "CONFIG_INVALID" and error["details"]["field"] == "app.data_dir", (label, error)


@pytest.mark.parametrize("command", ["serve", "ingest", "query"])
def test_unusable_data_dir_is_config_invalid_on_every_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: pytest.fail("serve must not start with a bad data_dir"))
    extra = {"serve": [], "ingest": [str(tmp_path)], "query": ["anything?"]}[command]
    for label, bad in bad_data_dirs(tmp_path).items():
        result = runner.invoke(app, ["--config", str(write_config(tmp_path, bad)), "--json", command, *extra])
        assert_typed(result, f"{command}/{label}")


@pytest.mark.parametrize("command", ["serve", "ingest", "query"])
def test_simulated_permission_failures_are_typed_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """An existing data_dir with mode 0500 (open(O_CREAT) fails) and a parent with mode 0555 (mkdir fails)."""
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: pytest.fail("serve must not start with a bad data_dir"))
    extra = {"serve": [], "ingest": [str(tmp_path)], "query": ["anything?"]}[command]
    real_open, real_mkdir = os.open, Path.mkdir

    def deny_lock_file(path: Any, flags: int, *a: Any, **k: Any) -> int:
        if str(path).endswith(".serve.lock"):
            raise PermissionError(13, "Permission denied", str(path))
        return real_open(path, flags, *a, **k)

    def deny_mkdir(self: Path, *a: Any, **k: Any) -> None:
        if self.name == "ro-parent-child":
            raise PermissionError(13, "Permission denied", str(self))
        real_mkdir(self, *a, **k)

    existing = tmp_path / "existing-0500"
    existing.mkdir()
    monkeypatch.setattr("agentic_rag.store.lock.os.open", deny_lock_file)
    # the lock file cannot be created or opened: ingest/serve take it, query only looks at it if it exists
    if command != "query":
        assert_typed(runner.invoke(app, ["--config", str(write_config(tmp_path, existing)), "--json", command, *extra]),
                     f"{command}/0500")  # fmt: skip
    monkeypatch.setattr(Path, "mkdir", deny_mkdir)
    result = runner.invoke(
        app, ["--config", str(write_config(tmp_path, tmp_path / "ro-parent-child")), "--json", command, *extra]
    )
    assert_typed(result, f"{command}/mkdir")


def test_the_lock_primitives_raise_typed_errors_not_oserror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    for bad in (blocker, blocker / "sub", Path("/proc/qa_nope/x")):
        with pytest.raises(RagError) as info:
            ServeLock(bad).acquire()
        assert info.value.code == "CONFIG_INVALID" and info.value.details["field"] == "app.data_dir"
    lock_dir = tmp_path / "d"
    lock_dir.mkdir()
    (lock_dir / ".serve.lock").write_text("123\n")
    real_open = os.open

    def deny(path: Any, flags: int, *a: Any, **k: Any) -> int:
        if str(path).endswith(".serve.lock"):
            raise PermissionError(13, "Permission denied", str(path))
        return real_open(path, flags, *a, **k)

    monkeypatch.setattr("agentic_rag.store.lock.os.open", deny)
    with pytest.raises(RagError) as info:
        check_not_locked(lock_dir)  # an unreadable lock file must not be a PermissionError traceback
    assert info.value.code == "CONFIG_INVALID" and info.value.details["field"] == "app.data_dir"


def test_config_validate_rejects_a_data_dir_that_is_a_file_without_creating_anything(tmp_path: Path) -> None:
    a_file = tmp_path / "plainfile"
    a_file.write_text("x")
    result = runner.invoke(app, ["--config", str(write_config(tmp_path, a_file)), "--json", "config", "validate"])
    assert_typed(result, "config validate/file")
    missing = tmp_path / "does" / "not" / "exist"
    ok = runner.invoke(app, ["--config", str(write_config(tmp_path, missing)), "--json", "config", "validate"])
    assert ok.exit_code == 0 and not missing.exists(), "validate must not create data_dir"
