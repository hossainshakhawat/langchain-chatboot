"""M1.12: serve lock (data_dir/.serve.lock). One ``rag serve`` per data_dir; the CLI refuses while it is held."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agentic_rag.errors import RagError
from agentic_rag.store.lock import ServeLock, check_not_locked

HELPER = Path(__file__).resolve().parents[1] / "helpers_hold_lock.py"


def test_lock_is_exclusive_and_released_on_exit(tmp_path: Path) -> None:
    with ServeLock(tmp_path):
        with pytest.raises(RagError) as info:
            ServeLock(tmp_path).acquire()
        assert info.value.code == "DATA_DIR_LOCKED"
        with pytest.raises(RagError):
            check_not_locked(tmp_path)
    check_not_locked(tmp_path)  # released
    with ServeLock(tmp_path):
        pass


def test_serve_lock_released_on_exit(tmp_path: Path) -> None:
    with pytest.raises(ValueError), ServeLock(tmp_path):
        raise ValueError("crash while serving")
    check_not_locked(tmp_path)


def test_stale_serve_lock_is_ignored(tmp_path: Path) -> None:
    """A lock file left behind by a dead process holds nothing."""
    (tmp_path / ".serve.lock").write_text("999999999\n")
    check_not_locked(tmp_path)
    with ServeLock(tmp_path):
        assert (tmp_path / ".serve.lock").read_text().strip() == str(os.getpid())


def test_check_not_locked_on_a_missing_directory_or_file_is_fine(tmp_path: Path) -> None:
    check_not_locked(tmp_path / "does-not-exist")
    check_not_locked(tmp_path)


def test_lock_held_by_another_live_process_is_detected_and_dies_with_it(tmp_path: Path) -> None:
    child = subprocess.Popen(  # noqa: S603
        [sys.executable, str(HELPER), str(tmp_path)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        assert child.stdout is not None and child.stdout.readline().strip() == "READY"
        with pytest.raises(RagError) as info:
            check_not_locked(tmp_path)
        assert info.value.code == "DATA_DIR_LOCKED"
        child.kill()  # a crash, not a clean exit: the OS drops the advisory lock with the process
        child.wait(10)
        time.sleep(0.1)
        check_not_locked(tmp_path)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(10)
