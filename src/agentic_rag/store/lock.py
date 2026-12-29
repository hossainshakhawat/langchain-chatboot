"""Advisory ``data_dir/.serve.lock``: one ``rag serve`` per data_dir (embedded Chroma is not multi-process safe).

The lock is an ``fcntl.flock`` on the file, so the OS drops it when the process dies; a leftover file holds nothing.
"""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
from types import TracebackType

from agentic_rag.errors import RagError

LOCK_NAME = ".serve.lock"


def _locked_error(path: Path) -> RagError:
    return RagError(
        "DATA_DIR_LOCKED",
        "Another `rag serve` or `rag ingest` holds this data_dir; wait for it to finish or stop it.",
        {"lock": str(path)},
    )


class ServeLock:
    def __init__(self, data_dir: Path) -> None:
        self.path = Path(data_dir) / LOCK_NAME
        self._fd: int | None = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise _locked_error(self.path) from None
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
        self._fd = fd

    def release(self) -> None:
        if self._fd is not None:
            os.close(self._fd)  # closing drops the flock
            self._fd = None

    def __enter__(self) -> ServeLock:
        self.acquire()
        return self

    def __exit__(self, *exc: type[BaseException] | BaseException | TracebackType | None) -> None:
        self.release()


def check_not_locked(data_dir: Path) -> None:
    """Raise DATA_DIR_LOCKED if a live process holds the lock. Never creates files."""
    path = Path(data_dir) / LOCK_NAME
    if not path.exists():
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            raise _locked_error(path) from None
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
