"""Helper process for test_serve_lock: take the lock, print READY, wait for stdin to close."""

from __future__ import annotations

import sys
from pathlib import Path

from agentic_rag.store.lock import ServeLock

if __name__ == "__main__":
    with ServeLock(Path(sys.argv[1])):
        print("READY", flush=True)  # noqa: T201
        sys.stdin.read()
