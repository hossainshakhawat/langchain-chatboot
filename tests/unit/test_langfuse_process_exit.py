"""M1/B1: the PROCESS exit is bounded, not only ``shutdown()``.

Before the fix the OpenTelemetry atexit hook kept joining the exporter thread after ``shutdown()`` had given up
(a hanging server held the process for about ``batches x export_timeout_s``). These tests start a real child
process against a loopback server that hangs, or against a port nothing listens on, and measure the wall time from
"shutdown() called" to "process ended".
"""

from __future__ import annotations

import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

pytest.importorskip("langfuse")

from tests.fake_langfuse import FakeLangfuse  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "tests" / "helpers_langfuse_exit_probe.py"
FLUSH_S = 1.0
EXPORT_S = 6.0  # long on purpose: without the fix the exit waits for several of these
TRACES = 200  # more than three export batches (64 spans each)
MARGIN_S = 1.5  # interpreter teardown, thread scheduling
CEILING_S = FLUSH_S + 0.1 + MARGIN_S  # the bounded join plus a small margin


class HangServer:
    """Accepts connections and never answers."""

    def __init__(self) -> None:
        self._sock = socket.socket()
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(64)
        self.port = self._sock.getsockname()[1]
        self._held: list[socket.socket] = []
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            self._held.append(conn)  # never read, never answer

    def close(self) -> None:
        self._sock.close()
        for conn in self._held:
            conn.close()


@pytest.fixture
def hang_server() -> Iterator[HangServer]:
    server = HangServer()
    yield server
    server.close()


def refused_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = int(sock.getsockname()[1])
    sock.close()  # nothing listens here any more
    return port


def run_probe(
    port: int, *, export_s: float = EXPORT_S, flush_s: float = FLUSH_S, traces: int = TRACES, how: str = "close"
) -> tuple[float, str]:
    """Returns (seconds from shutdown() start to process end, stdout). ``how="leave"`` never calls shutdown()."""
    env = {"PYTHONPATH": f"{REPO}:{REPO / 'src'}", "PATH": "/usr/bin:/bin"}
    process = subprocess.Popen(  # noqa: S603
        [sys.executable, str(PROBE), str(port), str(export_s), str(flush_s), str(traces), how],
        cwd=REPO,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        out, err = process.communicate(timeout=120)
    finally:
        if process.poll() is None:
            process.kill()
    ended = time.time()
    assert process.returncode == 0, err
    start = float(next(line for line in out.splitlines() if line.startswith("SHUTDOWN_START")).split()[1])
    return ended - start, out


def test_a_hanging_server_does_not_hold_the_process_past_the_bounded_shutdown(hang_server: HangServer) -> None:
    seconds, out = run_probe(hang_server.port)
    assert "MAIN_DONE" in out
    assert seconds <= CEILING_S, f"process needed {seconds:.1f}s after shutdown() was called (ceiling {CEILING_S:.1f}s)"


def test_a_refused_port_does_not_hold_the_process_past_the_bounded_shutdown() -> None:
    seconds, _ = run_probe(refused_port())
    assert seconds <= CEILING_S, f"process needed {seconds:.1f}s after shutdown() was called (ceiling {CEILING_S:.1f}s)"


def test_a_library_user_who_never_calls_shutdown_is_bounded_at_exit_too(hang_server: HangServer) -> None:
    seconds, out = run_probe(hang_server.port, how="leave")
    assert "MAIN_DONE" in out
    assert seconds <= CEILING_S + 0.5, f"unclosed telemetry held the process {seconds:.1f}s (ceiling {CEILING_S:.1f}s)"


def test_a_healthy_server_still_receives_every_span_before_the_process_ends() -> None:
    server = FakeLangfuse().start()
    try:
        seconds, _ = run_probe(server.port, traces=100)
        assert server.wait_for(1) and seconds <= CEILING_S + 2.0
        assert b"rag.query" in server.body_bytes()  # the abandon path must not drop data when nothing is wrong
    finally:
        server.stop()
