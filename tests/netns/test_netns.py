"""M1.13: the network-less run. These tests only mean something inside ``unshare -rn`` (CI job ``offline-netns``)."""

from __future__ import annotations

import errno
import os
import socket

import pytest

pytestmark = pytest.mark.netns  # skips the Python-level socket block: this tier tests the kernel, not the fixture

needs_netns = pytest.mark.skipif(os.environ.get("NETNS_JOB") != "1", reason="runs only inside `unshare -rn` (CI)")


@needs_netns
def test_netns_blocks_non_loopback_connect() -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(3)
    try:
        with pytest.raises(OSError) as info:
            sock.connect(("93.184.216.34", 80))  # a public IP literal: no DNS involved
    finally:
        sock.close()
    assert info.value.errno == errno.ENETUNREACH, "expected 'Network is unreachable'"


@needs_netns
def test_netns_loopback_is_up() -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    client = socket.create_connection(server.getsockname(), timeout=3)
    client.close()
    server.close()


def test_netns_job_variable_is_not_leaked_into_other_tiers() -> None:
    if os.environ.get("NETNS_JOB") != "1":
        assert "NETNS_JOB" not in os.environ
