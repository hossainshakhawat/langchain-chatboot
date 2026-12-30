"""Shared fixtures. The autouse socket-block fixture is Python-level only (PROCESS: Review gates)."""

from __future__ import annotations

import ipaddress
import os
import socket
from collections.abc import Iterator

import pytest
import structlog

_REAL = {
    "connect": socket.socket.connect,
    "connect_ex": socket.socket.connect_ex,
    "sendto": socket.socket.sendto,
    "create_connection": socket.create_connection,
    "getaddrinfo": socket.getaddrinfo,
}


class NonLoopbackBlocked(AssertionError):
    """Raised when a test touches a non-loopback host."""


def assert_loopback(host: object) -> None:
    if host is None or host == "":
        return
    if isinstance(host, bytes):
        host = host.decode()
    if not isinstance(host, str):
        raise NonLoopbackBlocked(f"unexpected host type {type(host)!r}")
    if host == "localhost":
        return
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        raise NonLoopbackBlocked(f"non-loopback name {host!r}") from None
    ip = getattr(ip, "ipv4_mapped", None) or ip
    if not ip.is_loopback:
        raise NonLoopbackBlocked(f"non-loopback address {host!r}")


def _host_of(address: object) -> object:
    return address[0] if isinstance(address, tuple) else address


def install_socket_block(monkeypatch: pytest.MonkeyPatch) -> None:
    def connect(self: socket.socket, address: object) -> object:
        if self.family != socket.AF_UNIX:
            assert_loopback(_host_of(address))
        return _REAL["connect"](self, address)

    def connect_ex(self: socket.socket, address: object) -> object:
        if self.family != socket.AF_UNIX:
            assert_loopback(_host_of(address))
        return _REAL["connect_ex"](self, address)

    def sendto(self: socket.socket, data: object, *args: object) -> object:
        if self.family != socket.AF_UNIX:
            assert_loopback(_host_of(args[-1]))
        return _REAL["sendto"](self, data, *args)

    def create_connection(address: object, *args: object, **kwargs: object) -> object:
        assert_loopback(_host_of(address))
        return _REAL["create_connection"](address, *args, **kwargs)

    def getaddrinfo(host: object, *args: object, **kwargs: object) -> object:
        assert_loopback(host)
        return _REAL["getaddrinfo"](host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket.socket, "sendto", sendto)
    monkeypatch.setattr(socket, "create_connection", create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


@pytest.fixture(autouse=True)
def block_non_loopback_sockets(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    if request.node.get_closest_marker("live") or request.node.get_closest_marker("netns"):
        return
    install_socket_block(monkeypatch)


@pytest.fixture(autouse=True)
def restore_environ() -> Iterator[None]:
    """Config loading writes telemetry variables; do not leak them between tests."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture(autouse=True)
def reset_one_time_warnings() -> Iterator[None]:
    """Warnings that are logged once per process (privacy guard) must be logged again in every test."""
    from agentic_rag.config.privacy import reset_announcements

    reset_announcements()
    yield
    reset_announcements()


@pytest.fixture(autouse=True)
def reset_structlog() -> Iterator[None]:
    """Tests that configure logging must not leak a closed stream into later tests."""
    yield
    structlog.reset_defaults()


@pytest.fixture(autouse=True)
def clean_rag_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("RAG_") or key in {
            "LANGCHAIN_TRACING_V2",
            "LANGSMITH_TRACING",
            "LANGCHAIN_TRACING",
            "LANGSMITH_TRACING_V2",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "OPENAI_PROXY",
            "OLLAMA_HOST",
            "OPENAI_BASE_URL",
            "OPENAI_API_BASE",
        }:
            monkeypatch.delenv(key, raising=False)
