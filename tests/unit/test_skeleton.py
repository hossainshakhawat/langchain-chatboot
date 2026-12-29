"""M1.0: skeleton, errors, socket-block fixture, layering."""

from __future__ import annotations

import ast
import socket
from pathlib import Path

import pytest

from agentic_rag.errors import (
    BudgetExceeded,
    RagError,
    UpstreamModelError,
)

SRC = Path(__file__).resolve().parents[2] / "src" / "agentic_rag"
ORDER = [
    "errors", "types", "config", "observability", "runtime", "llm", "store",
    "ingestion", "graph", "app", "api", "eval", "cli",
]  # fmt: skip


def test_error_payload_shape() -> None:
    err = RagError("INTERNAL", "oops", {"a": 1})
    assert err.payload() == {"error": {"code": "INTERNAL", "message": "oops", "details": {"a": 1}}}


def test_error_default_message_and_details_are_safe() -> None:
    err = RagError("BUSY")
    assert err.payload()["error"]["details"] == {}
    assert err.message


def test_typed_subclasses_carry_codes() -> None:
    assert BudgetExceeded().code == "BUDGET_EXCEEDED"
    assert UpstreamModelError().code == "UPSTREAM_MODEL_ERROR"


def test_socket_fixture_blocks_remote_connect() -> None:
    with socket.socket() as sock, pytest.raises(AssertionError, match="non-loopback"):
        sock.connect(("93.184.216.34", 80))
    with pytest.raises(AssertionError, match="non-loopback"):
        socket.create_connection(("example.com", 80), timeout=0.1)


def test_socket_fixture_blocks_getaddrinfo_and_sendto() -> None:
    with pytest.raises(AssertionError, match="non-loopback"):
        socket.getaddrinfo("example.com", 80)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock, pytest.raises(AssertionError):
        sock.sendto(b"x", ("8.8.8.8", 53))
    with socket.socket() as sock, pytest.raises(AssertionError):
        sock.connect_ex(("10.0.0.1", 80))


def test_socket_fixture_allows_loopback() -> None:
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    with socket.create_connection(("localhost", port), timeout=2) as client:
        assert client.getpeername()[1] == port
    server.close()
    assert socket.getaddrinfo("127.0.0.1", 80)
    assert socket.getaddrinfo("::1", 80)


def _imports(path: Path) -> set[str]:
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module.startswith("agentic_rag."):
                found.add(node.module.split(".")[1])
            elif node.module == "agentic_rag":
                found.update(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            found.update(a.name.split(".")[1] for a in node.names if a.name.startswith("agentic_rag."))
    return found


def test_layers_do_not_import_upward() -> None:
    allowed_exceptions = {("cli", "api"), ("cli", "eval"), ("cli", "app")}
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC)
        layer = rel.parts[0].removesuffix(".py")
        if layer == "__init__" or layer not in ORDER:
            continue
        for dep in _imports(path):
            if dep not in ORDER or dep == layer:
                continue
            assert ORDER.index(dep) < ORDER.index(layer) or (layer, dep) in allowed_exceptions, (
                f"{rel} imports {dep} which is not an earlier layer"
            )
    # ingestion and store receive embeddings by injection: they may not import llm
    for pkg in ("ingestion", "store"):
        for path in (SRC / pkg).rglob("*.py"):
            assert "llm" not in _imports(path), f"{path} imports llm"
