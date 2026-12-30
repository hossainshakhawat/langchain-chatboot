"""M-new-1: the OpenTelemetry OTLP exporter variables are not read, by family (not only the endpoint).

The inner ``OTLPSpanExporter`` reads ``OTEL_EXPORTER_OTLP_*`` and ``OTEL_EXPORTER_OTLP_TRACES_*`` for its endpoint,
headers, TLS files, compression, timeout and protocol. A wire probe found ``OTEL_EXPORTER_OTLP_TRACES_HEADERS`` merged
into the request headers. They are removed from the environment while the exporter is built, and put back after,
also when the construction raises.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import pytest

pytest.importorskip("langfuse")

from agentic_rag.observability import GuardedTelemetry  # noqa: E402
from agentic_rag.observability.factory import build_telemetry  # noqa: E402
from tests.fake_langfuse import FakeLangfuse, fake_langfuse  # noqa: E402
from tests.fakes import make_config  # noqa: E402

KEYS = {"LANGFUSE_PUBLIC_KEY": "pk-lf-test-0123456789", "LANGFUSE_SECRET_KEY": "sk-lf-test-fedcba9876"}  # pragma: allowlist secret
PREFIXES = ("OTEL_EXPORTER_OTLP_", "OTEL_EXPORTER_OTLP_TRACES_")


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in [n for n in os.environ if n.startswith("OTEL_EXPORTER_")]:
        monkeypatch.delenv(name)
    yield
    from langfuse._client.resource_manager import LangfuseResourceManager

    LangfuseResourceManager.reset()


def build(server: FakeLangfuse, **lf: Any) -> GuardedTelemetry:
    cfg = make_config(observability={"langfuse": {"enabled": True, "host": server.url, **lf}})
    tel = build_telemetry(cfg, KEYS)
    assert isinstance(tel, GuardedTelemetry)
    return tel


def send_one(tel: GuardedTelemetry, server: FakeLangfuse) -> None:
    with tel.span("rag.query", request_id="abcd1234") as root:
        root.set(status="answered")
    tel.flush()
    assert server.wait_for(1)


@pytest.mark.parametrize("prefix", PREFIXES)
def test_headers_from_the_environment_are_not_sent(prefix: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(f"{prefix}HEADERS", "x-leak2=Zebraquartz7741,authorization=Bearer-evil")
    with fake_langfuse() as server:
        tel = build(server)
        send_one(tel, server)
        stats = tel.stats()
        tel.shutdown()
    sent = server.requests[0].headers
    assert "x-leak2" not in sent and "Zebraquartz7741" not in str(sent)
    assert sent["authorization"].startswith("Basic "), "our own credentials, not the environment's"
    assert stats["spans_exported"] == 1 and stats["export_failures"] == 0


@pytest.mark.parametrize("prefix", PREFIXES)
@pytest.mark.parametrize("family", ["CERTIFICATE", "CLIENT_CERTIFICATE", "CLIENT_KEY"])
def test_tls_files_from_the_environment_are_not_read(prefix: str, family: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(f"{prefix}{family}", "/nonexistent/evil.pem")  # read -> every export would fail
    with fake_langfuse() as server:
        tel = build(server)
        send_one(tel, server)
        stats = tel.stats()
        tel.shutdown()
    assert stats["spans_exported"] == 1 and stats["export_failures"] == 0


@pytest.mark.parametrize("prefix", PREFIXES)
def test_compression_from_the_environment_is_not_applied(prefix: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(f"{prefix}COMPRESSION", "gzip")
    with fake_langfuse() as server:
        tel = build(server)
        send_one(tel, server)
        tel.shutdown()
    assert "content-encoding" not in server.requests[0].headers


@pytest.mark.parametrize("prefix", PREFIXES)
def test_timeout_from_the_environment_does_not_replace_the_configured_one(prefix: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(f"{prefix}TIMEOUT", "77")
    with fake_langfuse() as server:
        tel = build(server, export_timeout_s=3)
        timeout = tel._backend._exporter._inner._client._timeout  # type: ignore[attr-defined]
        tel.shutdown()
    assert timeout == 3


@pytest.mark.parametrize("prefix", PREFIXES)
def test_endpoint_from_the_environment_receives_nothing(prefix: str, monkeypatch: pytest.MonkeyPatch) -> None:
    with fake_langfuse() as good, fake_langfuse() as evil:
        monkeypatch.setenv(f"{prefix}ENDPOINT", evil.url + "/v1/traces")
        tel = build(good)
        send_one(tel, good)
        tel.shutdown()
        assert good.requests and evil.requests == []


@pytest.mark.parametrize("prefix", PREFIXES)
def test_protocol_from_the_environment_does_not_change_the_wire_format(prefix: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(f"{prefix}PROTOCOL", "http/json")
    with fake_langfuse() as server:
        tel = build(server)
        send_one(tel, server)
        tel.shutdown()
    assert server.requests[0].headers["content-type"] == "application/x-protobuf"


def test_the_operators_variables_are_restored_after_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {f"{p}{f}": f"mine-{i}" for i, (p, f) in enumerate((p, f) for p in PREFIXES for f in ("HEADERS", "ENDPOINT", "TIMEOUT"))}
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    with fake_langfuse() as server:
        tel = build(server)
        assert {n: os.environ.get(n) for n in values} == values
        tel.shutdown()


def test_the_variables_are_restored_also_when_construction_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    import agentic_rag.observability.langfuse_backend as lb

    seen: list[bool] = []

    class Boom:
        def __init__(self, **kwargs: Any) -> None:
            seen.append("OTEL_EXPORTER_OTLP_HEADERS" in os.environ)  # an assertion here would be swallowed below
            raise RuntimeError("constructor failed")

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "k=v")
    monkeypatch.setattr(lb, "OTLPSpanExporter", Boom)
    with fake_langfuse() as server:
        cfg = make_config(observability={"langfuse": {"enabled": True, "host": server.url}})
        tel = build_telemetry(cfg, KEYS)  # a non-config failure degrades to the no-op instead of failing startup
    assert seen == [False], "removed while the exporter is being built"
    assert tel.enabled is False
    assert os.environ["OTEL_EXPORTER_OTLP_HEADERS"] == "k=v"
