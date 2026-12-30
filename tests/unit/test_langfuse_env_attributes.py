"""B3: operator environment values must not reach the wire.

``LANGFUSE_TRACING_ENVIRONMENT``, ``LANGFUSE_RELEASE`` (and the release variables the SDK looks for, such as a git
SHA) become the span attributes ``langfuse.environment`` / ``langfuse.release`` / ``langfuse.version``, and
``OTEL_RESOURCE_ATTRIBUTES`` / ``OTEL_SERVICE_NAME`` become OTLP resource attributes. None is document data, but the
README promises "only the keys below". The export filter keeps only the fixed values this code sets; whatever the
environment supplies is dropped, and the tracer provider gets an explicit resource.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

pytest.importorskip("langfuse")

from agentic_rag.observability import GuardedTelemetry  # noqa: E402
from agentic_rag.observability.factory import build_telemetry  # noqa: E402
from tests.fake_langfuse import FakeLangfuse, fake_langfuse  # noqa: E402
from tests.fakes import make_config  # noqa: E402

SENTINEL = "Zebraquartz7741"
KEYS = {"LANGFUSE_PUBLIC_KEY": "pk-lf-test-0123456789", "LANGFUSE_SECRET_KEY": "sk-lf-test-fedcba9876"}  # pragma: allowlist secret
HOSTILE = {
    "LANGFUSE_TRACING_ENVIRONMENT": f"doc-text-{SENTINEL}",
    "LANGFUSE_RELEASE": f"rel-{SENTINEL}",
    "OTEL_RESOURCE_ATTRIBUTES": f"service.name=svc-{SENTINEL},deployment.environment=env-{SENTINEL},evil.key=v-{SENTINEL}",
    "OTEL_SERVICE_NAME": f"name-{SENTINEL}",
    "GIT_SHA": f"sha-{SENTINEL}",
    "GITHUB_SHA": f"sha-{SENTINEL}",
    "HEROKU_SLUG_COMMIT": f"slug-{SENTINEL}",
    "RENDER_GIT_COMMIT": f"render-{SENTINEL}",
    "VERCEL_GIT_COMMIT_SHA": f"vercel-{SENTINEL}",
    "COMMIT_ID": f"commit-{SENTINEL}",
}


@pytest.fixture(autouse=True)
def fresh_sdk() -> Iterator[None]:
    yield
    from langfuse._client.resource_manager import LangfuseResourceManager

    LangfuseResourceManager.reset()


def build(server: FakeLangfuse) -> GuardedTelemetry:
    cfg = make_config(observability={"langfuse": {"enabled": True, "host": server.url}})
    tel = build_telemetry(cfg, KEYS)
    assert isinstance(tel, GuardedTelemetry)
    return tel


def send_one(server: FakeLangfuse) -> bytes:
    tel = build(server)
    with tel.span("rag.query", request_id="abcd1234") as root:
        root.set(status="answered")
    tel.flush()
    assert server.wait_for(1)
    tel.shutdown()
    return server.body_bytes()


@pytest.mark.parametrize("variable", sorted(HOSTILE))
def test_an_environment_value_never_reaches_the_exported_body(variable: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(variable, HOSTILE[variable])
    with fake_langfuse() as server:
        body = send_one(server)
    assert SENTINEL.encode() not in body, f"{variable} reached the wire"
    assert b"rag.query" in body, "the span itself is still exported"


def test_all_hostile_variables_together(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in HOSTILE.items():
        monkeypatch.setenv(name, value)
    with fake_langfuse() as server:
        body = send_one(server)
    assert SENTINEL.encode() not in body and b"evil.key" not in body


def test_the_environment_attribute_is_the_fixed_default_and_release_and_version_are_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_RELEASE", "1.2.3")
    monkeypatch.setenv("LANGFUSE_TRACING_ENVIRONMENT", "staging")
    with fake_langfuse() as server:
        body = send_one(server)
    assert b"staging" not in body and b"1.2.3" not in body
    assert b"langfuse.release" not in body and b"langfuse.version" not in body


def test_the_operators_environment_is_left_as_it_was_after_the_client_is_built(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    monkeypatch.setenv("LANGFUSE_TRACING_ENVIRONMENT", "mine")
    monkeypatch.setenv("LANGFUSE_RELEASE", "r1")
    with fake_langfuse() as server:
        tel = build(server)
        assert (os.environ["LANGFUSE_TRACING_ENVIRONMENT"], os.environ["LANGFUSE_RELEASE"]) == ("mine", "r1")
        tel.shutdown()


def test_the_export_filter_keeps_only_the_fixed_environment_value() -> None:
    from agentic_rag.observability.langfuse_backend import _keep

    assert _keep("langfuse.environment", "default", False) is True
    assert _keep("langfuse.environment", f"x-{SENTINEL}", False) is False
    assert _keep("langfuse.release", "1.2.3", False) is False
    assert _keep("langfuse.version", "1", False) is False
