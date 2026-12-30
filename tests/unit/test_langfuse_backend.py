"""O4: the Langfuse SDK adapter, against the REAL SDK and a fake loopback server. Skipped without the extra."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("langfuse")
pytest.importorskip("opentelemetry.proto.collector.trace.v1.trace_service_pb2")

import structlog  # noqa: E402
from opentelemetry import trace as otel_trace  # noqa: E402
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest  # noqa: E402

from agentic_rag.errors import RagError  # noqa: E402
from agentic_rag.observability import current_telemetry, use_telemetry  # noqa: E402
from agentic_rag.observability.factory import build_telemetry  # noqa: E402
from tests.fake_langfuse import FakeLangfuse, fake_langfuse  # noqa: E402
from tests.fakes import make_config  # noqa: E402

CANARY = "CANARYtext-ZZZ-9q"
PK = "pk-lf-test-0123456789"  # pragma: allowlist secret
SK = "sk-lf-test-fedcba9876"  # pragma: allowlist secret
KEYS = {"LANGFUSE_PUBLIC_KEY": PK, "LANGFUSE_SECRET_KEY": SK}
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def fresh_sdk(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for var in (
        "LANGFUSE_HOST", "LANGFUSE_BASE_URL", "LANGFUSE_TRACING_ENABLED", "LANGFUSE_MEDIA_UPLOAD_ENABLED",
        "OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "HTTP_PROXY", "HTTPS_PROXY",
        "ALL_PROXY", "http_proxy", "https_proxy", "NO_PROXY", "no_proxy",
    ):  # fmt: skip
        monkeypatch.delenv(var, raising=False)
    yield
    from langfuse._client.resource_manager import LangfuseResourceManager

    LangfuseResourceManager.reset()


def telemetry(host: str, *, capture: bool = False, **lf: Any) -> Any:
    cfg = make_config(
        observability={"langfuse": {"enabled": True, "host": host, "capture_content": capture, **lf}},
    )
    return build_telemetry(cfg, env=KEYS)


def spans_of(server: FakeLangfuse) -> list[Any]:
    out: list[Any] = []
    for request in list(server.requests):
        if request.path.endswith("/otel/v1/traces"):
            message = ExportTraceServiceRequest.FromString(request.body)
            for resource in message.resource_spans:
                for scope in resource.scope_spans:
                    out.extend(scope.spans)
    return out


def attrs_of(span: Any) -> dict[str, Any]:
    """Span attributes; metadata values are JSON-encoded by the SDK, so they are decoded here."""
    out: dict[str, Any] = {}
    for a in span.attributes:
        raw = a.value.string_value or str(a.value)
        try:
            out[a.key] = json.loads(raw) if a.key.startswith("langfuse.observation.metadata.") else raw
        except ValueError:
            out[a.key] = raw
    return out


def emit_query(tel: Any, *, question: str = "what?", content: bool = True) -> None:
    with use_telemetry(tel):
        with tel.span("rag.query", request_id="a1b2c3") as root:
            if content:
                root.content(input=question, output=f"answer {question}")
            with tel.span("synthesizer", kind="generation", role="synthesizer", model="llama3.1:8b") as gen:
                if content:
                    gen.content(input={"question": question}, output=f"it is {question}")
                gen.set(input_tokens=11, output_tokens=7, attempts=1)
            with tel.span("retrieval_agent", kind="retriever", task_id="r0-0") as agent:
                agent.set(hits=3, top_score=0.5)
            root.set(status="answered", answer_mode="llm")
    tel.flush()


# ------------------------------------------------------------------ what is sent, where


def test_spans_reach_only_the_configured_host_with_the_documented_path_and_auth() -> None:
    with fake_langfuse() as server:
        tel = telemetry(server.url)
        emit_query(tel)
        assert server.wait_for(1)
        tel.shutdown()
        assert set(server.paths()) == {"POST /api/public/otel/v1/traces"}
        auth = server.requests[0].headers["authorization"]
        assert base64.b64decode(auth.split()[1]).decode() == f"{PK}:{SK}"
        assert SK.encode() not in server.body_bytes()  # the secret key travels only in the Authorization header
        names = {s.name for s in spans_of(server)}
        assert names == {"rag.query", "synthesizer", "retrieval_agent"}


def test_the_structure_parent_child_usage_and_metadata_are_exported() -> None:
    with fake_langfuse() as server:
        tel = telemetry(server.url)
        emit_query(tel, content=False)
        assert server.wait_for(1)
        tel.shutdown()
        spans = {s.name: s for s in spans_of(server)}
        root, gen, agent = spans["rag.query"], spans["synthesizer"], spans["retrieval_agent"]
        assert gen.parent_span_id == root.span_id and agent.parent_span_id == root.span_id and not root.parent_span_id
        assert gen.trace_id == root.trace_id == agent.trace_id
        gen_attrs = attrs_of(gen)
        assert gen_attrs["langfuse.observation.type"] == "generation"
        assert gen_attrs["langfuse.observation.model.name"] == "llama3.1:8b"
        assert json.loads(gen_attrs["langfuse.observation.usage_details"]) == {"input": 11, "output": 7}
        assert gen_attrs["langfuse.observation.metadata.role"] == "synthesizer"
        assert attrs_of(agent)["langfuse.observation.type"] == "retriever"
        assert attrs_of(root)["langfuse.observation.metadata.status"] == "answered"


def test_an_error_marks_the_span_with_level_error_and_the_code_only() -> None:
    with fake_langfuse() as server:
        tel = telemetry(server.url)
        with pytest.raises(RagError), tel.span("rag.query"):
            raise RagError("UPSTREAM_MODEL_ERROR", f"secret {CANARY}")
        tel.flush()
        assert server.wait_for(1)
        tel.shutdown()
        attrs = attrs_of(spans_of(server)[0])
        assert attrs["langfuse.observation.level"] == "ERROR"
        assert attrs["langfuse.observation.metadata.error_code"] == "UPSTREAM_MODEL_ERROR"
        assert CANARY.encode() not in server.body_bytes()


# ------------------------------------------------------------------ content: off by default, bounded, and a second line


def test_the_canary_never_reaches_the_wire_with_capture_content_false() -> None:
    with fake_langfuse() as server:
        tel = telemetry(server.url, capture=False)
        emit_query(tel, question=CANARY)
        assert server.wait_for(1)
        tel.shutdown()
        assert spans_of(server)
        assert CANARY.encode() not in server.body_bytes()
        assert not any("observation.input" in k or "observation.output" in k for s in spans_of(server) for k in attrs_of(s))


def test_the_export_stage_filter_strips_content_even_if_something_bypasses_the_facade() -> None:
    with fake_langfuse() as server:
        tel = telemetry(server.url, capture=False)
        client = tel._backend._client  # the SDK client behind the adapter (test-only access)
        with client.start_as_current_observation(
            name="rogue", as_type="generation", input=f"q {CANARY}", output=f"a {CANARY}", model="m",
            metadata={"note": CANARY},
        ):  # fmt: skip
            pass
        tel.flush()
        assert server.wait_for(1)
        tel.shutdown()
        assert CANARY.encode() not in server.body_bytes()
        assert spans_of(server), "the structural span is still exported"


def test_capture_content_true_sends_content_so_the_test_above_is_not_vacuous() -> None:
    with fake_langfuse() as server:
        tel = telemetry(server.url, capture=True, max_content_chars=50)
        emit_query(tel, question=CANARY)
        assert server.wait_for(1)
        tel.shutdown()
        assert CANARY.encode() in server.body_bytes()


def test_media_upload_never_calls_the_media_api_even_with_a_data_uri_in_captured_content() -> None:
    uri = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
    with fake_langfuse() as server:
        tel = telemetry(server.url, capture=True, max_content_chars=500)
        with tel.span("rag.query") as root:
            root.content(input={"image": uri})
        tel.flush()
        assert server.wait_for(1)
        tel.shutdown()
        assert all("/media" not in p for p in server.paths()), server.paths()
        assert os.environ.get("LANGFUSE_MEDIA_UPLOAD_ENABLED") == "false"


# ------------------------------------------------------------------ hermetic: the environment cannot redirect it


def test_environment_variables_cannot_redirect_the_exporter_or_the_client(monkeypatch: pytest.MonkeyPatch) -> None:
    with fake_langfuse() as good, fake_langfuse() as evil:
        for var in ("LANGFUSE_HOST", "LANGFUSE_BASE_URL", "OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
            monkeypatch.setenv(var, evil.url)
        for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
            monkeypatch.setenv(var, evil.url)
        monkeypatch.setenv("NO_PROXY", "")
        tel = telemetry(good.url)
        emit_query(tel)
        assert good.wait_for(1)
        tel.shutdown()
        assert good.requests and evil.requests == []


def test_a_redirect_is_not_followed() -> None:
    with fake_langfuse() as target, fake_langfuse() as hop:
        hop.mode, hop.redirect_to = "redirect", target.url + "/api/public/otel/v1/traces"
        tel = telemetry(hop.url)
        emit_query(tel)
        assert hop.wait_for(1)
        tel.shutdown()
        assert target.requests == [], "a 307 must not carry the spans to another host"
        assert tel.stats()["export_failures"] >= 1


def test_the_process_wide_tracer_provider_is_not_replaced() -> None:
    before = otel_trace.get_tracer_provider()
    with fake_langfuse() as server:
        tel = telemetry(server.url)
        emit_query(tel)
        tel.shutdown()
    assert otel_trace.get_tracer_provider() is before


def test_a_second_client_with_the_same_public_key_uses_its_own_host_not_the_first_ones() -> None:
    with fake_langfuse() as first, fake_langfuse() as second:
        tel1 = telemetry(first.url)
        tel2 = telemetry(second.url)  # the SDK keeps one singleton per public key; the adapter must not reuse it
        emit_query(tel2)
        assert second.wait_for(1)
        tel1.shutdown()
        tel2.shutdown()
        assert second.requests and first.requests == []


def test_sdk_environment_tunables_cannot_change_the_batching_or_enable_debug(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_FLUSH_AT", "100000")
    monkeypatch.setenv("LANGFUSE_FLUSH_INTERVAL", "100000")
    monkeypatch.setenv("LANGFUSE_SAMPLE_RATE", "0")
    monkeypatch.setenv("LANGFUSE_DEBUG", "true")
    with fake_langfuse() as server:
        tel = telemetry(server.url)
        emit_query(tel)  # flush() would not matter if the env had won; the sample rate 0 would drop everything
        assert server.wait_for(1)
        tel.shutdown()
        assert spans_of(server)


# ------------------------------------------------------------------ failure isolation, with the real SDK


def test_an_unreachable_server_never_fails_a_request_and_warns_once() -> None:
    server = FakeLangfuse().start()
    url = server.url
    server.stop()  # nothing listens on that loopback port any more
    tel = telemetry(url, export_timeout_s=1.0, flush_timeout_s=3.0)
    results = []
    with structlog.testing.capture_logs() as logs:
        for i in range(3):
            with tel.span("rag.query") as root:
                root.set(status="answered")
                results.append(i)
        tel.flush()
        tel.shutdown()
    assert results == [0, 1, 2]
    failures = [e for e in logs if e["event"] == "langfuse_export_failed"]
    assert len(failures) <= 1
    assert tel.stats()["export_failures"] >= 1 or tel.stats()["flush_timeouts"] >= 1


def test_a_server_returning_500_is_counted_and_never_raised() -> None:
    with fake_langfuse() as server:
        server.mode = "error"
        tel = telemetry(server.url, export_timeout_s=1.0)
        emit_query(tel)
        assert server.wait_for(1)
        tel.shutdown()
        assert tel.stats()["export_failures"] >= 1


def test_a_slow_server_does_not_slow_the_request_and_shutdown_is_bounded() -> None:
    import time

    with fake_langfuse() as server:
        server.delay_s = 5.0
        tel = telemetry(server.url, export_timeout_s=1.0, flush_timeout_s=0.5)
        started = time.monotonic()
        with tel.span("rag.query") as root:
            root.set(status="answered")
        request_seconds = time.monotonic() - started
        tel.flush()
        tel.shutdown()
        total = time.monotonic() - started
    assert request_seconds < 0.5
    assert total < 3.0


def test_shutdown_flushes_pending_spans_to_the_server() -> None:
    with fake_langfuse() as server:
        tel = telemetry(server.url, flush_timeout_s=3.0)
        with tel.span("rag.query") as root:
            root.set(status="answered")
        tel.shutdown()
        assert server.wait_for(1)
        assert spans_of(server)


# ------------------------------------------------------------------ construction rules


def test_a_missing_sdk_is_a_config_error_with_the_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "langfuse" or name.startswith("langfuse."):
            raise ImportError("No module named 'langfuse'")
        return real_import(name, *args, **kwargs)

    for module in [m for m in sys.modules if m == "langfuse" or m.startswith("langfuse.")]:
        monkeypatch.delitem(sys.modules, module)
    monkeypatch.delitem(sys.modules, "agentic_rag.observability.langfuse_backend", raising=False)
    with monkeypatch.context() as patched:  # undone before the fixture teardown imports the SDK again
        patched.setattr(builtins, "__import__", fake_import)
        with pytest.raises(RagError) as info:
            telemetry("http://127.0.0.1:3000")
    assert info.value.code == "CONFIG_INVALID" and "observability" in info.value.message
    assert info.value.details["field"] == "observability.langfuse.enabled"


def test_building_the_telemetry_does_not_announce_the_enabled_state_a_second_time() -> None:
    with fake_langfuse() as server, structlog.testing.capture_logs() as logs:
        tel = telemetry(server.url)
        tel.shutdown()
    assert [e for e in logs if e["event"] == "observability_langfuse_enabled"] == []  # the guard logs it once


def test_an_abandoned_exporter_fails_every_export_at_once_counts_it_and_never_calls_the_server() -> None:
    from opentelemetry.sdk.trace.export import SpanExportResult

    from agentic_rag.observability.langfuse_backend import _Reporter, _ReportingExporter

    class Boom:
        calls = 0

        def export(self, spans: Any) -> Any:
            Boom.calls += 1
            return SpanExportResult.SUCCESS

        def shutdown(self) -> None:
            return None

        def force_flush(self, timeout_millis: int = 0) -> bool:
            Boom.calls += 1
            return True

    reports: list[tuple[int, bool]] = []
    reporter = _Reporter()
    reporter.sink = lambda n, ok: reports.append((n, ok))
    exporter = _ReportingExporter(Boom(), reporter)  # type: ignore[arg-type]
    assert exporter.export([object()] * 3) == SpanExportResult.SUCCESS and reports == [(3, True)]
    exporter.abandon()
    assert exporter.export([object()] * 5) == SpanExportResult.FAILURE
    assert exporter.force_flush() is False
    assert reports == [(3, True), (5, False)] and Boom.calls == 1, "nothing reached the inner exporter after abandon"


def test_the_sdk_provider_has_no_atexit_hook_and_the_facade_registers_the_only_one() -> None:
    import atexit

    registered: list[Any] = []
    real_register = atexit.register
    atexit.register = lambda fn, *a, **k: registered.append(fn) or fn  # type: ignore[assignment]
    try:
        with fake_langfuse() as server:
            tel = telemetry(server.url)
            provider_hooks = [f for f in registered if getattr(f, "__qualname__", "").startswith("TracerProvider")]
            ours = [f for f in registered if getattr(f, "__self__", None) is tel]
            tel.shutdown()
    finally:
        atexit.register = real_register  # type: ignore[assignment]
    assert provider_hooks == [], "the OpenTelemetry hook joins the exporter thread for as long as the server stalls"
    assert len(ours) == 1


def test_a_disabled_config_builds_the_shared_no_op_without_importing_the_sdk() -> None:
    cfg = make_config()
    tel = build_telemetry(cfg, env={})
    assert tel is current_telemetry() and tel.enabled is False


def test_the_base_import_does_not_import_the_sdk_in_a_fresh_interpreter() -> None:
    probe = REPO / "tests" / "helpers_langfuse_import_probe.py"
    out = subprocess.run(  # noqa: S603
        [sys.executable, str(probe)],
        capture_output=True,
        text=True,
        cwd=REPO,
        check=True,
        env={"PYTHONPATH": f"{REPO}:{REPO / 'src'}", "PATH": "/usr/bin:/bin"},
    )
    assert out.stdout.strip() == "CLEAN", out.stdout + out.stderr
