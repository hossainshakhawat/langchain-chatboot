"""The Langfuse SDK adapter (TECH_STACK: AD6). Imported only when ``observability.langfuse.enabled`` is true.

Everything that makes the SDK safe to run next to the privacy guard is in this file:

* an **explicit host** (already checked by the guard) and keys passed as arguments, never read by the SDK itself;
* an own OTLP exporter on a ``requests`` session with ``trust_env=False`` and no redirects, an own ``httpx`` client
  (``trust_env=False``, ``follow_redirects=False``), an own tracer provider (the process-wide one is untouched), and
  media upload forced off, so ``LANGFUSE_HOST``, ``OTEL_EXPORTER_*`` and proxy variables cannot redirect traffic;
* fixed batching (the SDK's ``LANGFUSE_FLUSH_*`` and ``LANGFUSE_SAMPLE_RATE`` variables lose to explicit arguments, and
  the ``OTEL_BSP_*`` batch-processor variables are removed from the environment while the client is built);
* an **export-stage allow-list** (``mask_otel_spans``) as a second line behind the facade's redaction: any attribute
  that is not an allow-listed metadata key with a valid value is deleted before the batch leaves the process (and
  input/output are deleted unless ``capture_content``). The structural attributes are checked too: the model name
  must have the shape of a model name, the usage details only ``input``/``output`` counts, the level one of the
  SDK's levels and the type one of the observation types this code creates. If the filter itself fails, the SDK drops
  the whole batch.

Verified against the pinned SDK with a loopback fake server (tests/unit/test_langfuse_backend.py), not from memory.
"""

from __future__ import annotations

import base64
import json
import math
import os
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Any

import httpx
import requests
import structlog
from langfuse import Langfuse
from langfuse.types import MaskOtelSpansParams, MaskOtelSpansResult, OtelSpanPatch
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.sampling import ALWAYS_ON

from agentic_rag.config.schema import LangfuseConfig
from agentic_rag.observability.telemetry import is_status_text, is_valid_metadata

log = structlog.get_logger("agentic_rag.observability.langfuse")

OTLP_PATH = "/api/public/otel/v1/traces"
FLUSH_AT = 64  # spans per export batch
FLUSH_INTERVAL_S = 1.0
ENVIRONMENT = "default"  # the Langfuse "environment" every span carries; the operator's variables do not choose it
_OTLP_ENV_PREFIX = "OTEL_EXPORTER_OTLP_"  # covers the generic and the _TRACES_ families
_BSP_ENV_PREFIX = "OTEL_BSP_"  # the SDK's BatchSpanProcessor: queue size, batch size, schedule delay, export timeout
# The only OTLP resource attributes; OTEL_RESOURCE_ATTRIBUTES and OTEL_SERVICE_NAME are not read.
RESOURCE_ATTRIBUTES = {"service.name": "agentic-rag"}
_OBSERVATION = "langfuse.observation."
_METADATA = f"{_OBSERVATION}metadata."
_STRUCTURAL = frozenset(
    {
        f"{_OBSERVATION}type",
        f"{_OBSERVATION}level",
        f"{_OBSERVATION}model.name",
        f"{_OBSERVATION}usage_details",
        f"{_OBSERVATION}status_message",
    }
)
_CONTENT = frozenset({f"{_OBSERVATION}input", f"{_OBSERVATION}output", "langfuse.trace.input", "langfuse.trace.output"})
_TOKEN_KEYS = {"input_tokens": "input", "output_tokens": "output"}
_USAGE_KINDS = frozenset({"generation", "embedding"})
# Fixed vocabularies of the structural attributes: the SDK's own levels and the observation types the facade creates.
_LEVELS = frozenset({"DEBUG", "DEFAULT", "WARNING", "ERROR"})
_TYPES = frozenset({"span", "generation", "embedding", "retriever"})
_USAGE_NAMES = frozenset(_TOKEN_KEYS.values())


# ---------------------------------------------------------------- export-stage allow-list


def _valid_usage(value: Any) -> bool:
    """Only token counts under the two names this code sets: ``{"input": n, "output": n}``."""
    try:
        decoded = json.loads(value) if isinstance(value, str) else value
    except ValueError:
        return False
    if not isinstance(decoded, dict) or not set(decoded) <= _USAGE_NAMES:
        return False
    return all(is_valid_metadata(f"{name}_tokens", count) for name, count in decoded.items())


def _valid_structural(key: str, value: Any) -> bool:
    if key == f"{_OBSERVATION}model.name":
        return is_valid_metadata("model", value)
    if key == f"{_OBSERVATION}usage_details":
        return _valid_usage(value)
    if key == f"{_OBSERVATION}level":
        return isinstance(value, str) and value in _LEVELS
    if key == f"{_OBSERVATION}status_message":
        return is_status_text(value)
    return isinstance(value, str) and value in _TYPES  # f"{_OBSERVATION}type"


def _keep(key: str, value: Any, capture_content: bool) -> bool:
    if key == "langfuse.environment":
        return value == ENVIRONMENT  # a fixed value: LANGFUSE_TRACING_ENVIRONMENT must not choose what is sent
    if key in _STRUCTURAL:
        return _valid_structural(key, value)
    if key.startswith("langfuse.internal."):
        return True
    if capture_content and key in _CONTENT:
        return True
    if key.startswith(_METADATA):
        try:
            decoded = json.loads(value) if isinstance(value, str) else value
        except ValueError:
            return False
        return is_valid_metadata(key[len(_METADATA) :], decoded)
    return False


def export_filter(capture_content: bool) -> Callable[..., MaskOtelSpansResult]:
    def mask_otel_spans(*, params: MaskOtelSpansParams) -> MaskOtelSpansResult:
        patches: dict[Any, OtelSpanPatch] = {}
        for identifier, span in params.spans.items():
            drop = tuple(k for k, v in span.attributes.items() if not _keep(k, v, capture_content))
            if drop:
                patches[identifier] = OtelSpanPatch(delete_attributes=drop)
        return MaskOtelSpansResult(span_patches=patches)

    return mask_otel_spans


# ---------------------------------------------------------------- exporter that reports back to the facade


class _Reporter:
    sink: Callable[[int, bool], None] | None = None

    def report(self, count: int, ok: bool) -> None:
        sink = self.sink
        if sink is not None and count:
            try:
                sink(count, ok)
            except Exception:  # noqa: BLE001, S110 - counting must never break the exporter thread
                pass


class _ReportingExporter(SpanExporter):
    """Delegates to the OTLP exporter and tells the facade how many spans left (or were lost).

    ``abandon()`` is the end of the line: once the facade has given up on a bounded shutdown, every remaining
    batch returns FAILURE at once (reported as lost) instead of waiting out ``export_timeout_s`` and the OTLP
    retry back-off for each of them. Without it the interpreter's exit path drained the queue batch by batch.
    """

    def __init__(self, inner: SpanExporter, reporter: _Reporter) -> None:
        self._inner, self._reporter = inner, reporter
        self._abandoned = threading.Event()

    def abandon(self) -> None:
        self._abandoned.set()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if self._abandoned.is_set():
            self._reporter.report(len(spans), False)
            return SpanExportResult.FAILURE
        try:
            result = self._inner.export(spans)
        except Exception:  # noqa: BLE001
            result = SpanExportResult.FAILURE
        self._reporter.report(len(spans), result == SpanExportResult.SUCCESS)
        return result

    def shutdown(self) -> None:
        self._inner.shutdown()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        if self._abandoned.is_set():
            return False
        return bool(self._inner.force_flush(timeout_millis))


# ---------------------------------------------------------------- the backend


class _Handle:
    __slots__ = ("kind", "observation")

    def __init__(self, observation: Any, kind: str) -> None:
        self.observation, self.kind = observation, kind


def _split(attrs: Mapping[str, Any], kind: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """(metadata, extra SDK arguments): model name and token usage have their own SDK fields."""
    metadata = dict(attrs)
    extra: dict[str, Any] = {}
    if kind in _USAGE_KINDS:
        model = metadata.pop("model", None)
        if model is not None:
            extra["model"] = model
        usage = {name: metadata.pop(key) for key, name in _TOKEN_KEYS.items() if key in metadata}
        if usage:
            extra["usage_details"] = usage
    return metadata, extra


class LangfuseBackend:
    def __init__(
        self, client: Any, reporter: _Reporter, *, capture_content: bool, exporter: _ReportingExporter | None = None
    ) -> None:
        self._client = client
        self._reporter = reporter
        self._capture = capture_content
        self._exporter = exporter

    def abandon(self) -> None:
        """Stop waiting for the server: every export from now on fails at once (and is counted as lost)."""
        if self._exporter is not None:
            self._exporter.abandon()

    def bind(self, sink: Callable[[int, bool], None]) -> None:
        self._reporter.sink = sink

    def start(self, name: str, kind: str, parent: Any, attrs: dict[str, Any]) -> _Handle:
        metadata, extra = _split(attrs, kind)
        owner = parent.observation if parent is not None else self._client
        observation = owner.start_observation(name=name, as_type=kind, metadata=metadata or None, **extra)
        return _Handle(observation, kind)

    def update(
        self,
        handle: _Handle,
        attrs: dict[str, Any],
        *,
        input: Any = None,  # noqa: A002
        output: Any = None,
        error: bool = False,
        level: str | None = None,
        status_message: str | None = None,
    ) -> None:
        metadata, extra = _split(attrs, handle.kind)
        if error:
            extra["level"] = "ERROR"
        elif level is not None:
            extra["level"] = level
        if status_message is not None:
            extra["status_message"] = status_message
        if self._capture:
            if input is not None:
                extra["input"] = input
            if output is not None:
                extra["output"] = output
        handle.observation.update(metadata=metadata or None, **extra)

    def end(self, handle: _Handle) -> None:
        handle.observation.end()

    def flush(self, timeout_s: float) -> None:
        self._client.flush()

    def shutdown(self, timeout_s: float) -> None:
        self._client.shutdown()


def _forget_existing_client(public_key: str) -> None:
    """The SDK keeps one singleton per public key and silently reuses it (with ITS host). Never reuse one."""
    try:
        from langfuse._client.resource_manager import LangfuseResourceManager

        existing = LangfuseResourceManager._instances.pop(public_key, None)
        if existing is not None:
            existing.shutdown()
    except Exception as exc:  # noqa: BLE001
        log.warning("langfuse_singleton_reset_failed", error_type=type(exc).__name__)


#: Variables the SDK or OpenTelemetry read at construction and that could switch the export off or on behind our
#: counters (a span the SDK swallows is never reported, so ``pending`` would not come back down). Forced while the
#: client is built; the operator's values are restored afterwards (all are read once, at construction: SDK source).
_FORCED_ENV = {"LANGFUSE_TRACING_ENABLED": "true", "LANGFUSE_DEBUG": "false", "OTEL_SDK_DISABLED": "false"}


@contextmanager
def _forced_environment() -> Iterator[None]:
    saved = {name: os.environ.get(name) for name in _FORCED_ENV}
    os.environ.update(_FORCED_ENV)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def _without_environment(prefix: str) -> Iterator[None]:
    saved = {name: value for name, value in os.environ.items() if name.startswith(prefix)}
    for name in saved:
        del os.environ[name]
    try:
        yield
    finally:
        os.environ.update(saved)


def _without_otlp_environment() -> AbstractContextManager[None]:
    """The OTLP exporter reads ``OTEL_EXPORTER_OTLP_*`` and ``OTEL_EXPORTER_OTLP_TRACES_*`` at construction: its
    endpoint, headers, TLS files, compression, timeout and protocol. None of them may reach the wire or choose a
    file, so they are removed while it is built and put back afterwards (also when construction raises)."""
    return _without_environment(_OTLP_ENV_PREFIX)


def _without_batch_processor_environment() -> AbstractContextManager[None]:
    """The SDK's ``BatchSpanProcessor`` reads ``OTEL_BSP_*`` when it is built (queue size, batch size, delay,
    timeout). A queue size of 100 made it drop spans the facade had admitted; one below the batch size made the
    constructor raise, which turned monitoring off. Removed while the client is built, put back afterwards."""
    return _without_environment(_BSP_ENV_PREFIX)


def reconcile_after_s(export_timeout_s: float) -> float:
    """How long the exporter may stay silent before the facade reclaims spans nobody reported (see ``_reconcile``)."""
    return 3 * export_timeout_s + FLUSH_INTERVAL_S


def build_langfuse_backend(cfg: LangfuseConfig, host: str, env: Mapping[str, str]) -> LangfuseBackend:
    public_key, secret_key = env[cfg.public_key_env], env[cfg.secret_key_env]
    os.environ["LANGFUSE_MEDIA_UPLOAD_ENABLED"] = "false"  # the SDK would call its media API for data URIs
    timeout = max(1, math.ceil(cfg.export_timeout_s))
    session = requests.Session()
    session.trust_env = False  # no proxy, CA bundle or netrc from the environment
    session.max_redirects = 0  # a redirect raises instead of being followed
    token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
    with _without_otlp_environment():
        inner = OTLPSpanExporter(
            endpoint=f"{host.rstrip('/')}{OTLP_PATH}",
            headers={
                "Authorization": f"Basic {token}",
                "x-langfuse-sdk-name": "python",
                "x-langfuse-public-key": public_key,
                "x-langfuse-ingestion-version": "4",
            },
            timeout=timeout,
            session=session,
        )
    reporter = _Reporter()
    exporter = _ReportingExporter(inner, reporter)
    _forget_existing_client(public_key)
    with _forced_environment(), _without_batch_processor_environment():
        client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=host,
            timeout=timeout,
            httpx_client=httpx.Client(trust_env=False, follow_redirects=False, timeout=timeout),
            tracing_enabled=True,
            debug=False,
            flush_at=FLUSH_AT,
            flush_interval=FLUSH_INTERVAL_S,
            sample_rate=1.0,  # sampling is decided by the facade, once per trace
            # An explicit sampler: OTEL_TRACES_SAMPLER would otherwise be read and could drop every span unseen.
            # No atexit hook: the OpenTelemetry one joins the exporter thread for as long as the server stalls, so
            # the process would outlive our bounded shutdown. The facade owns shutdown (and registers its own hook).
            tracer_provider=TracerProvider(
                sampler=ALWAYS_ON, resource=Resource(RESOURCE_ATTRIBUTES), shutdown_on_exit=False
            ),
            environment=ENVIRONMENT,
            release=None,
            span_exporter=exporter,
            mask_otel_spans=export_filter(cfg.capture_content),
        )
    return LangfuseBackend(client, reporter, capture_content=cfg.capture_content, exporter=exporter)
