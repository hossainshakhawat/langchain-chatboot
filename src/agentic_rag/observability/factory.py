"""Build the telemetry for a config: the shared no-op when monitoring is off, else the guarded Langfuse facade."""

from __future__ import annotations

import atexit
import os
from collections.abc import Mapping

import structlog

from agentic_rag.config.privacy import check_observability
from agentic_rag.config.schema import AppConfig
from agentic_rag.errors import RagError
from agentic_rag.observability.telemetry import NOOP, GuardedTelemetry, Telemetry

log = structlog.get_logger("agentic_rag.observability")


def build_telemetry(cfg: AppConfig, env: Mapping[str, str] | None = None) -> Telemetry:
    """Never imports the SDK unless ``observability.langfuse.enabled``. The host goes through the privacy guard."""
    lf = cfg.observability.langfuse
    if not lf.enabled:
        return NOOP
    environ = os.environ if env is None else env
    host = check_observability(cfg, environ, announce=False)  # enforce_privacy already announced it
    assert host is not None
    try:
        from agentic_rag.observability.langfuse_backend import build_langfuse_backend, reconcile_after_s
    except ImportError:
        raise RagError(
            "CONFIG_INVALID",
            "observability.langfuse.enabled needs the optional Langfuse SDK. "
            "Install it: uv sync --inexact --extra observability",
            {"field": "observability.langfuse.enabled", "extra": "observability"},
        ) from None
    try:
        backend = build_langfuse_backend(lf, host, environ)
    except Exception as exc:  # noqa: BLE001 - monitoring must never stop the application from starting
        log.warning("langfuse_unavailable", error_type=type(exc).__name__, note="monitoring is off for this process")
        return NOOP
    telemetry = GuardedTelemetry(
        backend,
        capture_content=lf.capture_content,
        max_content_chars=lf.max_content_chars,
        queue_size=lf.queue_size,
        sample_rate=lf.sample_rate,
        flush_timeout_s=lf.flush_timeout_s,
        reconcile_after_s=reconcile_after_s(lf.export_timeout_s),
    )
    # A caller that never calls close() (a library user, a startup that failed later) still exits within the same
    # bound: shutdown() is idempotent and ends by abandoning the exporter. Registered after the SDK's own hook, so
    # it runs first (atexit is last in, first out).
    atexit.register(telemetry.shutdown)
    return telemetry
