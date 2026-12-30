"""Optional monitoring (TECH_STACK: AD6). Importing this package never imports a monitoring SDK."""

from agentic_rag.observability.telemetry import (
    METADATA_FIELDS,
    NOOP,
    Backend,
    GuardedTelemetry,
    NoopTelemetry,
    SpanHandle,
    Telemetry,
    current_telemetry,
    use_telemetry,
)

__all__ = [
    "METADATA_FIELDS",
    "NOOP",
    "Backend",
    "GuardedTelemetry",
    "NoopTelemetry",
    "SpanHandle",
    "Telemetry",
    "current_telemetry",
    "use_telemetry",
]
