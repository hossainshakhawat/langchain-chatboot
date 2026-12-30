"""Configuration package: schema, loading, privacy guard, startup rules."""

from agentic_rag.config.loading import load_config
from agentic_rag.config.privacy import check_endpoint, enforce_privacy, role_spec, set_telemetry_env
from agentic_rag.config.rules import effective_chunking, validate_runtime
from agentic_rag.config.schema import AppConfig

__all__ = [
    "AppConfig",
    "check_endpoint",
    "effective_chunking",
    "enforce_privacy",
    "load_config",
    "role_spec",
    "set_telemetry_env",
    "validate_runtime",
]
