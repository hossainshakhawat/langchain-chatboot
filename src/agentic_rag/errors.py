"""The single error type shared by the library, CLI and HTTP API."""

from __future__ import annotations

from typing import Any

#: Every error code this package raises or reports. Span status text may only be one of these (or a fixed status
#: string), so a code a plugin invents never reaches a monitoring backend. ``TIMEOUT`` and ``CANCELLED`` are what the
#: telemetry facade reports for those exception types. ``tests/unit/test_span_level.py`` keeps the list complete.
ERROR_CODES: frozenset[str] = frozenset(
    {
        "AGENT_CRASH", "ALL_AGENTS_FAILED", "BUDGET_EXCEEDED", "BUSY", "CANCELLED", "CONFIG_INVALID",
        "CONFIG_PROVIDER_NOT_SET", "DATA_DIR_LOCKED", "DUPLICATE_DOCUMENT_KEY", "EMBEDDING_MISMATCH",
        "EMPTY_DOCUMENT", "ENCODING_ERROR", "FILE_TOO_LARGE", "HF_AUTH_REQUIRED", "HF_DATASET_INVALID",
        "HF_DATASET_NOT_FOUND", "HF_FIELD_MISSING", "HF_NETWORK_ERROR", "HOST_NOT_ALLOWED", "INTERNAL",
        "INVALID_REQUEST", "LOADER_TIMEOUT", "LOOP_LIMIT_EXCEEDED", "NOT_FOUND", "NO_TEXT_LAYER",
        "PATH_NOT_ALLOWED", "PDF_CORRUPT", "PDF_ENCRYPTED", "PRIVACY_VIOLATION", "REQUEST_TIMEOUT",
        "RUN_LIMIT_EXCEEDED", "TIMEOUT", "TOO_MANY_CHUNKS", "TOO_MANY_PAGES", "UNAUTHORIZED",
        "UNSUPPORTED_FORMAT", "UPSTREAM_MODEL_ERROR",
    }
)  # fmt: skip


class RagError(Exception):
    """An error with a stable code, a safe message and a details object.

    ``details`` never holds secrets, stack traces or document text.
    """

    def __init__(self, code: str, message: str = "", details: dict[str, Any] | None = None):
        self.code = code
        self.message = message or code.replace("_", " ").capitalize()
        self.details: dict[str, Any] = dict(details or {})
        super().__init__(f"{code}: {self.message}")

    def payload(self) -> dict[str, dict[str, Any]]:
        return {"error": {"code": self.code, "message": self.message, "details": self.details}}


class BudgetExceeded(RagError):
    def __init__(self, details: dict[str, Any] | None = None):
        super().__init__("BUDGET_EXCEEDED", "The per-request token budget was reached.", details)


class UpstreamModelError(RagError):
    def __init__(self, message: str = "", details: dict[str, Any] | None = None):
        super().__init__(
            "UPSTREAM_MODEL_ERROR",
            message or "The local model server failed. Check that it is running and the model is installed.",
            details,
        )
