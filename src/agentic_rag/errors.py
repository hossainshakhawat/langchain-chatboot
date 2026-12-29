"""The single error type shared by the library, CLI and HTTP API."""

from __future__ import annotations

from typing import Any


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
