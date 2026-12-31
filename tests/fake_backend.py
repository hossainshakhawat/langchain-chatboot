"""A recording backend for the telemetry facade (no SDK, no network). Shared by the unit and integration tests."""

from __future__ import annotations

import time
from typing import Any

CANARY = "CANARYtext-ZZZ-9q"  # has capitals and a hyphen: cannot pass the id, task, enum or code shapes


class FakeBackend:
    def __init__(self) -> None:
        self.starts: list[dict[str, Any]] = []
        self.updates: list[dict[str, Any]] = []
        self.ends: list[Any] = []
        self.flushes: list[float] = []
        self.shutdowns: list[float] = []
        self.sink: Any = None
        self.fail: set[str] = set()
        self.flush_seconds = 0.0
        self.abandoned = 0

    def bind(self, sink: Any) -> None:
        self.sink = sink

    def start(self, name: str, kind: str, parent: Any, attrs: dict[str, Any]) -> Any:
        if "start" in self.fail:
            raise RuntimeError(f"backend down {CANARY}")
        handle = {"id": len(self.starts), "name": name}
        self.starts.append({"handle": handle, "name": name, "kind": kind, "parent": parent, "attrs": dict(attrs)})
        return handle

    def update(
        self,
        handle: Any,
        attrs: dict[str, Any],
        *,
        input: Any = None,  # noqa: A002
        output: Any = None,
        error: bool = False,
        level: str | None = None,
        status_message: str | None = None,
    ) -> None:
        if "update" in self.fail:
            raise RuntimeError("update failed")
        self.updates.append(
            {
                "handle": handle, "attrs": dict(attrs), "input": input, "output": output, "error": error,
                "level": level, "status_message": status_message,
            }
        )  # fmt: skip

    def end(self, handle: Any) -> None:
        if "end" in self.fail:
            raise RuntimeError("end failed")
        self.ends.append(handle)

    def flush(self, timeout_s: float) -> None:
        if "flush" in self.fail:
            raise RuntimeError("flush failed")
        time.sleep(self.flush_seconds)
        self.flushes.append(timeout_s)

    def shutdown(self, timeout_s: float) -> None:
        time.sleep(self.flush_seconds)
        self.shutdowns.append(timeout_s)

    def abandon(self) -> None:
        if "abandon" in self.fail:
            raise RuntimeError("abandon failed")
        self.abandoned += 1

    def everything(self) -> str:
        return repr((self.starts, self.updates, self.ends))

    # ---- helpers for assertions on a finished trace

    def span(self, name: str) -> dict[str, Any]:
        """The first started span with this name, with every attribute set on it merged in."""
        start = next(s for s in self.starts if s["name"] == name)
        return self._merged(start)

    def spans(self, name: str) -> list[dict[str, Any]]:
        return [self._merged(s) for s in self.starts if s["name"] == name]

    def _merged(self, start: dict[str, Any]) -> dict[str, Any]:
        attrs = dict(start["attrs"])
        error = False
        content: dict[str, Any] = {}
        extra: dict[str, Any] = {}
        for update in self.updates:
            if update["handle"] is start["handle"]:
                attrs.update(update["attrs"])
                error = error or update["error"]
                content.update({k: update[k] for k in ("input", "output") if update[k] is not None})
                extra.update({k: update[k] for k in ("level", "status_message") if update[k] is not None})
        parent = next((s["name"] for s in self.starts if s["handle"] is start["parent"]), None)
        return {"name": start["name"], "kind": start["kind"], "parent": parent, "attrs": attrs, "error": error, **content, **extra}
