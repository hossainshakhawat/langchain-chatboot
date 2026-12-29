"""Test doubles. Built without importing any provider package (PLAN: M1.2)."""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Sequence
from typing import Any

from agentic_rag.config.schema import AppConfig

LOCAL_SPEC = {"provider": "ollama", "model": "chat-model", "base_url": "http://127.0.0.1:11434"}
EMBED_SPEC = {"provider": "ollama", "model": "embed-model"}


def merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def config_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "version": 1,
        "models": {"chat": dict(LOCAL_SPEC), "embeddings": dict(EMBED_SPEC)},
    }
    return merge(base, overrides)


def make_config(**overrides: Any) -> AppConfig:
    """A valid in-memory config (schema validation only, no guard)."""
    return AppConfig.model_validate(config_dict(**overrides))


class FakeClock:
    """Injected as ``Deadline``'s clock so deadline tests never sleep."""

    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def sleep_forever() -> None:
    await asyncio.sleep(3600)


def as_list(vector: Sequence[float]) -> list[float]:
    return [float(x) for x in vector]
