"""Dependencies shared by the graph nodes."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from agentic_rag.config.privacy import role_spec
from agentic_rag.config.schema import AppConfig, ModelSpec
from agentic_rag.store.base import ChunkStore


@dataclass
class GraphDeps:
    cfg: AppConfig
    store: ChunkStore
    embeddings: Any  # a LangChain Embeddings (async methods are used)
    chat_models: Mapping[str, BaseChatModel]
    clock: Callable[[], float] = time.monotonic  # deadlines read this clock; tests inject a FakeClock
    extra: dict[str, Any] = field(default_factory=dict)

    def identity(self, role: str) -> dict[str, str | None]:
        """Model and provider names for monitoring: from the client object when it says, else from the config."""
        spec: ModelSpec
        if role == "embed":
            spec = self.cfg.models.embeddings
            obj: Any = self.embeddings
        else:
            spec = role_spec(self.cfg, role)  # type: ignore[arg-type]
            obj = self.chat_models.get(role)
        named = getattr(obj, "model", None) or getattr(obj, "model_name", None)
        return {"model": named if isinstance(named, str) else spec.model, "provider": spec.provider}
