"""Dependencies shared by the graph nodes."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from agentic_rag.config.schema import AppConfig
from agentic_rag.store.base import ChunkStore


@dataclass
class GraphDeps:
    cfg: AppConfig
    store: ChunkStore
    embeddings: Any  # a LangChain Embeddings (async methods are used)
    chat_models: Mapping[str, BaseChatModel]
    clock: Callable[[], float] = time.monotonic  # deadlines read this clock; tests inject a FakeClock
    extra: dict[str, Any] = field(default_factory=dict)
