"""Model factory. Every build goes through ``check_endpoint``; clients are hermetic.

Hermetic means: explicit validated ``base_url`` (``localhost`` becomes the ``127.0.0.1`` literal),
``trust_env=False`` and ``follow_redirects=False``, so proxy and endpoint environment variables
and HTTP redirects cannot move model traffic (TECH_STACK: Privacy guard, rule 4).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import httpx
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from agentic_rag.config.privacy import check_endpoint, role_spec
from agentic_rag.config.schema import AppConfig, ModelSpec, PrivacyConfig
from agentic_rag.errors import RagError

ROLES = ("dispatcher", "synthesizer")
PLACEHOLDER_KEY = "local-server-placeholder"  # local servers that insist on a key accept anything


def _missing_extra(extra: str, package: str) -> RagError:
    return RagError(
        "CONFIG_INVALID",
        f"The {package} package is not installed. Install it with: pip install 'agentic-rag[{extra}]'",
        {"extra": extra},
    )


def _api_key(spec: ModelSpec, field: str) -> str:
    if not spec.api_key_env:
        return PLACEHOLDER_KEY
    value = os.environ.get(spec.api_key_env)
    if not value:
        raise RagError(
            "CONFIG_INVALID",
            f"{field}.api_key_env names the variable {spec.api_key_env}, which is not set.",
            {"field": f"{field}.api_key_env"},
        )
    return value


def _httpx_kwargs(timeout_s: float) -> dict[str, Any]:
    return {"trust_env": False, "follow_redirects": False, "timeout": timeout_s}


def _build_chat(spec: ModelSpec, privacy: PrivacyConfig, field: str, key_field: str | None = None) -> BaseChatModel:
    base_url = check_endpoint(spec, privacy, field=field)
    if spec.provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            raise _missing_extra("ollama", "langchain-ollama") from None
        return ChatOllama(
            model=spec.model,
            base_url=base_url,
            temperature=spec.temperature,
            num_predict=spec.max_tokens,
            client_kwargs=_httpx_kwargs(spec.timeout_s),
        )
    if spec.provider == "openai_compatible":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            raise _missing_extra("openai-compatible", "langchain-openai") from None
        return ChatOpenAI(
            model=spec.model,
            base_url=base_url,
            api_key=_api_key(spec, key_field or field),  # type: ignore[arg-type]
            temperature=spec.temperature,
            max_tokens=spec.max_tokens,  # type: ignore[call-arg]
            max_retries=0,
            timeout=spec.timeout_s,
            openai_proxy=None,  # never read OPENAI_PROXY from the environment
            http_client=httpx.Client(**_httpx_kwargs(spec.timeout_s)),
            http_async_client=httpx.AsyncClient(**_httpx_kwargs(spec.timeout_s)),
        )
    raise RagError(
        "CONFIG_INVALID", f"Provider {spec.provider!r} cannot serve chat.", {"field": f"{field}.provider"}
    )


def build_chat_models(
    cfg: AppConfig, overrides: Mapping[str, Mapping[str, Any]] | None = None
) -> dict[str, BaseChatModel]:
    """One chat model per role. ``overrides`` (per query, Python only) goes through the same guard."""
    overrides = overrides or {}
    unknown = sorted(set(overrides) - set(ROLES))
    if unknown:
        raise RagError("INVALID_REQUEST", f"Unknown model role override: {', '.join(unknown)}.")
    out: dict[str, BaseChatModel] = {}
    for role in ROLES:
        spec = role_spec(cfg, role, overrides.get(role))  # type: ignore[arg-type]
        has_own_key = getattr(cfg.models.roles, role).api_key_env is not None
        key_field = f"models.roles.{role}" if has_own_key else "models.chat"
        out[role] = _build_chat(spec, cfg.privacy, f"models.roles.{role}", key_field)
    return out


def build_embeddings(cfg: AppConfig) -> Embeddings:
    spec, field = cfg.models.embeddings, "models.embeddings"
    base_url = check_endpoint(spec, cfg.privacy, field=field)
    if spec.provider == "ollama":
        try:
            from langchain_ollama import OllamaEmbeddings
        except ImportError:
            raise _missing_extra("ollama", "langchain-ollama") from None
        return OllamaEmbeddings(model=spec.model, base_url=base_url, client_kwargs=_httpx_kwargs(spec.timeout_s))
    if spec.provider == "openai_compatible":
        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError:
            raise _missing_extra("openai-compatible", "langchain-openai") from None
        return OpenAIEmbeddings(
            model=spec.model,
            base_url=base_url,
            api_key=_api_key(spec, field),  # type: ignore[arg-type]
            max_retries=0,
            timeout=spec.timeout_s,
            openai_proxy=None,  # never read OPENAI_PROXY from the environment
            check_embedding_ctx_length=False,  # avoids a tiktoken download; the server limits input itself
            http_client=httpx.Client(**_httpx_kwargs(spec.timeout_s)),
            http_async_client=httpx.AsyncClient(**_httpx_kwargs(spec.timeout_s)),
        )
    if spec.provider == "huggingface_local":
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            raise _missing_extra("local-embeddings", "langchain-huggingface and sentence-transformers") from None
        return HuggingFaceEmbeddings(model_name=spec.model)
    raise RagError(
        "CONFIG_INVALID", f"Provider {spec.provider!r} cannot serve embeddings.", {"field": f"{field}.provider"}
    )
