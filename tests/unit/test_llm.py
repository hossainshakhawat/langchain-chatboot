"""M1.2: model factory (rows X7, X8). Real client classes are built; nothing touches the network."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from agentic_rag.errors import RagError
from agentic_rag.llm import build_chat_models, build_embeddings
from tests.fakes import make_config

REPO = Path(__file__).resolve().parents[2]


def httpx_clients(model: Any) -> list[httpx.Client | httpx.AsyncClient]:
    """Reach the httpx clients inside a built LangChain model (private attributes; see TECH_STACK ledger)."""
    name = type(model).__name__
    if name == "ChatOllama":
        return [model._client._client, model._async_client._client]
    if name == "OllamaEmbeddings":
        return [model._client._client, model._async_client._client]
    if name == "ChatOpenAI":
        return [model.root_client._client, model.root_async_client._client]
    if name == "OpenAIEmbeddings":
        return [model.client._client._client, model.async_client._client._client]
    raise AssertionError(name)


def base_url_of(model: Any) -> str:
    name = type(model).__name__
    if name == "ChatOpenAI":
        return str(model.root_client.base_url).rstrip("/")
    if name == "OpenAIEmbeddings":
        return str(model.client._client.base_url).rstrip("/")
    return str(httpx_clients(model)[0].base_url).rstrip("/")


def openai_cfg(base_url: str = "http://localhost:8000/v1", **kw: Any) -> Any:
    spec = {"provider": "openai_compatible", "model": "m", "base_url": base_url}
    return make_config(models={"chat": spec, "embeddings": dict(spec)}, **kw)


def test_ollama_models_are_built_for_both_roles() -> None:
    models = build_chat_models(make_config())
    assert set(models) == {"dispatcher", "synthesizer"}
    assert type(models["synthesizer"]).__name__ == "ChatOllama"
    assert type(build_embeddings(make_config())).__name__ == "OllamaEmbeddings"


def test_client_built_with_trust_env_false_and_no_redirects() -> None:
    cfg_ollama, cfg_openai = make_config(), openai_cfg()
    built = [
        *build_chat_models(cfg_ollama).values(),
        build_embeddings(cfg_ollama),
        *build_chat_models(cfg_openai).values(),
        build_embeddings(cfg_openai),
    ]
    assert {type(m).__name__ for m in built} == {"ChatOllama", "OllamaEmbeddings", "ChatOpenAI", "OpenAIEmbeddings"}
    for model in built:
        for client in httpx_clients(model):
            assert client.trust_env is False, type(model).__name__
            assert client.follow_redirects is False, type(model).__name__


def test_localhost_is_rewritten_to_loopback_literal() -> None:
    cfg = make_config(models={"chat": {"provider": "ollama", "model": "m", "base_url": "http://localhost:11434"}})
    assert base_url_of(build_chat_models(cfg)["synthesizer"]) == "http://127.0.0.1:11434"
    assert base_url_of(build_embeddings(openai_cfg("http://localhost:8000/v1"))) == "http://127.0.0.1:8000/v1"


def test_endpoint_env_vars_do_not_redirect_client_when_base_url_omitted(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("OLLAMA_HOST", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.setenv(var, "http://127.0.0.1:9")
    cfg = make_config(models={"chat": {"provider": "ollama", "model": "m"}})  # no base_url
    assert base_url_of(build_chat_models(cfg)["synthesizer"]) == "http://127.0.0.1:11434"
    assert base_url_of(build_embeddings(cfg)) == "http://127.0.0.1:11434"
    monkeypatch.setenv("OPENAI_PROXY", "http://127.0.0.1:9")
    assert base_url_of(build_chat_models(openai_cfg())["dispatcher"]) == "http://127.0.0.1:8000/v1"


def test_placeholder_key_comes_from_named_env_var_or_a_constant(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_PLACEHOLDER", "local-placeholder-value")
    spec = {"provider": "openai_compatible", "model": "m", "base_url": "http://127.0.0.1:8000/v1"}
    named = make_config(models={"chat": {**spec, "api_key_env": "LOCAL_PLACEHOLDER"}, "embeddings": spec})
    assert build_chat_models(named)["synthesizer"].openai_api_key.get_secret_value() == "local-placeholder-value"  # type: ignore[attr-defined]
    plain = build_chat_models(openai_cfg())["synthesizer"]
    assert plain.openai_api_key.get_secret_value()  # type: ignore[attr-defined]


def test_unset_api_key_env_variable_is_config_invalid() -> None:
    spec = {"provider": "openai_compatible", "model": "m", "base_url": "http://127.0.0.1:8000/v1"}
    cfg = make_config(models={"chat": {**spec, "api_key_env": "NOT_SET_ANYWHERE_123"}, "embeddings": spec})
    with pytest.raises(RagError) as info:
        build_chat_models(cfg)
    assert info.value.code == "CONFIG_INVALID"
    assert info.value.details["field"] == "models.chat.api_key_env"


def test_role_limits_reach_the_client() -> None:
    models = build_chat_models(make_config())
    assert models["dispatcher"].num_predict == 300  # type: ignore[attr-defined]
    assert models["synthesizer"].num_predict == 800  # type: ignore[attr-defined]
    assert models["synthesizer"].temperature == 0.1  # type: ignore[attr-defined]


def test_query_model_override_to_remote_rejected() -> None:
    cfg = make_config()
    for override, kind in (
        ({"synthesizer": {"base_url": "http://8.8.8.8:1"}}, "endpoint"),
        ({"dispatcher": {"provider": "openai"}}, "provider"),
        ({"synthesizer": {"model": "x:cloud"}}, "model"),
    ):
        with pytest.raises(RagError) as info:
            build_chat_models(cfg, overrides=override)
        assert info.value.code == "PRIVACY_VIOLATION" and info.value.details["kind"] == kind


def test_local_override_is_applied() -> None:
    models = build_chat_models(make_config(), overrides={"synthesizer": {"model": "other-model"}})
    assert models["synthesizer"].model == "other-model"  # type: ignore[attr-defined]
    assert models["dispatcher"].model == "chat-model"  # type: ignore[attr-defined]


def test_every_build_calls_check_endpoint_so_a_non_loopback_config_is_refused() -> None:
    """make_config skips the guard on purpose: llm.py must apply it itself."""
    bad = make_config(models={"chat": {"provider": "ollama", "model": "m", "base_url": "http://8.8.8.8:11434"}})
    with pytest.raises(RagError) as info:
        build_chat_models(bad)
    assert info.value.details["kind"] == "endpoint"
    bad_embed = make_config(models={"embeddings": {"provider": "ollama", "model": "m", "base_url": "http://example.com"}})
    with pytest.raises(RagError) as info2:
        build_embeddings(bad_embed)
    assert info2.value.details["kind"] == "endpoint"


def test_missing_extra_is_config_invalid_with_install_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "langchain_ollama", None)
    with pytest.raises(RagError) as info:
        build_chat_models(make_config())
    assert info.value.code == "CONFIG_INVALID"
    assert "agentic-rag[ollama]" in info.value.message


def test_huggingface_local_without_its_extra_is_config_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "langchain_huggingface", None)
    cfg = make_config(models={"embeddings": {"provider": "huggingface_local", "model": "some-local-dir"}})
    with pytest.raises(RagError) as info:
        build_embeddings(cfg)
    assert info.value.code == "CONFIG_INVALID"
    assert "local-embeddings" in info.value.message


def test_fakes_and_runtime_import_without_any_provider_package() -> None:
    out = subprocess.run(  # noqa: S603
        [sys.executable, str(REPO / "tests" / "helpers_import_probe.py")],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONPATH": f"{REPO}:{REPO / 'src'}", "PATH": "/usr/bin:/bin"},
    )
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []
