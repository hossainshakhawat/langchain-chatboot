"""M1.2: hermetic clients against real loopback listeners (rows X7). Rows: redirect, proxy, env redirection."""

from __future__ import annotations

import httpx
import pytest

from agentic_rag.errors import RagError
from agentic_rag.llm import build_embeddings
from agentic_rag.runtime import error_info
from tests.fake_server import FakeServer, redirecting_to
from tests.fakes import make_config, word_vector


def ollama_cfg(url: str) -> object:
    return make_config(models={"embeddings": {"provider": "ollama", "model": "m", "base_url": url}})


def openai_cfg(url: str) -> object:
    spec = {"provider": "openai_compatible", "model": "m", "base_url": f"{url}/v1"}
    return make_config(models={"chat": spec, "embeddings": spec})


async def test_ollama_embeddings_reach_the_fake_server() -> None:
    with FakeServer() as server:
        vector = await build_embeddings(ollama_cfg(server.url)).aembed_query("hello")  # type: ignore[arg-type]
    assert vector == pytest.approx(word_vector("hello"))
    assert server.requests == ["/api/embed"]


async def test_openai_compatible_embeddings_reach_the_fake_server() -> None:
    with FakeServer() as server:
        vector = await build_embeddings(openai_cfg(server.url)).aembed_query("hello")  # type: ignore[arg-type]
    assert vector == pytest.approx(word_vector("hello"))
    assert server.requests == ["/v1/embeddings"]


async def test_endpoint_env_vars_do_not_redirect_client(monkeypatch: pytest.MonkeyPatch) -> None:
    with FakeServer() as configured, FakeServer() as decoy:
        for var in ("OLLAMA_HOST", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
            monkeypatch.setenv(var, decoy.url)
        monkeypatch.setenv("OPENAI_PROXY", decoy.url)
        await build_embeddings(ollama_cfg(configured.url)).aembed_query("x")  # type: ignore[arg-type]
        await build_embeddings(openai_cfg(configured.url)).aembed_query("x")  # type: ignore[arg-type]
    assert configured.requests == ["/api/embed", "/v1/embeddings"]
    assert decoy.requests == []


@pytest.mark.parametrize("make_cfg", [ollama_cfg, openai_cfg])
async def test_client_does_not_follow_redirect_to_non_loopback(make_cfg: object) -> None:
    """The second loopback listener stands in for the foreign redirect target."""
    with FakeServer() as target:
        redirecting = FakeServer(redirecting_to(target.url))
        with redirecting:
            with pytest.raises(Exception) as info:  # noqa: PT011 - library-specific type
                await build_embeddings(make_cfg(redirecting.url)).aembed_query("secret text")  # type: ignore[operator]
        assert target.requests == [], "the redirect target saw a request"
        assert len(redirecting.requests) >= 1
    assert error_info(info.value).code == "UPSTREAM_MODEL_ERROR"


async def test_client_ignores_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    with FakeServer() as model, FakeServer() as proxy:
        for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "OPENAI_PROXY", "http_proxy", "https_proxy"):
            monkeypatch.setenv(var, proxy.url)
        await build_embeddings(ollama_cfg(model.url)).aembed_query("x")  # type: ignore[arg-type]
        await build_embeddings(openai_cfg(model.url)).aembed_query("x")  # type: ignore[arg-type]
        assert model.requests == ["/api/embed", "/v1/embeddings"]
        assert proxy.requests == []


async def test_proxy_control_a_default_httpx_client_does_use_the_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Negative control: without trust_env=False the same proxy variable DOES capture traffic."""
    with FakeServer() as model, FakeServer() as proxy:
        monkeypatch.setenv("HTTP_PROXY", proxy.url)
        async with httpx.AsyncClient() as client:
            await client.post(f"{model.url}/api/embed", json={})
        assert proxy.requests, "control failed: the proxy variable had no effect, so the test above proves nothing"
        assert model.requests == []


def test_guard_error_is_a_rag_error() -> None:
    with pytest.raises(RagError):
        build_embeddings(make_config(models={"embeddings": {"provider": "openai", "model": "m"}}))
