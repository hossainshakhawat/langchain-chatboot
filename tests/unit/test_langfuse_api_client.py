"""The SDK's own API client (``client.api``, ``auth_check()``) is as hermetic as the exporter.

With the explicit span exporter nothing in this application calls the SDK's API client, but the SDK object is
reachable (``tel._backend._client``) and the adapter promises that its ``httpx`` client has ``trust_env=False`` and
that ``base_url`` is the configured host, not ``LANGFUSE_HOST`` / ``LANGFUSE_BASE_URL``. These tests make the SDK
use that client, with the environment pointing at a second loopback server.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

pytest.importorskip("langfuse")

from tests.fake_langfuse import fake_langfuse  # noqa: E402
from tests.unit.test_langfuse_backend import telemetry  # noqa: E402

PROXIES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
API_PATH = "GET /api/public/projects"  # what ``auth_check()`` requests


@pytest.fixture(autouse=True)
def fresh_sdk() -> Iterator[None]:
    yield
    from langfuse._client.resource_manager import LangfuseResourceManager

    LangfuseResourceManager.reset()


def call_the_sdk_api(client: Any) -> None:
    try:
        client.auth_check()  # the fake server answers with an empty body: the SDK may raise, the request is what counts
    except Exception:  # noqa: BLE001, S110
        pass


def test_the_sdk_api_client_goes_to_the_configured_host_not_to_langfuse_host(monkeypatch: pytest.MonkeyPatch) -> None:
    with fake_langfuse() as good, fake_langfuse() as evil:
        monkeypatch.setenv("LANGFUSE_HOST", evil.url)
        monkeypatch.setenv("LANGFUSE_BASE_URL", evil.url)
        tel = telemetry(good.url)
        call_the_sdk_api(tel._backend._client)  # test-only access to the SDK client behind the adapter
        tel.shutdown()
        assert API_PATH in good.paths(), good.paths()
        assert evil.requests == []


def test_the_sdk_api_client_ignores_the_proxy_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    with fake_langfuse() as good, fake_langfuse() as proxy:
        for var in PROXIES:
            monkeypatch.setenv(var, proxy.url)
        monkeypatch.setenv("NO_PROXY", "")
        monkeypatch.setenv("no_proxy", "")
        tel = telemetry(good.url)
        call_the_sdk_api(tel._backend._client)
        tel.shutdown()
        assert API_PATH in good.paths(), good.paths()
        assert proxy.requests == []


def test_the_sdk_api_client_does_not_follow_a_redirect() -> None:
    with fake_langfuse() as target, fake_langfuse() as hop:
        hop.mode, hop.redirect_to = "redirect", target.url + "/api/public/projects"
        tel = telemetry(hop.url)
        call_the_sdk_api(tel._backend._client)
        tel.shutdown()
        assert API_PATH in hop.paths()
        assert target.requests == []
