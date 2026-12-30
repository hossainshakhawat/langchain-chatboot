"""M1.1: privacy guard (rows F20, F21, X7, X8, X11)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import structlog
import yaml

from agentic_rag.config import check_endpoint, load_config, set_telemetry_env
from agentic_rag.config.privacy import enforce_privacy, role_spec, validate_allowed_hosts
from agentic_rag.config.schema import ModelSpec, PrivacyConfig
from agentic_rag.errors import RagError
from tests.fakes import config_dict, make_config

TRACING = ["LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGCHAIN_TRACING", "LANGSMITH_TRACING_V2"]


def spec(url: str | None, provider: str = "ollama", model: str = "llama3:8b") -> ModelSpec:
    return ModelSpec(provider=provider, model=model, base_url=url)


def violation(fn: Any, kind: str) -> None:
    with pytest.raises(RagError) as info:
        fn()
    assert info.value.code == "PRIVACY_VIOLATION", info.value.payload()
    assert info.value.details["kind"] == kind


def write(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:11434", "http://127.0.0.1:11434"),
        ("http://127.0.0.1:11434", "http://127.0.0.1:11434"),
        ("http://127.0.0.2:9", "http://127.0.0.2:9"),
        ("http://[::1]:11434", "http://[::1]:11434"),
        ("http://[::ffff:127.0.0.1]:11434", "http://127.0.0.1:11434"),
        ("http://localhost:8000/v1", "http://127.0.0.1:8000/v1"),
        ("https://127.0.0.1", "https://127.0.0.1"),
    ],
)
def test_loopback_forms_accepted(url: str, expected: str) -> None:
    assert check_endpoint(spec(url), PrivacyConfig()) == expected


@pytest.mark.parametrize(
    "url",
    [
        "http://8.8.8.8:11434", "http://example.com", "http://localhost.evil.com",
        "http://127.0.0.1.evil.com", "http://user:pw@127.0.0.1:11434", "http://***@evil.com",  # pragma: allowlist secret
        "http://127.0.0.1:11434@evil.com", "http://127.0.0.1\\@evil.com", "ftp://127.0.0.1",
        "http://[::ffff:8.8.8.8]", "http://0.0.0.0", "http://2130706433", "http://0x7f.1",
        "http://127.0.0.1 .evil.com", "http://", "not a url", "http://127.0.0.1?x=http://evil.com",
        "http://192.168.1.20:11434", "http://10.0.0.5", "http://169.254.1.1", "http://[fe80::1]",
        "http://[fd00::1]", "http://[::1%eth0]", "http://[fe80::1%25eth0]", "http://[::1%251]",
    ],
)  # fmt: skip
def test_non_loopback_base_url_rejected(url: str) -> None:
    violation(lambda: check_endpoint(spec(url), PrivacyConfig()), "endpoint")


def test_ipv6_scope_id_is_rejected_even_for_loopback_and_in_allowed_hosts() -> None:
    """ARCH R1 minor: ``[::1%eth0]`` names an interface, not a plain loopback literal."""
    violation(lambda: check_endpoint(spec("http://[::1%eth0]:11434"), PrivacyConfig()), "endpoint")
    violation(lambda: validate_allowed_hosts(PrivacyConfig(allowed_hosts=["fe80::1%eth0"])), "endpoint")


@pytest.mark.parametrize("url", ["http://127.0.0.1:0", "http://127.0.0.1:99999", "http://127.0.0.1:abc", "http://127.0.0.1:-1"])
def test_base_url_port_out_of_range_rejected(url: str) -> None:
    violation(lambda: check_endpoint(spec(url), PrivacyConfig()), "endpoint")


def test_lan_host_rejected_unless_listed_in_allowed_hosts() -> None:
    url = "http://192.168.1.20:11434"
    violation(lambda: check_endpoint(spec(url), PrivacyConfig()), "endpoint")
    assert check_endpoint(spec(url), PrivacyConfig(allowed_hosts=["192.168.1.20"])) == url
    # listing one box does not open the others
    violation(lambda: check_endpoint(spec("http://192.168.1.21"), PrivacyConfig(allowed_hosts=["192.168.1.20"])), "endpoint")


@pytest.mark.parametrize("host", ["8.8.8.8", "example.com", "127.0.0.1", "93.184.216.34", "0.0.0.0"])  # noqa: S104
def test_allowed_hosts_rejects_public_ip(host: str) -> None:
    cfg = make_config(privacy={"allowed_hosts": [host]})
    violation(lambda: enforce_privacy(cfg), "endpoint")


def test_remote_provider_name_rejected() -> None:
    for provider in ("openai", "anthropic", "azure", ""):
        violation(lambda p=provider: check_endpoint(spec(None, p), PrivacyConfig()), "provider")  # type: ignore[misc]


@pytest.mark.parametrize("model", ["qwen:7b-cloud", "x:cloud", "Y-CLOUD", "m:Cloud", " a:cloud "])
def test_cloud_model_tag_rejected(model: str, tmp_path: Path) -> None:
    violation(lambda: check_endpoint(spec(None, model=model), PrivacyConfig()), "model")
    chat = config_dict()
    chat["models"]["chat"]["model"] = model
    violation(lambda: load_config(write(tmp_path, chat)), "model")
    emb = config_dict()
    emb["models"]["embeddings"]["model"] = model
    violation(lambda: load_config(write(tmp_path, emb)), "model")
    role = config_dict(models={"roles": {"synthesizer": {"model": model}}})
    violation(lambda: load_config(write(tmp_path, role)), "model")
    assert check_endpoint(spec(None, model="llama3:8b"), PrivacyConfig()) is not None


def test_role_override_to_remote_base_url_rejected(tmp_path: Path) -> None:
    data = config_dict(models={"roles": {"dispatcher": {"base_url": "http://8.8.8.8:1"}}})
    violation(lambda: load_config(write(tmp_path, data)), "endpoint")
    data = config_dict(models={"roles": {"synthesizer": {"provider": "openai"}}})
    violation(lambda: load_config(write(tmp_path, data)), "provider")


def test_env_override_to_remote_base_url_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_MODELS__CHAT__BASE_URL", "http://8.8.8.8:1")
    violation(lambda: load_config(write(tmp_path, config_dict())), "endpoint")
    monkeypatch.delenv("RAG_MODELS__CHAT__BASE_URL")
    monkeypatch.setenv("RAG_MODELS__EMBEDDINGS__PROVIDER", "openai")
    violation(lambda: load_config(write(tmp_path, config_dict())), "provider")


def test_role_spec_inherits_chat_fields() -> None:
    cfg = make_config(models={"roles": {"synthesizer": {"temperature": 0.5, "max_tokens": 99}}})
    eff = role_spec(cfg, "synthesizer")
    assert eff.provider == "ollama" and eff.temperature == 0.5
    assert eff.timeout_s == 120 and eff.max_tokens == 99
    assert role_spec(cfg, "dispatcher").max_tokens == 300


@pytest.mark.parametrize("var", TRACING)
@pytest.mark.parametrize("value", ["true", "True", "1", "yes"])
def test_tracing_env_rejected_while_remote_disallowed(var: str, value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(var, value)
    violation(lambda: enforce_privacy(make_config()), "tracing")


@pytest.mark.parametrize("var", TRACING)
@pytest.mark.parametrize("value", ["", "false", "0"])
def test_tracing_env_off_values_pass(var: str, value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(var, value)
    enforce_privacy(make_config())


def test_set_telemetry_env_disables_all_four_tracing_vars() -> None:
    set_telemetry_env(make_config())
    assert all(os.environ[var] == "false" for var in TRACING)


def test_telemetry_flags_set_at_startup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("ANONYMIZED_TELEMETRY", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK"):
        monkeypatch.delenv(var, raising=False)
    load_config(write(tmp_path, config_dict()))
    assert os.environ["ANONYMIZED_TELEMETRY"] == "False"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert os.environ["DO_NOT_TRACK"] == "1"
    assert all(os.environ[v] == "false" for v in TRACING)


def test_offline_flag_sets_hf_offline_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("HF_DATASETS_OFFLINE", raising=False)
    load_config(write(tmp_path, config_dict(privacy={"offline": False})))
    assert "HF_HUB_OFFLINE" not in os.environ
    load_config(write(tmp_path, config_dict(privacy={"offline": True})))
    assert os.environ["HF_HUB_OFFLINE"] == "1" and os.environ["HF_DATASETS_OFFLINE"] == "1"


def test_remote_egress_flag_true_logs_warning_each_start(tmp_path: Path) -> None:
    data = config_dict(privacy={"allow_remote_providers": True})
    for _ in range(2):
        with structlog.testing.capture_logs() as logs:
            load_config(write(tmp_path, data))
        assert [e for e in logs if e["event"] == "remote_egress_enabled"]


def test_remote_flag_lifts_provider_endpoint_and_tracing_rules_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = config_dict(privacy={"allow_remote_providers": True})
    data["models"]["chat"] = {"provider": "openai_compatible", "model": "m", "base_url": "http://8.8.8.8/v1"}
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    assert load_config(write(tmp_path, data)).privacy.allow_remote_providers
    data["models"]["chat"]["model"] = "m:cloud"
    violation(lambda: load_config(write(tmp_path, data)), "model")


def test_proxy_environment_only_logs_warning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    with structlog.testing.capture_logs() as logs:
        load_config(write(tmp_path, config_dict()))
    assert any(e["event"] == "proxy_environment_ignored" for e in logs)


def test_privacy_guard_passed_is_logged(tmp_path: Path) -> None:
    with structlog.testing.capture_logs() as logs:
        load_config(write(tmp_path, config_dict()))
    assert any(e["event"] == "privacy_guard_passed" for e in logs)


def test_openai_compatible_without_base_url_is_config_invalid() -> None:
    with pytest.raises(RagError) as info:
        check_endpoint(spec(None, "openai_compatible"), PrivacyConfig())
    assert info.value.code == "CONFIG_INVALID"


def test_ollama_default_base_url_is_loopback_literal() -> None:
    assert check_endpoint(spec(None), PrivacyConfig()) == "http://127.0.0.1:11434"
    assert check_endpoint(spec(None, "huggingface_local"), PrivacyConfig()) is None
