"""O1: the observability.langfuse config section and its place in the privacy guard."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import structlog
import yaml

from agentic_rag.config import load_config, set_telemetry_env
from agentic_rag.config.privacy import check_observability, enforce_privacy
from agentic_rag.errors import RagError
from tests.fakes import config_dict, make_config

PUBLIC = "pk-lf-0123456789abcdef"  # pragma: allowlist secret
SECRET = "sk-lf-fedcba9876543210"  # pragma: allowlist secret


def langfuse(**fields: Any) -> dict[str, Any]:
    return {"observability": {"langfuse": {"enabled": True, "host": "http://127.0.0.1:3000", **fields}}}


@pytest.fixture(autouse=True)
def keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", PUBLIC)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", SECRET)
    for var in ("LANGFUSE_HOST", "LANGFUSE_BASE_URL", "LANGFUSE_TRACING_ENABLED", "LANGFUSE_MEDIA_UPLOAD_ENABLED"):
        monkeypatch.delenv(var, raising=False)


def write(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def rejected(fn: Any, code: str, **details: object) -> RagError:
    with pytest.raises(RagError) as info:
        fn()
    assert info.value.code == code, info.value.payload()
    for key, value in details.items():
        assert info.value.details[key] == value, info.value.payload()
    return info.value


# ------------------------------------------------------------------ defaults


def test_defaults_are_off_with_no_host_and_metadata_only() -> None:
    cfg = make_config()
    lf = cfg.observability.langfuse
    assert lf.enabled is False and lf.host is None and lf.capture_content is False
    assert (lf.public_key_env, lf.secret_key_env) == ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")
    assert 0 < lf.queue_size <= 2048 and lf.flush_timeout_s <= 5 and lf.sample_rate == 1.0
    enforce_privacy(cfg)  # a disabled section needs no host and no keys


def test_unknown_keys_and_out_of_range_values_are_rejected_by_the_schema(tmp_path: Path) -> None:
    for bad in ({"unknown": 1}, {"sample_rate": 1.5}, {"sample_rate": -0.1}, {"queue_size": 0}, {"queue_size": 5000},
                {"flush_timeout_s": 0}, {"flush_timeout_s": 120}, {"max_content_chars": 0}, {"capture_content": "maybe"}):  # fmt: skip
        rejected(lambda bad=bad: load_config(write(tmp_path, config_dict(**langfuse(**bad)))), "CONFIG_INVALID")


def test_key_values_in_the_config_file_are_rejected_names_are_fine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_PK", PUBLIC)
    monkeypatch.setenv("MY_SK", SECRET)
    err = rejected(
        lambda: load_config(write(tmp_path, config_dict(**langfuse(secret_key=SECRET)))), "CONFIG_INVALID"
    )
    assert SECRET not in str(err.payload())
    # a key value pasted where an env-var NAME belongs is rejected, and never echoed
    for field in ("public_key_env", "secret_key_env"):
        err = rejected(
            lambda f=field: load_config(write(tmp_path, config_dict(**langfuse(**{f: PUBLIC})))),
            "CONFIG_INVALID",
            field=f"observability.langfuse.{field}",
        )
        assert PUBLIC not in str(err.payload())
    load_config(write(tmp_path, config_dict(**langfuse(public_key_env="MY_PK", secret_key_env="MY_SK"))))  # pragma: allowlist secret


# ------------------------------------------------------------------ host rules (the guard)


@pytest.mark.parametrize(
    "host",
    ["http://127.0.0.1:3000", "http://localhost:3000", "http://[::1]:3000", "https://127.0.0.1", "http://127.0.0.1:3000/base"],
)
def test_loopback_hosts_are_accepted_and_normalised(host: str, tmp_path: Path) -> None:
    cfg = load_config(write(tmp_path, config_dict(**langfuse(host=host))))
    assert cfg.observability.langfuse.enabled
    normalised = check_observability(cfg)  # what the SDK adapter is given: localhost becomes the 127.0.0.1 literal
    assert normalised and "localhost" not in normalised and normalised.startswith(host.split("//")[0])


@pytest.mark.parametrize(
    "host",
    [
        "https://cloud.langfuse.com", "https://us.cloud.langfuse.com", "http://langfuse.internal:3000",
        "http://8.8.8.8:3000", "http://10.0.0.5:3000", "http://127.0.0.1.evil.com", "http://localhost.evil.com",
        "http://user:pw@127.0.0.1:3000", "http://127.0.0.1@evil.com", "http://127.0.0.1:3000?x=1",  # pragma: allowlist secret
        "http://[::ffff:8.8.8.8]", "http://0.0.0.0:3000", "ftp://127.0.0.1", "127.0.0.1:3000", "http://",
        "http://127.0.0.1 .evil.com", "http://127.0.0.1\n.evil.com",
    ],
)  # fmt: skip
def test_non_loopback_hosts_are_a_privacy_violation_of_kind_observability(host: str) -> None:
    rejected(lambda: enforce_privacy(make_config(**langfuse(host=host))), "PRIVACY_VIOLATION", kind="observability")


def test_private_lan_host_needs_the_exact_ip_in_allowed_hosts() -> None:
    cfg = langfuse(host="http://10.0.0.5:3000")
    rejected(lambda: enforce_privacy(make_config(**cfg)), "PRIVACY_VIOLATION", kind="observability")
    enforce_privacy(make_config(**cfg, privacy={"allowed_hosts": ["10.0.0.5"]}))
    rejected(  # a neighbour address is still rejected
        lambda: enforce_privacy(make_config(**langfuse(host="http://10.0.0.6:3000"), privacy={"allowed_hosts": ["10.0.0.5"]})),
        "PRIVACY_VIOLATION",
        kind="observability",
    )


def test_remote_host_only_with_the_explicit_escape_hatch_and_it_is_logged() -> None:
    cfg = make_config(**langfuse(host="https://cloud.langfuse.com"), privacy={"allow_remote_providers": True})
    with structlog.testing.capture_logs() as logs:
        enforce_privacy(cfg)
    assert any(e["event"] == "remote_observability_enabled" and e["log_level"] == "warning" for e in logs)
    # even then the URL must be well formed: no credentials, no query, http(s) only
    for host in ("https://u:p@cloud.langfuse.com", "https://cloud.langfuse.com?x=1", "ftp://cloud.langfuse.com", "https://"):
        rejected(
            lambda h=host: enforce_privacy(make_config(**langfuse(host=h), privacy={"allow_remote_providers": True})),
            "PRIVACY_VIOLATION",
            kind="observability",
        )


def test_content_capture_is_loopback_only_even_for_a_listed_lan_ip_and_even_with_the_remote_hatch() -> None:
    """M3/B2: ``capture_content: true`` sends questions, prompts and document text. The README promises loopback only."""
    lan = langfuse(host="http://192.168.1.20:3000", capture_content=True)
    cloud = langfuse(host="https://cloud.langfuse.com", capture_content=True)
    # 1. a listed private IP is a valid host for METADATA, not for content
    enforce_privacy(make_config(**langfuse(host="http://192.168.1.20:3000"), privacy={"allowed_hosts": ["192.168.1.20"]}))
    err = rejected(
        lambda: enforce_privacy(make_config(**lan, privacy={"allowed_hosts": ["192.168.1.20"]})),
        "PRIVACY_VIOLATION",
        kind="observability",
        field="observability.langfuse.capture_content",
    )
    assert "192.168.1.20" in err.message and "loopback" in err.message
    # 2. the remote hatch accepts a cloud host for metadata (logged) but never enables content export
    enforce_privacy(make_config(**langfuse(host="https://cloud.langfuse.com"), privacy={"allow_remote_providers": True}))
    rejected(
        lambda: enforce_privacy(make_config(**cloud, privacy={"allow_remote_providers": True})),
        "PRIVACY_VIOLATION",
        kind="observability",
        field="observability.langfuse.capture_content",
    )
    # 3. the hatch with a LAN host is no different
    rejected(
        lambda: enforce_privacy(make_config(**lan, privacy={"allow_remote_providers": True})),
        "PRIVACY_VIOLATION",
        kind="observability",
    )


@pytest.mark.parametrize("host", ["http://127.0.0.1:3000", "http://localhost:3000", "http://[::1]:3000", "http://127.0.0.2:3000"])
def test_content_capture_is_accepted_on_loopback_and_warns_at_startup(host: str) -> None:
    with structlog.testing.capture_logs() as logs:
        enforce_privacy(make_config(**langfuse(host=host, capture_content=True)))
    warnings = [e for e in logs if e["event"] == "langfuse_content_capture_enabled"]
    assert len(warnings) == 1 and warnings[0]["log_level"] == "warning"
    assert "document text" in warnings[0]["note"] and "question" in warnings[0]["note"]
    assert not any(e["event"] == "langfuse_content_capture_enabled" for e in _logs_for(langfuse(host=host)))


def _logs_for(data: dict[str, Any]) -> list[Any]:
    with structlog.testing.capture_logs() as logs:
        enforce_privacy(make_config(**data))
    return logs


def test_the_remote_hatch_warning_says_what_it_does_and_does_not_enable() -> None:
    cfg = make_config(**langfuse(host="https://cloud.langfuse.com"), privacy={"allow_remote_providers": True})
    with structlog.testing.capture_logs() as logs:
        enforce_privacy(cfg)
    (event,) = [e for e in logs if e["event"] == "remote_observability_enabled"]
    assert "METADATA" in event["note"] and "capture_content needs a loopback host" in event["note"]


def test_the_content_capture_warning_is_logged_once_per_process_not_once_per_validation() -> None:
    """R2-4: the config is validated by the loader and again when the application is built (and by `config validate`)."""
    from agentic_rag.config.privacy import reset_announcements

    reset_announcements()
    cfg = make_config(**langfuse(capture_content=True))
    with structlog.testing.capture_logs() as logs:
        enforce_privacy(cfg)
        enforce_privacy(cfg)
        enforce_privacy(cfg)
    assert [e["event"] for e in logs].count("langfuse_content_capture_enabled") == 1
    # a different host or setting is a different fact: announced again
    with structlog.testing.capture_logs() as logs:
        enforce_privacy(make_config(**langfuse(host="http://127.0.0.2:3000", capture_content=True)))
    assert [e["event"] for e in logs].count("langfuse_content_capture_enabled") == 1


def test_the_remote_hatch_warning_is_also_logged_once_per_process() -> None:
    from agentic_rag.config.privacy import reset_announcements

    reset_announcements()
    cfg = make_config(**langfuse(host="https://cloud.langfuse.com"), privacy={"allow_remote_providers": True})
    with structlog.testing.capture_logs() as logs:
        enforce_privacy(cfg)
        enforce_privacy(cfg)
    assert [e["event"] for e in logs].count("remote_observability_enabled") == 1


def test_the_ignored_environment_and_the_enabled_notice_are_also_logged_once_per_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loader and ``RagApp.build`` both validate: two calls must not log either of them twice."""
    from agentic_rag.config.privacy import reset_announcements

    reset_announcements()
    monkeypatch.setenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
    cfg = make_config(**langfuse())
    with structlog.testing.capture_logs() as logs:
        enforce_privacy(cfg)
        enforce_privacy(cfg)
    events = [e["event"] for e in logs]
    assert events.count("langfuse_env_ignored") == 1 and events.count("observability_langfuse_enabled") == 1
    (ignored,) = [e for e in logs if e["event"] == "langfuse_env_ignored"]
    assert ignored["variables"] == ["LANGFUSE_HOST"]
    # a different setting is a different fact: announced again
    with structlog.testing.capture_logs() as logs:
        enforce_privacy(make_config(**langfuse(sample_rate=0.5)))
    assert [e["event"] for e in logs].count("observability_langfuse_enabled") == 1
    with structlog.testing.capture_logs() as logs:
        monkeypatch.setenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
        enforce_privacy(cfg)
    assert [e["event"] for e in logs].count("langfuse_env_ignored") == 1, "another variable set: another fact"


def test_the_test_suite_resets_the_announcements_between_tests() -> None:
    """Guards the autouse fixture: this test starts from a clean slate whatever ran before it."""
    cfg = make_config(**langfuse(capture_content=True))
    with structlog.testing.capture_logs() as logs:
        enforce_privacy(cfg)
    assert [e["event"] for e in logs].count("langfuse_content_capture_enabled") == 1


def test_enabled_without_a_host_is_a_config_error_naming_the_field() -> None:
    rejected(
        lambda: enforce_privacy(make_config(observability={"langfuse": {"enabled": True}})),
        "CONFIG_INVALID",
        field="observability.langfuse.host",
    )


def test_disabled_section_is_not_checked_even_with_a_cloud_host() -> None:
    enforce_privacy(make_config(observability={"langfuse": {"enabled": False, "host": "https://cloud.langfuse.com"}}))


# ------------------------------------------------------------------ keys: format only, never echoed


def test_missing_or_malformed_keys_are_config_errors_that_do_not_echo_values(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = make_config(**langfuse())
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY")
    rejected(lambda: enforce_privacy(cfg), "CONFIG_INVALID", field="observability.langfuse.public_key_env")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", PUBLIC)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY")
    rejected(lambda: enforce_privacy(cfg), "CONFIG_INVALID", field="observability.langfuse.secret_key_env")
    for bad in ("short", "has space in it 12345", "line\nbreak123456", "ü" * 12, "x" * 500, ""):
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", bad)
        err = rejected(lambda: enforce_privacy(cfg), "CONFIG_INVALID", field="observability.langfuse.secret_key_env")
        assert bad.strip() == "" or bad not in str(err.payload())


def test_a_valid_enabled_config_passes_and_logs_without_keys() -> None:
    with structlog.testing.capture_logs() as logs:
        enforce_privacy(make_config(**langfuse()))
    text = str(logs)
    assert PUBLIC not in text and SECRET not in text
    assert any(e["event"] == "observability_langfuse_enabled" and e["capture_content"] is False for e in logs)


# ------------------------------------------------------------------ the tracing check is split, not weakened


@pytest.mark.parametrize("var", ["LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGCHAIN_TRACING", "LANGSMITH_TRACING_V2"])
def test_the_four_langsmith_variables_are_still_rejected_even_with_langfuse_enabled(
    var: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(var, "true")
    rejected(lambda: enforce_privacy(make_config(**langfuse())), "PRIVACY_VIOLATION", kind="tracing", variable=var)


def test_langfuse_environment_variables_are_ignored_with_a_warning_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
    with structlog.testing.capture_logs() as logs:
        enforce_privacy(make_config(**langfuse()))  # the configured loopback host still wins; no violation
    ignored = [e for e in logs if e["event"] == "langfuse_env_ignored"]
    assert ignored and set(ignored[0]["variables"]) == {"LANGFUSE_HOST", "LANGFUSE_BASE_URL"}


def test_set_telemetry_env_forces_the_langsmith_vars_off_and_leaves_the_langfuse_switch_alone() -> None:
    os.environ.pop("LANGFUSE_TRACING_ENABLED", None)
    set_telemetry_env(make_config())
    for var in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGCHAIN_TRACING", "LANGSMITH_TRACING_V2"):
        assert os.environ[var] == "false"
    # nothing imports the SDK when it is off, and a process hosting a second, enabled app must not be disabled by this
    assert "LANGFUSE_TRACING_ENABLED" not in os.environ


def test_set_telemetry_env_when_enabled_keeps_langsmith_off_and_turns_media_upload_off() -> None:
    os.environ.pop("LANGFUSE_TRACING_ENABLED", None)
    set_telemetry_env(make_config(**langfuse()))
    for var in ("LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING", "LANGCHAIN_TRACING", "LANGSMITH_TRACING_V2"):
        assert os.environ[var] == "false"
    assert os.environ["LANGFUSE_MEDIA_UPLOAD_ENABLED"] == "false"  # the SDK would otherwise call its media API
    assert os.environ.get("LANGFUSE_TRACING_ENABLED") != "false"


def test_config_show_prints_env_var_names_never_values() -> None:
    cfg = make_config(**langfuse())
    dumped = str(cfg.model_dump(mode="json"))
    assert "LANGFUSE_PUBLIC_KEY" in dumped and PUBLIC not in dumped and SECRET not in dumped
