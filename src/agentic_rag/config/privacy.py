"""Privacy guard (TECH_STACK: Privacy guard). ``check_endpoint`` is the only gate.

No DNS lookups happen here: a host is accepted by its literal form only.
"""

from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Mapping
from typing import Any, Literal
from urllib.parse import urlsplit

import structlog
from pydantic import ValidationError

from agentic_rag.config.schema import (
    AppConfig,
    ModelSpec,
    PrivacyConfig,
    validation_error,
)
from agentic_rag.errors import RagError

TRACING_VARS = (
    "LANGCHAIN_TRACING_V2",
    "LANGSMITH_TRACING",
    "LANGCHAIN_TRACING",
    "LANGSMITH_TRACING_V2",
)
PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "OPENAI_PROXY")
LOCAL_PROVIDERS = ("ollama", "openai_compatible", "huggingface_local")
OLLAMA_DEFAULT_URL = "http://127.0.0.1:11434"
_FORBIDDEN_CHARS = re.compile(r"[\s\x00-\x1f\x7f]")

log = structlog.get_logger("agentic_rag.privacy")


def _violation(kind: str, message: str, **details: object) -> RagError:
    return RagError("PRIVACY_VIOLATION", message, {"kind": kind, **details})


def _parse_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return None
    if "%" in host:  # an IPv6 scope id names an interface, not an address we can judge
        return None
    # An IPv4-mapped literal is judged by its embedded IPv4 address (ipaddress differs by version).
    mapped = getattr(ip, "ipv4_mapped", None)
    return mapped if mapped is not None else ip


def _is_lan(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        (ip.is_private or ip.is_link_local)
        and not ip.is_loopback
        and not ip.is_unspecified
        and not ip.is_multicast
    )


def validate_allowed_hosts(privacy: PrivacyConfig) -> None:
    """``allowed_hosts`` may only list exact private-network IP literals."""
    for entry in privacy.allowed_hosts:
        ip = _parse_ip(entry.strip("[]"))
        if ip is None or not _is_lan(ip):
            raise _violation(
                "endpoint",
                "privacy.allowed_hosts accepts only exact private-network IP literals.",
                field="privacy.allowed_hosts",
            )


def _check_url(
    url: str,
    privacy: PrivacyConfig,
    field: str | None,
    *,
    kind: str = "endpoint",
    label: str = "Model endpoint",
    shape_only: bool = False,
) -> str:
    """Validate and normalise a URL. ``shape_only`` skips the loopback rule (the remote escape hatch)."""

    def bad(reason: str) -> RagError:
        details: dict[str, object] = {"reason": reason}
        if field:
            details["field"] = field
        return _violation(
            kind,
            f"{label} rejected ({reason}). Only loopback hosts are accepted.",
            **details,
        )

    if _FORBIDDEN_CHARS.search(url):
        raise bad("whitespace or control characters")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise bad("malformed URL or port") from None
    if parts.scheme not in ("http", "https"):
        raise bad("scheme must be http or https")
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise bad("credentials in URL")
    if parts.query or parts.fragment:
        raise bad("query or fragment in URL")
    host = parts.hostname
    if not host:
        raise bad("no host")
    if port is not None and not 1 <= port <= 65535:
        raise bad("port out of range")
    if shape_only:
        return f"{parts.scheme}://{parts.netloc}{parts.path}".rstrip("/")

    if host == "localhost":
        out_host = "127.0.0.1"
    else:
        ip = _parse_ip(host)
        if ip is None:
            raise bad("host is not localhost or an IP literal")  # no DNS lookups, ever
        if ip.is_loopback:
            out_host = str(ip)
        elif _is_lan(ip) and str(ip) in {h.strip("[]") for h in privacy.allowed_hosts}:
            out_host = str(ip)
        else:
            raise bad("host is not loopback")
    if ":" in out_host:
        out_host = f"[{out_host}]"
    netloc = out_host if port is None else f"{out_host}:{port}"
    return f"{parts.scheme}://{netloc}{parts.path}"


def check_endpoint(spec: ModelSpec, privacy: PrivacyConfig, *, field: str | None = None) -> str | None:
    """Validate one model spec; return the normalised base URL (None for in-process models)."""
    provider = spec.provider
    model = spec.model.strip().lower()
    remote_ok = privacy.allow_remote_providers
    if provider not in LOCAL_PROVIDERS and not remote_ok:
        raise _violation(
            "provider",
            f"Provider {provider!r} is not a local provider. Allowed: {', '.join(LOCAL_PROVIDERS)}.",
            **({"field": field} if field else {}),
        )
    if model.endswith(("-cloud", ":cloud")):
        raise _violation(
            "model",
            "Cloud model tags (-cloud, :cloud) would forward text off this machine.",
            **({"field": field} if field else {}),
        )
    if provider == "huggingface_local":
        return None
    if spec.base_url is None:
        if provider == "ollama":
            return OLLAMA_DEFAULT_URL
        if provider == "openai_compatible":
            raise RagError(
                "CONFIG_INVALID",
                "openai_compatible requires base_url (a server on this machine).",
                {"field": f"{field}.base_url" if field else "base_url"},
            )
        return None  # remote provider allowed by the unsupported escape hatch
    if remote_ok:
        return spec.base_url
    return _check_url(spec.base_url, privacy, field and f"{field}.base_url")


def role_spec(
    cfg: AppConfig, role: Literal["dispatcher", "synthesizer"], extra: Mapping[str, Any] | None = None
) -> ModelSpec:
    """The effective chat spec for a role: ``models.chat``, the role's overrides, then ``extra`` (per query)."""
    override = getattr(cfg.models.roles, role)
    data = cfg.models.chat.model_dump()
    for key, value in override.model_dump().items():
        if value is not None:
            data[key] = value
    if extra:
        data.update({k: v for k, v in extra.items() if v is not None})
    try:
        return ModelSpec.model_validate(data)
    except ValidationError as exc:
        raise validation_error(exc, prefix=f"models.roles.{role}") from None


def tracing_enabled_value(value: str | None) -> bool:
    return value is not None and value.strip().lower() not in ("", "false", "0")


LANGFUSE_ENV_HOSTS = ("LANGFUSE_HOST", "LANGFUSE_BASE_URL")
_KEY_FORMAT = re.compile(r"^[A-Za-z0-9_-]{8,200}$")


_ANNOUNCED: set[tuple[Any, ...]] = set()


def reset_announcements() -> None:
    """Forget which one-time messages were logged (the test suite calls this between tests)."""
    _ANNOUNCED.clear()


def _log_once(level: str, event: str, host: str, *, identity: object = None, **fields: object) -> None:
    """The config is validated more than once per start (loader, application build): log once per process.

    The same event for a different host, or with a different ``identity`` (the settings it reports), is a different
    fact and is logged again.
    """
    key = (event, host, identity)
    if key not in _ANNOUNCED:
        _ANNOUNCED.add(key)
        getattr(log, level)(event, host=host, **fields)


def _warn_once(event: str, host: str, **fields: object) -> None:
    _log_once("warning", event, host, **fields)


def _require_loopback_for_content(host: str, field: str) -> None:
    """``capture_content: true`` exports question and document text: loopback only, whatever else is allowed.

    A listed private IP is another machine, and ``allow_remote_providers`` only widens the METADATA rule.
    """
    name = (urlsplit(host).hostname or "").strip("[]")
    try:
        loopback = ipaddress.ip_address(name).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        raise _violation(
            "observability",
            f"capture_content: true sends questions and document text, so the Langfuse host must be loopback "
            f"(127.0.0.0/8 or ::1); {name or host!r} is not. Use capture_content: false, "
            "or run Langfuse on this machine.",
            field=f"{field}.capture_content",
            host=host,
        )


def check_observability(cfg: AppConfig, env: Mapping[str, str] | None = None, *, announce: bool = True) -> str | None:
    """Validate ``observability.langfuse`` and return the normalised host (None when it is off).

    The host goes through the same loopback / exact-private-IP rule as model endpoints; a remote host needs the
    explicit ``privacy.allow_remote_providers`` hatch and is logged. Keys are read from the named environment
    variables for a FORMAT check only and are never echoed, logged or stored.
    """
    lf = cfg.observability.langfuse
    if not lf.enabled:
        return None
    field = "observability.langfuse"
    if not lf.host or not lf.host.strip():
        raise RagError(
            "CONFIG_INVALID",
            "observability.langfuse.host is required when Langfuse is enabled.",
            {"field": f"{field}.host"},
        )
    privacy = cfg.privacy
    options: dict[str, Any] = {"kind": "observability", "label": "Langfuse host"}
    try:
        host = _check_url(lf.host, privacy, f"{field}.host", **options)
    except RagError:
        if not privacy.allow_remote_providers:
            raise
        host = _check_url(lf.host, privacy, f"{field}.host", shape_only=True, **options)  # still a well-formed URL
        _warn_once(
            "remote_observability_enabled",
            host,
            note="unsupported escape hatch; span METADATA leaves this machine (counts, latencies, model names, error "
            "codes); question, prompt, answer and document text still never do: capture_content needs a loopback host",
        )
    if lf.capture_content:
        _require_loopback_for_content(host, field)
        if announce:
            _warn_once(
                "langfuse_content_capture_enabled",
                host,
                note="capture_content is true: questions, prompts, model answers and document text are sent to the "
                "Langfuse server on this machine and stored there; apply the same care as to the documents",
            )
    environ = os.environ if env is None else env
    for name_field, env_name in (("public_key_env", lf.public_key_env), ("secret_key_env", lf.secret_key_env)):
        if not _KEY_FORMAT.match(environ.get(env_name, "")):
            raise RagError(
                "CONFIG_INVALID",
                f"{env_name} must hold a Langfuse key (8-200 characters of A-Z a-z 0-9 _ -); it is unset or malformed.",
                {"field": f"{field}.{name_field}", "env": env_name},
            )
    ignored = [v for v in LANGFUSE_ENV_HOSTS if os.environ.get(v)]
    if ignored and announce:
        _log_once(
            "warning",
            "langfuse_env_ignored",
            host,
            identity=tuple(ignored),
            variables=ignored,
            note="observability.langfuse.host is the only host used",
        )
    if announce:
        settings = {
            "capture_content": lf.capture_content,
            "sample_rate": lf.sample_rate,
            "max_content_chars": lf.max_content_chars,
            "queue_size": lf.queue_size,
            "export_timeout_s": lf.export_timeout_s,
            "flush_timeout_s": lf.flush_timeout_s,
        }
        _log_once("info", "observability_langfuse_enabled", host, identity=tuple(settings.values()), **settings)
    return host


def enforce_privacy(cfg: AppConfig) -> None:
    """Run every guard rule over the final merged config and the environment."""
    privacy = cfg.privacy
    validate_allowed_hosts(privacy)
    check_endpoint(cfg.models.chat, privacy, field="models.chat")
    check_endpoint(cfg.models.embeddings, privacy, field="models.embeddings")
    for role in ("dispatcher", "synthesizer"):
        check_endpoint(role_spec(cfg, role), privacy, field=f"models.roles.{role}")
    check_observability(cfg)
    if privacy.allow_remote_providers:
        log.warning("remote_egress_enabled", note="unsupported escape hatch; remote path untested")
    else:
        for var in TRACING_VARS:  # the four LangChain / LangSmith switches; Langfuse has its own section above
            if tracing_enabled_value(os.environ.get(var)):
                raise _violation(
                    "tracing",
                    f"{var} enables remote tracing, which would send prompts off this machine.",
                    variable=var,
                )
    proxies = [v for v in PROXY_VARS if os.environ.get(v) or os.environ.get(v.lower())]
    if proxies:
        log.warning("proxy_environment_ignored", variables=proxies)
    log.info("privacy_guard_passed")


def set_telemetry_env(cfg: AppConfig) -> None:
    """Switch library telemetry off. Call before importing chromadb / huggingface libraries."""
    os.environ["ANONYMIZED_TELEMETRY"] = "False"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["DO_NOT_TRACK"] = "1"
    for var in TRACING_VARS:
        os.environ[var] = "false"
    if cfg.observability.langfuse.enabled:
        os.environ["LANGFUSE_MEDIA_UPLOAD_ENABLED"] = "false"  # the SDK would call its media API for data URIs
    if cfg.privacy.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
