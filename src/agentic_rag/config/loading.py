"""Config loading: defaults < YAML < environment < overrides, merged BEFORE validation."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import structlog
import yaml
from pydantic import ValidationError

from agentic_rag.config.privacy import enforce_privacy, set_telemetry_env
from agentic_rag.config.rules import check_rules
from agentic_rag.config.schema import CHAT_PROVIDERS, EMBEDDING_PROVIDERS, AppConfig
from agentic_rag.errors import RagError

ENV_PREFIX = "RAG_"
DEFAULT_CONFIG = Path("config/config.yaml")
SECRET_KEY = re.compile(r"^(.+_)?(api_?key|secret|password|passwd|token|access_key|private_key)$")
SECRET_VALUE = re.compile(r"^(sk-|hf_|ghp_|xox[bp]-)[A-Za-z0-9_-]{16,}$")

log = structlog.get_logger("agentic_rag.config")


def validation_error(exc: ValidationError, *, prefix: str = "") -> RagError:
    """Turn the first pydantic error into ``CONFIG_INVALID``; the offending value is never echoed."""
    first = exc.errors(include_input=False, include_url=False)[0]
    field = ".".join(str(p) for p in first["loc"])
    if prefix:
        field = f"{prefix}.{field}" if field else prefix
    return RagError("CONFIG_INVALID", f"Invalid configuration at {field}: {first['msg']}", {"field": field})


def deep_merge(base: dict[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        elif isinstance(value, Mapping):
            out[key] = deep_merge({}, value)
        else:
            out[key] = value
    return out


def _env_value(raw: str) -> Any:
    if raw[:1] in "[{":  # lists and maps are JSON strings
        try:
            return json.loads(raw)
        except ValueError:
            raise RagError("CONFIG_INVALID", "An environment override is not valid JSON.") from None
    return raw


def env_overrides(environ: Mapping[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, raw in environ.items():
        if not name.startswith(ENV_PREFIX) or name == "RAG_CONFIG":
            continue
        path = name[len(ENV_PREFIX) :].lower().split("__")
        node = out
        for part in path[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                break
        else:
            node[path[-1]] = _env_value(raw)
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        raise RagError("CONFIG_INVALID", f"Cannot read config file {path}.", {"field": "config"}) from None
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError:
        raise RagError("CONFIG_INVALID", f"Config file {path} is not valid YAML.", {"field": "config"}) from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise RagError("CONFIG_INVALID", "The config file must hold a mapping.", {"field": "config"})
    return data


def reject_secrets(data: Mapping[str, Any], prefix: str = "") -> None:
    """Secrets are env-only. Errors name the key path, never the value."""
    for key, value in data.items():
        path = f"{prefix}{key}"
        if SECRET_KEY.match(str(key).lower()) and not str(key).lower().endswith("_env"):
            raise RagError("CONFIG_INVALID", f"Config key {path} looks like a secret; use an env var.", {"field": path})
        if isinstance(value, Mapping):
            reject_secrets(value, f"{path}.")
        elif isinstance(value, str) and SECRET_VALUE.match(value):
            raise RagError("CONFIG_INVALID", f"Config value at {path} looks like a secret.", {"field": path})
        elif isinstance(value, list):
            for i, item in enumerate(value):
                if isinstance(item, str) and SECRET_VALUE.match(item):
                    raise RagError(
                        "CONFIG_INVALID", f"Config value at {path}[{i}] looks like a secret.", {"field": path}
                    )


def _require_providers(data: Mapping[str, Any]) -> None:
    models = data.get("models")
    models = models if isinstance(models, Mapping) else {}
    for section, supported, hint in (
        ("chat", CHAT_PROVIDERS, "ollama, openai_compatible (a server on this machine)"),
        ("embeddings", EMBEDDING_PROVIDERS, "ollama, openai_compatible, huggingface_local (in-process)"),
    ):
        raw = models.get(section)
        spec = raw if isinstance(raw, Mapping) else {}
        for key in ("model", "provider"):
            if not spec.get(key):
                field = f"models.{section}.{key}"
                raise RagError(
                    "CONFIG_PROVIDER_NOT_SET",
                    f"{field} is not set; there is no default provider. Supported local options: {hint}.",
                    {"field": field, "supported": list(supported)},
                )


def resolve_path(path: Path | str | None) -> Path | None:
    if path is not None:
        return Path(path)
    env = os.environ.get("RAG_CONFIG")
    if env:
        return Path(env)
    return DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else None


def load_config(path: Path | str | None = None, *, overrides: Mapping[str, Any] | None = None) -> AppConfig:
    """Startup path: merge, require providers, privacy guard, telemetry env, rules."""
    resolved = resolve_path(path)
    data: dict[str, Any] = _read_yaml(resolved) if resolved else {}
    data = deep_merge(data, env_overrides(os.environ))
    if overrides:
        data = deep_merge(data, overrides)
    reject_secrets(data)
    _require_providers(data)
    try:
        cfg = AppConfig.model_validate(data)
    except ValidationError as exc:
        raise validation_error(exc) from None
    enforce_privacy(cfg)
    set_telemetry_env(cfg)
    check_rules(cfg)
    return cfg
