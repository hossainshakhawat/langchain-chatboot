"""Cross-field rules and runtime startup checks (TECH_STACK: Startup validation; AGENT: Startup checks)."""

from __future__ import annotations

import importlib
import ipaddress
import math
import os
from pathlib import Path

from agentic_rag.config.schema import AppConfig, ChunkingConfig, validation_error
from agentic_rag.errors import RagError
from agentic_rag.types import ChunkingOverrides

LOADER_ATTRS = ("name", "extensions", "sniff", "load")


def invalid(field: str, message: str) -> RagError:
    return RagError("CONFIG_INVALID", message, {"field": field})


def check_rules(cfg: AppConfig) -> None:
    """Pure cross-field rules; raises ``CONFIG_INVALID`` naming the field."""
    agents, limits = cfg.agents, cfg.limits
    synth_timeout = cfg.models.roles.synthesizer.timeout_s
    if limits.request_timeout_s < agents.agent_timeout_s:
        raise invalid("limits.request_timeout_s", "request_timeout_s must be >= agents.agent_timeout_s.")
    needed = limits.soft_deadline_s + agents.agent_timeout_s + synth_timeout
    if needed > limits.request_timeout_s:
        raise invalid(
            "limits.soft_deadline_s",
            f"soft_deadline_s + agent_timeout_s + synthesizer timeout_s = {needed:g} s exceeds "
            f"request_timeout_s ({limits.request_timeout_s:g} s); a soft-deadline synthesis must fit "
            "before the hard deadline.",
        )
    if agents.retry_initial_backoff_s > agents.retry_max_backoff_s:
        raise invalid("agents.retry_initial_backoff_s", "retry_initial_backoff_s must be <= retry_max_backoff_s.")
    if cfg.models.embeddings.timeout_s > agents.agent_timeout_s:
        raise invalid("models.embeddings.timeout_s", "Embedding timeout_s must be <= agents.agent_timeout_s.")
    if cfg.models.chat.provider == "huggingface_local":
        raise invalid("models.chat.provider", "huggingface_local is accepted for embeddings only.")
    for name in ("dispatcher", "synthesizer"):
        if getattr(cfg.models.roles, name).provider == "huggingface_local":
            raise invalid(f"models.roles.{name}.provider", "huggingface_local is accepted for embeddings only.")
    for section, spec in (("chat", cfg.models.chat), ("embeddings", cfg.models.embeddings)):
        if spec.provider == "openai_compatible" and not spec.base_url:
            raise invalid(f"models.{section}.base_url", "openai_compatible requires base_url.")
    bad = sorted(set(cfg.retrieval.filter) - set(cfg.retrieval.filterable_keys))
    if bad:
        raise invalid("retrieval.filter", f"Filter keys not in filterable_keys: {', '.join(bad)}.")


def effective_chunking(cfg: AppConfig, run: ChunkingOverrides | None = None) -> ChunkingConfig:
    """Per-run values over the base config, re-validated after merging."""
    from pydantic import ValidationError

    data = cfg.chunking.model_dump()
    if run is not None:
        data.update({k: v for k, v in run.model_dump().items() if v is not None})
    try:
        return ChunkingConfig.model_validate(data)
    except ValidationError as exc:
        err = validation_error(exc, prefix="chunking")
        raise err from None


def _is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def import_plugin_class(path: str) -> type:
    """Import ``pkg.module:Class`` and check it has the DocumentLoader members (config error otherwise)."""
    field = "ingest.plugins"
    module_name, sep, attr = path.partition(":")
    if not sep or not module_name or not attr:
        raise invalid(field, f"Plugin {path!r} must look like 'package.module:Class'.")
    try:
        obj = getattr(importlib.import_module(module_name), attr)
    except Exception:  # noqa: BLE001 - any import failure is a config error, reported without detail
        raise invalid(field, f"Plugin {path!r} could not be imported.") from None
    if not isinstance(obj, type) or not all(hasattr(obj, a) for a in LOADER_ATTRS):
        raise invalid(field, f"Plugin {path!r} does not implement DocumentLoader.")
    return obj


def _overlaps(a: Path, b: Path) -> bool:
    a, b = a.resolve(), b.resolve()
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def expected_pre_synthesis_s(cfg: AppConfig) -> float:
    agents = cfg.agents
    waits = sum(
        min(agents.retry_max_backoff_s, agents.retry_initial_backoff_s * 2**k)
        for k in range(agents.agent_max_attempts - 1)
    )
    rounds = math.ceil(cfg.dispatcher.max_subquestions / agents.max_concurrent_agents)
    dispatcher = 0.0 if cfg.dispatcher.strategy == "passthrough" else cfg.models.roles.dispatcher.timeout_s
    return dispatcher + rounds * (agents.agent_max_attempts * 2 * agents.agent_timeout_s + waits)


def validate_runtime(cfg: AppConfig) -> list[str]:
    """Run the rules and the environment-dependent checks; return warnings, raise on errors."""
    check_rules(cfg)
    if cfg.app.data_dir.exists() and not cfg.app.data_dir.is_dir():  # read-only check: validate never creates it
        raise invalid("app.data_dir", "app.data_dir exists but is not a directory.")
    for root in cfg.ingest.allowed_roots:
        if _overlaps(cfg.app.data_dir, root):
            raise invalid("ingest.allowed_roots", "allowed_roots must not overlap data_dir in either direction.")
    for plugin in cfg.ingest.plugins:
        import_plugin_class(plugin)
    if not _is_loopback_host(cfg.api.host) and not (
        cfg.api.token_env and os.environ.get(cfg.api.token_env)
    ):
        raise invalid("api.token_env", "A non-loopback api.host requires api.token_env to name a non-empty variable.")

    warnings: list[str] = []
    if cfg.agents.max_concurrent_agents > cfg.dispatcher.max_subquestions:
        warnings.append(
            f"agents.max_concurrent_agents ({cfg.agents.max_concurrent_agents}) exceeds "
            f"dispatcher.max_subquestions ({cfg.dispatcher.max_subquestions}); extra agents never run."
        )
    worst = expected_pre_synthesis_s(cfg)
    if worst > cfg.limits.soft_deadline_s:
        warnings.append(
            f"Pre-synthesis worst case for this query's own steps is {worst:.1f} s, above "
            f"limits.soft_deadline_s ({cfg.limits.soft_deadline_s:g} s). This check does not bound waiting "
            "caused by other queries or local-server stalls (model loading, GPU contention); the soft and "
            "hard deadlines cover those."
        )
    return warnings
