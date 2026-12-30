"""M1.1: configuration (rows F7, F16, F20, X6, X11)."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import pytest
import yaml

from agentic_rag.config import effective_chunking, load_config, validate_runtime
from agentic_rag.config.schema import AppConfig
from agentic_rag.errors import RagError
from agentic_rag.types import ChunkingOverrides
from tests.fakes import config_dict, make_config

REPO = Path(__file__).resolve().parents[2]


def write_yaml(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def expect(code: str, field: str | None = None):
    class _Ctx:
        def __enter__(self) -> _Ctx:
            return self

        def __exit__(self, et: Any, ev: Any, tb: Any) -> bool:
            assert et is RagError or (et and issubclass(et, RagError)), f"no RagError: {ev!r}"
            assert ev.code == code, ev.payload()
            if field is not None:
                assert ev.details.get("field") == field, ev.payload()
            self.error = ev
            return True

    return _Ctx()


def test_precedence_defaults_yaml_env_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = write_yaml(tmp_path, config_dict(agents={"max_concurrent_agents": 3}))
    assert load_config(path).agents.max_concurrent_agents == 3
    monkeypatch.setenv("RAG_AGENTS__MAX_CONCURRENT_AGENTS", "8")
    assert load_config(path).agents.max_concurrent_agents == 8
    cfg = load_config(path, overrides={"agents": {"max_concurrent_agents": 2}})
    assert cfg.agents.max_concurrent_agents == 2
    assert load_config(write_yaml(tmp_path, config_dict())).agents.max_concurrent_agents == 8


def test_env_values_parse_json_lists_and_maps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_INGEST__ALLOWED_ROOTS", f'["{tmp_path}"]')
    cfg = load_config(write_yaml(tmp_path, config_dict()))
    assert cfg.ingest.allowed_roots == [tmp_path]


def test_rag_config_env_selects_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_CONFIG", str(write_yaml(tmp_path, config_dict(dispatcher={"max_subquestions": 7}))))
    assert load_config().dispatcher.max_subquestions == 7


def test_secret_key_in_yaml_rejected(tmp_path: Path) -> None:
    for key in ("api_key", "token", "hf_token", "password", "client_secret"):
        data = config_dict()
        data["models"]["chat"][key] = "x"
        with expect("CONFIG_INVALID") as ctx:
            load_config(write_yaml(tmp_path, data))
        assert key in ctx.error.details["field"]
        assert "x" not in ctx.error.message.split(":")[-1].split()  # value never echoed


def test_env_name_keys_are_not_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PLACEHOLDER_KEY", "not-used-by-this-test")
    data = config_dict()
    data["models"]["chat"]["api_key_env"] = "PLACEHOLDER_KEY"  # pragma: allowlist secret
    data["limits"] = {"max_tokens_per_request": 1000}
    assert load_config(write_yaml(tmp_path, data)).models.chat.api_key_env == "PLACEHOLDER_KEY"  # pragma: allowlist secret


def test_secret_looking_value_rejected_without_echo(tmp_path: Path) -> None:
    secret = "sk-" + "a" * 24  # pragma: allowlist secret
    data = config_dict(app={"data_dir": secret})
    with expect("CONFIG_INVALID") as ctx:
        load_config(write_yaml(tmp_path, data))
    assert secret not in str(ctx.error.payload())


def test_unknown_key_is_config_invalid(tmp_path: Path) -> None:
    with expect("CONFIG_INVALID", "agents.bogus"):
        load_config(write_yaml(tmp_path, config_dict(agents={"bogus": 1})))
    with expect("CONFIG_INVALID", "agents.local_grading"):  # [M2] keys fail in M1
        load_config(write_yaml(tmp_path, config_dict(agents={"local_grading": True})))


def test_provider_not_set_fails_startup_with_code(tmp_path: Path) -> None:
    data = config_dict()
    del data["models"]["chat"]["provider"]
    with expect("CONFIG_PROVIDER_NOT_SET", "models.chat.provider") as ctx:
        load_config(write_yaml(tmp_path, data))
    assert ctx.error.details["supported"] == ["ollama", "openai_compatible"]
    assert "no default provider" in ctx.error.message
    data = config_dict()
    del data["models"]["chat"]["model"]
    with expect("CONFIG_PROVIDER_NOT_SET", "models.chat.model"):
        load_config(write_yaml(tmp_path, data))


def test_embeddings_provider_not_set_fails_startup(tmp_path: Path) -> None:
    data = config_dict()
    del data["models"]["embeddings"]["provider"]
    with expect("CONFIG_PROVIDER_NOT_SET", "models.embeddings.provider") as ctx:
        load_config(write_yaml(tmp_path, data))
    assert "huggingface_local" in ctx.error.details["supported"]
    with expect("CONFIG_PROVIDER_NOT_SET", "models.embeddings.model"):
        load_config(write_yaml(tmp_path, {"version": 1, "models": {"chat": config_dict()["models"]["chat"]}}))
    with expect("CONFIG_PROVIDER_NOT_SET"):
        load_config(write_yaml(tmp_path, {"version": 1}))


def test_example_config_has_no_working_default() -> None:
    with expect("CONFIG_PROVIDER_NOT_SET"):
        load_config(REPO / "config" / "config.example.yaml")


def test_example_config_with_placeholders_filled_validates(tmp_path: Path) -> None:
    text = (REPO / "config" / "config.example.yaml").read_text()
    uncommented = "\n".join(line.replace("# ", "", 1) if line.lstrip().startswith("# ") and ":" in line and "REQUIRED" in line else line for line in text.splitlines())
    data = yaml.safe_load(uncommented)
    data["models"]["chat"].update(provider="ollama", model="chat-model")
    data["models"]["embeddings"].update(provider="ollama", model="embed-model")
    cfg = load_config(write_yaml(tmp_path, data))
    assert validate_runtime(cfg) == []


@pytest.mark.parametrize(
    ("size", "overlap", "field"),
    [(500, 500, "chunking.chunk_overlap"), (500, 300, "chunking.chunk_overlap"),
     (63, 0, "chunking.chunk_size"), (8001, 0, "chunking.chunk_size"),
     (500, -1, "chunking.chunk_overlap")],
)  # fmt: skip
def test_chunk_overlap_must_be_less_than_size(tmp_path: Path, size: int, overlap: int, field: str) -> None:
    with expect("CONFIG_INVALID", field):
        load_config(write_yaml(tmp_path, config_dict(chunking={"chunk_size": size, "chunk_overlap": overlap})))


def test_chunk_overlap_at_half_size_is_allowed() -> None:
    assert make_config(chunking={"chunk_size": 500, "chunk_overlap": 250}).chunking.chunk_overlap == 250


@pytest.mark.parametrize("n", [0, 17, -1])
def test_max_concurrent_agents_bounds(tmp_path: Path, n: int) -> None:
    with expect("CONFIG_INVALID", "agents.max_concurrent_agents"):
        load_config(write_yaml(tmp_path, config_dict(agents={"max_concurrent_agents": n})))
    for ok in (1, 16):
        assert load_config(write_yaml(tmp_path, config_dict(agents={"max_concurrent_agents": ok}))).agents.max_concurrent_agents == ok


def test_effective_chunking_precedence_and_revalidation() -> None:
    cfg = make_config(chunking={"chunk_size": 1000, "chunk_overlap": 200})
    eff = effective_chunking(cfg, ChunkingOverrides(chunk_size=500, chunk_overlap=50))
    assert (eff.chunk_size, eff.chunk_overlap) == (500, 50)
    assert effective_chunking(cfg).chunk_size == 1000
    assert effective_chunking(cfg, ChunkingOverrides(chunk_size=500)).chunk_overlap == 200
    with expect("CONFIG_INVALID", "chunking.chunk_overlap"):
        effective_chunking(cfg, ChunkingOverrides(chunk_size=300))  # 200 > 300 // 2 after merge


def test_soft_deadline_must_leave_room_for_synthesizer(tmp_path: Path) -> None:
    with expect("CONFIG_INVALID", "limits.soft_deadline_s"):
        load_config(write_yaml(tmp_path, config_dict(limits={"soft_deadline_s": 400})))


def test_request_timeout_must_cover_agent_timeout(tmp_path: Path) -> None:
    with expect("CONFIG_INVALID", "limits.request_timeout_s"):
        load_config(write_yaml(tmp_path, config_dict(limits={"request_timeout_s": 10, "soft_deadline_s": 1}, agents={"agent_timeout_s": 30})))


def test_embedding_timeout_must_fit_agent_timeout(tmp_path: Path) -> None:
    data = config_dict(agents={"agent_timeout_s": 10})
    data["models"]["embeddings"]["timeout_s"] = 30
    with expect("CONFIG_INVALID", "models.embeddings.timeout_s"):
        load_config(write_yaml(tmp_path, data))


def test_client_side_retries_must_be_zero(tmp_path: Path) -> None:
    data = config_dict()
    data["models"]["embeddings"]["max_retries"] = 2
    with expect("CONFIG_INVALID", "models.embeddings.max_retries"):
        load_config(write_yaml(tmp_path, data))


@pytest.mark.parametrize("name", ["a", "-bad", "bad-", "has space", "x" * 600])
def test_collection_name_rule(tmp_path: Path, name: str) -> None:
    with expect("CONFIG_INVALID", "vector_store.collection"):
        load_config(write_yaml(tmp_path, config_dict(vector_store={"collection": name})))


def test_collection_name_accepts_valid(tmp_path: Path) -> None:
    assert load_config(write_yaml(tmp_path, config_dict(vector_store={"collection": "my.coll-1"}))).vector_store.collection == "my.coll-1"


def test_openai_compatible_requires_base_url(tmp_path: Path) -> None:
    data = config_dict()
    data["models"]["chat"] = {"provider": "openai_compatible", "model": "m"}
    with expect("CONFIG_INVALID", "models.chat.base_url"):
        load_config(write_yaml(tmp_path, data))


def test_huggingface_local_is_embeddings_only(tmp_path: Path) -> None:
    data = config_dict()
    data["models"]["chat"] = {"provider": "huggingface_local", "model": "m"}
    with expect("CONFIG_INVALID", "models.chat.provider"):
        load_config(write_yaml(tmp_path, data))
    data = config_dict()
    data["models"]["embeddings"] = {"provider": "huggingface_local", "model": "all-MiniLM"}
    assert load_config(write_yaml(tmp_path, data)).models.embeddings.provider == "huggingface_local"


def test_filter_keys_must_be_filterable(tmp_path: Path) -> None:
    with expect("CONFIG_INVALID", "retrieval.filter"):
        load_config(write_yaml(tmp_path, config_dict(retrieval={"filter": {"secret_field": "x"}})))


def test_default_data_dir_and_allowed_roots_do_not_overlap() -> None:
    cfg = make_config()
    assert validate_runtime(cfg) == []  # raises on overlap


def test_allowed_root_overlapping_data_dir_rejected(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    for roots in ([str(tmp_path)], [str(data_dir / "inner")], [str(data_dir)]):
        cfg = make_config(app={"data_dir": str(data_dir)}, ingest={"allowed_roots": roots})
        with expect("CONFIG_INVALID", "ingest.allowed_roots"):
            validate_runtime(cfg)


def test_non_loopback_api_host_requires_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = make_config(api={"host": "0.0.0.0"})  # noqa: S104
    with expect("CONFIG_INVALID", "api.token_env"):
        validate_runtime(cfg)
    cfg = make_config(api={"host": "0.0.0.0", "token_env": "MY_TOKEN"})  # noqa: S104
    with expect("CONFIG_INVALID", "api.token_env"):
        validate_runtime(cfg)  # variable named but empty
    monkeypatch.setenv("MY_TOKEN", "t")
    assert validate_runtime(cfg) == []


def test_max_concurrent_queries_is_one_in_m1(tmp_path: Path) -> None:
    with expect("CONFIG_INVALID", "api.max_concurrent_queries"):
        load_config(write_yaml(tmp_path, config_dict(api={"max_concurrent_queries": 2})))


def test_rewrite_rounds_is_zero_in_m1(tmp_path: Path) -> None:
    with expect("CONFIG_INVALID", "loop.max_rewrite_rounds"):
        load_config(write_yaml(tmp_path, config_dict(loop={"max_rewrite_rounds": 1})))


def test_plugin_must_implement_document_loader() -> None:
    cfg = make_config(ingest={"plugins": ["json:loads"]})
    with expect("CONFIG_INVALID", "ingest.plugins"):
        validate_runtime(cfg)
    cfg = make_config(ingest={"plugins": ["no.such.module:Thing"]})
    with expect("CONFIG_INVALID", "ingest.plugins"):
        validate_runtime(cfg)


def test_startup_check_defaults_have_no_warning() -> None:
    assert validate_runtime(make_config()) == []


def test_startup_warns_when_pre_synthesis_worst_case_exceeds_soft_deadline() -> None:
    warnings = validate_runtime(make_config(agents={"agent_max_attempts": 4}))
    assert len(warnings) == 1
    assert "303.5" in warnings[0]
    assert "other queries" in warnings[0]


def test_startup_message_states_unbounded_waits() -> None:
    (warning,) = validate_runtime(make_config(agents={"agent_max_attempts": 4}))
    assert "other queries" in warning and "stall" in warning
    assert "does not bound" in warning


def test_passthrough_dispatcher_removes_dispatcher_term() -> None:
    cfg = make_config(agents={"agent_max_attempts": 3}, dispatcher={"strategy": "passthrough"})
    # 1 * (3*2*30 + 1.5) = 181.5 <= 240
    assert validate_runtime(cfg) == []


def test_n_above_max_subquestions_warns() -> None:
    warnings = validate_runtime(make_config(agents={"max_concurrent_agents": 8}, dispatcher={"max_subquestions": 2}))
    assert any("max_subquestions" in w for w in warnings)


def test_backoff_order_validated() -> None:
    with expect("CONFIG_INVALID", "agents.retry_initial_backoff_s"):
        validate_runtime(make_config(agents={"retry_initial_backoff_s": 9, "retry_max_backoff_s": 1}))


def test_every_config_field_is_referenced() -> None:
    """G7 meta-test: each config leaf name appears in src/ outside config/."""
    src = REPO / "src" / "agentic_rag"
    corpus = "\n".join(
        p.read_text()
        for p in src.rglob("*.py")
        if "config" not in p.relative_to(src).parts[:1] or p.name == "privacy.py"  # the guard is the consumer
    )

    def leaves(model: Any, prefix: str = "") -> list[str]:
        out: list[str] = []
        for name, info in model.model_fields.items():
            ann = info.annotation
            sub = ann if hasattr(ann, "model_fields") else None
            if sub is None:
                out.append(prefix + name)
            else:
                out += leaves(sub, prefix + name + ".")
        return out

    # Literal-pinned M2 hooks: M1 accepts exactly one value, so there is nothing to read until M2.2 / M2.4.
    allowed_unreferenced = {"version", "loop.max_rewrite_rounds", "ingest.unknown_format_policy"}
    missing = [p for p in leaves(AppConfig) if p.split(".")[-1] not in corpus and p not in allowed_unreferenced]
    assert not missing, f"config fields never read by code: {missing}"


def test_cli_missing_config_file_is_config_invalid(tmp_path: Path) -> None:
    with expect("CONFIG_INVALID"):
        load_config(tmp_path / "nope.yaml")


def test_empty_rag_env_value_is_not_reported_as_invalid_json(tmp_path: Path) -> None:
    """PR2 review 9: ``'' in '[{'`` is True, so a set-but-empty RAG_* variable failed startup with 'not valid JSON'."""
    from agentic_rag.config.loading import env_overrides

    assert env_overrides({"RAG_APP__LOG_LEVEL": ""}) == {"app": {"log_level": ""}}
    assert env_overrides({"RAG_AGENTS__MAX_CONCURRENT_AGENTS": "8"})["agents"]["max_concurrent_agents"] == "8"
    assert env_overrides({"RAG_INGEST__ALLOWED_ROOTS": '["a"]'}) == {"ingest": {"allowed_roots": ["a"]}}
    with expect("CONFIG_INVALID"):
        env_overrides({"RAG_INGEST__ALLOWED_ROOTS": "[oops"})


def test_env_override_max_retries_zero_string_is_accepted_only_as_exactly_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA R5 N11: env values are strings, so RAG_MODELS__CHAT__MAX_RETRIES=0 was rejected ('Input should be 0')."""
    from agentic_rag.config.loading import env_overrides

    assert env_overrides({"RAG_MODELS__CHAT__MAX_RETRIES": " 0 "})["models"]["chat"]["max_retries"] == 0
    base = write_yaml(tmp_path, config_dict())
    for name, read in (
        ("RAG_MODELS__CHAT__MAX_RETRIES", lambda c: c.models.chat.max_retries),
        ("RAG_MODELS__EMBEDDINGS__MAX_RETRIES", lambda c: c.models.embeddings.max_retries),
        ("RAG_MODELS__ROLES__DISPATCHER__MAX_RETRIES", lambda c: c.models.roles.dispatcher.max_retries),
    ):
        monkeypatch.setenv(name, "0")
        cfg = load_config(base)
        assert read(cfg) == 0 and type(read(cfg)) is int, name
        for bad in ("0.0", "false", "true", "1", "00", "-0", ""):
            monkeypatch.setenv(name, bad)
            with expect("CONFIG_INVALID"):
                load_config(base)
        monkeypatch.delenv(name)


def test_max_retries_rejects_floats_and_booleans_that_equal_zero(tmp_path: Path) -> None:
    """QA R4 N9: Literal[0] accepted 0.0 and false in lax mode, so the pin was only half a pin."""
    for bad in (0.0, False, True, 1, 0.5):
        for override, field in (
            ({"models": {"chat": {"max_retries": bad}}}, "models.chat.max_retries"),
            ({"models": {"embeddings": {"max_retries": bad}}}, "models.embeddings.max_retries"),
            ({"models": {"roles": {"dispatcher": {"max_retries": bad}}}}, "models.roles.dispatcher.max_retries"),
        ):
            with expect("CONFIG_INVALID", field):
                load_config(write_yaml(tmp_path, config_dict(**override)))
    ok = load_config(write_yaml(tmp_path, config_dict(models={"chat": {"max_retries": 0}})))
    assert ok.models.chat.max_retries == 0 and type(ok.models.chat.max_retries) is int


def test_chat_and_role_max_retries_are_pinned_to_zero_like_embeddings(tmp_path: Path) -> None:
    """PR2 review 10: the client builders hardcode max_retries=0, so a non-zero value would silently do nothing."""
    for override, field in (
        ({"models": {"chat": {"max_retries": 3}}}, "models.chat.max_retries"),
        ({"models": {"roles": {"synthesizer": {"max_retries": 2}}}}, "models.roles.synthesizer.max_retries"),
    ):
        with expect("CONFIG_INVALID", field):
            load_config(write_yaml(tmp_path, config_dict(**override)))
    assert make_config(models={"chat": {"max_retries": 0}}).models.chat.max_retries == 0


def test_nul_byte_in_a_path_field_is_config_invalid_everywhere(tmp_path: Path) -> None:
    """QA R3 N3: a NUL in ingest.allowed_roots or app.data_dir used to be a ValueError traceback in config/rules."""
    from typer.testing import CliRunner

    from agentic_rag.cli import app

    for body, field in (
        ('app:\n  data_dir: "a\\0b"\n', "app.data_dir"),
        ('ingest:\n  allowed_roots: ["ok", "a\\0b"]\n', "ingest.allowed_roots"),
    ):
        path = tmp_path / "nul.yaml"
        path.write_text(f"version: 1\nmodels:\n  chat: {{provider: ollama, model: m}}\n  embeddings: {{provider: ollama, model: e}}\n{body}")
        with expect("CONFIG_INVALID", field):
            load_config(path)
        result = CliRunner().invoke(app, ["--config", str(path), "--json", "config", "validate"])
        assert result.exit_code == 2 and "Traceback" not in result.output, field
        assert '"CONFIG_INVALID"' in result.stderr and field in result.stderr
        shown = CliRunner().invoke(app, ["--config", str(path), "config", "show"])
        assert shown.exit_code == 2 and "Traceback" not in shown.output


def test_malformed_yaml_is_config_invalid(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(textwrap.dedent("a: [unclosed"))
    with expect("CONFIG_INVALID"):
        load_config(path)
