"""The ledger gate (G8): every test named in PROCESS.md's failure matrix and STRIDE tables exists under tests/.

Names come from the ``Tests`` column of the F-rows and X-rows (``{a,b}`` groups are expanded; ``api_*``-style
patterns and parenthesised task tags are ignored). The Privacy-guard testing rules are bullets, not table rows,
so their names are listed here by hand. ``PENDING`` holds names owned by tasks that have not landed yet; the
test fails if a pending name already exists, so the list can only shrink.
"""

from __future__ import annotations

import itertools
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TESTS = REPO / "tests"
PROCESS = (REPO / "docs" / "PROCESS.md").read_text(encoding="utf-8")

PRIVACY_BULLET_NAMES = {
    "provider_not_set_fails_startup_with_code", "embeddings_provider_not_set_fails_startup",
    "example_config_has_no_working_default", "remote_provider_name_rejected",
    "lan_host_rejected_unless_listed_in_allowed_hosts", "allowed_hosts_rejects_public_ip",
    "role_override_to_remote_base_url_rejected", "env_override_to_remote_base_url_rejected",
    "remote_egress_flag_true_logs_warning_each_start", "non_loopback_base_url_rejected", "loopback_forms_accepted",
    "base_url_port_out_of_range_rejected", "cloud_model_tag_rejected", "tracing_env_rejected_while_remote_disallowed",
    "set_telemetry_env_disables_all_four_tracing_vars", "query_model_override_to_remote_rejected",
    "endpoint_env_vars_do_not_redirect_client", "client_does_not_follow_redirect_to_non_loopback",
    "client_ignores_proxy_env", "localhost_is_rewritten_to_loopback_literal",
    "client_built_with_trust_env_false_and_no_redirects",
}  # fmt: skip

# Names from the PLAN task rows (not in the PROCESS tables) that M1.0, M1.2, M1.7, M1.8 and M1.12 own.
PLAN_NAMES = {
    "socket_fixture_blocks_remote_connect", "socket_fixture_blocks_getaddrinfo_and_sendto",
    "socket_fixture_allows_loopback", "usage_estimated_when_server_reports_none", "offline_flag_sets_hf_offline_env",
    "hf_non_streaming_uses_select_and_cache", "chroma_client_telemetry_disabled", "peak_concurrency_never_exceeds_n",
    "telemetry_flags_set_at_startup", "every_config_field_is_referenced",
}  # fmt: skip

PENDING: set[str] = {
    # M1.12
    "api_health_ok", "api_query_returns_query_result", "api_ingest_under_allowed_roots",
    "api_error_shape_and_status_mapping", "api_allows_loopback_host_with_port", "api_second_concurrent_query_returns_busy",
    "api_serve_runs_single_worker", "cli_refuses_while_serve_lock_held", "serve_lock_released_on_exit",
    "stale_serve_lock_is_ignored", "api_ingest_path_outside_allowed_roots_403", "api_busy_returns_409",
    "api_rejects_foreign_host_header", "api_rejects_foreign_origin", "api_token_required_when_set",
    "api_non_ascii_token_gives_401", "api_nonloopback_bind_without_token_refused",
    "api_nonloopback_bind_warns_cleartext", "api_rejects_unknown_fields", "api_ingest_rejects_reset_field",
    "api_docs_and_openapi_disabled", "api_ingest_rejects_url_scheme_paths",
    # M1.13
    "netns_blocks_non_loopback_connect",
}  # fmt: skip


def expand(token: str) -> list[str]:
    groups = re.findall(r"\{([^{}]*)\}", token)
    if not groups:
        return [token]
    options = [g.split(",") for g in groups]
    out = []
    for combo in itertools.product(*options):
        name = token
        for choice in combo:
            name = re.sub(r"\{[^{}]*\}", choice.strip(), name, count=1)
        out.append(name)
    return out


def section(start: str, end: str) -> str:
    return PROCESS.split(start, 1)[1].split(end, 1)[0]


def table_names(text: str, prefix: str) -> set[str]:
    names: set[str] = set()
    for line in text.splitlines():
        if not line.startswith(f"| {prefix}"):
            continue
        cell = line.rstrip().rstrip("|").rsplit("|", 1)[-1]
        cell = re.sub(r"\([^)]*\)", " ", cell)  # drop (M1.4)-style tags
        for token in re.findall(r"`([^`]+)`", cell):
            if "*" in token:
                continue
            for name in expand(token):
                if re.fullmatch(r"[a-z][a-z0-9_]*", name):
                    names.add(name)
    return names


def ledger_names() -> set[str]:
    failures = table_names(section("## Testing strategy", "## Evaluation plan"), "F")
    stride = table_names(section("## Security (STRIDE)", "### Privacy-guard testing rules"), "X")
    return failures | stride | PRIVACY_BULLET_NAMES | PLAN_NAMES


def defined_tests() -> set[str]:
    names: set[str] = set()
    for path in TESTS.rglob("*.py"):
        names.update(re.findall(r"^\s*(?:async\s+)?def test_(\w+)\(", path.read_text(encoding="utf-8"), re.M))
    return names


def test_ledger_extraction_finds_the_documented_names() -> None:
    names = ledger_names()
    assert len(names) >= 100, f"expected about 110 names from PROCESS F1-F23 and X1-X11, got {len(names)}"
    for known in ("pdf_no_text_layer", "extractive_answer_is_pure_and_cites_every_excerpt", "api_busy_returns_409",
                  "netns_blocks_non_loopback_connect", "logs_never_contain_chunk_text_at_info"):  # fmt: skip
        assert known in names
    assert expand("a_{x,y}_b") == ["a_x_b", "a_y_b"]


def test_every_section9_test_exists() -> None:
    missing = sorted(ledger_names() - defined_tests() - PENDING)
    assert not missing, f"tests named in PROCESS.md but not defined under tests/: {missing}"


def test_pending_names_only_shrink() -> None:
    defined = defined_tests()
    done = sorted(name for name in PENDING if name in defined)
    assert not done, f"these tests now exist: remove them from PENDING in tests/unit/test_ledger.py: {done}"
