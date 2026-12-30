"""M1.12: the HTTP wrapper (rows F23, X2, X9, X10). Real FastAPI app driven in-process through ASGI; fake models."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest
import structlog

from agentic_rag.api import create_app
from agentic_rag.app import RagApp
from agentic_rag.errors import RagError
from agentic_rag.ingestion.loaders.base import Source
from tests.fakes import CountingEmbeddings, InMemoryStore, ScriptedChatModel, make_config

CORPUS = Path(__file__).resolve().parents[1] / "fixtures" / "corpus"
GOOD = {"Host": "127.0.0.1:8080"}
TECH_STACK = CORPUS.parents[2] / "docs" / "TECH_STACK.md"


def make_app(tmp_path: Path, synth: ScriptedChatModel | None = None, **cfg: Any) -> tuple[Any, RagApp, Any]:
    inbox = tmp_path / "inbox"
    inbox.mkdir(exist_ok=True)
    cfg.setdefault("dispatcher", {"strategy": "passthrough"})
    config = make_config(app={"data_dir": str(tmp_path / "data")}, ingest={"allowed_roots": [str(inbox)]}, **cfg)
    rag = RagApp.build(
        config,
        embeddings=CountingEmbeddings(),
        store=InMemoryStore(),
        chat_models={"dispatcher": ScriptedChatModel(), "synthesizer": synth or ScriptedChatModel()},
    )
    return create_app(rag, config, env={"RAG_API_TOKEN": "s3cret-token"}), rag, config


def client(app: Any, **kw: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url="http://127.0.0.1:8080", **kw
    )


async def seed(rag: RagApp) -> None:
    await rag.ingest([Source(kind="path", uri=str(CORPUS), path=CORPUS, trusted_root=CORPUS)])


def code(response: httpx.Response) -> str:
    return response.json()["error"]["code"]  # type: ignore[no-any-return]


async def test_api_health_ok_without_token_even_when_one_is_configured(tmp_path: Path) -> None:
    app, _, _ = make_app(tmp_path, api={"token_env": "RAG_API_TOKEN"})
    async with client(app) as c:
        response = await c.get("/health")
    assert response.status_code == 200 and response.json() == {"status": "ok"}


async def test_api_query_returns_query_result(tmp_path: Path) -> None:
    from agentic_rag.types import QueryResult

    app, rag, _ = make_app(tmp_path, ScriptedChatModel(script=["The limit is 70 degrees [1]."]))
    await seed(rag)
    async with client(app) as c:
        response = await c.post("/query", json={"question": "main bearing temperature?", "include_trace": True})
    assert response.status_code == 200
    result = QueryResult.model_validate(response.json())
    assert result.status == "answered" and result.citations and result.trace


async def test_api_ingest_under_allowed_roots(tmp_path: Path) -> None:
    app, rag, _ = make_app(tmp_path)
    (tmp_path / "inbox" / "note.txt").write_text("The kettle is on the second shelf of the pantry cupboard.\n" * 3)
    async with client(app) as c:
        default = await c.post("/ingest", json={})
        named = await c.post("/ingest", json={"paths": [str(tmp_path / "inbox" / "note.txt")]})
        tuned = await c.post("/ingest", json={"paths": [str(tmp_path / "inbox")], "chunk_size": 100, "chunk_overlap": 10})
        bad = await c.post("/ingest", json={"chunk_size": 100, "chunk_overlap": 100})
    assert default.status_code == 200 and default.json()["documents_ingested"] == 1
    assert named.status_code == 200 and named.json()["documents_skipped"] == 1 and rag.store.count() >= 1  # type: ignore[attr-defined]
    assert tuned.status_code == 200 and tuned.json()["documents_ingested"] == 1
    assert bad.status_code == 400 and code(bad) == "INVALID_REQUEST"


async def test_api_ingest_path_outside_allowed_roots_403(tmp_path: Path) -> None:
    app, rag, _ = make_app(tmp_path)
    secret = tmp_path / "outside.txt"
    secret.write_text("private text outside the inbox\n")
    (tmp_path / "inbox" / "link.txt").symlink_to(secret)
    async with client(app) as c:
        for path in (str(secret), str(tmp_path / "inbox" / ".." / "outside.txt"), str(tmp_path / "inbox" / "link.txt")):
            response = await c.post("/ingest", json={"paths": [path]})
            assert response.status_code == 403 and code(response) == "PATH_NOT_ALLOWED", path
        missing = await c.post("/ingest", json={"paths": [str(tmp_path / "inbox" / "nope.txt")]})
    assert missing.status_code == 404 and code(missing) == "NOT_FOUND"
    assert rag.store.count() == 0  # type: ignore[attr-defined]


async def test_api_ingest_rejects_url_scheme_paths(tmp_path: Path) -> None:
    app, _, _ = make_app(tmp_path)
    async with client(app) as c:
        for path in ("hf://rajpurkar/squad", "file:///etc/passwd", "https://example.com/a.pdf"):
            response = await c.post("/ingest", json={"paths": [path]})
            assert response.status_code == 400 and code(response) == "INVALID_REQUEST", path


async def test_api_rejects_unknown_fields(tmp_path: Path) -> None:
    app, _, _ = make_app(tmp_path)
    async with client(app) as c:
        for body in ({"question": "q?", "model": "x"}, {"question": "q?", "base_url": "http://evil"},
                     {"question": "q?", "provider": "openai"}):  # fmt: skip
            response = await c.post("/query", json=body)
            assert response.status_code == 400 and code(response) == "INVALID_REQUEST", body


async def test_api_ingest_rejects_reset_field(tmp_path: Path) -> None:
    app, rag, _ = make_app(tmp_path)
    await seed(rag)
    before = rag.store.count()  # type: ignore[attr-defined]
    async with client(app) as c:
        response = await c.post("/ingest", json={"reset": True})
    assert response.status_code == 400 and code(response) == "INVALID_REQUEST"
    assert rag.store.count() == before  # type: ignore[attr-defined]


async def test_api_error_shape_and_status_mapping(tmp_path: Path) -> None:
    app, rag, _ = make_app(tmp_path)
    async with client(app) as c:
        empty = await c.post("/query", json={"question": "  "})
        not_json = await c.post("/query", content=b"{oops", headers={"Content-Type": "application/json"})
        bad_filter = await c.post("/query", json={"question": "q?", "filters": {"title": "x"}})
        missing = await c.get("/nothing-here")
    for response, status, expected in ((empty, 400, "INVALID_REQUEST"), (not_json, 400, "INVALID_REQUEST"),
                                       (bad_filter, 400, "INVALID_REQUEST"), (missing, 404, "NOT_FOUND")):  # fmt: skip
        assert response.status_code == status and code(response) == expected
        error = response.json()["error"]
        assert set(error) == {"code", "message", "details"} and isinstance(error["details"], dict)

    async def boom(*a: Any, **k: Any) -> Any:
        raise RagError("ALL_AGENTS_FAILED", "all failed", {"statuses": ["failed"]})

    rag.query = boom  # type: ignore[method-assign]
    async with client(app) as c:
        failed = await c.post("/query", json={"question": "q?"})
    assert failed.status_code == 502 and code(failed) == "ALL_AGENTS_FAILED"

    async def crash(*a: Any, **k: Any) -> Any:
        raise RuntimeError("secret internals /home/user/x")

    rag.query = crash  # type: ignore[method-assign]
    async with client(app, ) as c:
        internal = await c.post("/query", json={"question": "q?"})
    assert internal.status_code == 500 and code(internal) == "INTERNAL" and "secret" not in internal.text


async def test_api_ingest_nul_byte_path_is_a_4xx_with_the_standard_error_shape(tmp_path: Path) -> None:
    """QA B1: an embedded NUL used to surface as a 500 INTERNAL (ValueError from Path.resolve)."""
    app, rag, _ = make_app(tmp_path)
    async with client(app) as c:
        response = await c.post("/ingest", json={"paths": ["a\u0000b", str(tmp_path / "inbox" / "x\u0000.txt")]})
        slot_free = await c.post("/ingest", json={})
    assert response.status_code in {400, 403} and code(response) in {"PATH_NOT_ALLOWED", "INVALID_REQUEST"}
    assert set(response.json()["error"]) == {"code", "message", "details"}
    assert slot_free.status_code == 200, "the BUSY slot must not leak"


async def test_api_deeply_nested_json_is_400_on_every_python(tmp_path: Path) -> None:
    """QA B2: json.loads raises RecursionError on 3.11 for deep nesting; it must map to INVALID_REQUEST."""
    app, _, _ = make_app(tmp_path)
    deep = b'{"question": ' + b"[" * 200_000 + b"]" * 200_000 + b"}"
    async with client(app) as c:
        for route in ("/query", "/ingest"):
            response = await c.post(route, content=deep, headers={"Content-Type": "application/json"})
            assert response.status_code == 400 and code(response) == "INVALID_REQUEST", route


async def test_api_oversized_body_is_rejected_from_content_length_without_reading_it(tmp_path: Path) -> None:
    app, _, _ = make_app(tmp_path)
    reads = 0

    async def receive() -> dict[str, Any]:
        nonlocal reads
        reads += 1
        return {"type": "http.request", "body": b"x" * 65536, "more_body": True}

    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http", "method": "POST", "path": "/query", "raw_path": b"/query", "query_string": b"",
        "headers": [(b"host", b"127.0.0.1:8080"), (b"content-length", b"50000000"), (b"content-type", b"application/json")],
        "http_version": "1.1", "scheme": "http", "server": ("127.0.0.1", 8080), "client": ("127.0.0.1", 1), "root_path": "",
    }  # fmt: skip
    await app(scope, receive, send)
    assert sent[0]["status"] == 400 and reads == 0


async def test_api_body_size_errors_use_one_details_key(tmp_path: Path) -> None:
    """QA R3 N4: the declared-length and the streaming path both report ``details.max_bytes``."""
    import json as jsonlib

    app, _, _ = make_app(tmp_path)

    async def call(headers: list[tuple[bytes, bytes]]) -> dict[str, Any]:
        sent: list[dict[str, Any]] = []

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"x" * 65536, "more_body": True}

        async def send(message: dict[str, Any]) -> None:
            sent.append(message)

        scope = {
            "type": "http", "method": "POST", "path": "/query", "raw_path": b"/query", "query_string": b"",
            "headers": [(b"host", b"127.0.0.1:8080"), (b"content-type", b"application/json"), *headers],
            "http_version": "1.1", "scheme": "http", "server": ("127.0.0.1", 8080), "client": ("127.0.0.1", 1), "root_path": "",
        }  # fmt: skip
        await app(scope, receive, send)
        assert sent[0]["status"] == 400
        return jsonlib.loads(b"".join(m.get("body", b"") for m in sent[1:]))["error"]  # type: ignore[no-any-return]

    declared = await call([(b"content-length", b"50000000")])
    streamed = await call([])
    malformed = await call([(b"content-length", b"\xb2")])
    for error in (declared, streamed, malformed):
        assert error["code"] == "INVALID_REQUEST" and error["details"] == {"max_bytes": 1_000_000}


async def test_api_non_ascii_or_garbage_content_length_is_400_not_500(tmp_path: Path) -> None:
    """str.isdigit() accepts the superscript two (latin-1 0xB2) but int() rejects it: that used to be a 500."""
    app, _, _ = make_app(tmp_path)
    for value in (b"\xb2", b"-5", b"1e3", b"", b"12 34", b"0x10"):
        sent: list[dict[str, Any]] = []

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": b"{}", "more_body": False}

        async def send(message: dict[str, Any], _s: list[dict[str, Any]] = sent) -> None:
            _s.append(message)

        scope = {
            "type": "http", "method": "POST", "path": "/query", "raw_path": b"/query", "query_string": b"",
            "headers": [(b"host", b"127.0.0.1:8080"), (b"content-length", value), (b"content-type", b"application/json")],
            "http_version": "1.1", "scheme": "http", "server": ("127.0.0.1", 8080), "client": ("127.0.0.1", 1), "root_path": "",
        }  # fmt: skip
        await app(scope, receive, send)
        assert sent[0]["status"] == 400, value


async def test_api_oversized_chunked_body_is_cut_off_while_streaming(tmp_path: Path) -> None:
    app, _, _ = make_app(tmp_path)
    reads = 0

    async def receive() -> dict[str, Any]:
        nonlocal reads
        reads += 1
        return {"type": "http.request", "body": b"x" * 65536, "more_body": True}  # never ends: no Content-Length

    sent: list[dict[str, Any]] = []

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {
        "type": "http", "method": "POST", "path": "/query", "raw_path": b"/query", "query_string": b"",
        "headers": [(b"host", b"127.0.0.1:8080"), (b"content-type", b"application/json")],
        "http_version": "1.1", "scheme": "http", "server": ("127.0.0.1", 8080), "client": ("127.0.0.1", 1), "root_path": "",
    }  # fmt: skip
    await app(scope, receive, send)
    assert sent[0]["status"] == 400 and reads < 40  # 1 MB cap / 64 KiB chunks, then it stops reading


async def test_api_config_and_privacy_errors_are_not_a_bare_500(tmp_path: Path) -> None:
    """ARCH R1 minor: a lazily built model that fails (privacy, config, provider) maps to a documented status."""
    app, rag, _ = make_app(tmp_path)
    for raised, status in (
        (RagError("PRIVACY_VIOLATION", "bad endpoint", {"kind": "endpoint"}), 400),
        (RagError("CONFIG_INVALID", "bad config", {"field": "models.chat.api_key_env"}), 400),
        (RagError("CONFIG_PROVIDER_NOT_SET", "no provider", {"field": "models.chat.provider"}), 400),
    ):

        async def boom(*a: Any, _e: RagError = raised, **k: Any) -> Any:
            raise _e

        rag.query = boom  # type: ignore[method-assign]
        async with client(app) as c:
            response = await c.post("/query", json={"question": "q?"})
        assert response.status_code == status and code(response) == raised.code, raised.code


async def test_api_every_documented_code_has_a_status_and_unknown_codes_are_internal(tmp_path: Path) -> None:
    """PR2 review 7: EMBEDDING_MISMATCH came back as 500 with its own code, contradicting 'anything else is INTERNAL'."""
    import re

    from agentic_rag.api import STATUS

    tech = TECH_STACK.read_text(encoding="utf-8")
    table = tech.split("| Group | Codes |", 1)[1].split("\n\n", 1)[0]
    documented: set[str] = set()
    for line in table.splitlines()[2:]:
        m1_part = line.split("[M2")[0]  # Milestone 2 codes do not exist yet
        documented |= set(re.findall(r"`([A-Z][A-Z_]+)`", m1_part)) - {"HF_"}
    unreachable_over_http = {  # HF ingest is CLI-only; the table lists the HF_* sub-codes by their bare suffix
        "DATASET_INVALID", "DATASET_NOT_FOUND", "AUTH_REQUIRED", "FIELD_MISSING", "NETWORK_ERROR",
    }  # fmt: skip
    missing = sorted(code for code in documented - unreachable_over_http if code not in STATUS)
    assert not missing, f"documented codes without an HTTP status: {missing}"
    assert STATUS["EMBEDDING_MISMATCH"] == 409

    app, rag, _ = make_app(tmp_path)

    async def mismatch(*a: Any, **k: Any) -> Any:
        raise RagError("EMBEDDING_MISMATCH", "different model", {"stored": "a", "configured": "b"})

    async def alien(*a: Any, **k: Any) -> Any:
        raise RagError("SOMETHING_NEW", "secret detail", {"x": 1})

    rag.ingest = mismatch  # type: ignore[method-assign]
    rag.query = alien  # type: ignore[method-assign]
    async with client(app) as c:
        first = await c.post("/ingest", json={})
        second = await c.post("/query", json={"question": "q?"})
    assert first.status_code == 409 and code(first) == "EMBEDDING_MISMATCH"
    assert second.status_code == 500 and code(second) == "INTERNAL" and "secret" not in second.text


async def test_api_allows_loopback_host_with_port(tmp_path: Path) -> None:
    app, _, _ = make_app(tmp_path)
    async with client(app) as c:
        for host in ("localhost", "localhost:8080", "127.0.0.1", "127.0.0.1:9", "[::1]", "[::1]:8080"):
            assert (await c.get("/health", headers={"Host": host})).status_code == 200, host
        ok = await c.get("/health", headers={**GOOD, "Origin": "http://localhost:3000"})
    assert ok.status_code == 200


async def test_api_rejects_foreign_host_header(tmp_path: Path) -> None:
    app, _, _ = make_app(tmp_path)
    async with client(app) as c:
        for host in ("evil.example", "evil.example:8080", "127.0.0.1.evil.example", "10.0.0.5"):
            response = await c.get("/health", headers={"Host": host})
            assert response.status_code == 403 and code(response) == "HOST_NOT_ALLOWED", host
        unknown_route = await c.get("/nothing", headers={"Host": "evil.example"})
    assert unknown_route.status_code == 403  # rejected before routing, so a 404 never leaks to a rebinding page


async def test_api_rejects_foreign_origin(tmp_path: Path) -> None:
    app, _, _ = make_app(tmp_path)
    async with client(app) as c:
        for origin in ("http://evil.example", "https://attacker.test:8080", "null"):
            response = await c.post("/query", json={"question": "q?"}, headers={**GOOD, "Origin": origin})
            assert response.status_code == 403 and code(response) == "HOST_NOT_ALLOWED", origin


async def test_api_token_required_when_set(tmp_path: Path) -> None:
    app, _, _ = make_app(tmp_path, api={"token_env": "RAG_API_TOKEN"})
    async with client(app) as c:
        for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "s3cret-token"},
                        {"Authorization": "Basic czNjcmV0LXRva2Vu"}, {"Authorization": "Bearer "}):  # fmt: skip
            for route, body in (("/query", {"question": "q?"}), ("/ingest", {})):
                response = await c.post(route, json=body, headers=headers)
                assert response.status_code == 401 and code(response) == "UNAUTHORIZED", (route, headers)
        ok = await c.post("/query", json={"question": "anything?"}, headers={"Authorization": "Bearer s3cret-token"})
    assert ok.status_code == 200


async def test_api_non_ascii_token_gives_401(tmp_path: Path) -> None:
    app, _, _ = make_app(tmp_path, api={"token_env": "RAG_API_TOKEN"})
    async with client(app) as c:
        response = await c.post("/query", json={"question": "q?"}, headers={"Authorization": "Bearer tökén-ünï".encode()})
    assert response.status_code == 401 and code(response) == "UNAUTHORIZED"


def test_api_nonloopback_bind_without_token_refused(tmp_path: Path) -> None:
    _, rag, _ = make_app(tmp_path)
    cfg = make_config(api={"host": "0.0.0.0"})  # noqa: S104
    with pytest.raises(RagError) as info:
        create_app(rag, cfg, env={})
    assert info.value.code == "CONFIG_INVALID" and info.value.details["field"] == "api.token_env"
    cfg = make_config(api={"host": "0.0.0.0", "token_env": "MISSING_VAR"})  # noqa: S104
    with pytest.raises(RagError):  # the variable is named but not set
        create_app(rag, cfg, env={})


def test_api_token_env_named_but_unset_on_loopback_is_refused(tmp_path: Path) -> None:
    _, rag, _ = make_app(tmp_path)
    with pytest.raises(RagError) as info:
        create_app(rag, make_config(api={"token_env": "NOT_SET_ANYWHERE"}), env={})
    assert info.value.code == "CONFIG_INVALID"


def test_api_nonloopback_bind_warns_cleartext(tmp_path: Path) -> None:
    _, rag, _ = make_app(tmp_path)
    cfg = make_config(api={"host": "192.168.1.20", "token_env": "RAG_API_TOKEN"})
    with structlog.testing.capture_logs() as logs:
        create_app(rag, cfg, env={"RAG_API_TOKEN": "tok"})
    assert any(e["event"] == "api_cleartext_warning" and e["log_level"] == "warning" for e in logs)
    with structlog.testing.capture_logs() as quiet:
        create_app(rag, make_config(), env={})
    assert not any(e["event"] == "api_cleartext_warning" for e in quiet)


async def test_api_non_loopback_configured_host_is_accepted_in_host_header(tmp_path: Path) -> None:
    _, rag, _ = make_app(tmp_path)
    cfg = make_config(api={"host": "192.168.1.20", "token_env": "RAG_API_TOKEN"})
    app = create_app(rag, cfg, env={"RAG_API_TOKEN": "tok"})
    async with client(app) as c:
        assert (await c.get("/health", headers={"Host": "192.168.1.20:8080"})).status_code == 200
        assert (await c.get("/health", headers={"Host": "192.168.1.21"})).status_code == 403


async def test_api_docs_and_openapi_disabled(tmp_path: Path) -> None:
    app, _, _ = make_app(tmp_path)
    async with client(app) as c:
        for route in ("/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"):
            response = await c.get(route)
            assert response.status_code == 404, route


async def test_api_second_concurrent_query_returns_busy(tmp_path: Path) -> None:
    synth = ScriptedChatModel(delay_s=0.3, script=["Fine [1].", "Fine [1]."])
    app, rag, _ = make_app(tmp_path, synth)
    await seed(rag)
    async with client(app) as c:
        started = asyncio.get_running_loop().time()
        first = asyncio.create_task(c.post("/query", json={"question": "pump alarm?"}))
        await asyncio.sleep(0.05)
        second = await c.post("/query", json={"question": "pump alarm?"})
        waited = asyncio.get_running_loop().time() - started
        done = await first
    assert second.status_code == 409 and code(second) == "BUSY" and waited < 0.25, "BUSY must be immediate, not queued"
    assert done.status_code == 200
    async with client(app) as c:  # the slot is free again
        assert (await c.post("/query", json={"question": "pump alarm?"})).status_code == 200


async def test_api_busy_returns_409(tmp_path: Path) -> None:
    """Querying while an ingest runs is rejected (and the reverse), because embedded Chroma is single-writer."""
    app, rag, _ = make_app(tmp_path)
    (tmp_path / "inbox" / "a.txt").write_text("A long enough sentence about turbine blades and bearings.\n" * 3)
    gate = asyncio.Event()
    original = rag.ingest

    async def slow_ingest(*a: Any, **k: Any) -> Any:
        await gate.wait()
        return await original(*a, **k)

    rag.ingest = slow_ingest  # type: ignore[method-assign]
    async with client(app) as c:
        running = asyncio.create_task(c.post("/ingest", json={}))
        await asyncio.sleep(0.05)
        query = await c.post("/query", json={"question": "turbines?"})
        second_ingest = await c.post("/ingest", json={})
        gate.set()
        finished = await running
        health = await c.get("/health")
    assert query.status_code == 409 and code(query) == "BUSY" and second_ingest.status_code == 409
    assert finished.status_code == 200 and health.status_code == 200


def test_api_serve_runs_single_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import yaml
    from typer.testing import CliRunner

    from agentic_rag import cli
    from tests.fakes import config_dict

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("uvicorn.run", lambda app, **kw: calls.append({"app": app, **kw}))
    data = config_dict(app={"data_dir": str(tmp_path / "data")}, api={"port": 8123})
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(data))
    result = CliRunner().invoke(cli.app, ["--config", str(config), "serve"])
    assert result.exit_code == 0, result.output
    assert len(calls) == 1 and calls[0]["workers"] == 1 and calls[0]["host"] == "127.0.0.1" and calls[0]["port"] == 8123
    assert calls[0]["reload"] is False and calls[0]["server_header"] is False
    from agentic_rag.store.lock import check_not_locked

    check_not_locked(tmp_path / "data")  # released after serve returns
