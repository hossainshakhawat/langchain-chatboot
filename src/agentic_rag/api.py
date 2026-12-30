"""The plain HTTP wrapper: validation, auth, Host/Origin checks and error mapping, then a call into ``RagApp``."""

from __future__ import annotations

import asyncio
import hmac
import json
import os
import re
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import urlsplit

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Receive, Scope, Send

from agentic_rag.app import RagApp
from agentic_rag.config.rules import effective_chunking
from agentic_rag.config.schema import AppConfig
from agentic_rag.errors import RagError
from agentic_rag.ingestion.loaders.base import Source
from agentic_rag.ingestion.security import resolve_under_roots
from agentic_rag.types import ChunkingOverrides, Model, QueryRequest

log = structlog.get_logger("agentic_rag.api")
M = TypeVar("M", bound=Model)

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
MAX_BODY_BYTES = 1_000_000
SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*:")
STATUS = {
    "INVALID_REQUEST": 400,
    "CONFIG_INVALID": 400,
    "CONFIG_PROVIDER_NOT_SET": 400,
    "PRIVACY_VIOLATION": 400,
    "UNAUTHORIZED": 401,
    "HOST_NOT_ALLOWED": 403,
    "PATH_NOT_ALLOWED": 403,
    "NOT_FOUND": 404,
    "BUSY": 409,
    "DATA_DIR_LOCKED": 409,
    "EMBEDDING_MISMATCH": 409,  # the index was built with another embedding model: a conflict with stored state
    # Per-document codes normally sit inside the IngestReport (status 200); they escape only with
    # ``ingest.continue_on_error: false``, and then the document, not the request, is the problem.
    "UNSUPPORTED_FORMAT": 422,
    "FILE_TOO_LARGE": 422,
    "EMPTY_DOCUMENT": 422,
    "ENCODING_ERROR": 422,
    "PDF_CORRUPT": 422,
    "PDF_ENCRYPTED": 422,
    "NO_TEXT_LAYER": 422,
    "TOO_MANY_PAGES": 422,
    "TOO_MANY_CHUNKS": 422,
    "DUPLICATE_DOCUMENT_KEY": 422,
    "LOADER_TIMEOUT": 504,
    "BUDGET_EXCEEDED": 422,
    "RUN_LIMIT_EXCEEDED": 422,
    "UPSTREAM_MODEL_ERROR": 502,
    "ALL_AGENTS_FAILED": 502,
    "REQUEST_TIMEOUT": 504,
    "LOOP_LIMIT_EXCEEDED": 500,
    "INTERNAL": 500,
}


class IngestRequest(Model):
    paths: list[str] | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None


def error_response(error: RagError, status: int | None = None) -> JSONResponse:
    """A code outside ``STATUS`` is a bug or a CLI-only code: 500 ``INTERNAL``, without echoing its message."""
    if status is None and error.code not in STATUS:
        log.error("api_unmapped_error_code", code=error.code)
        error = RagError("INTERNAL", "An internal error occurred.")
    return JSONResponse(error.payload(), status_code=status or STATUS[error.code])


def host_of(header: str) -> str:
    """``host[:port]`` or ``[v6][:port]`` -> lowercase host."""
    value = header.strip().lower()
    if value.startswith("["):
        return value[1:].split("]", 1)[0]
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


class HostOriginMiddleware:
    """DNS-rebinding defence: runs before routing, so even unknown paths answer 403 for a foreign Host."""

    def __init__(self, app: ASGIApp, allowed: frozenset[str]) -> None:
        self.app = app
        self.allowed = allowed

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        bad: str | None = None
        if host_of(headers.get("host", "")) not in self.allowed:
            bad = "host"
        elif "origin" in headers:
            try:
                origin_host = urlsplit(headers["origin"]).hostname
            except ValueError:
                origin_host = None
            if origin_host is None or origin_host.lower() not in self.allowed:
                bad = "origin"
        if bad:
            error = RagError("HOST_NOT_ALLOWED", f"The {bad} is not allowed.", {"header": bad})
            await error_response(error)(scope, receive, send)
            return
        await self.app(scope, receive, send)


def resolve_token(cfg: AppConfig, env: Mapping[str, str]) -> bytes | None:
    name = cfg.api.token_env
    token = env.get(name, "") if name else ""
    if name and not token:
        raise RagError(
            "CONFIG_INVALID", f"api.token_env names {name}, which is not set.", {"field": "api.token_env"}
        )
    if cfg.api.host not in LOOPBACK_HOSTS and not token:
        raise RagError(
            "CONFIG_INVALID",
            "A non-loopback api.host requires a bearer token (set api.token_env and export that variable).",
            {"field": "api.token_env", "host": cfg.api.host},
        )
    return token.encode() if token else None


def create_app(rag: RagApp, cfg: AppConfig, *, env: Mapping[str, str] | None = None) -> FastAPI:
    token = resolve_token(cfg, os.environ if env is None else env)
    if cfg.api.host not in LOOPBACK_HOSTS:
        log.warning(
            "api_cleartext_warning",
            host=cfg.api.host,
            detail="answers (document content) are served over unencrypted HTTP to whoever holds the token",
        )
    allowed = frozenset(LOOPBACK_HOSTS | {cfg.api.host.lower().strip("[]")})

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await asyncio.to_thread(rag.close)  # flush monitoring spans, bounded; never raises

    api = FastAPI(title="agentic-rag", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    api.add_middleware(HostOriginMiddleware, allowed=allowed)
    state: dict[str, int] = {"running": 0}  # asyncio is single-threaded: check-and-increment has no await between
    limit = cfg.api.max_concurrent_queries

    def check_token(request: Request) -> None:
        if token is None:
            return
        header = next((v for k, v in request.scope["headers"] if k == b"authorization"), b"")
        scheme, _, received = header.partition(b" ")
        if scheme.lower() != b"bearer" or not hmac.compare_digest(received, token):
            raise RagError("UNAUTHORIZED", "A valid bearer token is required.")

    async def body_of(request: Request) -> Any:
        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                size = int(declared) if declared.isascii() and declared.isdigit() else -1
            except ValueError:
                size = -1
            if not 0 <= size <= MAX_BODY_BYTES:
                raise RagError("INVALID_REQUEST", "Invalid or too large Content-Length.", {"max_bytes": MAX_BODY_BYTES})
        received = bytearray()
        async for part in request.stream():  # cap while streaming: a chunked body has no Content-Length
            received += part
            if len(received) > MAX_BODY_BYTES:
                raise RagError("INVALID_REQUEST", "The request body is too large.", {"max_bytes": MAX_BODY_BYTES})
        try:
            return json.loads(bytes(received) or b"{}")
        except (ValueError, RecursionError):  # RecursionError: deep nesting on Python 3.11
            raise RagError("INVALID_REQUEST", "The request body is not valid JSON.") from None

    def parse(model: type[M], data: Any) -> M:
        try:
            return model.model_validate(data)
        except ValidationError as exc:
            fields = sorted({".".join(str(p) for p in e["loc"]) or "body" for e in exc.errors()})
            raise RagError("INVALID_REQUEST", "The request body is invalid.", {"fields": fields}) from None

    def acquire() -> None:
        if state["running"] >= limit:
            raise RagError("BUSY", "Another query or ingest is running; retry shortly.")
        state["running"] += 1

    @api.exception_handler(RagError)
    async def on_rag_error(_: Request, exc: RagError) -> JSONResponse:
        return error_response(exc)

    @api.exception_handler(StarletteHTTPException)
    async def on_http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code == 404:
            return error_response(RagError("NOT_FOUND", "No such route."), 404)
        return error_response(RagError("INVALID_REQUEST", "The request is not allowed here."), exc.status_code)

    @api.exception_handler(Exception)
    async def on_crash(_: Request, exc: Exception) -> JSONResponse:
        log.error("api_internal_error", error_type=type(exc).__name__)
        return error_response(RagError("INTERNAL", "An internal error occurred."), 500)

    @api.get("/health")
    async def health() -> dict[str, Any]:
        body: dict[str, Any] = {"status": "ok"}
        if rag.telemetry.enabled:  # numbers only: spans dropped, export failures, swallowed errors (never text)
            body["observability"] = rag.telemetry.stats()
        return body

    @api.post("/query")
    async def query(request: Request) -> Any:
        check_token(request)
        req = parse(QueryRequest, await body_of(request))
        acquire()
        try:
            result = await rag.query(
                req.question,
                max_agents=req.max_agents,
                top_k=req.top_k,
                filters=req.filters,
                include_trace=req.include_trace,
            )
        finally:
            state["running"] -= 1
        return JSONResponse(json.loads(result.model_dump_json()))

    @api.post("/ingest")
    async def ingest(request: Request) -> Any:
        check_token(request)
        req = parse(IngestRequest, await body_of(request))
        sources: list[Source] = []
        for raw in req.paths or []:
            if SCHEME.match(raw):
                raise RagError("INVALID_REQUEST", "Paths must be server-side paths, not URLs.", {"field": "paths"})
            resolved = resolve_under_roots(Path(raw), cfg.ingest.allowed_roots)
            sources.append(Source(kind="path", uri=str(resolved), path=resolved))
        chunking = ChunkingOverrides(chunk_size=req.chunk_size, chunk_overlap=req.chunk_overlap)
        try:
            effective_chunking(cfg, chunking)  # a bad per-request value is the caller's error, not a config error
        except RagError as error:
            raise RagError("INVALID_REQUEST", error.message, error.details) from None
        acquire()
        try:
            report = await rag.ingest(sources, chunking=chunking)
        finally:
            state["running"] -= 1
        return JSONResponse(json.loads(report.model_dump_json()))

    return api
