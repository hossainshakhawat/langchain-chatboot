"""The ``rag`` command line: ingest, query, config, serve. Exit codes: 0 ok, 2 usage/config/privacy, 3 ingest finished
with failures, 4 runtime error."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn, TypeVar

import typer
import yaml

from agentic_rag.app import RagApp
from agentic_rag.config import load_config, validate_runtime
from agentic_rag.config.schema import AppConfig
from agentic_rag.errors import RagError
from agentic_rag.ingestion.loaders.base import Source
from agentic_rag.ingestion.security import ensure_data_dir
from agentic_rag.observability.logging import configure_logging
from agentic_rag.store.lock import ServeLock, check_not_locked
from agentic_rag.types import ChunkingOverrides, QueryResult

USAGE_CODES = frozenset(
    {
        "INVALID_REQUEST",
        "CONFIG_INVALID",
        "CONFIG_PROVIDER_NOT_SET",
        "PRIVACY_VIOLATION",
        "PATH_NOT_ALLOWED",
        "NOT_FOUND",
        "RUN_LIMIT_EXCEEDED",
        "UNSUPPORTED_FORMAT",
        "HF_DATASET_INVALID",
    }
)
T = TypeVar("T")

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Local-only agentic RAG over a private corpus.")
config_app = typer.Typer(no_args_is_help=True, help="Show or validate the configuration.")
app.add_typer(config_app, name="config")


@dataclass
class Settings:
    config: Path | None
    json_mode: bool


def exit_code_for(error: RagError) -> int:
    return 2 if error.code in USAGE_CODES else 4


def fail(settings: Settings, error: RagError) -> NoReturn:
    if settings.json_mode:
        typer.echo(json.dumps(error.payload()), err=True)
    else:
        typer.echo(f"error: {error.code}: {error.message}", err=True)
    raise typer.Exit(exit_code_for(error))


def guarded(ctx: typer.Context, fn: Callable[[], T]) -> T:
    settings: Settings = ctx.obj
    try:
        return fn()
    except RagError as error:
        fail(settings, error)


def startup(settings: Settings, *, check_lock: bool = False) -> AppConfig:
    configure_logging(stream=sys.stderr)  # before load_config: it logs, and stdout must stay clean
    cfg = load_config(settings.config)
    configure_logging(level=cfg.app.log_level, fmt=cfg.app.log_format, stream=sys.stderr)
    if check_lock:
        check_not_locked(cfg.app.data_dir)  # embedded Chroma is single-process: a running `rag serve` owns it
    return cfg


@app.callback()
def main(
    ctx: typer.Context,
    config: Path | None = typer.Option(None, "--config", help="Config file (default $RAG_CONFIG)."),
    json_mode: bool = typer.Option(False, "--json", help="Machine-readable output; errors as JSON on stderr."),
) -> None:
    ctx.obj = Settings(config=config, json_mode=json_mode)


# ---------------------------------------------------------------------- sources


def build_sources(
    paths: Sequence[Path],
    *,
    hf: str | None,
    hf_split: str | None = None,
    hf_config: str | None = None,
    hf_revision: str | None = None,
    hf_text_fields: Sequence[str] | None = None,
    hf_limit: int | None = None,
    loader: str | None = None,
) -> list[Source]:
    """A path named on the command line is trusted: its resolved directory is the trusted root."""
    sources: list[Source] = []
    for path in paths:
        if "\x00" in str(path):
            raise RagError("INVALID_REQUEST", "A path contains a NUL byte.", {"field": "paths"})
        resolved = path.resolve()
        # A typed directory is its own root; a typed file's root is the directory that holds it (as typed, so a link
        # is judged by where the link sits, not by where it points: the same link gives the same code in a directory).
        trusted = resolved if resolved.is_dir() else path.parent.resolve()
        sources.append(Source(kind="path", uri=str(path), path=path, loader=loader, trusted_root=trusted))
    if hf:
        options: dict[str, Any] = {}
        for key, value in (
            ("split", hf_split),
            ("config_name", hf_config),
            ("revision", hf_revision),
            ("max_rows", hf_limit),
        ):
            if value is not None:
                options[key] = value
        if hf_text_fields:
            options["text_fields"] = list(hf_text_fields)
        sources.append(Source(kind="huggingface", uri=hf, options=options))
    return sources


# ---------------------------------------------------------------------- ingest


@app.command()
def ingest(
    ctx: typer.Context,
    paths: list[Path] = typer.Argument(None, help="Files or directories to ingest (default: ingest.allowed_roots)."),
    hf: str | None = typer.Option(None, "--hf", help="Hugging Face dataset id ORG/NAME."),
    hf_split: str | None = typer.Option(None, "--hf-split"),
    hf_config: str | None = typer.Option(None, "--hf-config"),
    hf_revision: str | None = typer.Option(None, "--hf-revision"),
    hf_text_field: list[str] = typer.Option([], "--hf-text-field"),
    hf_limit: int | None = typer.Option(None, "--hf-limit", help="Maximum rows to ingest."),
    loader: str | None = typer.Option(None, "--loader", help="Force a loader by name."),
    chunk_size: int | None = typer.Option(None, "--chunk-size"),
    chunk_overlap: int | None = typer.Option(None, "--chunk-overlap"),
    reset: bool = typer.Option(False, "--reset", help="Drop and recreate the collection first."),
) -> None:
    settings: Settings = ctx.obj

    def run() -> int:
        cfg = startup(settings)
        ensure_data_dir(cfg.app.data_dir)  # mode 0700 on creation, before the lock file is put into it
        # The same exclusive flock `rag serve` takes, held for the whole run: a concurrent `rag serve`, `rag ingest`
        # or `rag query` gets DATA_DIR_LOCKED. The context manager releases it on every exit path.
        with ServeLock(cfg.app.data_dir):
            return _ingest_locked(cfg)

    def _ingest_locked(cfg: AppConfig) -> int:
        rag = RagApp.build(cfg, allow_mismatch=reset)
        try:
            return _ingest_with(rag)
        finally:
            rag.close()  # flush the monitoring spans (bounded); never raises

    def _ingest_with(rag: RagApp) -> int:
        sources = build_sources(
            paths or [],
            hf=hf,
            hf_split=hf_split,
            hf_config=hf_config,
            hf_revision=hf_revision,
            hf_text_fields=hf_text_field,
            hf_limit=hf_limit,
            loader=loader,
        )
        overrides = ChunkingOverrides(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        report = asyncio.run(rag.ingest(sources, chunking=overrides, reset=reset))
        if settings.json_mode:
            typer.echo(report.model_dump_json())
        else:
            typer.echo(
                f"{report.documents_ingested} ingested, {report.documents_skipped} unchanged, "
                f"{len(report.failures)} failed; {report.chunks_upserted} chunks written, "
                f"{report.chunks_deleted} stale removed (request_id={report.request_id})"
            )
            for failure in report.failures:
                typer.echo(f"  failed: {failure.source_uri}: {failure.error.code}: {failure.error.message}", err=True)
        return 3 if report.failures else 0

    code = guarded(ctx, run)
    if code:
        raise typer.Exit(code)


# ---------------------------------------------------------------------- query


def parse_filters(items: Sequence[str]) -> dict[str, str] | None:
    """``--filter KEY=VALUE`` (repeatable). Keys are whitelisted later by ``RagApp.query``."""
    filters: dict[str, str] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key.strip() or not value:
            raise RagError("INVALID_REQUEST", f"Filter {item!r} must look like KEY=VALUE.", {"field": "filters"})
        filters[key.strip()] = value
    return filters or None


@app.command()
def query(
    ctx: typer.Context,
    question: str = typer.Argument(..., help="The question to answer from the indexed documents."),
    max_agents: int | None = typer.Option(None, "--max-agents", help="Concurrent retrieval agents (capped by config)."),
    top_k: int | None = typer.Option(None, "--top-k", help="Chunks retrieved per sub-question."),
    filter_: list[str] = typer.Option([], "--filter", help="KEY=VALUE metadata filter (repeatable, whitelisted keys)."),
    trace: bool = typer.Option(False, "--trace", help="Include per-agent results."),
) -> None:
    """Run the graph once: the answer, then numbered sources."""
    settings: Settings = ctx.obj

    def run() -> QueryResult:
        cfg = startup(settings, check_lock=True)
        filters = parse_filters(filter_)
        rag = RagApp.build(cfg)
        try:
            return asyncio.run(
                rag.query(question, max_agents=max_agents, top_k=top_k, filters=filters, include_trace=trace)
            )
        finally:
            rag.close()  # flush the monitoring spans (bounded); never raises

    result = guarded(ctx, run)
    if settings.json_mode:
        typer.echo(result.model_dump_json())
        return
    typer.echo(result.answer)
    if result.answer_mode == "llm" and result.citations:
        typer.echo("\nSources:")
        for citation in result.citations:
            page = f" (p. {citation.page})" if citation.page is not None else ""
            typer.echo(f"[{citation.n}] {citation.source}{page}")
    if result.status == "extractive_fallback":
        typer.echo("note: excerpts only; the model did not produce an answer in time.", err=True)
    if result.degraded:
        typer.echo("note: degraded result (some steps failed, were skipped, or used a fallback).", err=True)


# ---------------------------------------------------------------------- serve


@app.command()
def serve(ctx: typer.Context) -> None:
    """Serve the HTTP wrapper on api.host:api.port (one worker; holds data_dir/.serve.lock)."""
    settings: Settings = ctx.obj

    def run() -> None:
        try:
            import uvicorn

            from agentic_rag.api import create_app
        except ImportError:
            raise RagError(
                "CONFIG_INVALID", "The HTTP API needs the optional extra: uv sync --extra api", {"extra": "api"}
            ) from None
        cfg = startup(settings)
        ensure_data_dir(cfg.app.data_dir)  # typed CONFIG_INVALID for an unusable dir; mode 0700 on creation
        with ServeLock(cfg.app.data_dir):  # taken before the store is opened
            api = create_app(RagApp.build(cfg), cfg)
            uvicorn.run(
                api, host=cfg.api.host, port=cfg.api.port, workers=1, reload=False, server_header=False,
                log_config=None, access_log=False,
            )  # fmt: skip

    guarded(ctx, run)


# ---------------------------------------------------------------------- config


@config_app.command("show")
def config_show(ctx: typer.Context) -> None:
    """Print the effective configuration (secrets are env-only, so none is printed)."""
    settings: Settings = ctx.obj
    cfg = guarded(ctx, lambda: startup(settings))
    data = cfg.model_dump(mode="json")
    typer.echo(json.dumps(data, indent=2) if settings.json_mode else yaml.safe_dump(data, sort_keys=False))


@config_app.command("validate")
def config_validate(ctx: typer.Context) -> None:
    """Load the config, apply the privacy guard and run the startup checks (exit 0 or 2)."""
    settings: Settings = ctx.obj

    def run() -> list[str]:
        return validate_runtime(startup(settings))

    warnings = guarded(ctx, run)
    if settings.json_mode:
        typer.echo(json.dumps({"ok": True, "warnings": warnings}))
    else:
        typer.echo("ok")
        for warning in warnings:
            typer.echo(f"warning: {warning}", err=True)


if __name__ == "__main__":
    app()
