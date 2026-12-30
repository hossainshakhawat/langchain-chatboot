"""Hugging Face dataset loader (TECH_STACK: HF datasets). Data comes IN from the Hub; no document text goes out."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import structlog
from pydantic import ValidationError

from agentic_rag.config.schema import HuggingFaceLoaderConfig, validation_error
from agentic_rag.errors import RagError
from agentic_rag.ingestion.loaders.base import LoaderLimits, RawDocument, RawPart, Source
from agentic_rag.types import Scalar

DATASET_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
BUILDER_NAMES = frozenset("json csv text parquet arrow imagefolder audiofolder webdataset sql pandas xml".split())
log = structlog.get_logger("agentic_rag.ingestion.hf")


def _invalid(message: str, **details: Any) -> RagError:
    return RagError("HF_DATASET_INVALID", message, details)


def validate_dataset_id(dataset: str) -> None:
    """``load_dataset`` accepts local directories and file builders; this keeps it on the Hub (S3)."""
    if dataset in BUILDER_NAMES:
        raise _invalid("A dataset builder name is not a Hub dataset id.", reason="builder_name")
    if not DATASET_ID.match(dataset) or ".." in dataset.split("/"):
        raise _invalid("The dataset id must look like ORG/NAME.", reason="bad_id")
    if Path(dataset).exists():
        raise _invalid(
            "The dataset id names an existing local path; only Hub datasets are allowed.", reason="local_path"
        )


def map_hub_error(exc: Exception) -> RagError:
    """Typed error for a failed ``load_dataset``; the library message is never echoed (it may hold URLs or tokens)."""
    names = {cls.__name__ for cls in type(exc).__mro__}
    status = getattr(exc, "status_code", None)
    if "GatedRepoError" in names or status in (401, 403):
        return RagError("HF_AUTH_REQUIRED", "The dataset needs authentication; set HF_TOKEN in the environment.")
    if names & {"DatasetNotFoundError", "RepositoryNotFoundError", "DataFilesNotFoundError"} or status == 404:
        return RagError("HF_DATASET_NOT_FOUND", "The dataset or revision was not found on the Hub.")
    if isinstance(exc, ConnectionError | TimeoutError | OSError) or names & {"ConnectError", "HfHubHTTPError"}:
        return RagError("HF_NETWORK_ERROR", "The Hugging Face Hub could not be reached.")
    return _invalid("The dataset could not be loaded.", error_type=type(exc).__name__)


class HuggingFaceDatasetLoader:
    name = "huggingface"
    extensions: tuple[str, ...] = ()
    strong_sniff = False

    def __init__(
        self,
        defaults: HuggingFaceLoaderConfig | None = None,
        *,
        load_dataset_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.defaults = defaults or HuggingFaceLoaderConfig()
        self._load_dataset_fn = load_dataset_fn

    def sniff(self, head: bytes) -> bool:
        return False

    def _load_dataset(self) -> Callable[..., Any]:
        if self._load_dataset_fn is not None:
            return self._load_dataset_fn
        from datasets import load_dataset  # imported late: HF env flags are read at import time

        return load_dataset

    def _options(self, source: Source) -> HuggingFaceLoaderConfig:
        merged = {**self.defaults.model_dump(), **dict(source.options)}
        try:
            return HuggingFaceLoaderConfig.model_validate(merged)
        except ValidationError as exc:
            raise validation_error(exc, prefix="ingest.loaders.huggingface") from None

    def _rows(self, dataset: str, opts: HuggingFaceLoaderConfig) -> Iterator[tuple[int, dict[str, Any]]]:
        try:
            ds = self._load_dataset()(
                dataset, name=opts.config_name, split=opts.split, revision=opts.revision, streaming=opts.streaming
            )
            if opts.streaming:
                window = ds.skip(opts.skip_rows).take(opts.max_rows)
            else:
                stop = min(len(ds), opts.skip_rows + opts.max_rows)
                window = ds.select(range(min(opts.skip_rows, stop), stop))
            for offset, row in enumerate(window):
                yield opts.skip_rows + offset, row
        except RagError:
            raise
        except Exception as exc:  # noqa: BLE001 - library errors are mapped to typed codes
            raise map_hub_error(exc) from None

    def validate_source(self, source: Source) -> HuggingFaceLoaderConfig:
        """Everything that can be checked without the Hub: id and options. The pipeline calls this before a reset."""
        validate_dataset_id(source.uri)
        return self._options(source)

    def load(self, source: Source, limits: LoaderLimits) -> Iterator[RawDocument]:
        dataset = source.uri
        opts = self.validate_source(source)
        if not opts.revision:
            log.warning("hf_revision_unpinned", dataset=dataset, note="row keys are stable only for a pinned revision")
        revision = opts.revision or "main"
        config = opts.config_name or "default"
        checked = False
        for index, row in self._rows(dataset, opts):
            if not checked:
                wanted = [*opts.text_fields, *opts.metadata_fields, *([opts.id_field] if opts.id_field else [])]
                for field in wanted:
                    if field not in row:
                        raise RagError(
                            "HF_FIELD_MISSING",
                            f"The dataset has no field named {field!r}.",
                            {"field": field, "available": sorted(row)},
                        )
                checked = True
            texts = [str(row[f]) for f in opts.text_fields if row.get(f) is not None]
            text = "\n\n".join(t for t in texts if t.strip()).strip()
            if not text:
                continue
            metadata: dict[str, Scalar] = {
                f: row[f] for f in opts.metadata_fields if isinstance(row.get(f), str | int | float | bool)
            }
            if len(text) > limits.max_text_chars_per_document:
                text = text[: limits.max_text_chars_per_document]
                metadata["truncated"] = True
            key_id = row[opts.id_field] if opts.id_field else index
            yield RawDocument(
                doc_key=f"hf://{dataset}@{revision}/{config}/{opts.split}#id={key_id}",
                title=f"{dataset} row {key_id}",
                parts=[RawPart(text, {"row": index})],
                metadata=metadata,
            )
