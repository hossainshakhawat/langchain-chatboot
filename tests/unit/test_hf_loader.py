"""M1.5: Hugging Face dataset loader (rows X4, F6). Uses the real `datasets` iterable API with a fake load function."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import structlog
from datasets import Dataset
from datasets.exceptions import DatasetNotFoundError

from agentic_rag.errors import RagError
from agentic_rag.ingestion.loaders.base import LoaderLimits, Source
from agentic_rag.ingestion.loaders.hf_dataset import HuggingFaceDatasetLoader

LIMITS = LoaderLimits(max_file_bytes=10**6, max_text_chars_per_document=10_000, max_pages=10, timeout_s=30)
ROWS = {
    "id": [f"r{i}" for i in range(10)],
    "text": [f"row {i} talks about topic {i}" for i in range(10)],
    "title": [f"Title {i}" for i in range(10)],
    "label": [i % 2 for i in range(10)],
    "tags": [["a", "b"]] * 10,
}


class Recorder:
    """A fake ``load_dataset`` that returns a real iterable dataset and records how it was called."""

    def __init__(self, data: dict[str, list[Any]] | None = None, *, iterable: bool = True) -> None:
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.data = data if data is not None else ROWS
        self.iterable = iterable
        self.dataset: Any = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        ds = Dataset.from_dict(self.data)
        self.dataset = ds.to_iterable_dataset() if kwargs.get("streaming") else ds
        return self.dataset


def source(dataset: str = "org/name", **options: Any) -> Source:
    return Source(kind="huggingface", uri=dataset, options=options)


def run(src: Source, fake: Any) -> list:  # type: ignore[type-arg]
    return list(HuggingFaceDatasetLoader(load_dataset_fn=fake).load(src, LIMITS))


def code_of(fn) -> RagError:  # type: ignore[no-untyped-def]
    with pytest.raises(RagError) as info:
        fn()
    return info.value


def test_real_iterable_dataset_yields_one_document_per_row_with_row_locator() -> None:
    fake = Recorder()
    docs = run(source(max_rows=3), fake)
    assert [d.parts[0].text for d in docs] == [f"row {i} talks about topic {i}" for i in range(3)]
    assert [d.parts[0].locator for d in docs] == [{"row": 0}, {"row": 1}, {"row": 2}]
    assert type(fake.dataset).__name__ == "IterableDataset"


def test_load_dataset_call_is_exactly_the_documented_one() -> None:
    fake = Recorder()
    run(source("org/name", split="validation", config_name="cfg", revision="abc123"), fake)
    (args, kwargs), = fake.calls
    assert args == ("org/name",)
    assert kwargs == {"name": "cfg", "split": "validation", "revision": "abc123", "streaming": True}


def test_hf_never_passes_trust_remote_code() -> None:
    fake = Recorder()
    run(source(), fake)
    for _, kwargs in fake.calls:
        assert "trust_remote_code" not in kwargs and "data_files" not in kwargs and "data_dir" not in kwargs


def test_options_cannot_smuggle_data_files_or_trust_remote_code() -> None:
    for option in ("data_files", "data_dir", "trust_remote_code"):
        err = code_of(lambda o=option: run(source(**{o: "x"}), Recorder()))  # type: ignore[misc]
        assert err.code == "CONFIG_INVALID"


def test_skip_and_take_select_a_window_with_absolute_row_numbers() -> None:
    docs = run(source(skip_rows=4, max_rows=3), Recorder())
    assert [d.parts[0].locator["row"] for d in docs] == [4, 5, 6]
    assert docs[0].parts[0].text == "row 4 talks about topic 4"


def test_doc_keys_are_stable_across_runs_and_use_id_field() -> None:
    first = run(source(id_field="id", revision="r1", max_rows=2), Recorder())
    second = run(source(id_field="id", revision="r1", max_rows=2), Recorder())
    assert [d.doc_key for d in first] == [d.doc_key for d in second]
    assert first[0].doc_key == "hf://org/name@r1/default/train#id=r0"
    by_index = run(source(revision="r1", max_rows=2), Recorder())
    assert by_index[1].doc_key == "hf://org/name@r1/default/train#id=1"


def test_text_fields_are_joined_by_blank_lines_and_metadata_fields_are_scalars() -> None:
    docs = run(source(text_fields=["title", "text"], metadata_fields=["label", "tags"], max_rows=1), Recorder())
    assert docs[0].parts[0].text == "Title 0\n\nrow 0 talks about topic 0"
    assert docs[0].metadata == {"label": 0}  # the list-valued field is not a scalar and is dropped


def test_hf_missing_field() -> None:
    err = code_of(lambda: run(source(text_fields=["body"]), Recorder()))
    assert err.code == "HF_FIELD_MISSING" and err.details["field"] == "body"
    assert code_of(lambda: run(source(id_field="nope"), Recorder())).code == "HF_FIELD_MISSING"


def test_blank_rows_are_skipped() -> None:
    data = {"text": ["first row", "   ", "third row"]}
    docs = run(source(), Recorder(data))
    assert [d.parts[0].text for d in docs] == ["first row", "third row"]
    assert [d.parts[0].locator["row"] for d in docs] == [0, 2]


def test_overlong_row_is_truncated_not_dropped() -> None:
    docs = run(source(), Recorder({"text": ["x" * 50_000]}))
    assert len(docs[0].parts[0].text) == 10_000 and docs[0].metadata["truncated"] is True


def test_hf_rejects_local_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "org").mkdir()
    (tmp_path / "org" / "name").mkdir()
    assert code_of(lambda: run(source("org/name"), Recorder())).code == "HF_DATASET_INVALID"
    assert code_of(lambda: run(source("/etc"), Recorder())).code == "HF_DATASET_INVALID"
    assert code_of(lambda: run(source("../org/name"), Recorder())).code == "HF_DATASET_INVALID"


@pytest.mark.parametrize(
    "name", ["json", "csv", "text", "parquet", "arrow", "imagefolder", "audiofolder", "webdataset", "sql", "pandas", "xml"]
)
def test_hf_rejects_builder_names(name: str) -> None:
    fake = Recorder()
    assert code_of(lambda: run(source(name), fake)).code == "HF_DATASET_INVALID"
    assert fake.calls == []


@pytest.mark.parametrize("bad", ["", "no-slash", "a/b/c", "org/", "/name", "org/na me", "-org/name", "org/name;rm"])
def test_dataset_id_regex_rejects_malformed_ids(bad: str) -> None:
    fake = Recorder()
    assert code_of(lambda: run(source(bad), fake)).code == "HF_DATASET_INVALID"
    assert fake.calls == []


def test_split_must_be_a_plain_name_not_slice_syntax() -> None:
    assert code_of(lambda: run(source(split="train[:5]"), Recorder())).code == "CONFIG_INVALID"


def test_hf_dataset_not_found() -> None:
    def missing(*a: Any, **k: Any) -> Any:
        raise DatasetNotFoundError("Dataset 'org/name' doesn't exist on the Hub")

    err = code_of(lambda: run(source(), missing))
    assert err.code == "HF_DATASET_NOT_FOUND"


def test_hf_auth_required() -> None:
    class GatedRepoError(Exception):
        pass

    class Unauthorized(Exception):
        status_code = 401

    for exc in (GatedRepoError("gated"), Unauthorized("401")):
        def boom(*a: Any, _exc: Exception = exc, **k: Any) -> Any:
            raise _exc

        assert code_of(lambda b=boom: run(source(), b)).code == "HF_AUTH_REQUIRED"  # type: ignore[misc]


def test_hf_network_error_is_typed_and_leaks_no_message() -> None:
    def down(*a: Any, **k: Any) -> Any:
        raise ConnectionError("Couldn't reach https://huggingface.co secret-token-123")

    err = code_of(lambda: run(source(), down))
    assert err.code == "HF_NETWORK_ERROR" and "secret-token-123" not in str(err.payload())


def test_unexpected_library_error_becomes_a_typed_error() -> None:
    def odd(*a: Any, **k: Any) -> Any:
        raise ValueError("Bad split")

    assert code_of(lambda: run(source(), odd)).code == "HF_DATASET_INVALID"


def test_hf_non_streaming_uses_select_and_cache() -> None:
    fake = Recorder()
    docs = run(source(streaming=False, skip_rows=2, max_rows=3), fake)
    (_, kwargs), = fake.calls
    assert kwargs["streaming"] is False  # a map-style Dataset: the library caches it on disk
    assert type(fake.dataset).__name__ == "Dataset"
    assert [d.parts[0].locator["row"] for d in docs] == [2, 3, 4]


def test_hf_revision_unpinned_warns() -> None:
    with structlog.testing.capture_logs() as logs:
        run(source(max_rows=1), Recorder())
        run(source(revision="abc", max_rows=1), Recorder())
    assert [e["event"] for e in logs].count("hf_revision_unpinned") == 1


def test_loader_defaults_come_from_config_and_options_override() -> None:
    from agentic_rag.config.schema import HuggingFaceLoaderConfig

    defaults = HuggingFaceLoaderConfig(text_fields=["title"], max_rows=2)
    loader = HuggingFaceDatasetLoader(defaults, load_dataset_fn=Recorder())
    docs = list(loader.load(source(), LIMITS))
    assert [d.parts[0].text for d in docs] == ["Title 0", "Title 1"]
    docs = list(loader.load(source(max_rows=1, text_fields=["text"]), LIMITS))
    assert len(docs) == 1 and docs[0].parts[0].text.startswith("row 0")
