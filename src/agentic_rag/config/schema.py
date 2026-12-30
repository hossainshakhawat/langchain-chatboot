"""Configuration schema (TECH_STACK: Example config). Keys tagged [M2*] are deliberately absent."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, ValidationError, ValidationInfo, field_validator

from agentic_rag.errors import RagError
from agentic_rag.types import Model, Scalar

Count = Annotated[int, Field(ge=1, le=16)]
COLLECTION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]$"

CHAT_PROVIDERS = ("ollama", "openai_compatible")
EMBEDDING_PROVIDERS = ("ollama", "openai_compatible", "huggingface_local")


def validation_error(exc: ValidationError, *, prefix: str = "") -> RagError:
    """Turn the first pydantic error into ``CONFIG_INVALID``; the offending value is never echoed."""
    first = exc.errors(include_input=False, include_url=False)[0]
    field = ".".join(str(p) for p in first["loc"])
    if prefix:
        field = f"{prefix}.{field}" if field else prefix
    return RagError("CONFIG_INVALID", f"Invalid configuration at {field}: {first['msg']}", {"field": field})


def _no_nul(path: Path) -> Path:
    """A NUL makes ``Path.resolve`` raise ValueError later (config/rules); reject it where the path is read."""
    if "\x00" in str(path):
        raise ValueError("a path must not contain a NUL byte")
    return path


class AppSection(Model):
    data_dir: Path = Path("./.rag_data")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "console"] = "json"
    log_document_text: bool = False

    @field_validator("data_dir")
    @classmethod
    def _data_dir_no_nul(cls, value: Path) -> Path:
        return _no_nul(value)


class PrivacyConfig(Model):
    allow_remote_providers: bool = False
    allowed_hosts: list[str] = Field(default_factory=list)
    offline: bool = False


def _reject_bool_and_float(value: object) -> object:
    """``Literal[0]`` accepts ``0.0`` and ``False`` in lax mode; only a real int (or the string an env override
    carries) may pass through to the literal check."""
    if isinstance(value, bool | float):
        raise ValueError("max_retries must be the integer 0")
    return value


ZeroRetries = Annotated[Literal[0], BeforeValidator(_reject_bool_and_float)]


class ModelSpec(Model):
    """One model endpoint. ``provider`` is a free string so the guard can reject unknown names."""

    provider: str
    model: str
    base_url: str | None = None
    api_key_env: str | None = None  # NAME of an env var; the key itself is never in config
    temperature: float = 0.0
    timeout_s: float = Field(default=120.0, gt=0)
    max_retries: ZeroRetries = 0  # retries belong to run_with_policy; the client builders hardcode 0
    max_tokens: int | None = Field(default=None, gt=0)


class EmbeddingSpec(ModelSpec):
    timeout_s: float = Field(default=30.0, gt=0)
    max_retries: ZeroRetries = 0  # retries belong to run_with_policy


class RoleOverride(Model):
    """Per-role overrides of any chat field, including provider and base_url (guarded the same)."""

    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float | None = None
    timeout_s: float = Field(default=120.0, gt=0)
    max_tokens: int | None = Field(default=None, gt=0)
    max_retries: ZeroRetries | None = None  # pinned like ModelSpec: retries are ours (run_with_policy)


def _dispatcher_role() -> RoleOverride:
    return RoleOverride(max_tokens=300, timeout_s=60)


def _synthesizer_role() -> RoleOverride:
    return RoleOverride(max_tokens=800, temperature=0.1, timeout_s=120)


class Roles(Model):
    dispatcher: RoleOverride = Field(default_factory=_dispatcher_role)
    synthesizer: RoleOverride = Field(default_factory=_synthesizer_role)


class Models(Model):
    chat: ModelSpec
    embeddings: EmbeddingSpec
    roles: Roles = Field(default_factory=Roles)


class DispatcherConfig(Model):
    strategy: Literal["llm", "passthrough"] = "llm"
    max_subquestions: Count = 4


class AgentsConfig(Model):
    max_concurrent_agents: Count = 4
    agent_timeout_s: float = Field(default=30.0, gt=0)
    agent_max_attempts: int = Field(default=2, ge=1, le=20)
    retry_initial_backoff_s: float = Field(default=0.5, ge=0)
    retry_max_backoff_s: float = Field(default=8.0, ge=0)
    retry_jitter: bool = True


class RetrievalConfig(Model):
    top_k: int = Field(default=5, ge=1, le=100)
    filter: dict[str, Scalar] = Field(default_factory=dict)
    filterable_keys: list[str] = Field(default_factory=lambda: ["source_kind", "loader", "doc_id"])
    max_context_chunks: int = Field(default=12, ge=1)
    max_context_tokens: int = Field(default=6000, ge=1)  # approximate, chars/4


class LoopConfig(Model):
    max_rewrite_rounds: Literal[0] = 0  # M1 accepts only 0


class SynthesizerConfig(Model):
    require_citations: bool = True
    on_insufficient: Literal["hedge", "abstain"] = "hedge"
    abstain_message: str = "I could not find enough information in the indexed documents to answer this."


class VectorStoreConfig(Model):
    provider: Literal["chroma"] = "chroma"
    collection: str = Field(default="default", pattern=COLLECTION_PATTERN)


class ChunkingConfig(Model):
    strategy: Literal["recursive"] = "recursive"
    chunk_size: int = Field(default=1000, ge=64, le=8000)
    chunk_overlap: int = Field(default=200, ge=0)
    separators: list[str] | None = None
    add_start_index: bool = True
    min_chunk_chars: int = Field(default=50, ge=0)

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_within_half(cls, value: int, info: ValidationInfo) -> int:
        size = info.data.get("chunk_size")
        if size is not None and value > size // 2:
            raise ValueError("chunk_overlap must be at most chunk_size // 2")
        return value


class TextLoaderConfig(Model):
    encodings: list[str] = Field(default_factory=lambda: ["utf-8-sig", "utf-16"])


class PdfLoaderConfig(Model):
    max_pages: int = Field(default=2000, ge=1)
    password_env: str | None = None  # NAME of an env var


class HuggingFaceLoaderConfig(Model):
    split: str = Field(default="train", pattern=r"^[A-Za-z0-9_]+$")
    config_name: str | None = None
    revision: str | None = None
    text_fields: list[str] = Field(default_factory=lambda: ["text"], min_length=1)
    id_field: str | None = None
    metadata_fields: list[str] = Field(default_factory=list)
    max_rows: int = Field(default=100000, ge=1)
    skip_rows: int = Field(default=0, ge=0)
    streaming: bool = True

    @field_validator("text_fields")
    @classmethod
    def _text_fields_not_blank(cls, value: list[str]) -> list[str]:
        if any(not name.strip() for name in value):  # detectable offline, so rejected before any --reset
            raise ValueError("text field names must not be empty or whitespace")
        return value


class LoadersConfig(Model):
    text: TextLoaderConfig = Field(default_factory=TextLoaderConfig)
    pdf: PdfLoaderConfig = Field(default_factory=PdfLoaderConfig)
    huggingface: HuggingFaceLoaderConfig = Field(default_factory=HuggingFaceLoaderConfig)


class IngestConfig(Model):
    allowed_roots: list[Path] = Field(default_factory=lambda: [Path("./data/inbox")])

    @field_validator("allowed_roots")
    @classmethod
    def _roots_no_nul(cls, value: list[Path]) -> list[Path]:
        return [_no_nul(p) for p in value]

    follow_symlinks: bool = False
    recursive: bool = True
    include_globs: list[str] = Field(default_factory=lambda: ["**/*"])
    exclude_globs: list[str] = Field(default_factory=lambda: ["**/.*", "**/~$*"])
    max_file_bytes: int = Field(default=52_428_800, ge=1)
    max_files_per_run: int = Field(default=5000, ge=1)
    max_total_bytes_per_run: int = Field(default=2_147_483_648, ge=1)
    max_text_chars_per_document: int = Field(default=5_000_000, ge=1)
    max_chunks_per_document: int = Field(default=10_000, ge=1)
    max_embedding_chars_per_run: int = Field(default=200_000_000, ge=1)
    continue_on_error: bool = True
    unknown_format_policy: Literal["fail"] = "fail"
    plugins: list[str] = Field(default_factory=list)
    loader_timeout_s: float = Field(default=120.0, gt=0)
    embed_batch_size: int = Field(default=32, ge=1)
    embed_concurrency: int = Field(default=1, ge=1)
    loaders: LoadersConfig = Field(default_factory=LoadersConfig)


class LimitsConfig(Model):
    max_question_chars: int = Field(default=2000, ge=1)
    request_timeout_s: float = Field(default=420.0, gt=0)  # HARD deadline
    soft_deadline_s: float = Field(default=240.0, gt=0)  # SOFT deadline
    extractive_fallback: bool = True
    extractive_max_chunks: int = Field(default=5, ge=1)
    max_tokens_per_request: int = Field(default=60000, ge=1)


class ApiConfig(Model):
    host: str = "127.0.0.1"
    port: int = Field(default=8080, ge=1, le=65535)
    token_env: str | None = None  # NAME of an env var holding one static bearer token
    max_concurrent_queries: Literal[1] = 1


ENV_NAME_PATTERN = r"^[A-Za-z_][A-Za-z0-9_]{0,127}$"


class LangfuseConfig(Model):
    """Optional Langfuse monitoring (TECH_STACK: AD6). Off by default; keys are env-var NAMES, never values."""

    enabled: bool = False
    host: str | None = None  # a loopback (or exact allowed private) URL; the privacy guard checks it
    public_key_env: str = Field(default="LANGFUSE_PUBLIC_KEY", pattern=ENV_NAME_PATTERN)
    secret_key_env: str = Field(default="LANGFUSE_SECRET_KEY", pattern=ENV_NAME_PATTERN)
    sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)  # per trace, decided at the trace root
    # True also sends questions, prompts, answers and document text; loopback host ONLY (also with the remote hatch)
    capture_content: bool = False
    max_content_chars: int = Field(default=2000, ge=1, le=20000)  # per captured field
    queue_size: int = Field(default=1000, ge=10, le=2048)  # spans admitted but not yet exported; more are dropped
    export_timeout_s: float = Field(default=3.0, gt=0, le=30)  # per export request
    flush_timeout_s: float = Field(default=2.0, gt=0, le=30)  # bound on the flush at shutdown


class ObservabilityConfig(Model):
    langfuse: LangfuseConfig = Field(default_factory=LangfuseConfig)


class AppConfig(Model):
    version: Literal[1] = 1
    app: AppSection = Field(default_factory=AppSection)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    models: Models
    dispatcher: DispatcherConfig = Field(default_factory=DispatcherConfig)
    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    loop: LoopConfig = Field(default_factory=LoopConfig)
    synthesizer: SynthesizerConfig = Field(default_factory=SynthesizerConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    # Cross-field rules live in config/rules.py because they must name the offending field.
