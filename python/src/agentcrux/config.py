"""Configuration for each layer: which provider to use, and its settings."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ._telemetry import LEVELS


class _TelemetryLayerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = "noop"
    level: str = "INFO"
    extra: dict[str, Any] = Field(default_factory=dict)
    """Provider-specific settings; see each provider's docstring."""

    @field_validator("level")
    @classmethod
    def _known_level(cls, value: str) -> str:
        value = value.upper()
        if value not in LEVELS:
            raise ValueError(f"unknown level {value!r}; choose from: {', '.join(LEVELS)}")
        return value


class ObservabilityLayerConfig(_TelemetryLayerConfig):
    """Settings for logs and spans."""


class MetricsLayerConfig(_TelemetryLayerConfig):
    """Settings for counters, gauges and distributions."""


class Pricing(BaseModel):
    """Prices per million tokens, in any currency. Cached tokens cost the same
    as other input unless priced separately."""

    model_config = ConfigDict(extra="forbid")

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None


class LLMLayerConfig(BaseModel):
    """Settings for one LLM provider."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str | None = None
    api_key_env: str | None = None
    """Environment variable holding the API key. By default, the vendor's usual one."""
    base_url: str | None = None
    max_tokens: int | None = None
    max_retries: int = 2
    timeout: float | None = None
    """Seconds to wait for the vendor. By default, the vendor SDK decides."""
    pricing: Pricing | None = None
    """Set this to get a cost on every response."""
    record_content: bool = False
    """Also record prompts and replies in telemetry. They may hold private data."""
    request_options: dict[str, Any] = Field(default_factory=dict)
    """Extra arguments for the vendor's API, e.g. {"temperature": 0.2} if the model allows it."""
    extra: dict[str, Any] = Field(default_factory=dict)
    """Provider-specific settings; see each provider's docstring."""
    providers: list["LLMLayerConfig"] = Field(default_factory=list)
    """For provider="fallback": the providers to try, in order."""


class EmbeddingLayerConfig(BaseModel):
    """Settings for one embedding model."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str | None = None
    dimensions: int | None = None
    """How many numbers each vector has, for models that let you choose."""
    query_prefix: str = ""
    """Put before every search query. Many local models need this, and say so
    in their documentation, e.g. "search_query: " for nomic-embed-text."""
    text_prefix: str = ""
    """Put before every text that isn't a search query."""
    api_key_env: str | None = None
    """Environment variable holding the API key. By default, the vendor's usual one."""
    base_url: str | None = None
    max_retries: int = 2
    timeout: float | None = None
    """Seconds to wait for the vendor. By default, the vendor SDK decides."""
    price: float | None = None
    """Price per million tokens. Set this to get a cost on every result."""
    request_options: dict[str, Any] = Field(default_factory=dict)
    """Extra arguments for the vendor's API."""
    extra: dict[str, Any] = Field(default_factory=dict)
    """Provider-specific settings; see each provider's docstring."""


class ToolsLayerConfig(BaseModel):
    """Settings for a tool provider."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "local"
    extra: dict[str, Any] = Field(default_factory=dict)
    """The provider's own arguments; see its class."""


class ContextLayerConfig(BaseModel):
    """Settings for keeping long conversations within a size."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "drop"
    max_tokens: int
    """Trim when a request is larger than this. It is estimated, so stay well
    below the model's own limit."""
    keep_tokens: int | None = None
    """How large a request may be after a trim. By default, half of max_tokens."""
    llm: LLMLayerConfig | None = None
    """For provider="summarize": the model that writes the summaries, if it
    shouldn't be the one having the conversation."""


class ConversationsLayerConfig(BaseModel):
    """Settings for storing conversations."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "sqlite"
    path: str | Path = "conversations.db"
    """For provider="sqlite": the file, which is created if need be."""


class JudgeLayerConfig(BaseModel):
    """Settings for judging answers in an evaluation."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "llm"
    llm: LLMLayerConfig | None = None
    """For provider="llm": the model that judges."""


class KnowledgeLayerConfig(BaseModel):
    """Settings for searching documents."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "sqlite"
    path: str | Path = "knowledge.db"
    """For provider="sqlite": the file, which is created if need be."""
    embedding: EmbeddingLayerConfig | None = None
    """Set this to search by meaning. By default, search is by word."""


class CodeExecutionLayerConfig(BaseModel):
    """Settings for running code that a model wrote."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "docker"
    image: str = Field("python:3.14-slim", pattern=r"^[a-zA-Z0-9]")
    """The Docker image. It needs Python, and can add packages such as pandas."""
    network: bool = False
    """Whether the code can use the internet, and with it your local network."""
    timeout: float = Field(30, gt=0)
    """Seconds a run may take, without the time to start the container."""
    memory_mb: int = Field(512, ge=32)
    """Memory for a run, including the files it writes."""
    disk_mb: int = Field(256, ge=1)
    """How much of that memory files may take up."""
    cpus: float = Field(1, gt=0)
    max_output_bytes: int = Field(40_000, ge=100)
    """Of a longer output, only the start and the end are kept."""


class MemoryLayerConfig(BaseModel):
    """Settings for storing memories."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "sqlite"
    path: str | Path = "memories.db"
    """For provider="sqlite": the file, which is created if need be."""
    embedding: EmbeddingLayerConfig | None = None
    """Set this to search by meaning. By default, search is by word."""
