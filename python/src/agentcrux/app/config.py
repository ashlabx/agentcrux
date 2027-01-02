"""What agentcrux.toml may contain."""

import tomllib
from pathlib import Path
from typing import Annotated, Any, Literal, Self, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ..config import (
    CodeExecutionLayerConfig,
    KnowledgeLayerConfig,
    LLMLayerConfig,
    MemoryLayerConfig,
    MetricsLayerConfig,
    ObservabilityLayerConfig,
)
from ..errors import ConfigError

FILE = "agentcrux.toml"

M = TypeVar("M", bound=BaseModel)


class AgentConfig(BaseModel):
    """One agent."""

    model_config = ConfigDict(extra="forbid")

    instructions: str = ""
    instructions_file: str | None = None
    """A text file with the instructions, instead of `instructions`."""
    about: str = ""
    """What to send it. This is shown before a chat."""
    model: str | None = None
    """By default, the model of the app."""
    tools: list[str] = Field(default_factory=list)
    """Names of functions in tools.py, and names from the config's `tools`."""
    agents: list[str] = Field(default_factory=list)
    """Other agents that it may give tasks to. They need an `about`."""
    approval: list[str] = Field(default_factory=list)
    """Which of the functions must wait for a person. Those that say so in the code always do."""
    output: str | None = None
    """A pydantic model in tools.py. The agent then answers with one, instead of with text."""
    before: str | None = None
    """A function in tools.py to run before each tool. It can change or block the call."""
    after: str | None = None
    """A function in tools.py to run after each tool. It can change the result."""
    max_rounds: int = Field(10, ge=1)
    """How often it may call its model for one task."""
    timeout: float = Field(60, gt=0)
    """Seconds that each tool may take."""
    max_result_chars: int = Field(50_000, ge=1)
    """Longer results of tools are shortened."""
    parallel: bool = True
    """Whether tools may run at the same time."""
    record_content: bool = False
    """Also record what goes into tools and comes out in telemetry. It may be private."""

    @model_validator(mode="after")
    def _has_instructions(self) -> Self:
        if bool(self.instructions) == bool(self.instructions_file):
            raise ValueError("set either `instructions` or `instructions_file`")
        return self


class ServerConfig(BaseModel):
    """Tools from a server. The other settings are the arguments of its provider's class."""

    model_config = ConfigDict(extra="allow")

    provider: Literal["mcp", "a2a"]

    @property
    def options(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


class DocumentsConfig(KnowledgeLayerConfig):
    """A tool to search the documents in a folder."""

    provider: Literal["documents"]
    folder: str
    """It is read when the program starts. After that, only what has changed is."""
    about: str = ""
    """What the documents are, so that the model knows when to search them."""
    limit: int = Field(6, ge=1)
    """How many passages a search returns."""
    model: str | None = None
    """What reads scans and pictures. By default, they are skipped."""
    path: str | Path = ""
    """By default, the name of the tool, and .db."""


class MemoryConfig(MemoryLayerConfig):
    """Tools to remember things across conversations."""

    provider: Literal["memory"]
    save: Literal["ask", "always", "never"] = "ask"
    """Whether the model may save something, and if a person must agree."""


class CodeConfig(CodeExecutionLayerConfig):
    """A tool to run Python in a Docker container."""

    provider: Literal["code"]
    files: list[str] = Field(default_factory=list)
    """Files that the code can read."""
    save_to: str | None = None
    """A folder for the files that the code makes. By default, they are thrown away."""
    needs_approval: bool | None = None
    """By default, only if the code can use the internet."""


ToolsConfig = Annotated[
    ServerConfig | DocumentsConfig | MemoryConfig | CodeConfig, Field(discriminator="provider")
]


class ContextConfig(BaseModel):
    """What to do when a conversation gets too long."""

    model_config = ConfigDict(extra="forbid")

    provider: str = "drop"
    """Either drop, which leaves out the oldest messages, or summarize."""
    max_tokens: int
    keep_tokens: int | None = None
    model: str | None = None
    """What writes the summaries. By default, the agent's own model."""


class AppConfig(BaseModel):
    """What agentcrux.toml may contain."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    """By default, the name of the folder."""
    model: str
    """Such as anthropic:claude-opus-5-6, or a name from `models`."""
    models: dict[str, LLMLayerConfig] = Field(default_factory=dict)
    """Models with settings, such as prices, by names of your own."""
    agents: dict[str, AgentConfig]
    max_cost: float | None = Field(None, gt=0)
    """Ask before a task goes on that has cost this much, with all agents that it asks."""
    max_cost_per_day: float | None = Field(None, gt=0)
    """Ask before anything goes on once the program has cost this much since midnight."""
    tools: dict[str, ToolsConfig] = Field(default_factory=dict)
    """Servers, documents, memories and code, by names of your own."""
    context: ContextConfig | None = None
    """By default, conversations are always sent whole."""
    metrics: MetricsLayerConfig | None = None
    observability: ObservabilityLayerConfig | None = None
    """By default, traces go to this computer's port 4318 while something listens there."""


def read_config(file: Path) -> AppConfig:
    return read_toml(file, AppConfig)


def read_toml(file: Path, model: type[M]) -> M:
    if not file.is_file():
        raise ConfigError(f"there is no {file.name} in {file.parent}")
    try:
        return model(**tomllib.loads(file.read_text(encoding="utf-8")))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{file.name}: {exc}") from exc
    except ValidationError as exc:
        problems = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
        raise ConfigError(f"{file.name}: {'; '.join(problems)}") from exc
