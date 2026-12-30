"""What agentcrux.toml may contain."""

import tomllib
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ..config import LLMLayerConfig, MetricsLayerConfig, ObservabilityLayerConfig
from ..errors import ConfigError

FILE = "agentcrux.toml"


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
    """Names of functions in tools.py, and of servers from `tools`."""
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
    """Tools from somewhere else. The other settings are the arguments of its provider's class."""

    model_config = ConfigDict(extra="allow")

    provider: str
    """Either mcp or a2a."""

    @property
    def options(self) -> dict[str, Any]:
        return dict(self.model_extra or {})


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
    tools: dict[str, ServerConfig] = Field(default_factory=dict)
    """Servers with tools, by names of your own."""
    context: ContextConfig | None = None
    """By default, conversations are always sent whole."""
    metrics: MetricsLayerConfig | None = None
    observability: ObservabilityLayerConfig | None = None
    """By default, traces go to this computer's port 4318 while something listens there."""


def read_config(file: Path) -> AppConfig:
    if not file.is_file():
        raise ConfigError(f"there is no {file.name} in {file.parent}")
    try:
        return AppConfig(**tomllib.loads(file.read_text(encoding="utf-8")))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{file.name}: {exc}") from exc
    except ValidationError as exc:
        problems = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
        raise ConfigError(f"{file.name}: {'; '.join(problems)}") from exc
