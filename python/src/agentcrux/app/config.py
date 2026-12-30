"""What agentcrux.toml may contain."""

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..config import LLMLayerConfig, ObservabilityLayerConfig
from ..errors import ConfigError

FILE = "agentcrux.toml"


class AgentConfig(BaseModel):
    """One agent."""

    model_config = ConfigDict(extra="forbid")

    instructions: str
    about: str = ""
    """What to send it. This is shown before a chat."""
    model: str | None = None
    """By default, the model of the app."""
    tools: list[str] = Field(default_factory=list)
    """Names of functions in tools.py."""
    approval: list[str] = Field(default_factory=list)
    """Which of the tools must wait for a person. Tools that say so in the code always do."""
    max_rounds: int = 10
    """How often it may call its model for one task."""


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
