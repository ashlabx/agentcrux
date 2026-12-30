"""What [tools.NAME] in a config offers to agents."""

import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..code_execution import code_tools, get_code_execution_provider
from ..config import (
    CodeExecutionLayerConfig,
    KnowledgeLayerConfig,
    MemoryLayerConfig,
    ToolsLayerConfig,
)
from ..errors import ConfigError
from ..knowledge import KnowledgeProvider, get_knowledge_provider, knowledge_tools
from ..llm import LLMProvider
from ..memory import get_memory_provider, memory_tools
from ..tools import ToolProvider, get_tool_provider
from .config import CodeConfig, DocumentsConfig, MemoryConfig, ServerConfig


class Toolbox:
    """The tools of one [tools.NAME]."""

    def __init__(
        self,
        name: str,
        config: ServerConfig | DocumentsConfig | MemoryConfig | CodeConfig,
        folder: Path,
        get_llm: Callable[[str], LLMProvider],
        **telemetry: Any,
    ) -> None:
        self.name = name
        self.tools: list[Any]
        self._documents: tuple[KnowledgeProvider, Path] | None = None
        if isinstance(config, ServerConfig):
            self.tools = [_connect(name, config)]
        elif isinstance(config, DocumentsConfig):
            path = folder / (config.path or f"{name}.db")
            knowledge = get_knowledge_provider(
                KnowledgeLayerConfig(path=path, embedding=config.embedding),
                llm=get_llm(config.model) if config.model else None,
                **telemetry,
            )
            self._documents = knowledge, folder / config.folder
            self.tools = knowledge_tools(
                knowledge, limit=config.limit, name=f"search_{name}", about=config.about
            )
        elif isinstance(config, MemoryConfig):
            layer = MemoryLayerConfig(path=folder / config.path, embedding=config.embedding)
            self.tools = memory_tools(get_memory_provider(layer, **telemetry), save=config.save)
        else:
            own = {"provider", "files", "save_to", "needs_approval"}
            code = CodeExecutionLayerConfig(**config.model_dump(exclude=own))
            self.tools = code_tools(
                get_code_execution_provider(code, **telemetry),
                files=[folder / file for file in config.files],
                save_to=folder / config.save_to if config.save_to else None,
                needs_approval=config.needs_approval,
            )

    def update(self) -> None:
        """Read the documents that are new or have changed."""
        if self._documents is None:
            return
        knowledge, folder = self._documents
        if not folder.is_dir():
            raise ConfigError(f"tools.{self.name}.folder: there is no folder {folder}")
        result = knowledge.add_folder(folder)
        if result.added:
            print(f"{self.name}: read {len(result.added)} new or changed documents")
        for source, reason in result.skipped.items():
            print(f"{self.name}: skipped {source}: {reason}")

    def close(self) -> None:
        for tool in self.tools:
            if close := getattr(tool, "close", None):
                close()


def _connect(name: str, config: ServerConfig) -> ToolProvider:
    """The tools of a server. It isn't contacted before they are needed."""
    options = _fill_in(f"tools.{name}", config.options)
    try:
        return get_tool_provider(ToolsLayerConfig(provider=config.provider, extra=options))
    except ConfigError as exc:
        raise ConfigError(f"tools.{name}: {exc.__cause__ or exc}") from exc


def _fill_in(where: str, value: Any) -> Any:
    """Replace each ${NAME} by that environment variable, as keys don't belong in the file."""
    if isinstance(value, dict):
        return {key: _fill_in(f"{where}.{key}", one) for key, one in value.items()}
    if isinstance(value, list):
        return [_fill_in(where, one) for one in value]
    if not isinstance(value, str):
        return value

    def look_up(found: re.Match[str]) -> str:
        if found[1] not in os.environ:
            raise ConfigError(f"{where}: the environment variable {found[1]} is not set")
        return os.environ[found[1]]

    return re.sub(r"\$\{(\w+)\}", look_up, value)
