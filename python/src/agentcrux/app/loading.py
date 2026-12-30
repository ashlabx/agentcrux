"""Loading what a config names: servers, and a program's own tools.py and workflow.py."""

import copy
import importlib
import inspect
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ..config import ToolsLayerConfig
from ..errors import ConfigError
from ..tools import ToolProvider, get_tool_provider
from ..tools.function_tool import FunctionTool
from .config import AgentConfig, ServerConfig


def connect(name: str, config: ServerConfig) -> ToolProvider:
    """The tools of a server. It isn't contacted before they are needed."""
    if config.provider not in ("a2a", "mcp"):
        raise ConfigError(f"tools.{name}.provider: {config.provider!r} is neither mcp nor a2a")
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


def find_function(where: str, name: str | None, tools: Mapping[str, Any]) -> Any:
    """A function in tools.py that a config names."""
    if name is not None and not inspect.isfunction(tools.get(name)):
        raise ConfigError(f"{where}: there is no function {name!r} in tools.py")
    return tools[name] if name else None


def find_model(where: str, name: str | None, tools: Mapping[str, Any]) -> Any:
    """A pydantic model in tools.py that a config names."""
    found = tools.get(name) if name else None
    if name and not (inspect.isclass(found) and issubclass(found, BaseModel)):
        raise ConfigError(f"{where}: there is no pydantic model {name!r} in tools.py")
    return found


def choose_tools(
    agent: str, config: AgentConfig, tools: Mapping[str, Any], servers: Mapping[str, ToolProvider]
) -> list[Any]:
    """The tools that an agent's config names."""
    if extra := set(config.approval) - set(config.tools):
        raise ConfigError(f"agents.{agent}.approval: not among its tools: {', '.join(extra)}")
    chosen: list[Any] = []
    for name in config.tools:
        if name in servers:
            if name in config.approval:
                raise ConfigError(
                    f"agents.{agent}.approval: {name!r} is a server. What it offers waits for a "
                    f"person already, except for what tools.{name}.trusted allows"
                )
            chosen.append(servers[name])
            continue
        found = tools.get(name)
        if isinstance(found, ToolProvider) and name not in config.approval:
            chosen.append(found)
            continue
        if not isinstance(found, FunctionTool) and not inspect.isfunction(found):
            raise ConfigError(
                f"agents.{agent}.tools: there is no function {name!r} in tools.py, and no "
                f"[tools.{name}] in the config"
            )
        one = copy.copy(found) if isinstance(found, FunctionTool) else FunctionTool(found)
        one.needs_approval = one.needs_approval or name in config.approval
        chosen.append(one)
    return chosen


def load_module(name: str, folder: Path) -> Any:
    """Import a file of the program's folder. It can import the others there."""
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    old = sys.modules.get(name)
    if old is not None and Path(getattr(old, "__file__", None) or ".").parent != folder:
        del sys.modules[name]  # another one that happens to have this name
    importlib.invalidate_caches()
    return importlib.import_module(name)
