"""Loading a program's own code: tools.py and workflow.py."""

import copy
import importlib
import inspect
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ..errors import ConfigError
from ..tools import ToolProvider
from ..tools.function_tool import FunctionTool
from .config import AgentConfig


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
    agent: str, config: AgentConfig, tools: Mapping[str, Any], toolboxes: Mapping[str, list[Any]]
) -> list[Any]:
    """The tools that an agent's config names."""
    if extra := set(config.approval) - set(config.tools):
        raise ConfigError(f"agents.{agent}.approval: not among its tools: {', '.join(extra)}")
    chosen: list[Any] = []
    for name in config.tools:
        if name in toolboxes:
            if name in config.approval:
                raise ConfigError(
                    f"agents.{agent}.approval: {name!r} isn't a function. [tools.{name}] says "
                    "what needs approval there"
                )
            chosen += toolboxes[name]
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
