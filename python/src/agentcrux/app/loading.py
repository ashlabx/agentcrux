"""Loading a program's own code: tools.py and workflow.py."""

import copy
import importlib
import inspect
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..errors import ConfigError
from ..tools import ToolProvider
from ..tools.function_tool import FunctionTool
from .config import AgentConfig


def choose_tools(agent: str, config: AgentConfig, tools: Mapping[str, Any]) -> list[Any]:
    """The tools that an agent's config names."""
    if extra := set(config.approval) - set(config.tools):
        raise ConfigError(f"agents.{agent}.approval: not among its tools: {', '.join(extra)}")
    chosen = []
    for name in config.tools:
        found = tools.get(name)
        if isinstance(found, ToolProvider) and name not in config.approval:
            chosen.append(found)
            continue
        if not isinstance(found, FunctionTool) and not inspect.isfunction(found):
            raise ConfigError(f"agents.{agent}.tools: there is no function {name!r} in tools.py")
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
