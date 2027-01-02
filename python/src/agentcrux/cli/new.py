"""agentcrux new"""

import argparse
import re
from importlib.resources import files
from pathlib import Path

from ..errors import ConfigError
from .run import has_terminal

MODELS = ("demo", "claude", "local")
_NEXT = """Made {name}/ with agentcrux.toml, tools.py and tests.toml. Now:

  cd {name}
  agentcrux run     talk to it, for example: Order 42 arrived broken. Please refund it.
  agentcrux test    check it, without refunding anything
"""
_HINTS = {
    "demo": "It only pretends to have a model, so it needs no key and costs nothing. For a real "
    "one, change `model` in agentcrux.toml.",
    "claude": 'It needs pip install "agentcrux[anthropic,dbos]", and ant auth login or '
    "ANTHROPIC_API_KEY.",
    "local": 'It needs pip install "agentcrux[openai,dbos]", and Ollama with: '
    "ollama pull qwen3:1.7b",
}


def new_app(options: argparse.Namespace) -> int:
    name = options.name
    if name is None:
        if not has_terminal():
            raise ConfigError("give it a name, such as: agentcrux new support")
        try:
            name = input("What should it be called? [support] ").strip() or "support"
        except (KeyboardInterrupt, EOFError):
            print()
            return 1
    if not re.fullmatch(r"[a-z0-9_-]{3,30}", name):
        raise ConfigError(f"the name {name!r} must have 3 to 30 characters, of a-z, 0-9, - and _")
    folder = Path(name)
    if folder.exists():
        raise ConfigError(f"{name} exists already, so nothing was changed")
    folder.mkdir()
    for file in ("agentcrux.toml", "tools.py", "tests.toml"):
        text = files(__package__).joinpath("template", f"{file}.txt").read_text(encoding="utf-8")
        text = text.replace("NAME", name).replace("MODEL", options.model)
        (folder / file).write_text(text, encoding="utf-8")
    print(_NEXT.format(name=name))
    print(_HINTS[options.model])
    return 0
