"""docs/agent-config.md must list every setting, with its real default."""

import ast
import inspect
import re
import sys
import tomllib
from pathlib import Path

import pytest
from dbos import DBOS

from agentcrux.app import App
from agentcrux.app.config import (
    AgentConfig,
    AppConfig,
    CodeConfig,
    ContextConfig,
    DocumentsConfig,
    MemoryConfig,
)
from agentcrux.config import (
    EmbeddingLayerConfig,
    LLMLayerConfig,
    MetricsLayerConfig,
    ObservabilityLayerConfig,
)
from agentcrux.tools.a2a_provider import A2AToolProvider
from agentcrux.tools.mcp_provider import McpToolProvider

PAGE = Path(__file__).parent.parent.joinpath("docs/agent-config.md").read_text(encoding="utf-8")
REQUIRED = object()


def section(title):
    return re.split(r"^##+ ", PAGE.partition(f"# {title}\n")[2], maxsplit=1, flags=re.M)[0]


def blocks(text, language):
    return re.findall(rf"^```{language}\n(.*?)^```", text, re.M | re.S)


def settings(source):
    """The names and defaults that the code has."""
    if hasattr(source, "model_fields"):
        return {
            name: REQUIRED if field.is_required() else field.get_default(call_default_factory=True)
            for name, field in source.model_fields.items()
        }
    parameters = list(inspect.signature(source).parameters.values())
    return {p.name: REQUIRED if p.default is p.empty else p.default for p in parameters}


@pytest.mark.parametrize(
    ("title", "source"),
    [
        ("Agent settings", AgentConfig),
        ("App settings", AppConfig),
        ("Models", LLMLayerConfig),
        ("MCP servers", McpToolProvider),
        ("Agents on other computers", A2AToolProvider),
        ("Documents", DocumentsConfig),
        ("Memory", MemoryConfig),
        ("Search by meaning", EmbeddingLayerConfig),
        ("Code", CodeConfig),
        ("Context", ContextConfig),
        ("Telemetry", MetricsLayerConfig),
        ("Telemetry", ObservabilityLayerConfig),
    ],
)
def test_every_setting_is_listed(title, source):
    rows = re.findall(r"^\| `(\w+)` \|[^|]*\|([^|]*)\|", section(title), re.M)
    listed = dict(rows)
    assert len(rows) == len(listed)
    expected = settings(source)
    if source in (DocumentsConfig, MemoryConfig, CodeConfig):
        del expected["provider"]  # it is what chooses the section
    assert listed.keys() == expected.keys()
    for name, default in expected.items():
        shown = listed[name].strip(" `").replace("true", "True").replace("false", "False")
        if default is REQUIRED:
            assert shown == "required", name
        elif shown:
            value = list(default) if isinstance(default, tuple) else default
            assert ast.literal_eval(shown) == value, name
        else:
            assert default in (None, "", {}, []), name


def test_the_full_schema():
    (text,) = blocks(section("Full schema"), "toml")
    shown = tomllib.loads(text.replace("# instructions_file", "instructions_file"))["agents"][
        "NAME"
    ]
    expected = settings(AgentConfig)
    assert list(shown) == list(expected)
    for name in ("max_rounds", "timeout", "max_result_chars", "parallel", "record_content"):
        assert shown[name] == expected[name]


@pytest.mark.parametrize("text", blocks(PAGE, "toml"))
def test_the_samples_are_valid(text):
    found = tomllib.loads(text)
    found.setdefault("model", "mock")
    found.setdefault("agents", {"one": {"instructions": "Help."}})
    AppConfig(**found)


def test_the_complete_example(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("AGENTCRUX_MODEL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "none")
    monkeypatch.setattr(sys, "path", [*sys.path])
    monkeypatch.chdir(tmp_path)
    (config,) = blocks(section("Complete example"), "toml")
    (tools,) = blocks(section("Complete example"), "python")
    example = Path(__file__).parent.parent / "examples/support"
    assert config == (example / "agentcrux.toml").read_text(encoding="utf-8")
    assert tools == (example / "tools.py").read_text(encoding="utf-8")
    # Something may listen for traces on this computer.
    text = f'observability.provider = "noop"\n{config}'
    (tmp_path / "agentcrux.toml").write_text(text, encoding="utf-8")
    (tmp_path / "tools.py").write_text(tools, encoding="utf-8")
    (tmp_path / "handbook").mkdir()
    (tmp_path / "handbook/refunds.md").write_text("Refunds take five days.")
    try:
        with App.from_config() as app:
            assert list(app.agents) == ["researcher", "support"]
            assert "handbook: read 1 new" in capsys.readouterr().out
            waits = {tool.name: tool.needs_approval for tool in app.agents.support.tools}
            assert waits["refund"] and not waits["find_order"]
    finally:
        sys.modules.pop("tools", None)
        DBOS.destroy(destroy_registry=True, workflow_completion_timeout_sec=0)
