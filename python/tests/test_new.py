"""agentcrux new"""

import logging
import sys
import tomllib

import pytest
from dbos import DBOS

from agentcrux import ConfigError, CostLimitError, LLMLayerConfig, Message, get_llm_provider
from agentcrux.app.config import read_config
from agentcrux.cli import main, new
from agentcrux.cli.chat import _is_news


@pytest.fixture
def here(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENTCRUX_MODEL", raising=False)
    monkeypatch.setattr(sys, "path", [*sys.path])
    monkeypatch.chdir(tmp_path)
    yield tmp_path
    sys.modules.pop("tools", None)
    DBOS.destroy(destroy_registry=True, workflow_completion_timeout_sec=0)


def test_it_works_right_away(here, capsys):
    assert main(["new", "my-shop"]) == 0
    assert "cd my-shop" in capsys.readouterr().out
    assert main(["test", "my-shop"]) == 0
    assert "1 of 1 passed" in capsys.readouterr().out


@pytest.mark.parametrize("name", new.MODELS)
def test_each_model_is_in_the_config(here, capsys, name):
    assert main(["new", "shop", "--model", name]) == 0
    config = read_config(here / "shop" / "agentcrux.toml")
    assert (config.name, config.model) == ("shop", name) and config.models[name].pricing
    assert config.max_cost and config.max_cost_per_day


def test_it_never_writes_over_something(here, capsys):
    (here / "shop").mkdir()
    assert main(["new", "shop"]) == 2
    assert "exists already" in capsys.readouterr().err and not list((here / "shop").iterdir())
    for name in ("Shop", "a", "../shop", "my shop"):
        assert main(["new", name]) == 2
    assert [path.name for path in here.iterdir()] == ["shop"]


def test_it_asks_for_a_name(here, capsys, monkeypatch):
    monkeypatch.setattr(new, "has_terminal", lambda: False)
    assert main(["new"]) == 2
    assert "give it a name" in capsys.readouterr().err
    monkeypatch.setattr(new, "has_terminal", lambda: True)
    monkeypatch.setattr("builtins.input", lambda text: "")
    assert main(["new"]) == 0 and (here / "support" / "tools.py").is_file()

    def stop(text):
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", stop)
    assert main(["new"]) == 1


def test_a_script_in_a_config():
    script = tomllib.loads('replies = [{tool = "look", arguments = {x = 1}}, "done"]')
    llm = get_llm_provider(LLMLayerConfig(provider="mock", extra=script))
    first = llm.complete("Go")
    assert (first.tool_calls[0].name, first.tool_calls[0].arguments) == ("look", {"x": 1})
    talk = [Message.user("Go"), first.to_message(), Message.tool(first.tool_calls[0], "seen")]
    done = llm.complete(talk)
    assert done.text == "done"
    talk += [done.to_message(), Message.user("Again")]
    again = llm.complete(talk)
    assert again.tool_calls and again.tool_calls[0].id != first.tool_calls[0].id
    wrong = get_llm_provider(LLMLayerConfig(provider="mock", extra={"replies": [{"tol": "x"}]}))
    with pytest.raises(ConfigError, match="neither a text nor a tool"):
        wrong.complete("Go")


def test_the_chat_hides_only_errors_that_explain_themselves():
    for error, shown in ((CostLimitError("too much"), False), (KeyError("bug"), True)):
        info = (type(error), error, None)
        record = logging.LogRecord("dbos", logging.ERROR, "", 0, "failed", (), info)
        assert _is_news(record) is shown
    assert _is_news(logging.LogRecord("dbos", logging.ERROR, "", 0, "other", (), None))
