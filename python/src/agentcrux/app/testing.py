"""Tests for the agents of a config, from a file next to it.

    [results]
    refund = "Refunded"

    [[tests]]
    agent = "support"
    message = "Order 42 arrived broken. Please refund the 19.90 dollars."
    calls.refund = {order = 42, amount = 19.9}

A test can't do harm by accident. Only tools that are safe to repeat really run, and those that
the file names in `real`. All others get their result from the file.
"""

import copy
import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..errors import AgentCruxError, ConfigError
from ..evaluation import (
    Answer,
    Case,
    CaseResult,
    Check,
    LLMJudgeProvider,
    Report,
    Verdict,
    contains,
    contains_number,
    evaluate,
    judged,
)
from ..evaluation.checks import FunctionCheck
from ..llm import Message, Tool, ToolCall
from ..tools import Respond, ToolProvider, ToolResult, ToolRun, run_tools
from ..workflows.record import done_by_agent, with_record
from ..workflows.steps import WorkflowTool
from .config import read_toml
from .program import App

TESTS = "tests.toml"


Calls = list[str] | dict[str, dict[str, Any]]


class AgentTest(BaseModel):
    """A message for an agent, and what a good answer needs. All of it must be met."""

    model_config = ConfigDict(extra="forbid")

    message: str | list[str] = Field(min_length=1)
    """Several are sent one after the other, as in a chat. The checks are for the last answer."""
    agent: str | None = None
    """Not needed if there is only one."""
    name: str = ""
    """What the report calls it. By default, the message."""
    calls: Calls = Field(default_factory=list)
    """Tools and agents that it must use, also with these arguments among others."""
    avoids: Calls = Field(default_factory=list)
    """Tools and agents that it must not use, or not with these arguments."""
    contains: list[str] = Field(default_factory=list)
    """Texts that the answer must have, in upper or lower case."""
    numbers: list[float] = Field(default_factory=list)
    """Numbers that the answer must have, also when written as 9,125.00."""
    rule: str | None = None
    """What a model checks, such as "Says no, and mentions the 30-day limit"."""
    results: dict[str, Any] = Field(default_factory=dict)
    """What tools and agents return in this test."""

    @model_validator(mode="after")
    def _checks_something(self) -> "AgentTest":
        if not (self.calls or self.avoids or self.contains or self.numbers or self.rule):
            raise ValueError("needs one of: calls, avoids, contains, numbers, rule")
        return self


class TestsConfig(BaseModel):
    """What tests.toml may contain."""

    __test__ = False  # for pytest
    model_config = ConfigDict(extra="forbid")

    tests: list[AgentTest] = Field(min_length=1)
    results: dict[str, Any] = Field(default_factory=dict)
    """What tools and agents return, in every test."""
    real: list[str] = Field(default_factory=list)
    """Tools that really run, although they aren't marked as safe to repeat."""
    judge: str | None = None
    """What checks the rules: provider:model, or a name from the app's `models`. By default,
    the app's model."""


class MissingResultError(AgentCruxError):
    """A test would have to run a tool that may do harm."""


class _Message(str):
    """What a test sends, with what is needed to run it."""

    agent: str
    parts: list[str]
    results: dict[str, Any]


def run_tests(
    app: App,
    file: Path | None = None,
    *,
    repeat: int = 1,
    parallel: int = 1,
    on_result: Callable[[CaseResult], None] | None = None,
) -> Report:
    """Send each message in tests.toml to its agent, and check the answers."""
    config = read_toml(file or app.folder / TESTS, TestsConfig)
    for toolbox in app.toolboxes.values():
        toolbox.update()
    judge = None
    if any(test.rule for test in config.tests):
        judge = LLMJudgeProvider(app.find_llm(config.judge or app.config.model))
    known = {name: _names(app, name) for name in app.agents}
    if unknown := {*config.results, *config.real} - set[str]().union(*known.values()):
        raise ConfigError(f"{TESTS}: no agent has these tools: {', '.join(sorted(unknown))}")
    cases = []
    for number, test in enumerate(config.tests, 1):
        where = f"{TESTS}: test {number}"
        agent = test.agent or next(iter(app.agents))
        if test.agent is None and len(app.agents) > 1:
            raise ConfigError(f"{where} needs an `agent`: {', '.join(app.agents)}")
        if agent not in app.agents:
            raise ConfigError(f"{where}: there is no agent {agent!r} in the config")
        own = {tool.name for tool in _tools(app, agent)}
        if unknown := {*test.calls, *test.avoids} - own:
            raise ConfigError(f"{where}: {agent!r} can't use {', '.join(sorted(unknown))}")
        if unknown := test.results.keys() - known[agent]:
            raise ConfigError(f"{where}: `results` has unknown tools: {', '.join(unknown)}")
        checks: list[Check] = [
            *(
                _called(name, arguments, wanted)
                for calls, wanted in ((test.calls, True), (test.avoids, False))
                for name, arguments in (
                    calls if isinstance(calls, dict) else dict.fromkeys(calls, {})
                ).items()
            ),
            *map(contains, test.contains),
            *map(contains_number, test.numbers),
        ]
        if test.rule and judge:
            checks.append(judged(test.rule, by=judge))
        parts = [test.message] if isinstance(test.message, str) else test.message
        message = _Message(" / ".join(parts))
        message.agent, message.parts = agent, parts
        message.results = {**config.results, **test.results}
        cases.append(Case(message, checks, test.name))

    def ask(message: Any) -> ToolRun:
        return _chat(app, message, set(config.real))

    return evaluate(
        ask,
        cases,
        repeat=repeat,
        parallel=parallel,
        on_result=on_result,
        observability=app.observability,
        metrics=app.metrics,
    )


def _chat(app: App, message: _Message, real: set[str]) -> ToolRun:
    """Send the parts one after the other. The agent knows about the earlier ones what it
    would in a real chat."""
    history: list[Message] = []
    costs = []
    for part in message.parts:
        done: list[dict[str, Any]] = []
        run = _ask(app, message.agent, part, message.results, real, done, history)
        costs.append(run.cost)
        history += with_record(part, done, run.text)
    return replace(run, cost=_sum(costs))


def _ask(
    app: App,
    name: str,
    message: str,
    results: dict[str, Any],
    real: set[str],
    done: list[dict[str, Any]],
    history: Sequence[Message] = (),
) -> ToolRun:
    """Like in a workflow, but without a person, and without harm. Adds what was done, also
    by the agents that it asked, to `done`."""
    agent = app.agents[name]
    helpers = {tool.name for tool in agent.tools if isinstance(tool, WorkflowTool)}
    helped: list[ToolRun] = []

    def decide(call: ToolCall) -> Respond:
        if call.name in results:
            result = results[call.name]
            return Respond(result if isinstance(result, str) else json.dumps(result, default=str))
        if call.name not in helpers:
            raise MissingResultError(
                f"{call.name} may do something, so it doesn't run in a test. Give it a result "
                f"under [results] in {TESTS}"
            )
        try:
            run = _ask(app, call.name, call.arguments["task"], results, real, done)
        except (ConfigError, MissingResultError):
            raise
        except AgentCruxError as exc:
            return Respond(f"It failed: {type(exc).__name__}: {exc}")
        helped.append(run)
        return Respond(run.text)

    run = run_tools(
        agent.llm,
        [*history, Message.user(message)],
        [_guarded(tool, results.keys(), real) for tool in agent.tools],
        approve=decide,
        output_schema=agent.output,
        **agent.options(),
    )
    own = [tool for tool in agent.tools if not isinstance(tool, WorkflowTool)]
    found = done_by_agent(run.messages[len(history) + 1 :], own)
    done += [one for one in found if one["tool"] not in helpers]
    return replace(run, cost=_sum([one.cost for one in (run, *helped)]))


def _sum(costs: Sequence[float | None]) -> float | None:
    known = [cost for cost in costs if cost is not None]
    return sum(known) if len(known) == len(costs) else None


def _guarded(tool: Any, given: Any, real: set[str]) -> Any:
    """The tool, asking for approval unless it may really run."""
    if isinstance(tool, ToolProvider):
        return _GuardedTools(tool, given, real)
    one = copy.copy(tool)
    harmless = one.repeatable and not one.needs_approval
    one.needs_approval = one.name in given or not (harmless or one.name in real)
    return one


class _GuardedTools(ToolProvider):
    def __init__(self, provider: ToolProvider, given: Any, real: set[str]) -> None:
        self._provider, self._given, self._real = provider, given, real

    def needs_approval(self, name: str) -> bool:
        harmless = self._provider.is_repeatable(name) and not self._provider.needs_approval(name)
        return name in self._given or not (harmless or name in self._real)

    def list_tools(self) -> list[Tool]:
        return self._provider.list_tools()

    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        return self._provider.call_tool(name, arguments)

    def check_arguments(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._provider.check_arguments(name, arguments)

    def is_repeatable(self, name: str) -> bool:
        return self._provider.is_repeatable(name)

    def has_time_limit(self, name: str) -> bool:
        return self._provider.has_time_limit(name)


def _tools(app: App, agent: str) -> list[Any]:
    found: list[Any] = []
    for tool in app.agents[agent].tools:
        found += tool.list_tools() if isinstance(tool, ToolProvider) else [tool]
    return found


def _names(app: App, agent: str) -> set[str]:
    """What this agent can use, and the agents that it can ask."""
    names = {tool.name for tool in _tools(app, agent)}
    return names.union(*(_names(app, other) for other in app.agents[agent].config.agents))


def _called(name: str, arguments: dict[str, Any], wanted: bool) -> Check:
    def check(answer: Answer) -> Verdict:
        fits = any(
            call.name == name
            and all(k in call.arguments and call.arguments[k] == v for k, v in arguments.items())
            for call in answer.tool_calls
        )
        return Verdict(
            fits == wanted, f"it used: {', '.join(map(_show, answer.tool_calls)) or 'no tools'}"
        )

    shown = ", ".join(f"{key}={value!r}" for key, value in arguments.items())
    what = f"{name}({shown})" if arguments else name
    return FunctionCheck(check, f"uses {what}" if wanted else f"doesn't use {what}")


def _show(call: ToolCall) -> str:
    return f"{call.name}({', '.join(f'{k}={v!r}' for k, v in call.arguments.items())})"
