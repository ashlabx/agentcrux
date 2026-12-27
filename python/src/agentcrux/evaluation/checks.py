"""What can be checked about an answer."""

import asyncio
import inspect
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from ..errors import ConfigError
from ..llm import ToolCall
from .base import JudgeProvider, Verdict


@dataclass(frozen=True)
class Answer:
    """What an agent answered, and how it got there."""

    question: str
    text: str
    output: Any = None
    """The parsed reply, if the agent uses output_schema."""
    tool_calls: list[ToolCall] = field(default_factory=list)
    """The tools it asked for, in order. Those used by an agent_tool() aren't here."""
    rounds: int | None = None
    cost: float | None = None
    seconds: float = 0


class Check(ABC):
    """Decides whether an answer is good enough.

    A function that takes an Answer and returns True or False works too.
    """

    name: str

    @abstractmethod
    def check(self, answer: Answer) -> Verdict: ...

    async def acheck(self, answer: Answer) -> Verdict:
        return await asyncio.to_thread(self.check, answer)


CheckFunction = Callable[[Answer], bool | Verdict | Awaitable[bool | Verdict]]


class FunctionCheck(Check):
    def __init__(self, function: CheckFunction, name: str | None = None) -> None:
        if not callable(function):
            raise ConfigError(f"{function!r} isn't a check")
        self._function = function
        found = name or getattr(function, "__name__", type(function).__name__)
        self.name = "custom check" if found == "<lambda>" else found

    def check(self, answer: Answer) -> Verdict:
        return self._verdict(self._function(answer))

    async def acheck(self, answer: Answer) -> Verdict:
        result = await asyncio.to_thread(self._function, answer)
        return self._verdict(await result if inspect.isawaitable(result) else result)

    def _verdict(self, result: Any) -> Verdict:
        if inspect.iscoroutine(result):
            result.close()
            raise ConfigError(f"the check {self.name!r} is async, which needs aevaluate()")
        if isinstance(result, bool):
            return Verdict(result)
        if not isinstance(result, Verdict):
            raise ConfigError(f"the check {self.name!r} must return True, False or a Verdict")
        return result


class _Judged(Check):
    def __init__(self, rule: str, judge: JudgeProvider) -> None:
        self.name = f"judged: {rule}"
        self._rule = rule
        self._judge = judge

    def check(self, answer: Answer) -> Verdict:
        return self._judge.judge(answer.question, answer.text, self._rule)

    async def acheck(self, answer: Answer) -> Verdict:
        return await self._judge.ajudge(answer.question, answer.text, self._rule)


def judged(rule: str, *, by: JudgeProvider) -> Check:
    """The answer follows a rule, such as "Says no, and mentions the 30-day limit".

    The judge sees the question, the answer and the rule, but not what tools
    found. It doesn't know what is true, so put the facts in the rule.
    """
    return _Judged(rule, by)


def contains(text: str, *, ignore_case: bool = True) -> Check:
    """The answer has this text in it. For numbers, use contains_number()."""
    if not text:
        raise ConfigError("contains() needs some text")

    def check(answer: Answer) -> bool:
        if ignore_case:
            return text.casefold() in answer.text.casefold()
        return text in answer.text

    return FunctionCheck(check, f"contains {text!r}")


_NUMBER = re.compile(
    r"(?:(?<![\w.,)])[-\u2212])?"  # a minus sign, but not the dash in "10-20"
    r"(?:\d{1,3}(?:[,\u00a0\u202f]\d{3})+(?!\d)|\d+)(?:\.\d+)?"
)


def contains_number(number: float, *, within: float = 0) -> Check:
    """The answer has this number in it, or one at most `within` away.

    Finds 9125 in "9,125.00", but not in "19125". Commas are read as in English,
    not as in "9,5".
    """

    def check(answer: Answer) -> bool:
        for found in _NUMBER.findall(answer.text):
            value = float(re.sub(r"[,\u00a0\u202f]", "", found).replace("\u2212", "-"))
            if abs(value - number) <= within or math.isclose(value, number, rel_tol=1e-9):
                return True
        return False

    return FunctionCheck(check, f"contains the number {number}")


def matches(pattern: str) -> Check:
    """A regular expression is found somewhere in the answer."""
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        raise ConfigError(f"{pattern!r} isn't a regular expression: {exc}") from exc
    return FunctionCheck(
        lambda answer: compiled.search(answer.text) is not None, f"matches {pattern!r}"
    )


def used_tool(name: str) -> Check:
    """The agent asked for this tool at least once, whether or not it worked."""
    return FunctionCheck(lambda answer: _tools(answer, name, True), f"used {name}")


def avoided_tool(name: str) -> Check:
    """The agent never asked for this tool."""
    return FunctionCheck(lambda answer: _tools(answer, name, False), f"didn't use {name}")


def _tools(answer: Answer, name: str, wanted: bool) -> Verdict:
    used = [call.name for call in answer.tool_calls]
    return Verdict((name in used) == wanted, f"it used: {', '.join(used) or 'no tools'}")


def cost_under(limit: float) -> Check:
    """The answer cost less than this. Needs `pricing` in the LLM's config."""

    def check(answer: Answer) -> Verdict:
        if answer.cost is None:
            raise ConfigError("cost_under() needs `pricing` in the config of the agent's LLM")
        return Verdict(answer.cost < limit, f"it cost {answer.cost:.4g}")

    return FunctionCheck(check, f"cost under {limit}")


def faster_than(seconds: float) -> Check:
    """The answer took less time than this."""
    return FunctionCheck(
        lambda answer: Verdict(answer.seconds < seconds, f"it took {answer.seconds:.1f} s"),
        f"faster than {seconds} s",
    )
