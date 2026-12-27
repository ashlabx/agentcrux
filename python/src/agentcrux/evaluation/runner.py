"""Asks an agent questions and checks its answers."""

import asyncio
import inspect
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ..errors import ConfigError
from ..llm import LLMResponse
from ..metrics import MetricsProvider, NoopMetricsProvider
from ..observability import NoopObservabilityProvider, ObservabilityProvider
from ..tools import ToolRun
from ..tools._threads import in_thread
from .base import Verdict
from .checks import Answer, Check, CheckFunction, FunctionCheck
from .report import CaseResult, CheckResult, Report

Reply = str | ToolRun | LLMResponse
Agent = Callable[[str], Reply]
AsyncAgent = Callable[[str], Awaitable[Reply]]
OnResult = Callable[[CaseResult], None]


@dataclass(frozen=True)
class Case:
    """A question, and what a good answer to it needs."""

    question: str
    checks: Sequence[Check | CheckFunction]
    """All of them must pass."""
    name: str = ""
    """What reports call it. By default, the question."""


def evaluate(
    agent: Agent,
    cases: Sequence[Case],
    *,
    repeat: int = 1,
    parallel: int = 1,
    on_result: OnResult | None = None,
    observability: ObservabilityProvider | None = None,
    metrics: MetricsProvider | None = None,
) -> Report:
    """Ask an agent every question, and check its answers.

        report = evaluate(lambda question: run_tools(llm, question, tools), cases)

    The agent really runs, so its tools do what they always do.

    agent      a function that takes a question, and returns what run_tools() or
               llm.complete() does, or a string
    repeat     how often to ask each question, as answers differ from time to time
    parallel   how many questions to ask at the same time
    on_result  on_result(result) is called after each answer, e.g. to show progress

    If the agent fails, that is in the report and the others still run. Only a
    ConfigError ends the evaluation.
    """
    evaluation = _Evaluation(cases, repeat, parallel, on_result, observability, metrics)

    def work() -> None:
        while (job := evaluation.next()) is not None:
            evaluation.add(job, evaluation.run(agent, *job))

    if parallel == 1:
        work()
    else:
        running = [in_thread(work) for _ in range(min(parallel, len(evaluation.jobs)))]
        try:
            for worker in running:
                worker.result()
        finally:
            evaluation.stop()
    return evaluation.report()


async def aevaluate(
    agent: AsyncAgent,
    cases: Sequence[Case],
    *,
    repeat: int = 1,
    parallel: int = 1,
    on_result: OnResult | None = None,
    observability: ObservabilityProvider | None = None,
    metrics: MetricsProvider | None = None,
) -> Report:
    """Async version of evaluate(), for an async agent. Checks may be async too."""
    evaluation = _Evaluation(cases, repeat, parallel, on_result, observability, metrics)

    async def work() -> None:
        while (job := evaluation.next()) is not None:
            evaluation.add(job, await evaluation.arun(agent, *job))

    running = [asyncio.create_task(work()) for _ in range(min(parallel, len(evaluation.jobs)))]
    try:
        await asyncio.gather(*running)
    finally:
        for worker in running:
            worker.cancel()
        await asyncio.gather(*running, return_exceptions=True)
    return evaluation.report()


_Job = tuple[int, int]


class _Evaluation:
    def __init__(
        self,
        cases: Sequence[Case],
        repeat: int,
        parallel: int,
        on_result: OnResult | None,
        observability: ObservabilityProvider | None,
        metrics: MetricsProvider | None,
    ) -> None:
        if repeat < 1 or parallel < 1:
            raise ConfigError("`repeat` and `parallel` must be at least 1")
        if not cases:
            raise ConfigError("there are no cases")
        self._cases = [(case.name or case.question, case.question, _checks(case)) for case in cases]
        names = [name for name, _, _ in self._cases]
        for name in names:
            if names.count(name) > 1:
                raise ConfigError(f"two cases are called {name!r}; give them a `name`")
        self.jobs: list[_Job] = [
            (index, attempt) for attempt in range(1, repeat + 1) for index in range(len(cases))
        ]
        self._waiting = iter(self.jobs)
        self._results: dict[_Job, CaseResult] = {}
        self._on_result = on_result
        self._observability = observability or NoopObservabilityProvider()
        self._metrics = metrics or NoopMetricsProvider()
        self._lock = threading.Lock()

    def next(self) -> _Job | None:
        with self._lock:
            return next(self._waiting, None)

    def stop(self) -> None:
        with self._lock:
            self._waiting = iter(())

    def add(self, job: _Job, result: CaseResult) -> None:
        self._metrics.increment("evaluation.answers", status=result.status)
        self._metrics.observe("evaluation.duration_ms", round(result.seconds * 1000, 2))
        with self._lock:
            self._results[job] = result
            if self._on_result:
                self._on_result(result)

    def report(self) -> Report:
        return Report(results=[self._results[job] for job in sorted(self._results)])

    def run(self, agent: Agent, index: int, attempt: int) -> CaseResult:
        name, question, checks = self._cases[index]
        # Names and questions may be private, so telemetry has only the number.
        with self._observability.start_span("evaluation.case", case=index + 1) as span:
            start = time.perf_counter()
            try:
                reply = agent(question)
                answer = _answer(question, reply, time.perf_counter() - start)
            except ConfigError:
                raise
            except Exception as exc:
                result = _no_answer(name, question, attempt, exc, time.perf_counter() - start)
            else:
                outcomes = []
                for check in checks:
                    try:
                        outcomes.append(check.check(answer))
                    except ConfigError:
                        raise
                    except Exception as exc:
                        outcomes.append(exc)
                result = _result(name, attempt, answer, checks, outcomes)
            span.set(status=result.status)
            return result

    async def arun(self, agent: AsyncAgent, index: int, attempt: int) -> CaseResult:
        name, question, checks = self._cases[index]
        with self._observability.start_span("evaluation.case", case=index + 1) as span:
            start = time.perf_counter()
            try:
                reply = agent(question)
                if not inspect.isawaitable(reply):
                    raise ConfigError("aevaluate() needs an async agent; otherwise use evaluate()")
                answer = _answer(question, await reply, time.perf_counter() - start)
            except ConfigError:
                raise
            except Exception as exc:
                result = _no_answer(name, question, attempt, exc, time.perf_counter() - start)
            else:
                outcomes = []
                for check in checks:
                    try:
                        outcomes.append(await check.acheck(answer))
                    except ConfigError:
                        raise
                    except Exception as exc:
                        outcomes.append(exc)
                result = _result(name, attempt, answer, checks, outcomes)
            span.set(status=result.status)
            return result


def _checks(case: Case) -> list[Check]:
    if not isinstance(case.checks, Sequence) or not case.checks:
        raise ConfigError(f"the case {case.name or case.question!r} needs a list of checks")
    return [check if isinstance(check, Check) else FunctionCheck(check) for check in case.checks]


def _answer(question: str, reply: Any, seconds: float) -> Answer:
    if isinstance(reply, str):
        return Answer(question, reply, seconds=seconds)
    if isinstance(reply, LLMResponse):
        return Answer(question, reply.text, reply.output, reply.tool_calls, 1, reply.cost, seconds)
    if isinstance(reply, ToolRun):
        calls = []
        for message in reversed(reply.messages):
            if message.role == "user":
                break  # what came before is from earlier turns
            calls[:0] = message.tool_calls
        return Answer(question, reply.text, reply.output, calls, reply.rounds, reply.cost, seconds)
    if inspect.iscoroutine(reply):
        reply.close()
        raise ConfigError("an async agent needs aevaluate()")
    raise ConfigError(
        "the agent must return a string, or what run_tools() or llm.complete() returns, "
        f"not {type(reply).__name__}"
    )


def _no_answer(
    name: str, question: str, attempt: int, exc: Exception, seconds: float
) -> CaseResult:
    return CaseResult(
        case=name, attempt=attempt, question=question, error=_describe(exc), seconds=seconds
    )


def _result(
    name: str,
    attempt: int,
    answer: Answer,
    checks: Sequence[Check],
    outcomes: Sequence[Verdict | Exception],
) -> CaseResult:
    found, costs = [], []
    for check, outcome in zip(checks, outcomes, strict=True):
        if isinstance(outcome, Exception):
            found.append(CheckResult(name=check.name, status="error", reason=_describe(outcome)))
            continue
        status = "passed" if outcome.passed else "failed"
        found.append(CheckResult(name=check.name, status=status, reason=outcome.reason))
        if outcome.cost is not None:
            costs.append(outcome.cost)
    return CaseResult(
        case=name,
        attempt=attempt,
        question=answer.question,
        answer=answer.text,
        checks=found,
        cost=answer.cost,
        judge_cost=sum(costs) if costs else None,
        seconds=answer.seconds,
    )


def _describe(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"
