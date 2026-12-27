"""The outcome of an evaluation."""

from collections.abc import Iterable, Mapping
from typing import Literal

from pydantic import BaseModel, Field

from ..errors import ConfigError

Status = Literal["passed", "failed", "error"]


class CheckResult(BaseModel):
    name: str
    status: Status
    """ "error" means that the check itself didn't work, so nothing was decided."""
    reason: str = ""


class CaseResult(BaseModel):
    """One answer to one case."""

    case: str
    """The name of the case."""
    attempt: int = 1
    question: str
    answer: str = ""
    checks: list[CheckResult] = Field(default_factory=list)
    error: str | None = None
    """Why the agent gave no answer."""
    cost: float | None = None
    judge_cost: float | None = None
    seconds: float = 0

    @property
    def status(self) -> Status:
        found = {check.status for check in self.checks}
        if "failed" in found:
            return "failed"
        return "error" if self.error is not None or "error" in found else "passed"


class Report(BaseModel):
    """All answers. Print it, or save it with model_dump_json().

    It holds the questions and answers, which may be private.
    """

    results: list[CaseResult]

    @property
    def ok(self) -> bool:
        """Whether every answer passed."""
        return all(result.status == "passed" for result in self.results)

    @property
    def pass_rate(self) -> float:
        """From 0 to 1. Errors count as not passed."""
        return _count(self.results) / len(self.results) if self.results else 0.0

    @property
    def cost(self) -> float | None:
        """What the agent's answers cost, without judging. None if that isn't known."""
        return _total(result.cost for result in self.results if result.error is None)

    @property
    def judge_cost(self) -> float | None:
        """What judging cost. None if there was none, or it isn't known."""
        costs = [result.judge_cost for result in self.results if result.judge_cost is not None]
        return sum(costs) if costs else None

    @property
    def seconds(self) -> float:
        """How long an answer took on average."""
        taken = [result.seconds for result in self.results if result.error is None]
        return sum(taken) / len(taken) if taken else 0.0

    def cases(self) -> dict[str, list[CaseResult]]:
        """The results of each case, by its name."""
        found: dict[str, list[CaseResult]] = {}
        for result in self.results:
            found.setdefault(result.case, []).append(result)
        return found

    def __str__(self) -> str:
        lines = []
        for name, results in self.cases().items():
            passed = _count(results)
            worst = {result.status for result in results}
            label = "FAIL" if "failed" in worst else "ERROR" if "error" in worst else "PASS"
            attempts = f"  ({passed} of {len(results)} passed)" if len(results) > 1 else ""
            lines.append(f"{label:<6}{name}{attempts}")
            for result in results:
                prefix = f"attempt {result.attempt}: " if len(results) > 1 else ""
                if result.error is not None:
                    lines.append(f"      {prefix}no answer: {_short(result.error)}")
                for check in result.checks:
                    if check.status != "passed":
                        what = "not met" if check.status == "failed" else "couldn't be checked"
                        reason = f" ({_short(check.reason)})" if check.reason else ""
                        lines.append(f"      {prefix}{what}: {check.name}{reason}")
                if result.status == "failed":
                    lines.append(f"      {prefix}answer: {_short(result.answer)}")
        total = f"{_count(self.results)} of {len(self.results)} passed ({self.pass_rate:.0%})"
        parts = [total, f"{self.seconds:.1f} s on average"]
        if self.cost is not None:
            parts.append(f"cost {self.cost:.4g}")
        if self.judge_cost is not None:
            parts.append(f"judging cost {self.judge_cost:.4g}")
        return "\n".join([*lines, "", ", ".join(parts)])


def compare(reports: Mapping[str, Report]) -> str:
    """A table of several reports side by side, by the names you give them.

    "2/3" means that two of three answers passed. Errors are also counted apart, as
    they may say more about the connection than about the agent.
    """
    if not reports:
        raise ConfigError("there are no reports to compare")
    grouped = [report.cases() for report in reports.values()]
    names = list(dict.fromkeys(name for cases in grouped for name in cases))
    rows = [["", *reports]]
    for name in names:
        results = [cases.get(name) for cases in grouped]
        rows.append([_short(name, 60), *(f"{_count(r)}/{len(r)}" if r else "-" for r in results)])
    every = list(reports.values())
    errors = [sum(result.status == "error" for result in r.results) for r in every]
    summary = len(rows)
    rows.append(["passed", *(f"{report.pass_rate:.0%}" for report in every)])
    if any(errors):
        rows.append(["errors", *map(str, errors)])
    rows.append(["cost", *("?" if r.cost is None else f"{r.cost:.4g}" for r in every)])
    rows.append(["average seconds", *(f"{report.seconds:.1f}" for report in every)])
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    lines = [
        "  ".join(
            cell.rjust(width) if index else cell.ljust(width)
            for index, (cell, width) in enumerate(zip(row, widths, strict=True))
        ).rstrip()
        for row in rows
    ]
    lines.insert(summary, "-" * sum(widths, 2 * len(reports)))
    return "\n".join(lines)


def _count(results: Iterable[CaseResult]) -> int:
    return sum(result.status == "passed" for result in results)


def _total(costs: Iterable[float | None]) -> float | None:
    found = list(costs)
    known = [cost for cost in found if cost is not None]
    return sum(known) if known and len(known) == len(found) else None


def _short(text: str, length: int = 200) -> str:
    text = " ".join(text.split())
    return text if len(text) <= length else f"{text[: length - 3]}..."
