"""A judge that follows a script. For tests."""

from collections.abc import Iterable

from .base import JudgeProvider, Verdict


class MockJudgeProvider(JudgeProvider):
    """Gives `verdicts` in turn, then passes everything. `seen` has what it was asked."""

    def __init__(self, verdicts: Iterable[Verdict | bool] = ()) -> None:
        self._verdicts = list(verdicts)
        self.seen: list[tuple[str, str, str]] = []

    def judge(self, question: str, answer: str, rule: str) -> Verdict:
        self.seen.append((question, answer, rule))
        verdict = self._verdicts.pop(0) if self._verdicts else True
        return Verdict(verdict) if isinstance(verdict, bool) else verdict
