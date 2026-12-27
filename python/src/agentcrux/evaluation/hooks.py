"""Run your own code before and after every call to a judge."""

from .._hooks import Hooked
from .base import JudgeProvider, Verdict


class HookedJudgeProvider(Hooked, JudgeProvider):
    """Wraps any judge. See Hooked for what `before` and `after` may do."""

    def judge(self, question: str, answer: str, rule: str) -> Verdict:
        return self._run("judge", question=question, answer=answer, rule=rule)

    async def ajudge(self, question: str, answer: str, rule: str) -> Verdict:
        return await self._arun("judge", question=question, answer=answer, rule=rule)
