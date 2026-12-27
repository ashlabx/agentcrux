"""The judge interface: decide whether an answer follows a rule."""

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class Verdict:
    """What a judge or a check decided."""

    passed: bool
    reason: str = ""
    cost: float | None = None
    """What it cost to decide, if known."""


class JudgeProvider(ABC):
    """Judges answers that can be worded in many ways."""

    @abstractmethod
    def judge(self, question: str, answer: str, rule: str) -> Verdict:
        """Decide whether the answer to a question follows the rule."""

    async def ajudge(self, question: str, answer: str, rule: str) -> Verdict:
        return await asyncio.to_thread(self.judge, question, answer, rule)
