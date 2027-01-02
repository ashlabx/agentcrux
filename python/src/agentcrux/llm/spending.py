"""Stops calls to models once they have cost too much."""

import threading

from ..errors import ConfigError, CostLimitError, LLMOutputError
from .base import LLMProvider, LLMRequest, LLMResponse
from .hooks import HookedLLMProvider


class SpendingLimit:
    """Limits what several models may cost together.

        limit = SpendingLimit(1.00)
        llm = limit.watch(get_llm_provider(config))
        run_tools(llm, "Write a report on Oslo", [search_web])
        print(limit.spent)

    Once that much is spent, the next call raises CostLimitError. What a reply costs is known
    only afterwards, so the last one can go over the limit, and so can calls that run at the
    same time. Each model needs `pricing` in its config.
    """

    def __init__(self, max_cost: float) -> None:
        if not max_cost > 0:
            raise ConfigError("the spending limit must be more than 0")
        self.max_cost = max_cost
        self._spent = 0.0
        self._lock = threading.Lock()

    @property
    def spent(self) -> float:
        return self._spent

    def watch(self, llm: LLMProvider) -> LLMProvider:
        """The same model, but it stops at this limit."""
        if names := llm.unpriced():
            raise ConfigError(
                f"a spending limit needs `pricing` for {', '.join(names)}. For a model on your "
                "own computer, it can be 0"
            )
        return HookedLLMProvider(llm, before=self._before, after=self._after)

    def check(self) -> None:
        """Raise CostLimitError if the limit is reached."""
        if self.spent >= self.max_cost:
            raise CostLimitError(
                f"stopped, as it has cost {self.spent:.4g}, and the limit is {self.max_cost:g}"
            )

    def add(self, cost: float) -> None:
        """Count something that was paid for."""
        with self._lock:
            self._spent += cost

    def _before(self, request: LLMRequest) -> None:
        self.check()

    def _after(
        self, request: LLMRequest, response: LLMResponse | None, error: Exception | None
    ) -> None:
        if response is not None:
            if response.cost is None:
                raise ConfigError("a spending limit needs to know what each reply costs")
            self.add(response.cost)
        elif isinstance(error, LLMOutputError) and error.cost:
            self.add(error.cost)
