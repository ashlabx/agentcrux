"""Leaves out the oldest messages. Free, but the model forgets what they said."""

from collections.abc import Generator

from ..llm import LLMResponse, Message
from .base import ContextProvider


class DropContextProvider(ContextProvider):
    def summarize(
        self, summary: str, messages: list[Message]
    ) -> Generator[tuple[str, str], LLMResponse, str]:
        return summary  # from another provider, if there was one
        yield  # never reached, but makes this a generator
