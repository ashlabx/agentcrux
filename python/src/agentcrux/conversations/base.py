"""The conversations interface: keep chats, so that they can be continued later."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime

from ..llm import Message, ToolCall
from ..llm.base import is_unfinished


@dataclass
class Conversation:
    """A chat, as it was when loaded or last saved."""

    id: str
    messages: list[Message] = field(default_factory=list)
    version: int = 0
    """How many times it has been saved."""

    @property
    def unfinished(self) -> bool:
        """Whether the model still has to answer. If so, give `messages` to
        run_tools() as they are, to go on where it stopped."""
        return is_unfinished(self.messages)

    @property
    def pending(self) -> list[ToolCall]:
        """The tool calls that are waiting for approval."""
        last = self.messages[-1] if self.messages else None
        return list(last.round.waiting) if last and last.round else []


@dataclass(frozen=True)
class ConversationInfo:
    """A saved chat without its messages."""

    id: str
    message_count: int
    created_at: datetime
    updated_at: datetime


class ConversationProvider(ABC):
    """Stores conversations.

    chat = chats.load("trip")
    run = run_tools(llm, [*chat.messages, Message.user("And on Sunday?")], tools)
    chats.save(chat, run.messages)
    """

    @abstractmethod
    def load(self, id: str) -> Conversation:
        """Get a conversation. An unknown id gives a new, empty one, which
        isn't stored until it is saved."""

    @abstractmethod
    def save(self, conversation: Conversation, messages: Sequence[Message]) -> None:
        """Store `messages` as the whole conversation, and update `conversation` to match.

        Raises ConversationConflictError, and stores nothing, if someone else
        has saved or deleted it since it was loaded.
        """

    @abstractmethod
    def recent(self, limit: int = 50) -> list[ConversationInfo]:
        """The conversations saved last, newest first."""

    @abstractmethod
    def delete(self, id: str) -> bool:
        """Delete a conversation. False if there was none."""

    async def aload(self, id: str) -> Conversation:
        return await asyncio.to_thread(self.load, id)

    async def asave(self, conversation: Conversation, messages: Sequence[Message]) -> None:
        await asyncio.to_thread(self.save, conversation, messages)

    async def arecent(self, limit: int = 50) -> list[ConversationInfo]:
        return await asyncio.to_thread(self.recent, limit)

    async def adelete(self, id: str) -> bool:
        return await asyncio.to_thread(self.delete, id)
