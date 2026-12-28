"""The conversations interface: keep chats, so that they can be continued later."""

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime

from ..errors import ConversationConflictError
from ..llm import Message, ToolCall
from ..llm.base import Pause


@dataclass
class Conversation:
    """A chat, as it was when loaded or last saved."""

    id: str
    messages: list[Message] = field(default_factory=list)
    version: int = 0
    """How many times it has been saved."""

    @property
    def pending(self) -> list[ToolCall]:
        """The tool calls that are waiting for approval, if the chat is paused."""
        return list(pause.waiting) if (pause := self._pause) else []

    @property
    def claimed(self) -> bool:
        """Whether someone is already going on with the paused chat."""
        return bool(self._pause and self._pause.claimed)

    @property
    def _pause(self) -> Pause | None:
        return self.messages[-1].pause if self.messages else None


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

    def claim(self, conversation: Conversation, *, again: bool = False) -> None:
        """Call this before going on with a paused conversation, so that its tools
        can't run twice if two people approve them.

        Raises ConversationConflictError if someone else was first. If a program
        stopped after claiming it, the conversation stays claimed, as its tools may
        have run. Find out if they did, and then pass `again=True` to go on.
        """
        self.save(conversation, _claimed(conversation, again))

    async def aclaim(self, conversation: Conversation, *, again: bool = False) -> None:
        await self.asave(conversation, _claimed(conversation, again))

    async def aload(self, id: str) -> Conversation:
        return await asyncio.to_thread(self.load, id)

    async def asave(self, conversation: Conversation, messages: Sequence[Message]) -> None:
        await asyncio.to_thread(self.save, conversation, messages)

    async def arecent(self, limit: int = 50) -> list[ConversationInfo]:
        return await asyncio.to_thread(self.recent, limit)

    async def adelete(self, id: str) -> bool:
        return await asyncio.to_thread(self.delete, id)


def _claimed(conversation: Conversation, again: bool) -> list[Message]:
    """The messages, marked as claimed."""
    if not conversation.pending:
        raise ConversationConflictError(conversation.id, "isn't waiting for approval")
    if conversation.claimed and not again:
        raise ConversationConflictError(conversation.id, "was already claimed by someone else")
    pause = Pause(waiting=conversation.pending, claimed=True)
    *earlier, last = conversation.messages
    return [*earlier, last.model_copy(update={"pause": pause})]
