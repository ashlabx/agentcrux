"""Run your own code before and after every call to a conversation provider."""

from collections.abc import Sequence

from .._hooks import Hooked
from ..llm import Message
from .base import Conversation, ConversationInfo, ConversationProvider


class HookedConversationProvider(Hooked, ConversationProvider):
    """Wraps any provider. See Hooked for what `before` and `after` may do.

    save() keeps the messages it is given. If `before` changes them, for instance
    to remove private data, the conversation continues with the changed ones.
    """

    def load(self, id: str) -> Conversation:
        return self._run("load", id=id)

    def save(self, conversation: Conversation, messages: Sequence[Message]) -> None:
        return self._run("save", conversation=conversation, messages=messages)

    def recent(self, limit: int = 50) -> list[ConversationInfo]:
        return self._run("recent", limit=limit)

    def delete(self, id: str) -> bool:
        return self._run("delete", id=id)

    # A claim changes what is stored, so hooks see it as the save() that it is.
    def claim(self, conversation: Conversation, *, again: bool = False) -> None:
        super().claim(conversation, again=again)

    async def aclaim(self, conversation: Conversation, *, again: bool = False) -> None:
        await super().aclaim(conversation, again=again)

    async def aload(self, id: str) -> Conversation:
        return await self._arun("load", id=id)

    async def asave(self, conversation: Conversation, messages: Sequence[Message]) -> None:
        return await self._arun("save", conversation=conversation, messages=messages)

    async def arecent(self, limit: int = 50) -> list[ConversationInfo]:
        return await self._arun("recent", limit=limit)

    async def adelete(self, id: str) -> bool:
        return await self._arun("delete", id=id)
