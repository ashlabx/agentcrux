"""Conversations that last as long as the program. Useful in tests."""

import threading
from collections.abc import Sequence
from datetime import UTC, datetime

from ..errors import ConversationConflictError
from ..llm import Message
from .base import Conversation, ConversationInfo, ConversationProvider


class InMemoryConversationProvider(ConversationProvider):
    def __init__(self) -> None:
        self._saved: dict[str, tuple[Conversation, ConversationInfo]] = {}  # newest last
        self._lock = threading.Lock()

    def load(self, id: str) -> Conversation:
        with self._lock:
            if id not in self._saved:
                return Conversation(id)
            saved = self._saved[id][0]
            return Conversation(id, _copy(saved.messages), saved.version)

    def save(self, conversation: Conversation, messages: Sequence[Message]) -> None:
        id, version = conversation.id, conversation.version
        now = datetime.now(UTC)
        with self._lock:
            saved, info = self._saved.get(id, (Conversation(id), None))
            if saved.version != version:
                raise ConversationConflictError(id)
            created = info.created_at if info else now
            self._saved.pop(id, None)
            self._saved[id] = (
                Conversation(id, _copy(messages), version + 1),
                ConversationInfo(id, len(messages), created, now),
            )
        conversation.messages = _copy(messages)
        conversation.version = version + 1

    def recent(self, limit: int = 50) -> list[ConversationInfo]:
        with self._lock:
            newest_first = [info for _, info in reversed(self._saved.values())]
        return newest_first[: max(limit, 0)]

    def delete(self, id: str) -> bool:
        with self._lock:
            return self._saved.pop(id, None) is not None


def _copy(messages: Sequence[Message]) -> list[Message]:
    return [message.model_copy(deep=True) for message in messages]
