"""Builds the conversation provider named in the config."""

from ..config import ConversationsLayerConfig
from ..errors import UnknownProviderError
from .base import ConversationProvider
from .in_memory_provider import InMemoryConversationProvider
from .sqlite_provider import SqliteConversationProvider


def get_conversation_provider(
    config: ConversationsLayerConfig | None = None,
) -> ConversationProvider:
    """Build a conversation provider. With no config, a SQLite file named
    conversations.db in the current folder."""
    config = config or ConversationsLayerConfig()
    if config.provider == "sqlite":
        return SqliteConversationProvider(config.path)
    if config.provider == "in_memory":
        return InMemoryConversationProvider()
    raise UnknownProviderError(
        f"Unknown conversations.provider {config.provider!r}. Choose from: in_memory, sqlite"
    )
