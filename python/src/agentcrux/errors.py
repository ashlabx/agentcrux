"""Error types shared by every layer."""


class AgentCruxError(Exception):
    """Base class for every agentcrux error."""


class ConfigError(AgentCruxError):
    """The configuration is missing or malformed."""


class UnknownProviderError(AgentCruxError):
    """The configuration names a provider that its layer doesn't have."""


class MissingDependencyError(AgentCruxError):
    """A provider's optional dependency isn't installed."""


class UnsafeTelemetryKeyError(AgentCruxError):
    """A log field, span attribute or metric tag is named like a credential
    (e.g. "api_key"). Only names are checked, never values."""


class MissingAPIKeyError(AgentCruxError):
    """No API key was found for a provider that needs one."""


class LLMError(AgentCruxError):
    """Base class for failed calls to a model, for text or for embeddings.
    `__cause__` is the vendor's own error."""


class LLMUnavailableError(LLMError):
    """A temporary failure: a timeout, connection error, rate limit or server
    error that outlasted the retries. The same call may work later or elsewhere."""


class LLMRequestError(LLMError):
    """The provider rejected the call, e.g. a bad API key, unknown model or
    invalid argument. Repeating it won't help."""


class LLMOutputError(LLMError):
    """The model replied, but the reply doesn't fit what was asked."""

    cost: float | None = None
    """What the reply cost, if that is known."""


class CostLimitError(AgentCruxError):
    """A spending limit was reached, so the model wasn't called."""

    per: str | None = None
    """What the limit is for, "task" or "day", if a person can be asked whether to go on."""
    spent: float = 0
    limit: float = 0


class DocumentError(AgentCruxError):
    """A document can't be read."""


class SandboxError(AgentCruxError):
    """Code couldn't be run at all, e.g. because Docker isn't running."""


class ToolBlocked(AgentCruxError):
    """Raise this in a `before` hook to stop a tool call. The model sees the reason."""


class LockedToolError(AgentCruxError):
    """A locked tool failed, or tried something that it isn't allowed to do."""


class ToolConnectionError(AgentCruxError):
    """An MCP server or a remote agent couldn't be reached, or the connection was lost."""


class ToolRoundLimitError(AgentCruxError):
    """The model still wanted tools when `max_rounds` was reached. The tools it
    last asked for were not run. `messages` holds the conversation up to then."""

    def __init__(self, max_rounds: int, messages: list) -> None:
        super().__init__(f"the model was still asking for tools after {max_rounds} rounds")
        self.max_rounds = max_rounds
        self.messages = messages

    def __reduce__(self) -> tuple:  # so that it can be pickled
        return type(self), (self.max_rounds, self.messages)


class ConversationConflictError(AgentCruxError):
    """A conversation was changed by someone else since it was loaded. Load it
    again, and repeat what you were doing."""

    def __init__(self, id: str) -> None:
        super().__init__(f"conversation {id!r} has changed since it was loaded")
        self.id = id

    def __reduce__(self) -> tuple:  # so that it can be pickled
        return type(self), (self.id,)
