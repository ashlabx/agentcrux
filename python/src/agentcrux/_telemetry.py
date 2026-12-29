"""Helpers shared by the observability and metrics layers."""

import json
import logging
import os
import re
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from contextvars import Context, ContextVar, copy_context
from datetime import UTC, datetime
from typing import Any

from .errors import ConfigError, UnsafeTelemetryKeyError

# Same values as stdlib logging.
LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}

# "token" is matched, but the plural is not: "input_tokens" is a count, not a secret.
_CREDENTIAL_KEY = re.compile(r"secret|password|api_?key|dsn|token(?!s(?:[^a-z]|$))")

_logger = logging.getLogger("agentcrux")

agent_name: ContextVar[str | None] = ContextVar("agent_name", default=None)
"""The agent_tool() that is running. One inside another is "outer/inner"."""


def agent_tag() -> dict[str, str]:
    """Says which agent did something. Empty outside an agent_tool()."""
    name = agent_name.get()
    return {"agent": name} if name else {}


workflow_step: ContextVar[tuple[str, str] | None] = ContextVar("workflow_step", default=None)
"""The id of the workflow that is running an agent, and the name of the step."""


def workflow_tag() -> dict[str, str]:
    """Says which workflow did something. Only for spans, as each id would be a new metric."""
    step = workflow_step.get()
    return {"workflow": step[0], "step": step[1]} if step else {}


def level_value(level: str) -> int:
    """The numeric value of a level name; unknown names count as INFO."""
    return LEVELS.get(level.upper(), LEVELS["INFO"])


def check_keys(keys: Mapping[str, Any]) -> None:
    """Raise UnsafeTelemetryKeyError if any key is named like a credential.

    Every provider calls this first, noop included, so a mistake shows up
    whichever provider is active. It catches accidents only: values are never
    inspected, so keeping secrets out of telemetry is still the caller's job.
    """
    for key in keys:
        match = _CREDENTIAL_KEY.search(key.lower())
        if match:
            raise UnsafeTelemetryKeyError(
                f"{key!r} looks like it names a credential (matched {match.group()!r}). "
                "Telemetry often leaves this machine: record an identifier instead."
            )


def prepare_logger() -> None:
    """Make the "agentcrux" logger print to stderr, unless the application has
    already configured logging, in which case its handlers are used."""
    # Thresholds are applied per provider. The logger is shared, so setting its
    # level from one provider's config would change every other provider's too.
    _logger.setLevel(logging.DEBUG)
    if not _logger.hasHandlers():
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        _logger.addHandler(handler)


def write_json_line(event: str, level: str, fields: Mapping[str, Any]) -> None:
    """Log one JSON object. The built-in keys win over fields of the same name."""
    record = {
        **fields,
        "timestamp": datetime.now(UTC).isoformat(),
        "level": level.upper(),
        "event": event,
    }
    _logger.log(level_value(level), json.dumps(record, default=str))


def otel_attributes(fields: Mapping[str, Any]) -> dict[str, Any]:
    """OpenTelemetry drops values that aren't simple types, so send those as text."""
    return {
        key: value if isinstance(value, (str, bool, int, float)) else json.dumps(value, default=str)
        for key, value in fields.items()
    }


def otlp_headers(extra: Mapping[str, Any]) -> dict[str, str] | None:
    """Merge `headers` with `headers_env` (header name -> environment variable)."""
    headers = dict(extra.get("headers") or {})
    for header, variable in (extra.get("headers_env") or {}).items():
        if variable not in os.environ:
            raise ConfigError(f"headers_env: environment variable {variable!r} is not set")
        headers[header] = os.environ[variable]
    return headers or None


@contextmanager
def in_own_context(manager: AbstractContextManager[Any]) -> Iterator[tuple[Context, Any]]:
    """Keep a context manager's context variables away from the caller.

    A generator shares its caller's context, so a span opened in one would
    otherwise become the parent of whatever the caller does between events.
    """
    context = copy_context()
    value = context.run(manager.__enter__)
    try:
        yield context, value
    except GeneratorExit:  # the caller stopped reading, which isn't an error
        context.run(manager.__exit__, None, None, None)
        raise
    except BaseException as exc:
        context.run(manager.__exit__, type(exc), exc, exc.__traceback__)
        raise
    context.run(manager.__exit__, None, None, None)
