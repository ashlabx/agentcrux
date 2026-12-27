"""Helpers shared by the vendor providers."""

import json
import os
from collections.abc import Mapping
from typing import Any

from ..config import EmbeddingLayerConfig, LLMLayerConfig
from ..errors import (
    LLMError,
    LLMOutputError,
    LLMRequestError,
    LLMUnavailableError,
    MissingAPIKeyError,
)
from .base import Message


def api_key(config: LLMLayerConfig | EmbeddingLayerConfig) -> str | None:
    """The key named by the config, or None to let the vendor SDK find its own."""
    if config.api_key_env is None:
        return None
    key = os.environ.get(config.api_key_env)
    if not key:
        raise MissingAPIKeyError(f"environment variable {config.api_key_env!r} is not set")
    return key


def status_error(vendor: str, status: int | None, exc: Exception) -> LLMError:
    """Sort an HTTP failure into temporary or permanent."""
    temporary = status is not None and (status in (408, 409, 429) or status >= 500)
    kind = LLMUnavailableError if temporary else LLMRequestError
    return kind(f"{vendor}: {exc}")


def merge_options(request: dict[str, Any], options: Mapping[str, Any]) -> dict[str, Any]:
    """Add the user's request_options. Nested dicts are combined, not replaced."""
    merged = dict(request)
    for key, value in options.items():
        current = merged.get(key)
        both = isinstance(current, dict) and isinstance(value, dict)
        merged[key] = {**current, **value} if both else value
    return merged


def parse_arguments(name: str, arguments: str) -> dict[str, Any]:
    """Decode a tool call's JSON arguments."""
    try:
        parsed = json.loads(arguments or "{}")
    except ValueError as exc:
        raise LLMOutputError(f"invalid JSON in the arguments for tool {name!r}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LLMOutputError(f"the arguments for tool {name!r} are not a JSON object")
    return parsed


def native_content(message: Message, provider: str) -> Any:
    """The message's original content, if it came from this provider."""
    if message.native is not None and message.native.provider == provider:
        return message.native.content
    return None


def merge_turns(turns: list[dict[str, Any]], parts: str) -> list[dict[str, Any]]:
    """Join neighbouring turns with the same role. Vendors expect the results of
    parallel tool calls together, in a single turn."""
    merged: list[dict[str, Any]] = []
    for turn in turns:
        if merged and merged[-1]["role"] == turn["role"]:
            merged[-1][parts] = [*merged[-1][parts], *turn[parts]]
        else:
            merged.append(dict(turn))
    return merged


def close_objects(schema: Any) -> Any:
    """Forbid extra properties wherever a schema doesn't say, as vendors require."""
    if isinstance(schema, list):
        return [close_objects(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    closed = {key: close_objects(value) for key, value in schema.items()}
    if closed.get("type") == "object" and isinstance(closed.get("properties"), dict):
        closed.setdefault("additionalProperties", False)
    return closed
