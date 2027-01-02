"""A fake model for tests, demos and offline work. No network, no API key.

By default it echoes the last user message, or fills in `output_schema` with
placeholder values. Pass `replies` to script it:

    MockLLMProvider(replies=[ToolCall(id="1", name="search", arguments={}), "Done."])

In a config, `extra.replies` is a list of texts and tool calls, such as
{tool = "search", arguments = {}}. It starts from the first after each message of
the user, and the last one is repeated.

Every request it receives is kept in `requests`.
"""

import json
from collections import deque
from collections.abc import Iterable, Iterator
from typing import Any

from pydantic import ValidationError

from ..config import LLMLayerConfig
from ..errors import ConfigError
from .backend import LLMBackend
from .base import LLMRequest, LLMResponse, Message, StreamEvent, ToolCall, Usage

Reply = str | dict[str, Any] | ToolCall | list[ToolCall] | LLMResponse | Exception


def _example(schema: dict[str, Any], root: dict[str, Any]) -> Any:
    """A small value that fits a JSON Schema."""
    if "$ref" in schema:
        target: Any = root
        for part in schema["$ref"].removeprefix("#/").split("/"):
            target = target[part]
        return _example(target, root)
    for key in ("default", "const"):
        if key in schema:
            return schema[key]
    if "enum" in schema:
        return schema["enum"][0]
    for key in ("anyOf", "oneOf", "allOf"):
        if key in schema:
            return _example(schema[key][0], root)
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = kind[0]
    if kind == "object":
        properties = schema.get("properties", {})
        return {name: _example(value, root) for name, value in properties.items()}
    if kind == "array":
        return [_example(schema.get("items", {}), root) for _ in range(schema.get("minItems", 0))]
    if kind in ("integer", "number"):
        return schema.get("minimum", 0)
    return {"string": "text", "boolean": False}.get(kind)


def _from_script(script: list[Any], messages: list[Message]) -> Reply:
    """The place in the script comes from the conversation, so it survives a restart."""
    place = 0
    for message in messages:
        place = 0 if message.role == "user" else place + (message.role == "assistant")
    reply = script[min(place, len(script) - 1)]
    if isinstance(reply, str):
        return reply
    try:
        return ToolCall(
            id=f"call_{len(messages)}", name=reply["tool"], arguments=reply.get("arguments", {})
        )
    except (AttributeError, KeyError, TypeError, ValidationError) as exc:
        raise ConfigError(
            f"`replies` of the mock model has neither a text nor a tool: {reply}"
        ) from exc


class MockLLMProvider(LLMBackend):
    name = "mock"

    def __init__(
        self,
        config: LLMLayerConfig | None = None,
        *,
        replies: Iterable[Reply] = (),
        **telemetry: Any,
    ) -> None:
        super().__init__(config or LLMLayerConfig(provider="mock"), **telemetry)
        self.requests: list[LLMRequest] = []
        self._replies = deque(replies)

    def _reply(self, request: LLMRequest) -> Reply:
        if self._replies:
            return self._replies.popleft()
        if script := self.config.extra.get("replies"):
            return _from_script(script, request.messages)
        if request.output_schema is not None:
            return _example(request.output_schema, request.output_schema)
        said = [m.content for m in request.messages if m.role != "assistant"]
        return f"You said: {said[-1] if said else ''}"

    def _complete(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        reply = self._reply(request)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, LLMResponse):
            return reply
        words = sum(len(m.content.split()) for m in request.messages)
        if isinstance(reply, ToolCall):
            reply = [reply]
        if isinstance(reply, list):
            usage = Usage(input_tokens=words, output_tokens=len(reply))
            return LLMResponse(text="", stop_reason="tool_use", tool_calls=reply, usage=usage)
        text = reply if isinstance(reply, str) else json.dumps(reply)
        usage = Usage(input_tokens=words, output_tokens=len(text.split()))
        return LLMResponse(text=text, stop_reason="stop", usage=usage)

    async def _acomplete(self, request: LLMRequest) -> LLMResponse:
        return self._complete(request)

    def _stream(self, request: LLMRequest) -> Iterator[StreamEvent]:
        response = self._complete(request)
        for word in response.text.splitlines(keepends=True):
            for i, piece in enumerate(word.split(" ")):
                yield StreamEvent(text=piece if i == 0 else f" {piece}")
        yield StreamEvent(response=response)
