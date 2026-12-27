"""OpenAI models, and any server with an OpenAI-compatible API. Needs the
`openai` extra.

For a local model, set `base_url`, e.g. http://localhost:11434/v1 for Ollama.
No API key is needed then, unless the server asks for one.
"""

import base64
import json
import os
from collections.abc import AsyncIterator, Iterator
from typing import Any

import openai

from ..config import EmbeddingLayerConfig, LLMLayerConfig
from ..errors import LLMError, LLMUnavailableError, MissingAPIKeyError
from ._shared import api_key, close_objects, merge_options, parse_arguments, status_error
from .backend import LLMBackend
from .base import LLMRequest, LLMResponse, Message, StreamEvent, ToolCall, Usage

_STOP_REASONS = {
    "stop": "stop",
    "tool_calls": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


def connect(
    config: LLMLayerConfig | EmbeddingLayerConfig,
) -> tuple[openai.OpenAI, openai.AsyncOpenAI]:
    key = api_key(config)
    if key is None and config.base_url is not None:
        # The SDK insists on a key, but another server must not be sent OpenAI's.
        key = "not-needed"
    if key is None and not os.environ.get("OPENAI_API_KEY"):
        raise MissingAPIKeyError("environment variable 'OPENAI_API_KEY' is not set")
    options: dict[str, Any] = {"api_key": key, "max_retries": config.max_retries}
    if config.base_url is not None:
        options["base_url"] = config.base_url
    if config.timeout is not None:
        options["timeout"] = config.timeout
    return openai.OpenAI(**options), openai.AsyncOpenAI(**options)


def to_error(exc: openai.OpenAIError) -> LLMError:
    if isinstance(exc, openai.APIConnectionError) and not isinstance(exc, openai.APITimeoutError):
        url = exc.request.url  # only a part of it, as the rest could hold a password
        address = f"{url.scheme}://{url.host}{f':{url.port}' if url.port else ''}"
        hint = " Is the server running?" if url.host in ("localhost", "127.0.0.1", "::1") else ""
        return LLMUnavailableError(f"openai: couldn't connect to {address}.{hint}")
    # A plain APIError is a failure reported in the middle of a stream.
    if isinstance(exc, openai.APIConnectionError) or type(exc) is openai.APIError:
        return LLMUnavailableError(f"openai: {exc}")
    return status_error("openai", getattr(exc, "status_code", None), exc)


def _is_strict(schema: Any) -> bool:
    """Strict mode needs every property of every object to be required."""
    if isinstance(schema, list):
        return all(_is_strict(item) for item in schema)
    if not isinstance(schema, dict):
        return True
    if schema.get("type") == "object":
        properties = schema.get("properties")
        if not isinstance(properties, dict) or schema.get("additionalProperties") is not False:
            return False
        if set(properties) != set(schema.get("required", [])):
            return False
    return all(_is_strict(value) for value in schema.values())


def _turn(message: Message) -> dict[str, Any]:
    if message.role == "tool":
        return {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content}
    if message.images:
        parts: list[dict[str, Any]] = [{"type": "text", "text": message.content}]
        for image in message.images:
            data = base64.b64encode(image.data).decode()
            url = f"data:{image.media_type};base64,{data}"
            parts.append({"type": "image_url", "image_url": {"url": url}})
        return {"role": message.role, "content": parts}
    turn: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        turn["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
            }
            for call in message.tool_calls
        ]
    return turn


class _Reply:
    """Collects a reply, whole or in chunks."""

    def __init__(self) -> None:
        self.text = ""
        self.refusal = ""
        self.finish_reason: str | None = None
        self.model = ""
        self.usage: Any = None
        self.raw: Any = None
        self._calls: dict[int, dict[str, str]] = {}

    def add(self, part: Any, message: Any | None, finish_reason: str | None) -> str:
        """Take in a completion or chunk, and return its text."""
        self.raw = part
        self.model = part.model or self.model
        self.usage = getattr(part, "usage", None) or self.usage
        self.finish_reason = finish_reason or self.finish_reason
        if message is None:
            return ""
        for position, call in enumerate(message.tool_calls or []):
            index = getattr(call, "index", None)
            entry = self._calls.setdefault(
                position if index is None else index, {"id": "", "name": "", "arguments": ""}
            )
            entry["id"] = call.id or entry["id"]
            if call.function is not None:
                entry["name"] = call.function.name or entry["name"]
                entry["arguments"] += call.function.arguments or ""
        self.refusal += getattr(message, "refusal", None) or ""
        text = message.content or ""
        self.text += text
        return text

    def response(self) -> LLMResponse:
        stop_reason = _STOP_REASONS.get(self.finish_reason or "", "other")
        if self.refusal:
            stop_reason = "refusal"
        elif self._calls and stop_reason == "stop":  # some compatible servers do this
            stop_reason = "tool_use"
        calls = []
        if stop_reason == "tool_use":
            calls = [
                ToolCall(
                    id=entry["id"],
                    name=entry["name"],
                    arguments=parse_arguments(entry["name"], entry["arguments"]),
                )
                for _, entry in sorted(self._calls.items())
            ]
        usage = Usage()
        if self.usage is not None:
            details = self.usage.prompt_tokens_details
            usage = Usage(
                input_tokens=self.usage.prompt_tokens or 0,
                output_tokens=self.usage.completion_tokens or 0,
                cache_read_tokens=getattr(details, "cached_tokens", None) or 0,
                cache_write_tokens=getattr(details, "cache_write_tokens", None) or 0,
            )
        return LLMResponse(
            text=self.text or self.refusal,
            stop_reason=stop_reason,
            tool_calls=calls,
            usage=usage,
            model=self.model,
            raw=self.raw,
        )


def _whole(completion: Any) -> LLMResponse:
    reply = _Reply()
    choice = completion.choices[0]
    reply.add(completion, choice.message, choice.finish_reason)
    return reply.response()


def _add_chunk(reply: _Reply, chunk: Any) -> str:
    choice = chunk.choices[0] if chunk.choices else None  # the last chunk has only usage
    return reply.add(chunk, choice and choice.delta, choice and choice.finish_reason)


class OpenAILLMProvider(LLMBackend):
    name = "openai"

    def __init__(self, config: LLMLayerConfig, **telemetry: Any) -> None:
        super().__init__(config, **telemetry)
        self._client, self._async_client = connect(config)
        self._model = self.model

    def _request(self, request: LLMRequest) -> dict[str, Any]:
        messages = [_turn(m) for m in request.messages]
        if request.system:
            messages.insert(0, {"role": "system", "content": request.system})
        body: dict[str, Any] = {"model": self._model, "messages": messages}
        if limit := request.max_tokens or self.config.max_tokens:
            # OpenAI renamed this, but compatible servers often know only the old name.
            name = "max_tokens" if self.config.base_url else "max_completion_tokens"
            body[name] = limit
        if request.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
                for tool in request.tools
            ]
        if request.stop:
            body["stop"] = request.stop
        if request.output_schema is not None:
            schema = close_objects(request.output_schema)
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": schema, "strict": _is_strict(schema)},
            }
        return merge_options(body, self.config.request_options)

    def _stream_request(self, request: LLMRequest) -> dict[str, Any]:
        options = {"stream": True, "stream_options": {"include_usage": True}}
        return {**self._request(request), **options}

    def _complete(self, request: LLMRequest) -> LLMResponse:
        try:
            return _whole(self._client.chat.completions.create(**self._request(request)))
        except openai.OpenAIError as exc:
            raise to_error(exc) from exc

    async def _acomplete(self, request: LLMRequest) -> LLMResponse:
        try:
            create = self._async_client.chat.completions.create
            return _whole(await create(**self._request(request)))
        except openai.OpenAIError as exc:
            raise to_error(exc) from exc

    def _stream(self, request: LLMRequest) -> Iterator[StreamEvent]:
        reply = _Reply()
        try:
            with self._client.chat.completions.create(**self._stream_request(request)) as chunks:
                for chunk in chunks:
                    if text := _add_chunk(reply, chunk):
                        yield StreamEvent(text=text)
        except openai.OpenAIError as exc:
            raise to_error(exc) from exc
        yield StreamEvent(response=reply.response())

    async def _astream(self, request: LLMRequest) -> AsyncIterator[StreamEvent]:
        reply = _Reply()
        try:
            create = self._async_client.chat.completions.create
            async with await create(**self._stream_request(request)) as chunks:
                async for chunk in chunks:
                    if text := _add_chunk(reply, chunk):
                        yield StreamEvent(text=text)
        except openai.OpenAIError as exc:
            raise to_error(exc) from exc
        yield StreamEvent(response=reply.response())
