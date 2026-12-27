"""Claude models, through the Anthropic API. Needs the `anthropic` extra.

Without `api_key_env`, the SDK finds credentials itself: ANTHROPIC_API_KEY, or
a sign-in made with `ant auth login`.

Useful `request_options`:
    {"output_config": {"effort": "high"}}         how hard the model thinks
    {"cache_control": {"type": "ephemeral"}}      prompt caching
"""

import base64
from collections.abc import AsyncIterator, Iterator
from typing import Any

import anthropic

from ..config import LLMLayerConfig
from ..errors import LLMError, LLMUnavailableError, MissingAPIKeyError
from ._shared import api_key, merge_options, merge_turns, native_content, status_error
from .backend import LLMBackend
from .base import LLMRequest, LLMResponse, Message, NativeContent, StreamEvent, ToolCall, Usage

# The API requires a limit.
_DEFAULT_MAX_TOKENS = 16_000

_STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "max_tokens",
    "refusal": "refusal",
}

# An error in the middle of a stream has no HTTP status of its own, only a type.
_TEMPORARY_TYPES = {"overloaded_error", "api_error", "rate_limit_error", "timeout_error"}


def _error(exc: anthropic.AnthropicError) -> LLMError:
    if isinstance(exc, anthropic.APIConnectionError):
        return LLMUnavailableError(f"anthropic: {exc}")
    body = getattr(exc, "body", None)
    detail = body.get("error") if isinstance(body, dict) else None
    if isinstance(detail, dict) and detail.get("type") in _TEMPORARY_TYPES:
        return LLMUnavailableError(f"anthropic: {exc}")
    return status_error("anthropic", getattr(exc, "status_code", None), exc)


def _turn(message: Message) -> dict[str, Any]:
    if message.role == "tool":
        result = {
            "type": "tool_result",
            "tool_use_id": message.tool_call_id,
            "content": message.content,
            "is_error": message.is_error,
        }
        return {"role": "user", "content": [result]}
    if (native := native_content(message, "anthropic")) is not None:
        return {"role": "assistant", "content": native}
    blocks: list[dict[str, Any]] = [
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": image.media_type,
                "data": base64.b64encode(image.data).decode(),
            },
        }
        for image in message.images
    ]
    if message.content:
        blocks.append({"type": "text", "text": message.content})
    for call in message.tool_calls:
        blocks.append(
            {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
        )
    return {"role": message.role, "content": blocks}


def _response(message: Any, *, structured: bool) -> LLMResponse:
    stop_reason = _STOP_REASONS.get(message.stop_reason, "other")
    texts = [block.text for block in message.content if block.type == "text"]
    calls = [
        ToolCall(id=block.id, name=block.name, arguments=block.input)
        for block in message.content
        if block.type == "tool_use"
    ]
    # A tool call that was cut short can't be answered, so it can't be sent back.
    unfinished = calls and stop_reason != "tool_use"
    content = [
        block.model_dump(mode="json", exclude_unset=True, exclude={"parsed_output"})
        for block in message.content
    ]
    usage = message.usage
    cache_read = usage.cache_read_input_tokens or 0
    cache_write = usage.cache_creation_input_tokens or 0
    return LLMResponse(
        # Structured output is always the last text block.
        text=(texts[-1] if texts else "") if structured else "".join(texts),
        stop_reason=stop_reason,
        tool_calls=calls if stop_reason == "tool_use" else [],
        usage=Usage(
            input_tokens=usage.input_tokens + cache_read + cache_write,
            output_tokens=usage.output_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
        ),
        model=message.model,
        native=None
        if unfinished or not content
        else NativeContent(provider="anthropic", content=content),
        raw=message,
    )


class AnthropicLLMProvider(LLMBackend):
    name = "anthropic"

    def __init__(self, config: LLMLayerConfig, **telemetry: Any) -> None:
        super().__init__(config, **telemetry)
        options: dict[str, Any] = {"max_retries": config.max_retries}
        if (key := api_key(config)) is not None:
            options["api_key"] = key
        if config.base_url is not None:
            options["base_url"] = config.base_url
        if config.timeout is not None:
            options["timeout"] = config.timeout
        self._client = anthropic.Anthropic(**options)
        self._async_client = anthropic.AsyncAnthropic(**options)
        client = self._client
        if not (client.api_key or client.auth_token or client.credentials):
            raise MissingAPIKeyError("no Anthropic credentials: set ANTHROPIC_API_KEY")
        self._model = self.model

    def _request(self, request: LLMRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self._model,
            "max_tokens": request.max_tokens or self.config.max_tokens or _DEFAULT_MAX_TOKENS,
            "messages": merge_turns([_turn(m) for m in request.messages], "content"),
        }
        if request.system:
            body["system"] = request.system
        if request.tools:
            body["tools"] = [tool.model_dump() for tool in request.tools]
        if request.stop:
            body["stop_sequences"] = request.stop
        if request.output_schema is not None:
            schema = anthropic.transform_schema(request.output_schema)
            body["output_config"] = {"format": {"type": "json_schema", "schema": schema}}
        return merge_options(body, self.config.request_options)

    # complete() also streams: the API limits how long other requests may take.
    def _complete(self, request: LLMRequest) -> LLMResponse:
        try:
            with self._client.messages.stream(**self._request(request)) as stream:
                message = stream.get_final_message()
        except anthropic.AnthropicError as exc:
            raise _error(exc) from exc
        return _response(message, structured=request.output_schema is not None)

    async def _acomplete(self, request: LLMRequest) -> LLMResponse:
        try:
            async with self._async_client.messages.stream(**self._request(request)) as stream:
                message = await stream.get_final_message()
        except anthropic.AnthropicError as exc:
            raise _error(exc) from exc
        return _response(message, structured=request.output_schema is not None)

    def _stream(self, request: LLMRequest) -> Iterator[StreamEvent]:
        try:
            with self._client.messages.stream(**self._request(request)) as stream:
                for text in stream.text_stream:
                    yield StreamEvent(text=text)
                message = stream.get_final_message()
        except anthropic.AnthropicError as exc:
            raise _error(exc) from exc
        response = _response(message, structured=request.output_schema is not None)
        yield StreamEvent(response=response)

    async def _astream(self, request: LLMRequest) -> AsyncIterator[StreamEvent]:
        try:
            async with self._async_client.messages.stream(**self._request(request)) as stream:
                async for text in stream.text_stream:
                    yield StreamEvent(text=text)
                message = await stream.get_final_message()
        except anthropic.AnthropicError as exc:
            raise _error(exc) from exc
        response = _response(message, structured=request.output_schema is not None)
        yield StreamEvent(response=response)
