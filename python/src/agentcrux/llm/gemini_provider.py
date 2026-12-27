"""Gemini models, through the Gemini API. Needs the `gemini` extra.

Without `api_key_env`, the key is read from GOOGLE_API_KEY or GEMINI_API_KEY.
`request_options` go into the SDK's GenerateContentConfig.
"""

import json
import os
import uuid
from collections.abc import AsyncIterator, Iterable, Iterator
from typing import Any

import httpx
from google import genai
from google.genai import errors, types

from ..config import EmbeddingLayerConfig, LLMLayerConfig
from ..errors import LLMError, LLMUnavailableError, MissingAPIKeyError
from ._shared import api_key, merge_options, merge_turns, native_content, status_error
from .backend import LLMBackend
from .base import LLMRequest, LLMResponse, Message, NativeContent, StreamEvent, ToolCall, Usage

# The SDK uses either of these, and lets their connection errors through.
_CONNECTION_ERRORS: tuple[type[Exception], ...] = (httpx.TransportError,)
try:
    import httpx2
except ImportError:
    pass
else:
    _CONNECTION_ERRORS += (httpx2.TransportError,)

ERRORS = (errors.APIError, *_CONNECTION_ERRORS)

_REFUSALS = {
    "SAFETY",
    "RECITATION",
    "BLOCKLIST",
    "PROHIBITED_CONTENT",
    "SPII",
    "IMAGE_SAFETY",
    "MODEL_ARMOR",
}

# Marks IDs made up here because Gemini gave none. They mean nothing to Gemini.
_LOCAL_ID = "local_"


def connect(config: LLMLayerConfig | EmbeddingLayerConfig) -> genai.Client:
    key = api_key(config) or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise MissingAPIKeyError("neither GOOGLE_API_KEY nor GEMINI_API_KEY is set")
    # `attempts` counts the first try.
    http_options: dict[str, Any] = {"retry_options": {"attempts": config.max_retries + 1}}
    if config.base_url is not None:
        http_options["base_url"] = config.base_url
    if config.timeout is not None:
        http_options["timeout"] = int(config.timeout * 1000)
    return genai.Client(api_key=key, vertexai=False, http_options=types.HttpOptions(**http_options))


def to_error(exc: Exception) -> LLMError:
    if isinstance(exc, _CONNECTION_ERRORS):
        return LLMUnavailableError(f"gemini: {type(exc).__name__}: {exc}")
    return status_error("gemini", getattr(exc, "code", None), exc)


def _id(call_id: str | None) -> dict[str, str]:
    return {"id": call_id} if call_id and not call_id.startswith(_LOCAL_ID) else {}


def _turn(message: Message, tool_names: dict[str, str]) -> dict[str, Any]:
    if message.role == "tool":
        call_id = message.tool_call_id or ""
        result = {
            **_id(call_id),
            "name": tool_names.get(call_id, "unknown"),
            "response": {"error" if message.is_error else "output": message.content},
        }
        return {"role": "user", "parts": [types.Part.model_validate({"function_response": result})]}
    if (native := native_content(message, "gemini")) is not None:
        content = types.Content.model_validate_json(json.dumps(native))
        return {"role": "model", "parts": content.parts or []}
    parts = [
        types.Part.from_bytes(data=image.data, mime_type=image.media_type)
        for image in message.images
    ]
    if message.content:
        parts.append(types.Part(text=message.content))
    for call in message.tool_calls:
        function_call = {**_id(call.id), "name": call.name, "args": call.arguments}
        parts.append(types.Part.model_validate({"function_call": function_call}))
    return {"role": "model" if message.role == "assistant" else "user", "parts": parts}


class _Reply:
    """Collects a reply, whole or in chunks."""

    def __init__(self) -> None:
        self.parts: list[types.Part] = []
        self.finish_reason: str | None = None
        self.model = ""
        self.usage: Any = None
        self.raw: Any = None
        self.blocked = False

    def add(self, chunk: types.GenerateContentResponse) -> str:
        """Take in a response or chunk, and return its text."""
        self.raw = chunk
        self.model = chunk.model_version or self.model
        self.usage = chunk.usage_metadata or self.usage
        if chunk.prompt_feedback is not None and chunk.prompt_feedback.block_reason:
            self.blocked = True
        if not chunk.candidates:
            return ""
        candidate = chunk.candidates[0]
        if candidate.finish_reason:
            self.finish_reason = candidate.finish_reason.value
        parts = (candidate.content.parts if candidate.content else None) or []
        self.parts += parts
        return _text(parts)

    def response(self) -> LLMResponse:
        requested = [part.function_call for part in self.parts if part.function_call]
        if self.blocked or self.finish_reason in _REFUSALS:
            stop_reason = "refusal"
        elif self.finish_reason == "STOP":
            stop_reason = "tool_use" if requested else "stop"
        elif self.finish_reason == "MAX_TOKENS":
            stop_reason = "max_tokens"
        else:
            stop_reason = "other"
        calls = []
        if stop_reason == "tool_use":
            calls = [
                ToolCall(
                    id=call.id or f"{_LOCAL_ID}{uuid.uuid4().hex}",
                    name=call.name or "",
                    arguments=call.args or {},
                )
                for call in requested
            ]
        native = None
        if self.parts and not (requested and stop_reason != "tool_use"):
            content = types.Content(role="model", parts=self.parts)
            native = NativeContent(
                provider="gemini", content=content.model_dump(mode="json", exclude_none=True)
            )
        usage = Usage()
        if self.usage is not None:
            written = self.usage.candidates_token_count or 0
            usage = Usage(
                input_tokens=self.usage.prompt_token_count or 0,
                output_tokens=written + (self.usage.thoughts_token_count or 0),
                cache_read_tokens=self.usage.cached_content_token_count or 0,
            )
        return LLMResponse(
            text=_text(self.parts),
            stop_reason=stop_reason,
            tool_calls=calls,
            usage=usage,
            model=self.model,
            native=native,
            raw=self.raw,
        )


def _text(parts: Iterable[types.Part]) -> str:
    return "".join(part.text for part in parts if part.text and not part.thought)


class GeminiLLMProvider(LLMBackend):
    name = "gemini"

    def __init__(self, config: LLMLayerConfig, **telemetry: Any) -> None:
        super().__init__(config, **telemetry)
        self._client = connect(config)
        self._model = self.model

    def _request(self, request: LLMRequest) -> dict[str, Any]:
        names = {call.id: call.name for m in request.messages for call in m.tool_calls}
        turns = merge_turns([_turn(m, names) for m in request.messages], "parts")
        config: dict[str, Any] = {}
        if limit := request.max_tokens or self.config.max_tokens:
            config["max_output_tokens"] = limit
        if request.system:
            config["system_instruction"] = request.system
        if request.stop:
            config["stop_sequences"] = request.stop
        if request.tools:
            declarations = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters_json_schema": tool.input_schema,
                }
                for tool in request.tools
            ]
            config["tools"] = [{"function_declarations": declarations}]
        if request.output_schema is not None:
            config["response_mime_type"] = "application/json"
            config["response_json_schema"] = request.output_schema
        return {
            "model": self._model,
            "contents": [types.Content(**turn) for turn in turns],
            "config": merge_options(config, self.config.request_options),
        }

    def _complete(self, request: LLMRequest) -> LLMResponse:
        reply = _Reply()
        try:
            reply.add(self._client.models.generate_content(**self._request(request)))
        except ERRORS as exc:
            raise to_error(exc) from exc
        return reply.response()

    async def _acomplete(self, request: LLMRequest) -> LLMResponse:
        reply = _Reply()
        try:
            reply.add(await self._client.aio.models.generate_content(**self._request(request)))
        except ERRORS as exc:
            raise to_error(exc) from exc
        return reply.response()

    def _stream(self, request: LLMRequest) -> Iterator[StreamEvent]:
        reply = _Reply()
        try:
            for chunk in self._client.models.generate_content_stream(**self._request(request)):
                if text := reply.add(chunk):
                    yield StreamEvent(text=text)
        except ERRORS as exc:
            raise to_error(exc) from exc
        yield StreamEvent(response=reply.response())

    async def _astream(self, request: LLMRequest) -> AsyncIterator[StreamEvent]:
        reply = _Reply()
        try:
            stream = self._client.aio.models.generate_content_stream
            async for chunk in await stream(**self._request(request)):
                if text := reply.add(chunk):
                    yield StreamEvent(text=text)
        except ERRORS as exc:
            raise to_error(exc) from exc
        yield StreamEvent(response=reply.response())
