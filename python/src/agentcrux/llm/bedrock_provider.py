"""Models on Amazon Bedrock, through the Converse API. Needs the `bedrock` extra.

Credentials and region come from the usual AWS places: environment variables,
~/.aws, or a role. `api_key_env` is not used.

Settings in `config.extra`:
    region     overrides the AWS default
    profile    a named profile from ~/.aws

boto3 has no async API, so the async methods run it in a thread.
"""

import json
from collections.abc import Iterator
from typing import Any

import boto3
from botocore import exceptions
from botocore.config import Config

from ..config import EmbeddingLayerConfig, LLMLayerConfig
from ..errors import ConfigError, LLMError, LLMRequestError, LLMUnavailableError
from ._shared import close_objects, merge_options, merge_turns, native_content, parse_arguments
from .backend import LLMBackend
from .base import LLMRequest, LLMResponse, Message, NativeContent, StreamEvent, ToolCall, Usage

_STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "max_tokens",
    "guardrail_intervened": "refusal",
    "content_filtered": "refusal",
    "refusal": "refusal",
}

# Lower case, because errors inside a stream are capitalised differently.
_TEMPORARY_CODES = {
    "throttlingexception",
    "serviceunavailableexception",
    "internalserverexception",
    "modeltimeoutexception",
    "modelnotreadyexception",
    "modelstreamerrorexception",
}


def connect(config: LLMLayerConfig | EmbeddingLayerConfig) -> Any:
    """A client for the Bedrock runtime."""
    # `max_attempts` counts the first try.
    retries = {"total_max_attempts": config.max_retries + 1, "mode": "standard"}
    options: dict[str, Any] = {"retries": retries}
    if config.timeout is not None:
        options["read_timeout"] = config.timeout
    try:
        session = boto3.Session(
            region_name=config.extra.get("region"), profile_name=config.extra.get("profile")
        )
        return session.client(
            "bedrock-runtime", endpoint_url=config.base_url, config=Config(**options)
        )
    except exceptions.BotoCoreError as exc:
        raise ConfigError(f"bedrock: {exc}") from exc


def to_error(exc: Exception) -> LLMError:
    if isinstance(exc, exceptions.ClientError):
        temporary = exc.response.get("Error", {}).get("Code", "").lower() in _TEMPORARY_CODES
    else:
        temporary = isinstance(exc, (exceptions.HTTPClientError, exceptions.ConnectionError))
    kind = LLMUnavailableError if temporary else LLMRequestError
    return kind(f"bedrock: {exc}")


ERRORS = (exceptions.ClientError, exceptions.BotoCoreError)


def _turn(message: Message) -> dict[str, Any]:
    if message.role == "tool":
        result = {
            "toolUseId": message.tool_call_id,
            "content": [{"text": message.content}],
            "status": "error" if message.is_error else "success",
        }
        return {"role": "user", "content": [{"toolResult": result}]}
    if (native := native_content(message, "bedrock")) is not None:
        return {"role": "assistant", "content": native}
    blocks: list[dict[str, Any]] = [
        {
            "image": {
                "format": image.media_type.removeprefix("image/"),
                "source": {"bytes": image.data},
            }
        }
        for image in message.images
    ]
    if message.content:
        blocks.append({"text": message.content})
    for call in message.tool_calls:
        tool_use = {"toolUseId": call.id, "name": call.name, "input": call.arguments}
        blocks.append({"toolUse": tool_use})
    return {"role": message.role, "content": blocks}


class _Blocks:
    """Rebuilds a reply's content blocks from stream events."""

    def __init__(self) -> None:
        self._blocks: dict[int, dict[str, Any]] = {}

    def start(self, event: dict[str, Any]) -> None:
        if tool_use := event["start"].get("toolUse"):
            self._blocks[event["contentBlockIndex"]] = {"toolUse": {**tool_use, "input": ""}}

    def add(self, event: dict[str, Any]) -> str:
        """Take in a delta, and return its text."""
        block = self._blocks.setdefault(event["contentBlockIndex"], {})
        delta = event["delta"]
        if "text" in delta:
            block["text"] = block.get("text", "") + delta["text"]
            return delta["text"]
        if "toolUse" in delta:
            block["toolUse"]["input"] += delta["toolUse"]["input"]
        if reasoning := delta.get("reasoningContent"):
            if "redactedContent" in reasoning:
                block["reasoningContent"] = {"redactedContent": reasoning["redactedContent"]}
            else:
                thought = block.setdefault("reasoningContent", {"reasoningText": {"text": ""}})
                thought["reasoningText"]["text"] += reasoning.get("text", "")
                if "signature" in reasoning:
                    thought["reasoningText"]["signature"] = reasoning["signature"]
        return ""

    def finish(self, stop_reason: str) -> list[dict[str, Any]]:
        content = [block for _, block in sorted(self._blocks.items()) if block]
        for block in content:
            if tool_use := block.get("toolUse"):
                # Unless the reply finished, the JSON may be cut short.
                finished = stop_reason == "tool_use"
                tool_use["input"] = (
                    parse_arguments(tool_use["name"], tool_use["input"]) if finished else {}
                )
        return content


class BedrockLLMProvider(LLMBackend):
    name = "bedrock"

    def __init__(self, config: LLMLayerConfig, **telemetry: Any) -> None:
        super().__init__(config, **telemetry)
        self._client = connect(config)
        self._model = self.model

    def _request(self, request: LLMRequest) -> dict[str, Any]:
        body: dict[str, Any] = {
            "modelId": self._model,
            "messages": merge_turns([_turn(m) for m in request.messages], "content"),
        }
        inference: dict[str, Any] = {}
        if limit := request.max_tokens or self.config.max_tokens:
            inference["maxTokens"] = limit
        if request.stop:
            inference["stopSequences"] = request.stop
        if inference:
            body["inferenceConfig"] = inference
        if request.system:
            body["system"] = [{"text": request.system}]
        if request.tools:
            specs = [
                {
                    "toolSpec": {
                        "name": tool.name,
                        "description": tool.description,
                        "inputSchema": {"json": tool.input_schema},
                    }
                }
                for tool in request.tools
            ]
            body["toolConfig"] = {"tools": specs}
        if request.output_schema is not None:
            schema = json.dumps(close_objects(request.output_schema))
            structure = {"jsonSchema": {"name": "output", "schema": schema}}
            body["outputConfig"] = {"textFormat": {"type": "json_schema", "structure": structure}}
        return merge_options(body, self.config.request_options)

    def _response(
        self, content: list[dict[str, Any]], native_reason: str, usage: dict[str, Any], raw: Any
    ) -> LLMResponse:
        stop_reason = _STOP_REASONS.get(native_reason, "other")
        calls = [
            ToolCall(id=use["toolUseId"], name=use["name"], arguments=use["input"])
            for use in (block["toolUse"] for block in content if "toolUse" in block)
        ]
        unfinished = calls and stop_reason != "tool_use"
        cache_read = usage.get("cacheReadInputTokens", 0)
        cache_write = usage.get("cacheWriteInputTokens", 0)
        return LLMResponse(
            text="".join(block["text"] for block in content if "text" in block),
            stop_reason=stop_reason,
            tool_calls=calls if stop_reason == "tool_use" else [],
            usage=Usage(
                input_tokens=usage.get("inputTokens", 0) + cache_read + cache_write,
                output_tokens=usage.get("outputTokens", 0),
                cache_read_tokens=cache_read,
                cache_write_tokens=cache_write,
            ),
            model=self._model,
            native=None
            if unfinished or not content
            else NativeContent(provider="bedrock", content=content),
            raw=raw,
        )

    def _complete(self, request: LLMRequest) -> LLMResponse:
        try:
            reply = self._client.converse(**self._request(request))
        except ERRORS as exc:
            raise to_error(exc) from exc
        content = reply["output"]["message"]["content"]
        return self._response(content, reply["stopReason"], reply["usage"], reply)

    def _stream(self, request: LLMRequest) -> Iterator[StreamEvent]:
        blocks = _Blocks()
        stop_reason, usage = "", {}
        try:
            reply = self._client.converse_stream(**self._request(request))
            for event in reply["stream"]:
                if "contentBlockStart" in event:
                    blocks.start(event["contentBlockStart"])
                elif "contentBlockDelta" in event:
                    if text := blocks.add(event["contentBlockDelta"]):
                        yield StreamEvent(text=text)
                elif "messageStop" in event:
                    stop_reason = event["messageStop"]["stopReason"]
                elif "metadata" in event:
                    usage = event["metadata"].get("usage", {})
        except ERRORS as exc:
            raise to_error(exc) from exc
        content = blocks.finish(stop_reason)
        yield StreamEvent(response=self._response(content, stop_reason, usage, None))
