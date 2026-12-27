"""Each vendor's wire format, for replying to its real SDK from a local server.

A reply is a list of parts: a string is text, a dict is a tool call.
"""

import binascii
import json
import struct

USAGE = {"fresh": 7, "read": 3, "out": 5}  # so input_tokens should be 10


def _sse(events, named=False):
    lines = []
    for event in events:
        if named:
            lines.append(f"event: {event['type']}\n")
        data = event if isinstance(event, str) else json.dumps(event)
        lines.append(f"data: {data}\n\n")
    return "text/event-stream", "".join(lines).encode()


def _json(body):
    return "application/json", json.dumps(body).encode()


class Anthropic:
    name, model = "anthropic", "claude-opus-5-6"
    env = {"ANTHROPIC_API_KEY": "k"}
    stops = {
        "stop": "end_turn",
        "tool_use": "tool_use",
        "max_tokens": "max_tokens",
        "refusal": "refusal",
    }

    @staticmethod
    def error(kind="overloaded_error"):
        return _json({"type": "error", "error": {"type": kind, "message": "nope"}})

    @classmethod
    def reply(cls, parts, stop, stream, before=()):
        # The provider streams for complete() too.
        usage = {
            "input_tokens": USAGE["fresh"],
            "cache_read_input_tokens": USAGE["read"],
            "cache_creation_input_tokens": 0,
            "output_tokens": 1,
        }
        events = [
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": cls.model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": usage,
                },
            }
        ]
        index = 0

        def block(start, *deltas):
            nonlocal index
            events.append({"type": "content_block_start", "index": index, "content_block": start})
            for delta in deltas:
                events.append({"type": "content_block_delta", "index": index, "delta": delta})
            events.append({"type": "content_block_stop", "index": index})
            index += 1

        for thought in before:
            block(
                {"type": "thinking", "thinking": "", "signature": ""},
                {"type": "thinking_delta", "thinking": thought},
                {"type": "signature_delta", "signature": "c2ln"},
            )
        for part in parts:
            if isinstance(part, str):
                half = len(part) // 2
                block(
                    {"type": "text", "text": ""},
                    *({"type": "text_delta", "text": t} for t in (part[:half], part[half:])),
                )
            else:
                raw = json.dumps(part["arguments"])
                block(
                    {"type": "tool_use", "id": part["id"], "name": part["name"], "input": {}},
                    *({"type": "input_json_delta", "partial_json": t} for t in (raw[:4], raw[4:])),
                )
        events.append(
            {
                "type": "message_delta",
                "delta": {"stop_reason": cls.stops[stop], "stop_sequence": None},
                "usage": {"output_tokens": USAGE["out"]},
            }
        )
        events.append({"type": "message_stop"})
        return _sse(events, named=True)


class OpenAI:
    name, model = "openai", "a-model"
    env = {}
    stops = {
        "stop": "stop",
        "tool_use": "tool_calls",
        "max_tokens": "length",
        "refusal": "content_filter",
    }
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "prompt_tokens_details": {"cached_tokens": 3},
    }

    @staticmethod
    def error(kind=None):
        return _json({"error": {"message": "nope", "type": kind, "code": None}})

    @classmethod
    def reply(cls, parts, stop, stream):
        text = "".join(p for p in parts if isinstance(p, str))
        calls = [
            {
                "index": i,
                "id": p["id"],
                "type": "function",
                "function": {"name": p["name"], "arguments": json.dumps(p["arguments"])},
            }
            for i, p in enumerate(p for p in parts if isinstance(p, dict))
        ]
        base = {"id": "c1", "created": 1, "model": cls.model}
        if not stream:
            message = {"role": "assistant", "content": text or None}
            if calls:
                message["tool_calls"] = calls
            return _json(
                {
                    **base,
                    "object": "chat.completion",
                    "usage": cls.usage,
                    "choices": [{"index": 0, "message": message, "finish_reason": cls.stops[stop]}],
                }
            )
        half = len(text) // 2
        deltas = [{"content": t} for t in (text[:half], text[half:]) if t]
        for call in calls:
            raw = call["function"]["arguments"]
            first = {**call, "function": {"name": call["function"]["name"], "arguments": raw[:4]}}
            rest = {"index": call["index"], "function": {"arguments": raw[4:]}}
            deltas += [{"tool_calls": [first]}, {"tool_calls": [rest]}]
        base["object"] = "chat.completion.chunk"
        chunks = [
            {**base, "choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas
        ]
        chunks.append(
            {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": cls.stops[stop]}]}
        )
        chunks.append({**base, "choices": [], "usage": cls.usage})
        return _sse([*chunks, "[DONE]"])


class Gemini:
    name, model = "gemini", "gemini-x"
    env = {"GEMINI_API_KEY": "k"}
    stops = {"stop": "STOP", "tool_use": "STOP", "max_tokens": "MAX_TOKENS", "refusal": "SAFETY"}

    @staticmethod
    def error(kind="UNAVAILABLE"):
        return _json({"error": {"code": 0, "message": "nope", "status": kind}})

    @classmethod
    def reply(cls, parts, stop, stream, signature=None):
        native = []
        for part in parts:
            if isinstance(part, str):
                native.append({"text": part})
            else:
                call = {"functionCall": {"name": part["name"], "args": part["arguments"]}}
                if signature:
                    call["thoughtSignature"] = signature
                native.append(call)
        usage = {
            "promptTokenCount": 10,
            "cachedContentTokenCount": 3,
            "candidatesTokenCount": 4,
            "thoughtsTokenCount": 1,
        }

        def chunk(parts, reason=None):
            candidate = {"content": {"role": "model", "parts": parts}}
            if reason:
                candidate["finishReason"] = reason
            return {"candidates": [candidate], "modelVersion": cls.model, "usageMetadata": usage}

        if not stream:
            return _json(chunk(native, cls.stops[stop]))
        return _sse([chunk([part]) for part in native] + [chunk([], cls.stops[stop])])


class Bedrock:
    name, model = "bedrock", "vendor.model"
    env = {
        "AWS_ACCESS_KEY_ID": "a",
        "AWS_SECRET_ACCESS_KEY": "s",
        "AWS_DEFAULT_REGION": "us-east-1",
    }
    stops = {
        "stop": "end_turn",
        "tool_use": "tool_use",
        "max_tokens": "max_tokens",
        "refusal": "content_filtered",
    }

    @staticmethod
    def error(kind=None):
        return _json({"message": "nope"})

    @staticmethod
    def _frame(event_type, payload):
        def header(name, value):
            name, value = name.encode(), value.encode()
            return bytes([len(name)]) + name + b"\x07" + struct.pack(">H", len(value)) + value

        headers = (
            header(":message-type", "event")
            + header(":event-type", event_type)
            + header(":content-type", "application/json")
        )
        data = json.dumps(payload).encode()
        prelude = struct.pack(">II", 16 + len(headers) + len(data), len(headers))
        prelude += struct.pack(">I", binascii.crc32(prelude))
        message = prelude + headers + data
        return message + struct.pack(">I", binascii.crc32(message))

    @classmethod
    def reply(cls, parts, stop, stream):
        usage = {
            "inputTokens": USAGE["fresh"],
            "cacheReadInputTokens": USAGE["read"],
            "outputTokens": USAGE["out"],
            "totalTokens": 15,
        }
        if not stream:
            content = [
                {"text": p}
                if isinstance(p, str)
                else {"toolUse": {"toolUseId": p["id"], "name": p["name"], "input": p["arguments"]}}
                for p in parts
            ]
            return _json(
                {
                    "output": {"message": {"role": "assistant", "content": content}},
                    "stopReason": cls.stops[stop],
                    "usage": usage,
                    "metrics": {"latencyMs": 1},
                }
            )
        frames = [cls._frame("messageStart", {"role": "assistant"})]
        for i, part in enumerate(parts):
            if isinstance(part, str):
                half = len(part) // 2
                deltas = [{"text": part[:half]}, {"text": part[half:]}]
            else:
                start = {"toolUse": {"toolUseId": part["id"], "name": part["name"]}}
                frames.append(
                    cls._frame("contentBlockStart", {"contentBlockIndex": i, "start": start})
                )
                raw = json.dumps(part["arguments"])
                deltas = [{"toolUse": {"input": raw[:4]}}, {"toolUse": {"input": raw[4:]}}]
            frames += [
                cls._frame("contentBlockDelta", {"contentBlockIndex": i, "delta": d})
                for d in deltas
            ]
            frames.append(cls._frame("contentBlockStop", {"contentBlockIndex": i}))
        frames.append(cls._frame("messageStop", {"stopReason": cls.stops[stop]}))
        frames.append(cls._frame("metadata", {"usage": usage, "metrics": {"latencyMs": 1}}))
        return "application/vnd.amazon.eventstream", b"".join(frames)


ALL = [Anthropic, OpenAI, Gemini, Bedrock]
