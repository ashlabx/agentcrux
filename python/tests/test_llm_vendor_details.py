"""Behaviour particular to one vendor."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import vendors

from agentcrux import (
    ConfigError,
    LLMLayerConfig,
    LLMUnavailableError,
    Message,
    MissingAPIKeyError,
    MissingDependencyError,
    get_llm_provider,
)

CALL = {"id": "call_1", "name": "search", "arguments": {"q": "cats"}}


def _llm(vendor, server, monkeypatch, **config):
    for name, value in vendor.env.items():
        monkeypatch.setenv(name, value)
    config = {"max_retries": 0, "model": vendor.model, "base_url": server.url, **config}
    return get_llm_provider(LLMLayerConfig(provider=vendor.name, **config))


def _tool_round_trip(llm):
    first = llm.complete("Find cats")
    # Survives being saved and loaded, as an app storing conversations would do.
    reply = Message.model_validate_json(first.to_message().model_dump_json())
    llm.complete([Message.user("Find cats"), reply, Message.tool(first.tool_calls[0], "ok")])


def test_anthropic_thinking_is_sent_back_unchanged(server, monkeypatch):
    vendor = vendors.Anthropic
    server.reply(200, *vendor.reply([CALL], "tool_use", True, before=["Hmm"]))
    server.reply(200, *vendor.reply(["Done"], "stop", True))
    _tool_round_trip(_llm(vendor, server, monkeypatch))
    assert server.body["messages"][1]["content"] == [
        {"type": "thinking", "thinking": "Hmm", "signature": "c2ln"},
        {"type": "tool_use", "id": "call_1", "name": "search", "input": {"q": "cats"}},
    ]


def test_anthropic_error_during_a_stream_is_temporary(server, monkeypatch):
    content_type, data = vendors.Anthropic.reply(["Hello"], "stop", True)
    start = data.split(b"\n\n")[0] + b"\n\n"
    error = b"event: error\ndata: " + vendors.Anthropic.error()[1] + b"\n\n"
    server.reply(200, content_type, start + error)
    with pytest.raises(LLMUnavailableError):
        list(_llm(vendors.Anthropic, server, monkeypatch).stream("Hi"))


def test_gemini_thought_signature_is_sent_back_unchanged(server, monkeypatch):
    vendor = vendors.Gemini
    server.reply(200, *vendor.reply([CALL], "tool_use", False, signature="c2lnbmVk"))
    server.reply(200, *vendor.reply(["Done"], "stop", False))
    _tool_round_trip(_llm(vendor, server, monkeypatch))
    _, reply, result = server.body["contents"]
    assert reply["parts"][0]["thoughtSignature"] == "c2lnbmVk"
    assert result["parts"][0]["functionResponse"] == {
        "name": "search",
        "response": {"output": "ok"},
    }


def test_openai_compatible_server_is_not_sent_the_openai_key(server, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "real-openai-key")
    server.reply(200, *vendors.OpenAI.reply(["Hi"], "stop", False))
    _llm(vendors.OpenAI, server, monkeypatch, max_tokens=9).complete("Hi")
    assert "real-openai-key" not in str(server.requests)
    assert server.body["max_tokens"] == 9


def test_openai_key_can_be_named(server, monkeypatch):
    monkeypatch.setenv("GATEWAY_KEY", "gateway")
    server.reply(200, *vendors.OpenAI.reply(["Hi"], "stop", False))
    _llm(vendors.OpenAI, server, monkeypatch, api_key_env="GATEWAY_KEY").complete("Hi")
    assert "Bearer gateway" in str(server.requests[0][1])


def test_openai_tool_calls_reported_as_a_normal_stop(server, monkeypatch):
    content_type, data = vendors.OpenAI.reply([CALL], "tool_use", False)
    server.reply(
        200,
        content_type,
        data.replace(b'"finish_reason": "tool_calls"', b'"finish_reason": "stop"'),
    )
    response = _llm(vendors.OpenAI, server, monkeypatch).complete("Hi")
    assert response.stop_reason == "tool_use" and response.tool_calls


@pytest.mark.parametrize("provider", ["openai", "gemini", "anthropic"])
def test_missing_key(provider, monkeypatch, tmp_path):
    for name in ("HOME", "USERPROFILE", "APPDATA"):  # hides any saved sign-in
        monkeypatch.setenv(name, str(tmp_path))
    for name in os.environ:
        if name.startswith(("OPENAI_", "GEMINI_", "GOOGLE_", "ANTHROPIC_")):
            monkeypatch.delenv(name)
    with pytest.raises(MissingAPIKeyError):
        get_llm_provider(LLMLayerConfig(provider=provider, model="m"))


@pytest.mark.parametrize("provider", ["openai", "gemini", "anthropic"])
def test_missing_named_key(provider, monkeypatch):
    monkeypatch.delenv("MY_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError, match="MY_KEY"):
        get_llm_provider(LLMLayerConfig(provider=provider, model="m", api_key_env="MY_KEY"))


@pytest.mark.parametrize("vendor", vendors.ALL, ids=lambda v: v.name)
def test_model_is_required(vendor, server, monkeypatch):
    with pytest.raises(ConfigError, match="model"):
        _llm(vendor, server, monkeypatch, model=None)


@pytest.mark.parametrize(
    ("provider", "module"),
    [("anthropic", "anthropic"), ("openai", "openai"), ("gemini", "google"), ("bedrock", "boto3")],
)
def test_vendor_sdks_are_optional(provider, module):
    code = (
        f"import sys; sys.modules[{module!r}] = None\n"
        "import agentcrux as a\n"
        f"try: a.get_llm_provider(a.LLMLayerConfig(provider={provider!r}, model='m'))\n"
        "except a.MissingDependencyError as e: print(e)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert f"agentcrux[{provider}]" in result.stdout
    assert issubclass(MissingDependencyError, Exception)


def test_importing_agentcrux_loads_no_vendor_sdk():
    vendors = "{'a2a', 'anthropic', 'openai', 'boto3', 'google.genai', 'mcp', 'dbos'}"
    code = f"import sys, agentcrux; print({vendors} & set(sys.modules))"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "set()"


@pytest.mark.parametrize(
    "name",
    "chat mcp_tools watch_agent telemetry tool_use locked_tool team evaluate_agent".split(),
)
def test_offline_examples_run(name):
    example = Path(__file__).parent.parent / "examples" / f"{name}.py"
    result = subprocess.run(
        [sys.executable, example], capture_output=True, text=True, stdin=subprocess.DEVNULL
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip()


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("http://localhost:9/v1", "couldn't connect to http://localhost:9. Is the server running?"),
        ("http://me:s3cret@nowhere.invalid/v1", "couldn't connect to http://nowhere.invalid."),
    ],
)
def test_a_server_that_cannot_be_reached_is_named(url, message):
    config = LLMLayerConfig(provider="openai", model="m", base_url=url, max_retries=0)
    with pytest.raises(LLMUnavailableError) as caught:
        get_llm_provider(config).complete("hi")
    assert str(caught.value) == f"openai: {message}"
