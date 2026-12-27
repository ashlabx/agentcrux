"""Behaviour every vendor must share, tested through its real SDK."""

import asyncio

import pytest
from pydantic import BaseModel
from vendors import ALL

from agentcrux import (
    Image,
    LLMLayerConfig,
    LLMOutputError,
    LLMRequestError,
    LLMUnavailableError,
    Message,
    Tool,
    ToolCall,
    get_llm_provider,
)

SEARCH = Tool(
    name="search",
    description="Search the web.",
    input_schema={"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
)
CALLS = [
    {"id": "call_1", "name": "search", "arguments": {"q": "cats"}},
    {"id": "call_2", "name": "search", "arguments": {"q": "dogs"}},
]


class City(BaseModel):
    name: str


@pytest.fixture(params=ALL, ids=lambda vendor: vendor.name)
def vendor(request, monkeypatch):
    for name, value in request.param.env.items():
        monkeypatch.setenv(name, value)
    return request.param


@pytest.fixture
def build(vendor, server):
    def build(**config):
        config = {"max_retries": 0, "model": vendor.model, **config}
        return get_llm_provider(LLMLayerConfig(provider=vendor.name, base_url=server.url, **config))

    return build


def _complete(llm, *args, **kwargs):
    return llm.complete(*args, **kwargs)


def _acomplete(llm, *args, **kwargs):
    return asyncio.run(llm.acomplete(*args, **kwargs))


def _stream(llm, *args, **kwargs):
    events = list(llm.stream(*args, **kwargs))
    assert "".join(e.text for e in events) == events[-1].response.text
    return events[-1].response


def _astream(llm, *args, **kwargs):
    async def collect():
        return [event async for event in llm.astream(*args, **kwargs)]

    events = asyncio.run(collect())
    assert "".join(e.text for e in events) == events[-1].response.text
    return events[-1].response


@pytest.fixture(params=[_complete, _acomplete, _stream, _astream], ids=lambda f: f.__name__[1:])
def ask(request):
    return request.param


def _is_stream(ask):
    return ask in (_stream, _astream)


def test_text(vendor, server, build, ask):
    server.reply(200, *vendor.reply(["Hello there"], "stop", _is_stream(ask)))
    response = ask(build(), "Hi", system="Be nice", max_tokens=50, stop=["END"])
    assert (response.text, response.stop_reason) == ("Hello there", "stop")
    assert (response.provider, response.model) == (vendor.name, vendor.model)
    usage = response.usage
    assert (usage.input_tokens, usage.cache_read_tokens, usage.output_tokens) == (10, 3, 5)
    sent = str(server.body)
    assert all(text in sent for text in ("Hi", "Be nice", "50", "END"))


def test_tool_calls(vendor, server, build, ask):
    server.reply(200, *vendor.reply(["Looking", *CALLS], "tool_use", _is_stream(ask)))
    response = ask(build(), "Find pets", tools=[SEARCH])
    assert response.stop_reason == "tool_use"
    assert [c.arguments for c in response.tool_calls] == [{"q": "cats"}, {"q": "dogs"}]
    assert len({c.id for c in response.tool_calls}) == 2
    assert "Search the web." in str(server.body)


def test_tool_calls_cut_short_are_not_returned(vendor, server, build, ask):
    server.reply(200, *vendor.reply(["Looking", CALLS[0]], "max_tokens", _is_stream(ask)))
    response = ask(build(), "Find pets", tools=[SEARCH])
    assert (response.stop_reason, response.tool_calls) == ("max_tokens", [])
    assert response.to_message().native is None


def test_tool_results_go_back_together(vendor, server, build):
    server.reply(200, *vendor.reply(CALLS, "tool_use", False))
    server.reply(200, *vendor.reply(["Done"], "stop", False))
    llm = build()
    messages = [Message.user("Find pets")]
    first = llm.complete(messages, tools=[SEARCH])
    messages.append(first.to_message())
    messages += [Message.tool(call, f"result {call.arguments['q']}") for call in first.tool_calls]
    assert llm.complete(messages, tools=[SEARCH]).text == "Done"

    turns = server.body.get("messages") or server.body["contents"]
    results = 2 if vendor.name == "openai" else 1
    assert len(turns) == 2 + results
    assert "result cats" in str(turns[2:]) and "result dogs" in str(turns[2:])


def test_a_conversation_can_move_between_vendors(vendor, server, build):
    """As happens with fallback: another vendor's native content must be ignored."""
    call = ToolCall(id="call_1", name="search", arguments={"q": "cats"})
    history = [
        Message.user("Find pets"),
        Message(
            role="assistant",
            tool_calls=[call],
            native={"provider": "someone-else", "content": "private"},
        ),
        Message.tool(call, "broken", is_error=True),
    ]
    server.reply(200, *vendor.reply(["Sorry"], "stop", False))
    assert build().complete(history, tools=[SEARCH]).text == "Sorry"
    assert "private" not in str(server.body)
    assert "cats" in str(server.body) and "broken" in str(server.body)


def test_structured_output(vendor, server, build, ask):
    server.reply(200, *vendor.reply(['{"name": "Oslo"}'], "stop", _is_stream(ask)))
    assert ask(build(), "Capital?", output_schema=City).output == City(name="Oslo")
    assert "name" in str(server.body)


def test_structured_output_from_a_plain_schema(vendor, server, build):
    server.reply(200, *vendor.reply(['{"name": "Oslo"}'], "stop", False))
    output = build().complete("Capital?", output_schema=City.model_json_schema()).output
    assert output == {"name": "Oslo"}


@pytest.mark.parametrize(
    ("text", "stop"), [('{"nam', "max_tokens"), ('{"wrong": 1}', "stop"), ("I can't", "refusal")]
)
def test_unusable_structured_output_raises(vendor, server, build, text, stop):
    server.reply(200, *vendor.reply([text], stop, False))
    with pytest.raises(LLMOutputError):
        build().complete("Capital?", output_schema=City)


def test_refusal(vendor, server, build, ask):
    server.reply(200, *vendor.reply(["No."], "refusal", _is_stream(ask)))
    assert ask(build(), "Hi").stop_reason == "refusal"


def test_images_are_sent(vendor, server, build):
    server.reply(200, *vendor.reply(["A cat"], "stop", False))
    build().complete([Message.user("What?", [Image(media_type="image/png", data=b"picture")])])
    assert "cGljdHVyZQ==" in str(server.body)


def test_request_options_reach_the_vendor(vendor, server, build):
    options = {
        "anthropic": {"output_config": {"effort": "low"}},
        "openai": {"temperature": 0.25},
        "gemini": {"temperature": 0.25},
        "bedrock": {"inferenceConfig": {"temperature": 0.25}},
    }[vendor.name]
    server.reply(200, *vendor.reply(['{"name": "Oslo"}'], "stop", False))
    llm = build(request_options=options, max_tokens=77)
    llm.complete("Hi", output_schema=City)
    sent = str(server.body)
    assert ("low" if vendor.name == "anthropic" else "0.25") in sent
    assert "77" in sent and "name" in sent  # combined with, not replaced


@pytest.mark.parametrize("status", [429, 500, 503])
def test_temporary_failures(vendor, server, build, ask, status):
    server.reply(status, *vendor.error())
    if vendor.name == "bedrock":
        code = {429: "ThrottlingException", 500: "InternalServerException"}
        server.replies.clear()
        body = (
            b'{"__type": "%s", "message": "nope"}'
            % code.get(status, "ServiceUnavailableException").encode()
        )
        server.reply(status, "application/json", body)
    with pytest.raises(LLMUnavailableError) as error:
        ask(build(), "Hi")
    assert error.value.__cause__ is not None


@pytest.mark.parametrize("status", [400, 401, 404])
def test_permanent_failures(vendor, server, build, ask, status):
    server.reply(status, *vendor.error("invalid_request_error"))
    with pytest.raises(LLMRequestError):
        ask(build(), "Hi")


def test_connection_failure_is_temporary(vendor, build, server, ask):
    server.close()
    with pytest.raises(LLMUnavailableError):
        ask(build(), "Hi")


def test_the_sdk_retries(vendor, server, build):
    server.reply(503, *vendor.error())
    server.reply(200, *vendor.reply(["Hello"], "stop", False))
    assert build(max_retries=1).complete("Hi").text == "Hello"
    assert len(server.requests) == 2
