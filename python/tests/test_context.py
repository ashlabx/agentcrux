import asyncio
import subprocess
import sys
from pathlib import Path

import pytest

from agentcrux import (
    ConfigError,
    ContextLayerConfig,
    ConversationsLayerConfig,
    Image,
    LLMLayerConfig,
    LLMOutputError,
    LLMResponse,
    LLMUnavailableError,
    Message,
    MetricsLayerConfig,
    Pricing,
    ToolCall,
    UnknownProviderError,
    Usage,
    arun_tools,
    astream_tools,
    get_context_provider,
    get_conversation_provider,
    get_metrics_provider,
    run_tools,
    stream_tools,
    tool,
)
from agentcrux.context import DropContextProvider, SummarizeContextProvider
from agentcrux.context.base import message_tokens, text_tokens
from agentcrux.llm import Cut, MockLLMProvider, NativeContent
from agentcrux.llm.base import sent_messages


def said(role, name, size=300):
    return Message(role=role, content=name.ljust(size))


def chat(turns, size=300):
    """Messages of about 100 tokens each: q0, a0, q1, a1, ... and a last question."""
    messages = []
    for i in range(turns):
        messages += [said("user", f"q{i}", size), said("assistant", f"a{i}", size)]
    return [*messages, said("user", f"q{turns}", size)]


def names(messages):
    return [m.content.split("\n")[0].rstrip() for m in messages]


def sent(messages):
    """What a model is really sent, seen from its side."""
    llm = MockLLMProvider()
    llm.complete(messages)
    return llm.requests[0].messages


def call(id, name="big"):
    return ToolCall(id=id, name=name, arguments={})


@tool
def big() -> str:
    """Return a lot."""
    return "r" * 600


LEFT_OUT = "[Earlier messages were left out to save space.]"


def test_a_short_chat_is_left_alone():
    messages = chat(3)
    trimmed = DropContextProvider(10_000).trim(messages)
    assert trimmed.messages == messages
    assert trimmed.responses == []


def test_whole_turns_are_kept_and_nothing_is_lost():
    messages = chat(10)
    original = [m.model_copy(deep=True) for m in messages]
    result = DropContextProvider(1_000).trim(messages).messages
    assert names(sent(result)) == [LEFT_OUT, "q9", "a9", "q10"]
    assert messages == original
    assert [m.model_copy(update={"cut": None}) for m in result] == original


def test_a_trim_lasts_until_the_chat_is_too_long_again():
    context = DropContextProvider(1_000)
    messages, cuts = [], []
    for i in range(20):
        messages = context.trim([*messages, said("user", f"q{i}")]).messages
        assert sum(map(message_tokens, sent(messages))) <= 1_000
        cuts.append(sum(m.cut is not None for m in messages))
        messages = [*messages, said("assistant", f"a{i}")]
    # Each prompt starts like the one before it, except after one of a few trims.
    assert 3 <= cuts[-1] <= 8
    assert context.trim(messages[:-1]).messages == messages[:-1]


def test_system_and_tools_count():
    messages = chat(3)
    context = DropContextProvider(1_000)
    assert context.trim(messages).messages == messages
    assert context.trim(messages, system="s" * 1_500).messages != messages
    assert context.trim(messages, tools=[big.definition()] * 20).messages != messages


@pytest.mark.parametrize(
    ("text", "real"),  # as counted by Claude Opus 5.6
    [
        ("今天天气很好，我们打算去公园散步。" * 60, 1021),
        ("Heute ist das Wetter schön und wir gehen im Park spazieren. " * 60, 1561),
        ('<div class="row"><a href="/item/1">View item</a></div>\n' * 120, 2760),
    ],
)
def test_sizes_are_about_right(text, real):
    assert 0.75 < text_tokens(text) / real < 1.25


def test_images_count():
    photo = Message.user("look", [Image(media_type="image/png", data=b"x")])
    messages = [photo, said("assistant", "a0"), said("user", "q1")]
    assert names(sent(DropContextProvider(1_000).trim(messages).messages))[1:] == ["q1"]


def test_one_message_that_is_too_long_is_still_sent():
    metrics = get_metrics_provider(MetricsLayerConfig(provider="in_memory"))
    context = DropContextProvider(100, metrics=metrics)
    only = [said("user", "q", 9_000)]
    assert context.trim(only).messages == only
    assert metrics.snapshot()["counters"] == {}
    assert names(sent(context.trim([*chat(1)[:2], *only]).messages)) == [LEFT_OUT, "q"]


def turn(rounds):
    messages = [*chat(2)[:4], said("user", "question")]
    for i in range(rounds):
        messages.append(Message(role="assistant", tool_calls=[call(f"{i}a"), call(f"{i}b")]))
        messages += [Message.tool(call(f"{i}{x}"), "r" * 300) for x in "ab"]
    return messages


def test_a_long_turn_keeps_its_question_and_latest_calls():
    result = DropContextProvider(1_000).trim(turn(6)).messages
    seen = sent(result)
    assert names(seen)[:2] == [LEFT_OUT, "question"]
    assert seen[2].role == "assistant"
    asked = [c.id for m in seen for c in m.tool_calls]
    answered = [m.tool_call_id for m in seen if m.role == "tool"]
    assert asked == answered and asked[-1] == "5b" and "0a" not in asked


@pytest.mark.parametrize("rounds", range(8))
@pytest.mark.parametrize("limit", [10, 400, 700, 1_500])
def test_calls_and_results_always_stay_together(rounds, limit):
    seen = sent(DropContextProvider(limit).trim(turn(rounds)).messages)
    asked = [c.id for m in seen for c in m.tool_calls]
    assert asked == [m.tool_call_id for m in seen if m.role == "tool"]
    assert seen[0].role == "user" and "question" in names(seen)


THINKING = {
    "anthropic": ({"type": "thinking", "thinking": "", "signature": "x"}, {"type": "text"}),
    "bedrock": ({"reasoningContent": {}}, {"text": "hi"}),
}


@pytest.mark.parametrize("vendor", THINKING)
def test_only_thinking_from_before_the_cut_is_left_out(vendor):
    thinking, text = THINKING[vendor]

    def reply(*blocks):
        native = NativeContent(provider=vendor, content=list(blocks))
        return Message(role="assistant", content="a", native=native)

    messages = [
        *chat(3)[:-1],
        Message.user("x"),
        reply(thinking, text),
        Message.user("y"),
        Message(role="assistant", native=NativeContent(provider=vendor, content=[thinking])),
        Message.user("z"),
    ]
    result = DropContextProvider(400).trim(messages).messages
    result += [reply(thinking, text), Message.user("more")]
    seen = sent(result)
    assert [m.content for m in seen][-6:] == ["x", "a", "y", "z", "a", "more"]
    assert seen[-5].native.content == [text]
    assert seen[-2].native.content == [thinking, text]
    assert result[-6].native.content == [thinking, text]  # still there to be saved


def test_gemini_keeps_its_signatures():
    native = NativeContent(provider="gemini", content={"parts": [{"thought_signature": "x"}]})
    messages = [*chat(5), Message(role="assistant", content="a", native=native), Message.user("z")]
    assert sent(DropContextProvider(600).trim(messages).messages)[-2].native == native


def test_a_summary_replaces_what_was_left_out():
    llm = MockLLMProvider(replies=["first summary", "second summary"])
    context = SummarizeContextProvider(4_000, llm=llm)
    trimmed = context.trim(chat(5, 1_200))
    seen = sent(trimmed.messages)
    assert seen[0].content.endswith("\n\nfirst summary")
    assert names(seen)[-1] == "q5"
    assert [r.text for r in trimmed.responses] == ["first summary"]
    asked = llm.requests[0].messages[0].content
    assert "q0" in asked and "a3" in asked and "q5" not in asked

    again = context.trim([*trimmed.messages, *chat(4, 1_200)[1:]])
    assert sent(again.messages)[0].content.endswith("\n\nsecond summary")
    asked = llm.requests[1].messages[0].content
    assert "first summary" in asked and "[Earlier" not in asked


def test_a_very_long_chat_is_summarized_in_pieces():
    llm = MockLLMProvider(replies=[f"summary {i}" for i in range(100)])
    messages = [said("user", "start", 20_000), *chat(30)]
    trimmed = SummarizeContextProvider(1_000, llm=llm).trim(messages)
    assert len(trimmed.responses) > 5
    assert sent(trimmed.messages)[0].content.endswith(trimmed.responses[-1].text)
    prompts = [r.messages[0].content for r in llm.requests]
    assert all(text_tokens(p) <= 1_000 for p in prompts)
    assert all(f"q{i} " in "".join(prompts) for i in range(27))
    assert all(f"summary {i}" in prompts[i + 1] for i in range(len(prompts) - 1))


def test_tool_calls_and_images_are_described_to_the_summarizer():
    llm = MockLLMProvider()
    messages = [
        Message.user("look", [Image(media_type="image/png", data=b"x")]),
        Message(role="assistant", tool_calls=[ToolCall(id="1", name="find", arguments={"q": "é"})]),
        Message.tool(call("1"), "start" + "x" * 50_000 + "end", is_error=True),
        *chat(1),
    ]
    SummarizeContextProvider(12_000, llm=llm).trim(messages)
    asked = llm.requests[0].messages[0].content
    assert "(an image)" in asked and '(called find with {"q": "é"})' in asked
    assert "[tool error]\nstart" in asked and "xend" in asked and "[...]" in asked


@pytest.mark.parametrize(
    "reply",
    ["", LLMUnavailableError("down"), LLMResponse(text="half", stop_reason="max_tokens")],
)
def test_a_failed_summary_is_reported(reply):
    context = SummarizeContextProvider(1_000, llm=MockLLMProvider(replies=[reply]))
    with pytest.raises((LLMOutputError, LLMUnavailableError)):
        context.trim(chat(10))


def test_switching_to_drop_keeps_the_last_summary():
    llm = MockLLMProvider(replies=["the summary"])
    messages = SummarizeContextProvider(4_000, llm=llm).trim(chat(5, 1_200)).messages
    messages = DropContextProvider(4_000).trim([*messages, *chat(5, 1_200)[1:]]).messages
    assert sent(messages)[0].content.endswith("the summary")


def scripted(rounds):
    replies = [call(str(i)) for i in range(rounds)]
    return MockLLMProvider(
        LLMLayerConfig(provider="mock", pricing=Pricing(input=1, output=1)),
        replies=[*replies, "done"],
    )


def run_sync(llm, **options):
    return run_tools(llm, "question", [big], **options)


def run_stream(llm, **options):
    return list(stream_tools(llm, "question", [big], **options))[-1].run


def run_async(llm, **options):
    return asyncio.run(arun_tools(llm, "question", [big], **options))


def run_async_stream(llm, **options):
    async def main():
        return [e async for e in astream_tools(llm, "question", [big], **options)][-1].run

    return asyncio.run(main())


RUNNERS = [run_sync, run_stream, run_async, run_async_stream]


@pytest.mark.parametrize("run", RUNNERS)
def test_a_long_run_is_trimmed_between_rounds(run):
    llm = scripted(9)
    metrics = get_metrics_provider(MetricsLayerConfig(provider="in_memory"))
    result = run(llm, context=ContextLayerConfig(max_tokens=1_200), metrics=metrics)
    assert result.text == "done" and result.rounds == 10
    assert len(result.messages) == 20
    for request in llm.requests:
        assert sum(map(message_tokens, request.messages)) <= 1_200
        assert "question" in names(request.messages)
    assert metrics.snapshot()["counters"]["context.trims"]


@pytest.mark.parametrize("run", RUNNERS)
def test_summaries_are_paid_for_but_are_not_rounds(run):
    llm = scripted(9)
    writer = MockLLMProvider(
        replies=[
            LLMResponse(text="s", stop_reason="stop", usage=Usage(input_tokens=1_000_000))
            for _ in range(20)
        ]
    )
    context = SummarizeContextProvider(1_200, llm=writer)
    result = run(llm, context=context)
    assert result.rounds == 10 and writer.requests
    assert result.usage.input_tokens >= 1_000_000 * len(writer.requests)
    assert llm.requests[-1].messages[0].content.endswith("\n\ns")


def test_the_same_model_writes_summaries_by_default():
    llm = MockLLMProvider(replies=["the summary", "done"])
    config = ContextLayerConfig(provider="summarize", max_tokens=4_000)
    result = run_tools(llm, chat(5, 1_200), [big], context=config)
    assert result.text == "done" and result.rounds == 1
    assert llm.requests[0].tools is None and llm.requests[1].tools
    assert llm.requests[1].messages[0].content.endswith("the summary")


def test_a_saved_chat_stays_trimmed(tmp_path):
    config = ConversationsLayerConfig(path=tmp_path / "chats.db")
    chats = get_conversation_provider(config)
    messages = DropContextProvider(1_000).trim(chat(10)).messages
    chats.save(chats.load("a"), messages)
    loaded = get_conversation_provider(config).load("a").messages
    assert loaded == messages
    assert sent(loaded) == sent(messages) and len(sent(loaded)) == 4


def test_a_mark_survives_a_shortened_list():
    messages = [Message.user("a").model_copy(update={"cut": Cut(keep=50)}), Message.user("b")]
    assert names(sent_messages(messages)) == [LEFT_OUT, "a", "b"]


def test_settings():
    drop = get_context_provider(ContextLayerConfig(max_tokens=100))
    assert isinstance(drop, DropContextProvider) and drop.keep_tokens == 50
    assert get_context_provider(ContextLayerConfig(max_tokens=100, keep_tokens=9)).keep_tokens == 9
    other = ContextLayerConfig(
        provider="summarize", max_tokens=100, llm=LLMLayerConfig(provider="mock", model="small")
    )
    llm = MockLLMProvider()
    assert get_context_provider(other, llm=llm).llm.config.model == "small"
    with pytest.raises(ConfigError, match="needs an LLM"):
        get_context_provider(ContextLayerConfig(provider="summarize", max_tokens=100))
    for keep in (0, 100, 200):
        with pytest.raises(ConfigError, match="keep_tokens"):
            get_context_provider(ContextLayerConfig(max_tokens=100, keep_tokens=keep))
    with pytest.raises(UnknownProviderError):
        get_context_provider(ContextLayerConfig(provider="nope", max_tokens=100))


@pytest.mark.parametrize("how", ["drop", "summarize"])
def test_the_example_trims(how):
    example = Path(__file__).parent.parent / "examples" / "long_chat.py"
    result = subprocess.run([sys.executable, str(example), how], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "[trimmed: " in result.stdout
