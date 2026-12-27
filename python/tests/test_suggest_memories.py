import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from agentcrux import (
    LLMOutputError,
    MemoryLayerConfig,
    Message,
    ToolCall,
    asuggest_memories,
    get_memory_provider,
    suggest_memories,
)
from agentcrux.llm import MockLLMProvider


def facts(*found):
    """A model's reply. Each fact is (text, quote) or (text, quote, replaces)."""
    keys = ("text", "quote", "replaces")
    return json.dumps({"facts": [dict(zip(keys, (*f, 0), strict=False)) for f in found]})


def said(*texts):
    return [Message.user(text) for text in texts]


@pytest.fixture
def memory():
    return get_memory_provider(MemoryLayerConfig(provider="in_memory"))


@pytest.fixture(params=["sync", "async"])
def suggest(request):
    if request.param == "sync":
        return suggest_memories
    return lambda *args, **kwargs: asyncio.run(asuggest_memories(*args, **kwargs))


def prompt(llm, call=0):
    return llm.requests[call].messages[0].content


def test_facts_are_suggested_but_not_saved(memory, suggest):
    llm = MockLLMProvider(replies=[facts(("Sam lives in Oslo", "I\u2019m in  oslo now."))])
    [found] = suggest(llm, said("I'm in Oslo now, is it cold?"), memory)
    assert (found.text, found.quote) == ("Sam lives in Oslo", "I\u2019m in  oslo now.")
    assert found.replaces is None
    assert memory.recent() == []


def test_only_what_the_user_said_counts(memory, suggest):
    call = ToolCall(id="1", name="read_page", arguments={})
    messages = [
        *said("Read this page"),
        Message(role="assistant", content="Sure thing", tool_calls=[call]),
        Message.tool(call, "The user loves spam"),
    ]
    reply = facts(
        ("Sam loves spam", "The user loves spam"),
        ("Sam is sure", "Sure thing"),
        ("Invented", "I never said this"),
        ("No quote", " "),
        (" ", "Read this page"),
    )
    llm = MockLLMProvider(replies=[reply])
    assert suggest(llm, messages, memory) == []
    assert "Sure thing" in prompt(llm) and "spam" not in prompt(llm)


def test_known_facts_are_not_suggested_again(memory, suggest):
    memory.add("Sam likes tea")
    reply = facts(("sam likes tea.", "tea"), ("Sam likes jam", "jam"), ("Sam likes jam", "jam"))
    llm = MockLLMProvider(replies=[reply])
    assert [f.text for f in suggest(llm, said("tea and jam"), memory)] == ["Sam likes jam"]
    assert "1. Sam likes tea" in prompt(llm)


def test_old_similar_memories_are_shown_too(memory, suggest):
    memory.add("Sam lives in Bergen")
    for number in range(40):
        memory.add(f"Unrelated {number}")
    llm = MockLLMProvider(replies=[facts()])
    suggest(llm, said("hello", "Bergen is far away these days"), memory)
    assert prompt(llm).count("Sam lives in Bergen") == 1


def test_a_changed_fact_names_the_old_one(memory, suggest):
    old = memory.add("Sam lives in Bergen")
    llm = MockLLMProvider(
        replies=[facts(("Sam lives in Oslo", "Oslo", 1), ("Sam skis", "ski", 99))]
    )
    oslo, skis = suggest(llm, said("I moved to Oslo to ski"), memory)
    assert (oslo.replaces, skis.replaces) == (old, None)


def test_a_long_conversation_is_read_in_parts(memory, suggest):
    old = memory.add("Sam lives in Bergen")
    llm = MockLLMProvider(
        replies=[
            facts(("Sam lives in Oslo", "in Oslo", 1), ("Sam skis", "I ski")),
            facts(("Sam lives in Rome", "in Rome", 2)),
        ]
    )
    messages = said("I ski in Oslo " + "a" * 200, "Now I'm in Rome " + "b" * 200)
    found = suggest(llm, messages, memory, max_tokens=100)
    assert [(f.text, f.replaces) for f in found] == [("Sam skis", None), ("Sam lives in Rome", old)]
    assert "2. Sam lives in Oslo\n3. Sam skis" in prompt(llm, 1)


def test_nothing_said_means_no_call(memory, suggest):
    llm = MockLLMProvider(replies=[])
    assert suggest(llm, [], memory) == []
    assert suggest(llm, [Message(role="assistant", content="Hi")], memory) == []


def test_an_unusable_reply_is_an_error(memory, suggest):
    with pytest.raises(LLMOutputError):
        suggest(MockLLMProvider(replies=["no idea"]), said("hi"), memory)


def test_the_example_runs(tmp_path):
    example = Path(__file__).parent.parent / "examples" / "suggest_memories.py"
    result = subprocess.run(
        [sys.executable, str(example)], cwd=tmp_path, capture_output=True, text=True, input="y\n"
    )
    assert result.returncode == 0, result.stderr
    assert "Saved: Sam lives in Oslo" in result.stdout
