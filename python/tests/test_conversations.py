import asyncio
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentcrux import (
    ConfigError,
    ConversationConflictError,
    ConversationsLayerConfig,
    Message,
    ToolCall,
    UnknownProviderError,
    get_conversation_provider,
    run_tools,
)
from agentcrux.llm import Image, MockLLMProvider, NativeContent
from agentcrux.tools import MockToolProvider


@pytest.fixture(params=["sqlite", "in_memory"])
def chats(request, tmp_path):
    return get_conversation_provider(
        ConversationsLayerConfig(provider=request.param, path=tmp_path / "chats.db")
    )


@pytest.fixture
def path(tmp_path):
    return tmp_path / "chats.db"


def open_file(path):
    return get_conversation_provider(ConversationsLayerConfig(path=path))


def user(*texts):
    return [Message.user(text) for text in texts]


def wait_for_clock():
    # Some systems, such as Windows, update the clock only every few milliseconds.
    start = datetime.now(UTC)
    while datetime.now(UTC) <= start:
        pass


EVERY_KIND = [
    Message.user("Hi ☃", [Image(media_type="image/png", data=b"\x89PNG\xff\x00")]),
    Message(
        role="assistant",
        tool_calls=[ToolCall(id="1", name="x", arguments={"a": [1, None, "b"]})],
        native=NativeContent(provider="bedrock", content=[{"data": b"\xff\x01", "n": {"k": 1}}]),
    ),
    Message(role="tool", content="no", tool_call_id="1", is_error=True),
]


def test_a_new_conversation_is_empty_and_not_stored(chats):
    chat = chats.load("a")
    assert (chat.id, chat.messages, chat.version) == ("a", [], 0)
    assert chats.recent() == []


def test_every_kind_of_message_survives(chats):
    chat = chats.load("a")
    chats.save(chat, EVERY_KIND)
    assert chat.messages == chats.load("a").messages == EVERY_KIND


def test_a_chat_with_tools_can_be_continued(chats):
    for question in ("one", "two"):
        llm = MockLLMProvider(replies=[ToolCall(id="1", name="x", arguments={}), "ok"])
        chat = chats.load("a")
        messages = [*chat.messages, Message.user(question)]
        chats.save(chat, run_tools(llm, messages, MockToolProvider({"x": 1})).messages)
    saved = chats.load("a")
    assert [m.role for m in saved.messages] == ["user", "assistant", "tool", "assistant"] * 2
    assert saved.version == 2


def test_saving_again_replaces_what_changed(chats):
    chat = chats.load("a")
    chats.save(chat, user("1", "2", "3"))
    for texts in (("1", "2", "3", "4"), ("1", "x"), (), ("new",)):
        chats.save(chat, user(*texts))
        assert chats.load("a").messages == chat.messages == user(*texts)


def test_a_conflict_is_reported_and_loses_nothing(chats):
    first, second = chats.load("a"), chats.load("a")
    chats.save(first, user("first"))
    with pytest.raises(ConversationConflictError):
        chats.save(second, user("second"))
    assert second.version == 0
    assert chats.load("a").messages == user("first")

    chats.delete("a")
    with pytest.raises(ConversationConflictError):
        chats.save(first, user("again"))
    assert chats.recent() == []


def test_changing_a_loaded_chat_does_not_change_the_saved_one(chats):
    messages = user("1")
    chat = chats.load("a")
    chats.save(chat, messages)
    messages[0].content = "changed"
    chat.messages.append(Message.user("2"))
    chats.load("a").messages.clear()
    assert chats.load("a").messages == user("1")


def test_recent_and_delete(chats):
    for id in ("a", "b", "c"):
        chats.save(chats.load(id), user("1", "2"))
        wait_for_clock()
    chats.save(chats.load("a"), user("1"))
    assert [(c.id, c.message_count) for c in chats.recent()] == [("a", 1), ("c", 2), ("b", 2)]
    assert [c.id for c in chats.recent(2)] == ["a", "c"]
    assert chats.recent(0) == []
    newest = chats.recent()[0]
    assert newest.created_at < newest.updated_at and newest.updated_at.tzinfo
    assert chats.delete("a") is True and chats.delete("a") is False
    assert chats.load("a").messages == []
    assert len(chats.recent()) == 2


def test_ids_can_be_any_text(chats):
    for id in ("", "a'; DROP TABLE messages; --", "../☃"):
        chats.save(chats.load(id), user(id))
        assert chats.load(id).messages == user(id)


def test_async(chats):
    async def main():
        chat = await chats.aload("a")
        await chats.asave(chat, user("1"))
        assert [c.id for c in await chats.arecent()] == ["a"]
        assert (await chats.aload("a")).messages == user("1")
        assert await chats.adelete("a")

    asyncio.run(main())


def test_threads_never_lose_a_message(chats):
    def add(number):
        while True:
            chat = chats.load("a")
            try:
                return chats.save(chat, [*chat.messages, Message.user(str(number))])
            except ConversationConflictError:
                pass

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(add, range(40)))
    assert sorted(int(m.content) for m in chats.load("a").messages) == list(range(40))


def test_a_file_is_kept_between_programs(path):
    code = (
        "import sys; from agentcrux import *\n"
        "c = get_conversation_provider(ConversationsLayerConfig(path=sys.argv[1]))\n"
        "chat = c.load('a'); c.save(chat, [*chat.messages, Message.user('hi')])"
    )
    for _ in range(2):
        subprocess.run([sys.executable, "-c", code, str(path)], check=True)
    assert open_file(path).load("a").messages == user("hi", "hi")


def test_programs_can_create_the_file_at_the_same_time(path):
    with ThreadPoolExecutor(8) as pool:
        for chats in pool.map(lambda _: open_file(path), range(16)):
            assert chats.recent() == []


@pytest.mark.skipif(os.name == "nt", reason="Windows has no Unix permissions")
def test_only_the_user_can_read_the_file(path):
    open_file(path)
    assert path.stat().st_mode & 0o777 == 0o600


def test_other_files_are_left_alone(path):
    path.write_text("my notes, which are long enough to look like a file header" * 20)
    before = path.read_bytes()
    with pytest.raises(ConfigError):
        open_file(path)
    assert path.read_bytes() == before


def test_other_databases_are_left_alone(path):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE mine (x)")
    db.close()
    with pytest.raises(ConfigError, match="left alone"):
        open_file(path)
    db = sqlite3.connect(path)
    assert db.execute("SELECT name FROM sqlite_master").fetchall() == [("mine",)]
    db.close()


def test_bad_settings(tmp_path):
    for bad in (":memory:", tmp_path / "missing" / "chats.db", tmp_path):
        with pytest.raises(ConfigError):
            open_file(bad)
    with pytest.raises(UnknownProviderError):
        get_conversation_provider(ConversationsLayerConfig(provider="nope"))


def test_the_example_remembers(tmp_path):
    example = Path(__file__).parent.parent / "examples" / "saved_chat.py"
    for question in ("one", "two"):
        command = [sys.executable, str(example), question]
        result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
    assert "user: one" in result.stdout and "user: two" in result.stdout
