import asyncio
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC
from pathlib import Path

import pytest

from agentcrux import (
    ConfigError,
    ConversationsLayerConfig,
    EmbeddingLayerConfig,
    LLMRequestError,
    LLMUnavailableError,
    MemoryLayerConfig,
    ObservabilityLayerConfig,
    ToolCall,
    UnknownProviderError,
    get_conversation_provider,
    get_memory_provider,
    get_observability_provider,
    memory_tools,
    run_tools,
)
from agentcrux.embedding import MockEmbeddingProvider
from agentcrux.llm import MockLLMProvider


@pytest.fixture(params=["sqlite", "in_memory"])
def memory(request, tmp_path):
    return get_memory_provider(
        MemoryLayerConfig(provider=request.param, path=tmp_path / "memories.db")
    )


@pytest.fixture
def path(tmp_path):
    return tmp_path / "memories.db"


def open_file(path):
    return get_memory_provider(MemoryLayerConfig(path=path))


def texts(memories):
    return [m.text for m in memories]


def test_add_recent_and_delete(memory):
    first = memory.add("  Sam likes tea \n", source="import")
    second = memory.add("Sam has a dog")
    assert (first.text, first.source, second.source) == ("Sam likes tea", "import", "user")
    assert first.created_at.tzinfo == UTC
    assert memory.recent() == [second, first]
    assert memory.recent(1) == [second] and memory.recent(0) == []
    assert memory.delete(second.id) is True and memory.delete(second.id) is False
    assert memory.recent() == [first] and memory.search("dog") == []
    assert memory.add("Sam has a cat").id > second.id  # an old id never means a new memory


def test_the_same_text_is_stored_once(memory):
    first = memory.add("Sam likes tea")
    assert memory.add(" Sam likes tea ", source="model") == first
    assert memory.recent() == memory.search("tea") == [first]


@pytest.mark.parametrize("text", ["", " \n"])
def test_blank_memories_are_refused(memory, text):
    with pytest.raises(ValueError, match="blank"):
        memory.add(text)


@pytest.mark.parametrize(
    ("query", "found"),
    [
        ("which units?", "Sam prefers metric units"),
        ("PREFERRING", "Sam prefers metric units"),
        ("cafe zurich", "Café Zürich is closed on Mondays"),
        ("公园在哪里", "今天天气很好，我们去公园散步"),
        ("公", "今天天气很好，我们去公园散步"),
        ("मौसम", "मौसम आज बहुत अच्छा है"),
        ("กาแฟ", "ฉันชอบกาแฟ"),
        ("what port, 5433?", "The database runs on port 5433"),
    ],
)
def test_search(memory, query, found):
    for text in (
        "Sam prefers metric units",
        "Café Zürich is closed on Mondays",
        "今天天气很好，我们去公园散步",
        "मौसम आज बहुत अच्छा है",
        "ฉันชอบกาแฟ",
        "The database runs on port 5433",
    ):
        memory.add(text)
    assert texts(memory.search(query)) == [found]


@pytest.mark.parametrize(
    "query", ["", "?!", '"', 'x" OR *', "NEAR(", "words:a", "-a", "x\0y", "公天"]
)
def test_odd_searches_find_nothing(memory, query):
    memory.add("今天公园")
    memory.add("Sam likes tea")
    assert memory.search(query) == []


def test_the_best_match_comes_first(memory):
    for text in ("the red car", "the blue car", "the red bus", "the tall tree", "the old house"):
        memory.add(text)
    assert texts(memory.search("where is the red bus"))[0] == "the red bus"
    assert len(memory.search("the")) == 5 and len(memory.search("the", 2)) == 2
    assert memory.search("the", 0) == []


def test_a_whole_text_can_be_searched_for(memory):
    memory.add("Sam likes tea")
    assert memory.search("tea " + " ".join(f"word{i}" for i in range(20_000)))


def test_async(memory):
    async def main():
        added = await memory.aadd("Sam likes tea", source="x")
        assert await memory.asearch("tea") == await memory.arecent() == [added]
        assert await memory.adelete(added.id)

    asyncio.run(main())


def test_threads(memory):
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: memory.add(f"fact {i % 20}"), range(60)))
    assert len(memory.recent()) == len(memory.search("fact", 50)) == 20


def test_a_file_is_kept(path):
    added = open_file(path).add("Sam likes tea")
    assert open_file(path).search("tea") == [added]


@pytest.mark.skipif(os.name == "nt", reason="Windows has no Unix permissions")
def test_only_the_user_can_read_the_file(path):
    open_file(path)
    assert path.stat().st_mode & 0o777 == 0o600


def test_other_databases_are_left_alone(path):
    get_conversation_provider(ConversationsLayerConfig(path=path))
    with pytest.raises(ConfigError, match="left alone"):
        open_file(path)
    db = sqlite3.connect(path)
    assert not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'memories'").fetchall()
    db.close()
    other = path.with_name("other.db")
    open_file(other)
    with pytest.raises(ConfigError, match="left alone"):
        get_conversation_provider(ConversationsLayerConfig(path=other))


def test_bad_settings(tmp_path):
    for bad in (":memory:", tmp_path / "missing" / "memories.db"):
        with pytest.raises(ConfigError):
            open_file(bad)
    with pytest.raises(UnknownProviderError):
        get_memory_provider(MemoryLayerConfig(provider="nope"))


def script(name, **arguments):
    return MockLLMProvider(replies=[ToolCall(id="1", name=name, arguments=arguments), "ok"])


def test_a_model_can_search(memory):
    memory.add("Sam likes tea")
    llm = script("search_memory", query="tea or coffee")
    result = run_tools(llm, "hi", memory_tools(memory, save="never")).messages[2]
    assert '"text":"Sam likes tea","source":"user","saved":"20' in result.content


def test_saving_needs_approval(memory):
    llm = script("save_memory", text="Sam likes tea")
    with pytest.raises(ConfigError, match="save_memory"):
        run_tools(llm, "hi", memory_tools(memory))
    run_tools(llm, "hi", memory_tools(memory), approve=lambda call: False)
    assert memory.recent() == []
    llm = script("save_memory", text="Sam likes tea")
    run_tools(llm, "hi", memory_tools(memory), approve=lambda call: True)
    assert [(m.text, m.source) for m in memory.recent()] == [("Sam likes tea", "model")]


def test_saving_can_be_always_or_never_allowed(memory):
    run_tools(script("save_memory", text="a"), "hi", memory_tools(memory, save="always"))
    run = run_tools(script("save_memory", text="b"), "hi", memory_tools(memory, save="never"))
    assert "no tool named" in run.messages[2].content
    assert texts(memory.recent()) == ["a"]
    with pytest.raises(ConfigError):
        memory_tools(memory, save="sometimes")


def test_the_example_runs(tmp_path):
    example = Path(__file__).parent.parent / "examples" / "memory.py"
    command = [sys.executable, str(example), "Hello"]
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, stdin=subprocess.DEVNULL
    )
    assert result.returncode == 0, result.stderr
    assert "You said: Hello" in result.stdout


MOCK = EmbeddingLayerConfig(provider="mock")


class Synonyms(MockEmbeddingProvider):
    """Knows that some words mean the same."""

    def _embed(self, texts, query):
        same = {"metres": "units", "feet": "units"}
        return super()._embed([" ".join(same.get(w, w) for w in t.split()) for t in texts], query)


@pytest.fixture(params=["sqlite", "in_memory"])
def by_meaning(request, tmp_path):
    config = MemoryLayerConfig(provider=request.param, path=tmp_path / "memories.db")
    embedding = Synonyms()
    memory = get_memory_provider(config, embedding=embedding)
    memory.calls = embedding.calls
    return memory


def test_search_by_meaning(by_meaning, memory):
    for each in (by_meaning, memory):
        each.add("Sam prefers metric units")
        each.add("The deploy failed")
    assert (by_meaning.by_meaning, memory.by_meaning) == (True, False)
    assert texts(memory.search("metres or feet")) == []
    assert texts(by_meaning.search("metres or feet", 1)) == ["Sam prefers metric units"]
    assert len(by_meaning.search("nothing like it")) == 2
    assert by_meaning.search(" ") == by_meaning.search("deploy", 0) == []


def test_each_memory_is_embedded_once(by_meaning):
    by_meaning.add("a")
    by_meaning.add("b")
    assert by_meaning.calls == []
    by_meaning.search("a")
    by_meaning.add("c")
    by_meaning.search("a")
    assert by_meaning.calls == [["a", "b"], ["a"], ["c"], ["a"]]


def test_long_memories_are_shortened_for_the_model(by_meaning):
    by_meaning.add("tea " * 5000)
    assert len(by_meaning.search("tea " * 5000)) == 1
    assert all(len(text) <= 6000 for call in by_meaning.calls for text in call)


def test_shared_words_decide_between_equals(tmp_path):
    class Blind(MockEmbeddingProvider):
        def _vector(self, words):
            return [1.0, 0.0]

    memory = get_memory_provider(MemoryLayerConfig(provider="in_memory"), embedding=Blind())
    for number in range(1000, 1020):
        memory.add(f"Ticket OPS-{number}")
    assert texts(memory.search("OPS-1007", 1)) == ["Ticket OPS-1007"]
    assert texts(memory.search("?", 1)) == ["Ticket OPS-1019"]


def test_a_file_can_start_and_stop_using_meaning(path):
    open_file(path).add("Sam likes tea")
    config = MemoryLayerConfig(path=path, embedding=MOCK)
    assert texts(get_memory_provider(config).search("coffee")) == ["Sam likes tea"]
    plain = open_file(path)
    assert plain.search("coffee") == []
    assert plain.delete(1)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT count(*) FROM memory_vectors").fetchone() == (0,)
    db.close()


def test_a_new_model_makes_new_vectors(path):
    for dimensions in (8, 16):
        embedding = MockEmbeddingProvider(
            EmbeddingLayerConfig(provider="mock", dimensions=dimensions)
        )
        memory = get_memory_provider(MemoryLayerConfig(path=path), embedding=embedding)
        memory.add("tea")
        assert texts(memory.search("tea")) == ["tea"]
        assert embedding.calls == [["tea"], ["tea"]]


def test_a_memory_deleted_during_the_call_is_left_out(path):
    class Slow(MockEmbeddingProvider):
        def _embed(self, texts, query):
            open_file(path).delete(1)
            return super()._embed(texts, query)

    memory = get_memory_provider(MemoryLayerConfig(path=path), embedding=Slow())
    memory.add("a")
    memory.add("b")
    assert texts(memory.search("a")) == ["b"]


def test_search_falls_back_to_words(caplog):
    class Broken(MockEmbeddingProvider):
        error = LLMUnavailableError("mock: down")

        def _embed(self, texts, query):
            raise self.error

    memory = get_memory_provider(
        MemoryLayerConfig(provider="in_memory"),
        embedding=Broken(),
        observability=get_observability_provider(ObservabilityLayerConfig(provider="stdlib")),
    )
    memory.add("Sam likes tea")
    assert texts(memory.search("tea")) == ["Sam likes tea"]
    assert "memory.searched_by_word_only" in caplog.text
    Broken.error = LLMRequestError("mock: no such model")
    with pytest.raises(LLMRequestError):
        memory.search("tea")


def test_threads_searching_by_meaning(by_meaning):
    def work(number):
        by_meaning.add(f"fact {number}")
        return texts(by_meaning.search(f"fact {number}", 1))

    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(work, range(24))) == [[f"fact {number}"] for number in range(24)]


def test_the_model_is_told_how_search_works(memory, by_meaning):
    def described(memory):
        spec = memory_tools(memory)[0].input_schema
        assert "{query}" not in str(spec)
        return "by word" in str(spec)

    assert described(memory) and not described(by_meaning)
