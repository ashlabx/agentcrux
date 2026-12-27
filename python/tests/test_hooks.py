import asyncio
import inspect

import pytest

from agentcrux import (
    Call,
    ConfigError,
    ConversationsLayerConfig,
    DocumentError,
    KnowledgeLayerConfig,
    MemoryLayerConfig,
    Message,
    get_conversation_provider,
    get_knowledge_provider,
    get_memory_provider,
    knowledge_tools,
    memory_tools,
)
from agentcrux.conversations import ConversationProvider, HookedConversationProvider
from agentcrux.embedding import (
    EmbeddingProvider,
    HookedEmbeddingProvider,
    MockEmbeddingProvider,
)
from agentcrux.evaluation import HookedJudgeProvider, JudgeProvider, MockJudgeProvider
from agentcrux.knowledge import HookedKnowledgeProvider, KnowledgeProvider, Section
from agentcrux.memory import HookedMemoryProvider, MemoryProvider


def memory(**options):
    return get_memory_provider(MemoryLayerConfig(provider="in_memory"), **options)


def chats():
    return get_conversation_provider(ConversationsLayerConfig(provider="in_memory"))


def knowledge(**options):
    return get_knowledge_provider(KnowledgeLayerConfig(provider="in_memory"), **options)


class Log:
    def __init__(self):
        self.lines = []

    def before(self, call):
        self.lines.append(f"before {call.operation}")

    def after(self, call, result, error):
        self.lines.append(f"after {call.operation} {type(error or result).__name__}")


def _calls(path):
    message = [Message.user("hi")]
    return [
        (HookedMemoryProvider, memory(), "add", ("a",), {"source": "x"}),
        (HookedMemoryProvider, memory(), "search", ("a", 1), {}),
        (HookedMemoryProvider, memory(), "recent", (), {}),
        (HookedMemoryProvider, memory(), "delete", (1,), {}),
        (HookedConversationProvider, chats(), "load", ("a",), {}),
        (HookedConversationProvider, chats(), "save", (chats().load("a"), message), {}),
        (HookedConversationProvider, chats(), "recent", (), {}),
        (HookedConversationProvider, chats(), "delete", ("a",), {}),
        (HookedKnowledgeProvider, knowledge(), "add_file", (path / "a.txt",), {}),
        (HookedKnowledgeProvider, knowledge(), "add_folder", (path,), {}),
        (HookedKnowledgeProvider, knowledge(), "add_text", ("a",), {"source": "x"}),
        (HookedKnowledgeProvider, knowledge(), "search", ("a",), {}),
        (HookedKnowledgeProvider, knowledge(), "sources", (), {}),
        (HookedKnowledgeProvider, knowledge(), "remove", ("a",), {}),
        (HookedEmbeddingProvider, MockEmbeddingProvider(), "embed", (["a"],), {"query": True}),
        (HookedJudgeProvider, MockJudgeProvider(), "judge", ("q", "a", "r"), {}),
    ]


def test_every_method_runs_the_hooks(tmp_path):
    (tmp_path / "a.txt").write_text("a")
    for hooked, provider, name, args, kwargs in _calls(tmp_path):
        log = Log()
        wrapped = hooked(provider, before=log.before, after=log.after)
        result = getattr(wrapped, name)(*args, **kwargs)
        assert log.lines == [f"before {name}", f"after {name} {type(result).__name__}"]
    for hooked, provider, name, args, kwargs in _calls(tmp_path):
        log = Log()
        wrapped = hooked(provider, before=log.before, after=log.after)
        asyncio.run(getattr(wrapped, f"a{name}")(*args, **kwargs))
        assert [line.split()[1] for line in log.lines] == [name, name]


@pytest.mark.parametrize(
    ("base", "hooked"),
    [
        (MemoryProvider, HookedMemoryProvider),
        (ConversationProvider, HookedConversationProvider),
        (KnowledgeProvider, HookedKnowledgeProvider),
        (EmbeddingProvider, HookedEmbeddingProvider),
        (JudgeProvider, HookedJudgeProvider),
    ],
)
def test_no_method_is_forgotten(base, hooked):
    for name, method in inspect.getmembers(base, inspect.isfunction):
        if not name.startswith("_"):
            assert name in vars(hooked), name
            assert inspect.signature(vars(hooked)[name]) == inspect.signature(method), name


def test_before_can_change_or_stop_a_call():
    def before(call: Call):
        if "password" in call.arguments["text"]:
            raise PermissionError("no secrets")
        return call.replace(text=call.arguments["text"].replace("Sam", "S."))

    store = memory()
    wrapped = HookedMemoryProvider(store, before=before)
    assert wrapped.add("Sam likes tea").text == "S. likes tea"
    with pytest.raises(PermissionError):
        wrapped.add("my password is x")
    assert [m.text for m in store.recent()] == ["S. likes tea"]


def test_after_can_change_the_result_even_to_nothing():
    store = memory()
    store.add("tea")
    assert HookedMemoryProvider(store, after=lambda *_: []).search("tea") == []
    assert HookedMemoryProvider(store, after=lambda *_: None).search("tea") != []


@pytest.mark.parametrize("sync", [True, False])
def test_after_sees_errors(sync):
    seen = []
    wrapped = HookedMemoryProvider(memory(), after=lambda call, result, error: seen.append(error))
    with pytest.raises(ValueError):
        wrapped.add(" ") if sync else asyncio.run(wrapped.aadd(" "))
    assert isinstance(seen[0], ValueError)


def test_async_hooks():
    async def before(call):
        return call.replace(text="changed")

    async def after(call, result, error):
        return result.text

    wrapped = HookedMemoryProvider(memory(), before=before, after=after)
    assert asyncio.run(wrapped.aadd("a")) == "changed"
    with pytest.raises(ConfigError, match="async"):
        wrapped.add("a")


def test_private_data_can_be_kept_out_of_saved_chats():
    def before(call):
        if call.operation == "save":
            return call.replace(messages=[Message.user("[removed]")])

    store = chats()
    wrapped = HookedConversationProvider(store, before=before)
    chat = wrapped.load("a")
    wrapped.save(chat, [Message.user("secret")])
    assert [m.content for m in store.load("a").messages] == ["[removed]"]
    assert [m.content for m in chat.messages] == ["[removed]"]


def test_embedding_hooks_work_inside_memory():
    inner = MockEmbeddingProvider()
    embedding = HookedEmbeddingProvider(
        inner, before=lambda call: call.replace(texts=[t.upper() for t in call.arguments["texts"]])
    )
    assert embedding.id == inner.id
    store = HookedMemoryProvider(memory(embedding=embedding))
    assert store.by_meaning and not HookedMemoryProvider(memory()).by_meaning
    store.add("tea")
    assert len(store.search("nothing like it")) == 1
    assert inner.calls == [["TEA"], ["NOTHING LIKE IT"]]


def test_embedding_hooks_cannot_change_the_number_of_texts():
    embedding = HookedEmbeddingProvider(
        MockEmbeddingProvider(), before=lambda call: call.replace(texts=["one"])
    )
    with pytest.raises(ConfigError, match="2 texts into 1"):
        embedding.embed(["a", "b"])


def test_before_store_sees_the_text_of_documents(tmp_path):
    (tmp_path / "a.md").write_text("# Pay\nSam earns 900")
    (tmp_path / "b.txt").write_text("internal only")
    (tmp_path / "c.txt").write_text("blank me")

    def before_store(source, sections):
        if "internal" in sections[0].text:
            raise DocumentError("not allowed")
        if "blank" in sections[0].text:
            return []
        return [Section(s.text.replace("900", "[hidden]"), s.place) for s in sections]

    store = knowledge(before_store=before_store)
    result = store.add_folder(tmp_path)
    assert list(result.skipped.values()) == ["not allowed", "`before_store` left no text"]
    [found] = store.search("Sam earns 900")
    assert (found.text, found.place) == ("Sam earns [hidden]", "Pay")
    store.add_text("she earns 900", source="note")
    assert "900" not in str(store.search("earns"))
    with pytest.raises(DocumentError):
        store.add_text("internal", source="x")


def test_before_store_cannot_be_async():
    async def before_store(source, sections):
        return sections

    with pytest.raises(ConfigError):
        knowledge(before_store=before_store).add_text("a", source="x")


def test_model_tools_use_the_hooks():
    log = Log()
    tools = [
        *memory_tools(HookedMemoryProvider(memory(), before=log.before), save="always"),
        *knowledge_tools(HookedKnowledgeProvider(knowledge(), before=log.before)),
    ]
    for tool, argument in zip(tools, ("query", "text", "query"), strict=True):
        asyncio.run(tool.function(**{argument: "x"}))
    assert log.lines == ["before search", "before add", "before search"]
