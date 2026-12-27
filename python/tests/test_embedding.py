import asyncio
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from agentcrux import (
    ConfigError,
    EmbeddingLayerConfig,
    LLMOutputError,
    LLMRequestError,
    LLMUnavailableError,
    MetricsLayerConfig,
    MissingAPIKeyError,
    MissingDependencyError,
    ObservabilityLayerConfig,
    UnknownProviderError,
    get_embedding_provider,
    get_metrics_provider,
    get_observability_provider,
    similarity,
)
from agentcrux.embedding import MockEmbeddingProvider


def vector(text):
    """A recognizable vector that isn't of length 1."""
    return [3.0 * len(text), 4.0 * len(text), 0.0] if "x" not in text else [0.0, 0.0, 7.0]


UNIT = {"plain": [0.6, 0.8, 0.0], "x": [0.0, 0.0, 1.0]}


class OpenAI:
    name, model, tokens = "openai", "embed-1", 5

    @staticmethod
    def reply(body):
        data = [
            {"object": "embedding", "index": i, "embedding": vector(text)}
            for i, text in enumerate(body["input"])
        ]
        usage = {"prompt_tokens": 5, "total_tokens": 5}
        return {"object": "list", "data": data[::-1], "model": "embed-1", "usage": usage}

    @staticmethod
    def sent(server):
        return [text for _, _, body in server.requests for text in body["input"]]


class Gemini:
    name, model, tokens = "gemini", "gemini-embedding-2", None

    @staticmethod
    def reply(body):
        texts = [request["content"]["parts"][0]["text"] for request in body["requests"]]
        # The prefix has an x in it.
        return {"embeddings": [{"values": vector(text.split(": ")[-1])} for text in texts]}

    @staticmethod
    def sent(server):
        return [
            request["content"]["parts"][0]["text"].split(": ")[-1]
            for _, _, body in server.requests
            for request in body["requests"]
        ]


class Titan:
    name, model, tokens = "bedrock", "amazon.titan-embed-text-v2:0", 5

    @staticmethod
    def reply(body):
        return {"embedding": vector(body["inputText"]), "inputTextTokenCount": 5}

    @staticmethod
    def sent(server):
        return sorted(body["inputText"] for _, _, body in server.requests)


class Cohere:
    name, model, tokens = "bedrock", "us.cohere.embed-v4:0", None

    @staticmethod
    def reply(body):
        return {"embeddings": [vector(text) for text in body["texts"]]}

    @staticmethod
    def sent(server):
        return [text for _, _, body in server.requests for text in body["texts"]]


VENDORS = [OpenAI, Gemini, Titan, Cohere]


@pytest.fixture(params=VENDORS, ids=lambda vendor: vendor.__name__)
def vendor(request):
    return request.param


@pytest.fixture(autouse=True)
def credentials(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "k")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "k")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "k")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")


@pytest.fixture
def build(server):
    def build(vendor, *, telemetry=None, **config):
        config = {"max_retries": 0, "model": vendor.model, "base_url": server.url, **config}
        return get_embedding_provider(
            EmbeddingLayerConfig(provider=vendor.name, **config), **(telemetry or {})
        )

    return build


def answer(server, vendor, times=1, **headers):
    for _ in range(times):
        server.reply(
            200,
            "application/json",
            lambda body: json.dumps(vendor.reply(body)).encode(),
            **headers,
        )


def embed(provider, *args, **kwargs):
    return provider.embed(*args, **kwargs)


def aembed(provider, *args, **kwargs):
    return asyncio.run(provider.aembed(*args, **kwargs))


@pytest.mark.parametrize("run", [embed, aembed])
def test_each_text_gets_its_own_vector_in_order(vendor, build, server, run):
    count = 3 if vendor is Titan else 1
    answer(server, vendor, count)
    result = run(build(vendor), ["ab", "x", "abcd"])
    assert result.vectors == [
        pytest.approx(UNIT["plain"]),
        pytest.approx(UNIT["x"]),
        pytest.approx(UNIT["plain"]),
    ]
    assert result.model == vendor.model
    assert result.input_tokens == (vendor.tokens and vendor.tokens * count)
    assert vendor.sent(server) == ["ab", "abcd", "x"] if vendor is Titan else ["ab", "x", "abcd"]


@pytest.mark.parametrize("run", [embed, aembed])
@pytest.mark.parametrize(("status", "kind"), [(400, LLMRequestError), (429, LLMUnavailableError)])
def test_errors(vendor, build, server, run, status, kind):
    code = "ThrottlingException" if status == 429 else "ValidationException"
    body = json.dumps({"error": {"message": "nope", "code": status}, "message": "nope"}).encode()
    server.reply(status, "application/json", body, **{"x-amzn-errortype": code})
    with pytest.raises(kind, match=f"{vendor.name}: ") as caught:
        run(build(vendor), ["a"])
    assert caught.value.__cause__ is not None


def test_a_missing_vector_is_an_error(build, server):
    server.reply(200, "application/json", b'{"embeddings": [{"values": [1, 0]}]}')
    with pytest.raises(LLMOutputError, match="asked for 2 embeddings, but got 1"):
        build(Gemini).embed(["a", "b"])


def test_long_lists_are_split(build, server):
    answer(server, OpenAI, 3)
    texts = [str(i) for i in range(250)]
    result = build(OpenAI, price=2.0).embed(texts)
    assert [len(body["input"]) for _, _, body in server.requests] == [100, 100, 50]
    assert OpenAI.sent(server) == texts and len(result.vectors) == 250
    assert result.input_tokens == 15 and result.cost == pytest.approx(30 / 1_000_000)
    answer(server, Cohere, 2)
    build(Cohere).embed(texts[:97])
    assert [len(body["texts"]) for _, _, body in server.requests[3:]] == [96, 1]


def test_long_texts_are_sent_in_separate_requests(build, server):
    answer(server, OpenAI, 2)
    build(OpenAI).embed(["é" * 100_000, "é" * 100_000, "a"])
    assert [len(body["input"]) for _, _, body in server.requests] == [1, 2]


def test_openai_request(build, server):
    answer(server, OpenAI)
    build(OpenAI, dimensions=3, request_options={"user": "me"}).embed(["a"])
    assert server.requests[0][0] == "/embeddings"
    assert server.body == {
        "model": "embed-1",
        "input": ["a"],
        "encoding_format": "float",
        "dimensions": 3,
        "user": "me",
    }


def test_another_server_is_not_sent_the_openai_key(build, server, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    answer(server, OpenAI)
    build(OpenAI).embed(["a"])
    assert "secret" not in str(server.requests[0][1])


def test_gemini_marks_queries(build, server):
    answer(server, Gemini, 4)
    new, old = build(Gemini, dimensions=768), build(Gemini, model="gemini-embedding-001")
    for provider in (new, old):
        provider.embed(["a"])
        provider.embed(["a"], query=True)
    requests = [body["requests"][0] for _, _, body in server.requests]
    assert [r["content"]["parts"][0]["text"] for r in requests] == [
        "title: none | text: a",
        "task: search result | query: a",
        "a",
        "a",
    ]
    assert [r.get("taskType") for r in requests] == [
        None,
        None,
        "RETRIEVAL_DOCUMENT",
        "RETRIEVAL_QUERY",
    ]
    assert [r.get("outputDimensionality") for r in requests] == [768, 768, None, None]


def test_bedrock_requests(build, server):
    answer(server, Titan)
    build(Titan, dimensions=512).embed(["a"], query=True)
    assert server.body == {"inputText": "a", "dimensions": 512}
    answer(server, Cohere, 2, **{"x-amzn-bedrock-input-token-count": "9"})
    cohere = build(Cohere, dimensions=256, request_options={"truncate": "NONE"})
    assert cohere.embed(["a"]).input_tokens == 9
    body = {"texts": ["a"], "output_dimension": 256, "truncate": "NONE"}
    assert server.body == {**body, "input_type": "search_document"}
    cohere.embed(["a"], query=True)
    assert server.body == {**body, "input_type": "search_query"}


def test_cohere_vectors_by_type(build, server):
    server.reply(200, "application/json", b'{"embeddings": {"float": [[2, 0]]}}')
    assert build(Cohere).embed(["a"]).vectors == [[1, 0]]


def test_prefixes():
    config = EmbeddingLayerConfig(provider="mock", query_prefix="q: ", text_prefix="t: ")
    mock = MockEmbeddingProvider(config)
    mock.embed(["a"])
    mock.embed(["a"], query=True)
    assert mock.calls == [["t: a"], ["q: a"]]


@pytest.mark.parametrize("run", [embed, aembed])
def test_bad_input(run):
    mock = MockEmbeddingProvider()
    with pytest.raises(ValueError, match="blank"):
        run(mock, ["a", " "])
    with pytest.raises(TypeError, match="list"):
        run(mock, "a")
    assert run(mock, []).vectors == [] and mock.calls == []


def test_mock_compares_words():
    mock = MockEmbeddingProvider()
    a, b, c = mock.embed(["Sam likes tea", "sam LIKES coffee", "deploy failed"]).vectors
    assert similarity(a, a) == pytest.approx(1)
    assert similarity(a, b) > 0.5 > similarity(a, c)
    assert all(math.hypot(*v) == pytest.approx(1) for v in (a, b, c))
    small = MockEmbeddingProvider(EmbeddingLayerConfig(provider="mock", dimensions=8))
    assert len(small.embed(["?"]).vectors[0]) == 8


def test_vectors_of_different_sizes_cannot_be_compared():
    with pytest.raises(ValueError):
        similarity([1.0], [1.0, 0.0])


def test_telemetry(caplog):
    caplog.set_level("INFO")
    metrics = get_metrics_provider(MetricsLayerConfig(provider="in_memory"))
    observability = get_observability_provider(ObservabilityLayerConfig(provider="stdlib"))
    config = EmbeddingLayerConfig(provider="mock", model="m", price=1.0)
    get_embedding_provider(config, observability=observability, metrics=metrics).embed(
        ["secret words"]
    )
    counters = str(metrics.snapshot()["counters"])
    assert "embedding.calls" in counters and "embedding.input_tokens" in counters
    assert "embedding.call.end" in caplog.text and '"cost"' in caplog.text
    assert "secret" not in caplog.text


def test_settings(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY")
    for name in ("openai", "gemini"):
        with pytest.raises(MissingAPIKeyError):
            get_embedding_provider(EmbeddingLayerConfig(provider=name, model="m"))
    with pytest.raises(ConfigError, match="model is required"):
        get_embedding_provider(EmbeddingLayerConfig(provider="bedrock"))
    with pytest.raises(ConfigError, match="can't embed with"):
        get_embedding_provider(EmbeddingLayerConfig(provider="bedrock", model="amazon.nova"))
    with pytest.raises(UnknownProviderError, match="bedrock, gemini, mock, openai"):
        get_embedding_provider(EmbeddingLayerConfig(provider="anthropic"))
    monkeypatch.setitem(sys.modules, "agentcrux.embedding.openai_provider", None)
    with pytest.raises(MissingDependencyError, match=r"agentcrux\[openai\]"):
        get_embedding_provider(EmbeddingLayerConfig(provider="openai", model="m"))


def test_the_example_runs():
    example = Path(__file__).parent.parent / "examples" / "find_similar.py"
    result = subprocess.run([sys.executable, str(example)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "metric units" in result.stdout.splitlines()[0]
