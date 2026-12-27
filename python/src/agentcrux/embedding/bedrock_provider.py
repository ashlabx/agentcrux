"""Amazon Titan and Cohere embedding models on Amazon Bedrock. Needs the
`bedrock` extra.

Credentials and region come from the usual AWS places: environment variables,
~/.aws, or a role. `api_key_env` is not used.

Settings in `config.extra`:
    region     overrides the AWS default
    profile    a named profile from ~/.aws

boto3 has no async API, so aembed() runs it in a thread.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..config import EmbeddingLayerConfig
from ..errors import ConfigError
from ..llm._shared import merge_options
from ..llm.bedrock_provider import ERRORS, connect, to_error
from .backend import Batch, EmbeddingBackend

_TOKENS_HEADER = "x-amzn-bedrock-input-token-count"


class BedrockEmbeddingProvider(EmbeddingBackend):
    name = "bedrock"

    def __init__(self, config: EmbeddingLayerConfig, **telemetry: Any) -> None:
        super().__init__(config, **telemetry)
        self._model = self.model
        self._cohere = "cohere.embed" in self._model
        if not self._cohere and "amazon.titan-embed-text" not in self._model:
            raise ConfigError(
                f"can't embed with {self._model!r}: only Bedrock models named "
                "amazon.titan-embed-text-... and cohere.embed-... are supported"
            )
        if self._cohere:
            self.batch_size = 96
        self._client = connect(config)

    def _invoke(self, body: dict[str, Any]) -> tuple[dict[str, Any], int | None]:
        body = merge_options(body, self.config.request_options)
        try:
            reply = self._client.invoke_model(modelId=self._model, body=json.dumps(body))
            answer = json.loads(reply["body"].read())
        except ERRORS as exc:
            raise to_error(exc) from exc
        tokens = reply["ResponseMetadata"]["HTTPHeaders"].get(_TOKENS_HEADER)
        return answer, None if tokens is None else int(tokens)

    def _embed(self, texts: list[str], query: bool) -> Batch:
        return self._embed_cohere(texts, query) if self._cohere else self._embed_titan(texts)

    def _embed_cohere(self, texts: list[str], query: bool) -> Batch:
        body: dict[str, Any] = {
            "texts": texts,
            "input_type": "search_query" if query else "search_document",
        }
        if self.config.dimensions:
            body["output_dimension"] = self.config.dimensions
        answer, tokens = self._invoke(body)
        vectors = answer["embeddings"]
        return Batch(vectors["float"] if isinstance(vectors, dict) else vectors, tokens)

    def _embed_titan(self, texts: list[str]) -> Batch:
        size = {"dimensions": self.config.dimensions} if self.config.dimensions else {}
        # Titan takes one text at a time.
        with ThreadPoolExecutor(min(len(texts), 8)) as pool:
            answers = list(pool.map(lambda text: self._invoke({"inputText": text, **size}), texts))
        return Batch(
            [answer["embedding"] for answer, _ in answers],
            sum(answer["inputTextTokenCount"] for answer, _ in answers),
        )
