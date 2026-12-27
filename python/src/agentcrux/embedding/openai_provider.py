"""OpenAI embedding models, and any server with an OpenAI-compatible API. Needs
the `openai` extra.

For a local model, set `base_url`, e.g. http://localhost:11434/v1 for Ollama.
No API key is needed then, unless the server asks for one.
"""

from typing import Any

import openai

from ..config import EmbeddingLayerConfig
from ..llm._shared import merge_options
from ..llm.openai_provider import connect, to_error
from .backend import Batch, EmbeddingBackend


def _read(reply: Any) -> Batch:
    vectors = [item.embedding for item in sorted(reply.data, key=lambda item: item.index)]
    return Batch(vectors, reply.usage.prompt_tokens if reply.usage else None)


class OpenAIEmbeddingProvider(EmbeddingBackend):
    name = "openai"

    def __init__(self, config: EmbeddingLayerConfig, **telemetry: Any) -> None:
        super().__init__(config, **telemetry)
        self._client, self._async_client = connect(config)
        self._model = self.model

    def _request(self, texts: list[str]) -> dict[str, Any]:
        # The SDK asks for base64 by default, which not every server knows.
        body: dict[str, Any] = {"model": self._model, "input": texts, "encoding_format": "float"}
        if self.config.dimensions:
            body["dimensions"] = self.config.dimensions
        return merge_options(body, self.config.request_options)

    def _embed(self, texts: list[str], query: bool) -> Batch:
        try:
            return _read(self._client.embeddings.create(**self._request(texts)))
        except openai.OpenAIError as exc:
            raise to_error(exc) from exc

    async def _aembed(self, texts: list[str], query: bool) -> Batch:
        try:
            return _read(await self._async_client.embeddings.create(**self._request(texts)))
        except openai.OpenAIError as exc:
            raise to_error(exc) from exc
