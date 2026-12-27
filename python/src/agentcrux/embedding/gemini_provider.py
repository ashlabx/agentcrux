"""Gemini embedding models, through the Gemini API. Needs the `gemini` extra.

Without `api_key_env`, the key is read from GOOGLE_API_KEY or GEMINI_API_KEY.
`request_options` go into the SDK's EmbedContentConfig.

Gemini shortens texts that are too long without saying so.
"""

from typing import Any

from google.genai import types

from ..config import EmbeddingLayerConfig
from ..llm._shared import merge_options
from ..llm.gemini_provider import ERRORS, connect, to_error
from .backend import Batch, EmbeddingBackend


def _read(reply: types.EmbedContentResponse) -> Batch:
    vectors = [embedding.values or [] for embedding in reply.embeddings or []]
    usage = reply.usage_metadata
    return Batch(vectors, usage.prompt_token_count if usage else None)


class GeminiEmbeddingProvider(EmbeddingBackend):
    name = "gemini"

    def __init__(self, config: EmbeddingLayerConfig, **telemetry: Any) -> None:
        super().__init__(config, **telemetry)
        self._client = connect(config)
        self._model = self.model

    def _request(self, texts: list[str], query: bool) -> dict[str, Any]:
        config: dict[str, Any] = {}
        if self.config.dimensions:
            config["output_dimensionality"] = self.config.dimensions
        if "embedding-001" in self._model:
            config["task_type"] = "RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT"
        else:  # later models are told in the text itself
            prefix = "task: search result | query: " if query else "title: none | text: "
            texts = [prefix + text for text in texts]
        return {
            "model": self._model,
            # Later models give a list of plain strings a single vector.
            "contents": [types.Content(parts=[types.Part(text=text)]) for text in texts],
            "config": merge_options(config, self.config.request_options),
        }

    def _embed(self, texts: list[str], query: bool) -> Batch:
        try:
            return _read(self._client.models.embed_content(**self._request(texts, query)))
        except ERRORS as exc:
            raise to_error(exc) from exc

    async def _aembed(self, texts: list[str], query: bool) -> Batch:
        try:
            return _read(await self._client.aio.models.embed_content(**self._request(texts, query)))
        except ERRORS as exc:
            raise to_error(exc) from exc
