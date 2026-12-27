"""A fake embedding model for tests, demos and offline work. No network, no API key.

Texts that share words get similar vectors. It knows nothing about meaning, so
"tea" is as far from "hot drink" as from anything else.

The texts of every call are kept in `calls`.
"""

import hashlib
import re
from typing import Any

from ..config import EmbeddingLayerConfig
from .backend import Batch, EmbeddingBackend


class MockEmbeddingProvider(EmbeddingBackend):
    name = "mock"

    def __init__(self, config: EmbeddingLayerConfig | None = None, **telemetry: Any) -> None:
        super().__init__(config or EmbeddingLayerConfig(provider="mock"), **telemetry)
        self.calls: list[list[str]] = []

    def _embed(self, texts: list[str], query: bool) -> Batch:
        self.calls.append(texts)
        words = [re.findall(r"\w+", text.lower()) or [text] for text in texts]
        return Batch([self._vector(found) for found in words], sum(map(len, words)))

    def _vector(self, words: list[str]) -> list[float]:
        vector = [0.0] * (self.config.dimensions or 256)
        for word in words:
            digest = hashlib.sha256(word.encode(errors="replace")).digest()
            vector[int.from_bytes(digest[:8]) % len(vector)] += 1
        return vector
