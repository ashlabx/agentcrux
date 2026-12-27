"""Finds the notes closest in meaning to a question.

    python examples/find_similar.py
    python examples/find_similar.py "metres or feet?" openai text-embedding-3-small
    python examples/find_similar.py "metres or feet?" openai embeddinggemma http://localhost:11434/v1

The last one uses a local model in Ollama. Without a provider and model, a mock
compares words instead of meaning.
"""

import sys

from agentcrux import EmbeddingLayerConfig, get_embedding_provider, similarity

NOTES = [
    "Sam prefers metric units",
    "The deploy failed because the disk was full",
    "Sam is allergic to peanuts",
    "The office is closed on Fridays",
]

question = sys.argv[1] if len(sys.argv) > 1 else "Which units?"
provider, model = sys.argv[2:4] if len(sys.argv) > 3 else ("mock", None)
base_url = sys.argv[4] if len(sys.argv) > 4 else None
embedding = get_embedding_provider(
    EmbeddingLayerConfig(provider=provider, model=model, base_url=base_url)
)

stored = embedding.embed(NOTES).vectors
[wanted] = embedding.embed([question], query=True).vectors

scores = [similarity(wanted, vector) for vector in stored]
for score, note in sorted(zip(scores, NOTES, strict=True), reverse=True):
    print(f"{score:.2f}  {note}")
