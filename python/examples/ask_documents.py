"""Answers a question from the documents in a folder.

    python examples/ask_documents.py docs "How long do refunds take?"
    python examples/ask_documents.py docs "How long do refunds take?" anthropic claude-opus-5-6

Without a provider and model, it only shows the passages it finds. With one, the
model also reads pictures and scanned pages, with a call for each. The text of the
documents is kept in knowledge.db in this folder.
"""

import sys

from agentcrux import (
    LLMLayerConfig,
    get_knowledge_provider,
    get_llm_provider,
    knowledge_tools,
    run_tools,
)

if len(sys.argv) not in (3, 5):
    sys.exit(__doc__)
folder, question = sys.argv[1:3]
llm = None
if len(sys.argv) == 5:
    llm = get_llm_provider(LLMLayerConfig(provider=sys.argv[3], model=sys.argv[4]))

knowledge = get_knowledge_provider(llm=llm)
result = knowledge.add_folder(folder)
print(f"{len(result.added)} added, {len(result.unchanged)} unchanged")
for source, why in {**result.skipped, **result.incomplete}.items():
    print(f"{source}: {why}")

if llm is not None:
    print(run_tools(llm, question, knowledge_tools(knowledge)).text)
else:
    for passage in knowledge.search(question, 3):
        print(f"\n{passage.source}, {passage.place}\n{passage.text}")
