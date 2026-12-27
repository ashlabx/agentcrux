"""Answers questions from the files in docs, and remembers the chat."""

import sys
from pathlib import Path

from agentcrux import (
    ConversationsLayerConfig,
    KnowledgeLayerConfig,
    LLMLayerConfig,
    Message,
    get_conversation_provider,
    get_knowledge_provider,
    get_llm_provider,
    knowledge_tools,
    run_tools,
)

FOLDER = Path(__file__).parent
SYSTEM = """You help the customers of a lamp shop. Search the documents before you answer a
question about the shop. If they don't have the answer, say that you don't know."""

llm = get_llm_provider(
    LLMLayerConfig(provider="openai", model="qwen3:1.7b", base_url="http://localhost:11434/v1")
)
knowledge = get_knowledge_provider(KnowledgeLayerConfig(path=FOLDER / "knowledge.db"))
knowledge.add_folder(FOLDER / "docs")


def ask(messages):
    return run_tools(llm, messages, knowledge_tools(knowledge), system=SYSTEM)


if __name__ == "__main__":
    chats = get_conversation_provider(ConversationsLayerConfig(path=FOLDER / "conversations.db"))
    chat = chats.load("my chat")
    question = " ".join(sys.argv[1:]) or input("You: ")
    run = ask([*chat.messages, Message.user(question)])
    chats.save(chat, run.messages)
    print(run.text)
