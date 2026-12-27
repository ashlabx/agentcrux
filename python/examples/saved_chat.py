"""A chat that is remembered between runs, in conversations.db in this folder.

    python examples/saved_chat.py "My name is Sam"
    python examples/saved_chat.py "What's my name?" anthropic claude-opus-5-6

Without a provider and model, a mock repeats what you say.
"""

import sys

from agentcrux import LLMLayerConfig, Message, get_conversation_provider, get_llm_provider

question = sys.argv[1] if len(sys.argv) > 1 else "Hello"
provider, model = sys.argv[2:4] if len(sys.argv) > 3 else ("mock", None)
llm = get_llm_provider(LLMLayerConfig(provider=provider, model=model))

chats = get_conversation_provider()
chat = chats.load("example")
messages = [*chat.messages, Message.user(question)]
messages.append(llm.complete(messages).to_message())
chats.save(chat, messages)

for message in chat.messages:
    print(f"{message.role}: {message.content}")
