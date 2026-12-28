"""Have a model write test questions from documents, and test two agents on them.

python examples/document_tests.py                              # scripted
python examples/document_tests.py anthropic claude-opus-5-6
"""

import sys
from pathlib import Path

from agentcrux import (
    Case,
    LLMLayerConfig,
    compare,
    evaluate,
    get_judge_provider,
    get_llm_provider,
)
from agentcrux.evaluation import draft_cases, quotes_from
from agentcrux.llm import MockLLMProvider

DOCS = Path(__file__).parent / "shop_assistant" / "docs"

if len(sys.argv) > 2:
    llm = get_llm_provider(LLMLayerConfig(provider=sys.argv[1], model=sys.argv[2]))
else:
    delivery = {
        "question": "What does delivery cost for an order of 500 kr?",
        "answer": "79 kr",
        "must_have": ["79"],
        "rule": "",
        "quote": "costs 79 kr",
    }
    returns = {
        "question": "How many days do I have to return an unused lamp?",
        "answer": "30 days",
        "must_have": ["30"],
        "rule": "",
        "quote": "You can return unused lamps within 30 days",
    }
    llm = MockLLMProvider(
        replies=[
            {"cases": [delivery]},
            {"answers": ["About 50 kr"]},  # without the document
            {"answers": ["79 kr"]},  # with it
            {"cases": [returns]},
            {"answers": ["Usually 30 days"]},
            {"answers": ["30 days"]},
            'It costs 79 kr: "costs 79 kr".',
            'You have 30 days: "return unused lamps within 30 days".',
            "I guess about 50 kr.",
            "Usually 30 days.",
        ]
    )

found = draft_cases(llm, DOCS, count=2)
for case in found.cases:
    note = " (can be guessed)" if case.guessable else ""
    print(f"{case.question}{note}\n  {case.answer}: {case.quote!r}, {case.source}")
    case.approved = True  # read them first when it matters

quoted = quotes_from(DOCS)
cases = [
    Case(case.question, [*case.checks, quoted])
    for case in found.to_cases(get_judge_provider(llm=llm))
]
documents = "\n\n".join(file.read_text(encoding="utf-8") for file in sorted(DOCS.glob("*.md")))
QUOTE = 'End with the words that prove it, copied exactly, in "quotation marks".'


def with_documents(question):
    return llm.complete(f"{documents}\n\n{question}", system=f"Answer from the text. {QUOTE}")


def without_documents(question):
    return llm.complete(question, system="Answer briefly. Give your best guess.")


reports = {agent.__name__: evaluate(agent, cases) for agent in (with_documents, without_documents)}
for name, report in reports.items():
    print(f"\n--- {name}\n{report}")
print(f"\n{compare(reports)}")
