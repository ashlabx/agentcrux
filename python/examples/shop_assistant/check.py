"""Tests how well the assistant answers."""

from assistant import ask

from agentcrux import Case, evaluate
from agentcrux.evaluation import contains_number, used_tool

cases = [
    Case(
        "How many days do I have to return a lamp?",
        [contains_number(30), used_tool("search_documents")],
    ),
    Case("What does delivery cost for an order of 500 kr?", [contains_number(79)]),
    Case("How soon do I get my money back?", [contains_number(5)]),
]
print(evaluate(ask, cases))
