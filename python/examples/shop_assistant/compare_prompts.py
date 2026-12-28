"""Asks two versions of the assistant the same questions."""

from assistant import SYSTEM, knowledge, llm

from agentcrux import Case, compare, evaluate, knowledge_tools, run_tools
from agentcrux.evaluation import contains, contains_number

cases = [
    Case("How many days do I have to return a lamp?", [contains_number(30)]),
    Case("What does delivery cost for an order of 500 kr?", [contains_number(79)]),
    Case("What does delivery cost for an order of 1,500 kr?", [contains("free")]),
    Case("How soon do I get my money back?", [contains_number(5)]),
]
prompts = {"no instructions": None, "search first": SYSTEM}


def agent(system):
    return lambda question: run_tools(llm, question, knowledge_tools(knowledge), system=system)


reports = {name: evaluate(agent(system), cases, repeat=2) for name, system in prompts.items()}
for name, report in reports.items():
    print(f"--- {name}\n{report}\n")
print(compare(reports))
