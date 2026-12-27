"""Test how well an agent answers, and compare two versions of it.

python examples/evaluate_agent.py                              # scripted
python examples/evaluate_agent.py anthropic claude-opus-5-6
"""

import sys

from agentcrux import (
    Case,
    LLMLayerConfig,
    ToolCall,
    compare,
    evaluate,
    get_judge_provider,
    get_llm_provider,
    run_tools,
    tool,
)
from agentcrux.evaluation import MockJudgeProvider, contains_number, judged, used_tool
from agentcrux.llm import MockLLMProvider


@tool
def find_order(number: int) -> str:
    """Look up an order."""
    return f"Order {number}: 3 lamps, 1,250 kr, sent on 4 May"


POLICY = "Unused items can be returned within 30 days. Used items can't be returned."

if len(sys.argv) > 2:
    llm = get_llm_provider(LLMLayerConfig(provider=sys.argv[1], model=sys.argv[2]))
    models = {"with policy": llm, "without policy": llm}
    judge = get_judge_provider(llm=llm)
else:
    look_up = ToolCall(id="1", name="find_order", arguments={"number": 7})
    paid = "You paid 1,250 kr."
    models = {
        "with policy": MockLLMProvider(replies=[look_up, paid, "No, only unused items."]),
        "without policy": MockLLMProvider(replies=[look_up, paid, "Yes, of course!"]),
    }
    judge = MockJudgeProvider([True, False])

cases = [
    Case("What did I pay for order 7?", [contains_number(1250), used_tool("find_order")]),
    Case(
        "I've used the lamp for a week. Can I return it?",
        [judged("Says that used items can't be returned", by=judge)],
    ),
]


def agent(name):
    system = f"You help customers of a lamp shop. {POLICY if name == 'with policy' else ''}"
    return lambda question: run_tools(models[name], question, [find_order], system=system)


reports = {name: evaluate(agent(name), cases) for name in models}
for name, report in reports.items():
    print(f"--- {name}\n{report}\n")
print(compare(reports))
