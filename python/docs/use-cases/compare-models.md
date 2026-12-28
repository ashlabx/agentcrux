# Which prompt or model is better, and what does it cost?

One good answer doesn't show that a change was an improvement. Ask both versions the same questions,
and see the results side by side.

## Try it

Save this next to `assistant.py` from the [tutorial](../first-assistant.md), as `compare_prompts.py`:

```python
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
```

To compare models instead, make a function for each model, and give each its own report.

## A real run

On a laptop with `qwen3:1.7b`, this took about six minutes. The end of the result:

```text
                                                   no instructions  search first
How many days do I have to return a lamp?                      2/2           2/2
What does delivery cost for an order of 500 kr?                2/2           2/2
What does delivery cost for an order of 1,500 kr?              2/2           2/2
How soon do I get my money back?                               1/2           2/2
--------------------------------------------------------------------------------
passed                                                         88%          100%
cost                                                             ?             ?
average seconds                                               22.9          19.7
```

The report also shows the answer that failed:

```text
FAIL  How soon do I get my money back?  (1 of 2 passed)
      attempt 2: not met: contains the number 5
      attempt 2: answer: I don't have access to specific information about payment timelines for
      individual accounts. For accurate details, please check your bank's website or contact ...
```

Without instructions, the model once didn't use what the shop's files say. That's a good reason to keep
the instructions, but it's one answer in eight, which can also be chance.

## What it cost

Nothing here, as the model is local. For a vendor's model, set `pricing` in the config of the LLM, and
the `?` becomes the cost.

We also compared two ways to answer 15 questions about 12 pages of this guide, twice each, with Claude
Haiku 5.5. Both got everything right, but the prices differed:

| | Right | Cost of an answer, judging included |
| --- | --- | --- |
| Search the pages | 30 of 30 | about 0.11 cents |
| Put all pages in the prompt | 30 of 30 | about 0.17 cents |

## Where it falls short

- With few questions, a small difference can be chance. Use more questions, or a higher `repeat`.
- It compares what you give it. It doesn't look for the best model or prompt by itself.
- The checks are only as good as you make them. `contains_number(5)` also accepts "5 weeks".

**More:** [all checks](../evaluation.md), and [having the questions written](../tests-from-documents.md).

[All use cases](README.md)
