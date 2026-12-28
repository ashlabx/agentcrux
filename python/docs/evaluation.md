# Testing how well an agent answers

A change to a prompt, model or tool can fix one answer and break three others. To see that, write
down questions and what a good answer needs, and run them all:

```python
from agentcrux import Case, evaluate, get_judge_provider
from agentcrux.evaluation import contains_number, judged, used_tool

judge = get_judge_provider(llm=llm)
cases = [
    Case("What did I pay for order 7?", [contains_number(1250), used_tool("find_order")]),
    Case(
        "Can I return a used lamp?",
        [judged("Says that used items can't be returned", by=judge)],
    ),
]
report = evaluate(lambda question: run_tools(llm, question, [find_order]), cases)
print(report)
```

```text
PASS  What did I pay for order 7?
FAIL  Can I return a used lamp?
      not met: judged: Says that used items can't be returned (It says "Yes, of course!")
      answer: Yes, of course!

1 of 2 passed (50%), 2.1 s on average
```

If your agent answers from documents, agentcrux can
[write the questions from them](tests-from-documents.md).

| Check | Passes if the answer |
| --- | --- |
| `contains(text)`, `matches(pattern)` | has this text, or fits this regular expression |
| `contains_number(9125)` | has this number, also when written as 9,125.00 |
| `used_tool(name)`, `avoided_tool(name)` | came with, or without, a call to this tool |
| `cost_under(0.05)`, `faster_than(10)` | was cheap or quick enough; for the cost, set `pricing` in the config of the agent's LLM |
| `judged(rule, by=judge)` | follows the rule, according to a model |
| your own function | makes it return True; it gets an `Answer` |

- **Which to use:** exact checks are free, and always decide the same. Keep `judged()` for answers
  that can be worded in many ways. A judge costs a model call and is sometimes wrong, so read some
  of its reasons. It doesn't see what tools found, and doesn't know what is true: put the facts in
  the rule.
- **Tools really run,** so give the agent test versions of those that send, buy or delete things.
- **Compare:** `print(compare({"old prompt": report1, "new prompt": report2}))` shows reports side by
  side.
- **How sure it is:** answers vary, so ask each question several times with `repeat=5`. With few
  questions, a small difference between two reports may be chance.
- **Speed:** `parallel=4` asks four questions at once, if your agent and tools can handle that. For
  async agents there is `aevaluate()`.
- **In CI:** end your script with `sys.exit(not report.ok)`.
- **Keep it:** save `report.model_dump_json()`, and load it with `Report.model_validate_json()`. It
  has the questions and answers in it, which may be private.
- **When something breaks:** an agent that fails is reported as `ERROR`, and so is a check that
  couldn't decide. The other cases still run.
- **Teams:** `used_tool()` sees the main agent's calls, not those its helpers make.

Example: [`evaluate_agent.py`](../examples/evaluate_agent.py).

[All pages](README.md)
