"""Let a model analyze a file by writing and running Python in a Docker container.

python examples/run_code.py                              # scripted
python examples/run_code.py anthropic claude-opus-5-6

Needs Docker to be running. New files are saved in the folder "results".
"""

import sys
import tempfile
from pathlib import Path

from agentcrux import (
    LLMLayerConfig,
    ToolCall,
    code_tools,
    get_code_execution_provider,
    get_llm_provider,
    run_tools,
)
from agentcrux.llm import MockLLMProvider

SALES = """month,shop,amount
May,Oslo,120
May,Bergen,80
June,Oslo,150
June,Bergen,95
"""
SCRIPT = """
import csv
from collections import Counter

totals = Counter()
for row in csv.DictReader(open("sales.csv")):
    totals[row["month"]] += int(row["amount"])
print(totals)
with open("totals.csv", "w", newline="") as file:
    csv.writer(file).writerows([("month", "total"), *totals.items()])
"""

if len(sys.argv) > 2:
    llm = get_llm_provider(LLMLayerConfig(provider=sys.argv[1], model=sys.argv[2]))
else:
    call = ToolCall(id="1", name="run_python", arguments={"code_to_run": SCRIPT})
    llm = MockLLMProvider(replies=[call, "June was the best month, with 245."])

with tempfile.TemporaryDirectory() as folder:
    sales = Path(folder, "sales.csv")
    sales.write_text(SALES, encoding="utf-8")
    run = run_tools(
        llm,
        "Which month had the highest sales? Also make totals.csv, with columns month and total.",
        code_tools(get_code_execution_provider(), files=[sales], save_to="results"),
    )
for message in run.messages:
    if message.role == "tool":
        print(f"The code printed:\n{message.content}\n")
print(run.text)
