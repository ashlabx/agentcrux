"""A program of agents that is described in a file, agentcrux.toml.

    name = "expenses"
    model = "anthropic:claude-opus-5-6"

    [agents.expense_agent]
    about = "Send an expense, such as: Taxi from the airport, 48 dollars."
    instructions = "You handle expenses. Read the policy first."
    tools = ["read_policy", "pay_back"]
    approval = ["pay_back"]

The tools are functions in tools.py, next to it. `agentcrux run` starts the program, and you
chat with the agent in the terminal. For more than one step, write a workflow.py:

    app = App.from_config()

    @app.workflow
    def handle_expense(expense, history=()):
        return app.agents.expense_agent(expense, history)

Needs the `dbos` extra. With the `otel` extra, it sends traces to a viewer on this computer.
"""

from ..workflows import run_once
from .config import AgentConfig, AppConfig
from .program import Agent, App, load_app

__all__ = ["Agent", "AgentConfig", "App", "AppConfig", "load_app", "run_once"]
