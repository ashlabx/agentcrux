"""Runs the examples that have a config with a scripted model. test_app.py starts and kills it.

In the incident the lead first blames the release, which is wrong, so it has to try again.
"""

import signal
import sys
import time

import agentcrux.app.program
from agentcrux import ToolCall
from agentcrux.cli import main
from agentcrux.llm import MockLLMProvider

RELEASE = {
    "cause": "Release v212 of checkout",
    "evidence": "It started at 14:01",
    "fix": "Roll checkout back to v211",
}
INDEX = {"cause": "The index rebuild", "evidence": "95% cpu", "fix": "Restart search"}
SETTING = {
    "cause": "payments has only 5 database connections",
    "evidence": "C-118 at 14:02, and all are in use",
    "fix": "Set db_connections of payments to 50",
}


def call(name, **arguments):
    return ToolCall(id=name, name=name, arguments=arguments)


def script(system, task):
    """What an agent does, one entry for each time that its model is called."""
    if "take in reports" in system:
        return [[call("list_services"), call("check_status")], "Payments fail since 14:03."]
    if "reading logs" in system:
        return [call("search_logs", service="payments"), "payments has no free connection."]
    if "reading metrics" in system:
        return [call("get_metrics", service="search"), "search has 95% cpu since 11:30."]
    if "what was changed" in system:
        return [call("list_changes"), call("read_change", id="C-118"), "C-118 changed payments."]
    if "means for customers" in system:
        return [[call("read_tickets"), call("count_failed_orders")], "412 orders failed."]
    if "lead the response" in system:
        return [{"causes": [SETTING] if "v211" in task else [INDEX, RELEASE]}]
    if "check one possible cause" in system:
        verdict = {"holds": "index" not in task, "reason": "It began at 11:30, long before."}
        return [call("get_metrics", service="payments"), verdict]
    if "repair an outage" in system:
        if "v211" in task:
            step = call("roll_back", service="checkout", version="v211")
        else:
            step = call("change_setting", service="payments", setting="db_connections", value=50)
        return [call("find_runbook", service="payments"), step, "Done as told."]
    if "write the public status" in system:
        better = "Please say" in task
        return ["Paying failed. " + ("Nobody was charged. Please order again." if better else "")]
    if "check a public status" in system:
        good = "Nobody was charged" in task
        return [{"good": good, "comment": "" if good else "Please say that nobody was charged"}]
    if "Look up the payment" in system:
        steps = [call("find_payment", order=42), call("refund", order=42, amount=19.9)]
        return [*steps, "I refunded 19.90 for order 42."]
    if "Look up the order" in system:
        return [call("find_order", order=42), "One lamp, delivered yesterday."]
    if "Find the shop's rule" in system:
        return [call("read_policy", topic="broken items"), "Broken items are refunded."]
    if "earlier claims" in system:
        return [call("find_claims", order=42), "No earlier claims."]
    if "Decide about the complaint" in system:
        return [call("refund", order=42, amount=39.9), "Settled as the refund tool reported."]
    if "Write a short, friendly reply" in system:
        return ["We're sorry. " + ("There is no new one by Friday." if "Say more" in task else "")]
    if "Check a reply to a customer" in system:
        good = "by Friday." in task.partition("Reply:")[2]
        return [{"good": good, "comment": "Say more about Friday."}]
    raise AssertionError(f"no script for: {system}")


class Script(MockLLMProvider):
    def _reply(self, request):
        time.sleep(0.15)
        done = sum(message.role == "assistant" for message in request.messages)
        task = next(m.content for m in request.messages if m.role == "user")
        return script(request.system, task)[done]


if __name__ == "__main__":
    # A program that a shell started in the background ignores Ctrl-C otherwise.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    agentcrux.app.program.get_llm_provider = lambda config, **telemetry: Script(
        config.model_copy(update={"provider": "mock"}), **telemetry
    )
    sys.exit(main(["run", *sys.argv[1:]]))
