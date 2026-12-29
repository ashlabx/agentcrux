"""Traces: what programs send, and what the runs and dashboards make of it."""
# ruff: noqa: F401, F811

import gzip
import json
import os
import sqlite3
import time
from datetime import date, timedelta

import pytest
from agentcrux import (
    ConfigError,
    LLMLayerConfig,
    LLMRequestError,
    ObservabilityLayerConfig,
    ToolCall,
    get_observability_provider,
    run_tools,
)
from agentcrux.config import Pricing
from agentcrux.dbos import DBOS, agent_step
from agentcrux.llm import MockLLMProvider
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from test_console import console, request, server, store
from test_dbos import call, chats, paid, pay, start, url, wait_for_questions

from agentcrux_console import Telemetry

PROTOBUF = {"Content_Type": "application/x-protobuf", "X_Agentcrux_Secret": ""}
SECOND = 1_000_000_000


@pytest.fixture
def program(server):
    """Makes what an agent needs to send its traces to the console, as a real program does."""
    opened = []

    def program(name="shop"):
        address = f"http://127.0.0.1:{server.server_port}/v1"
        extra = {
            "service_name": name,
            "traces_endpoint": f"{address}/traces",
            "logs_endpoint": f"{address}/logs",
        }
        config = ObservabilityLayerConfig(provider="otel", extra=extra)
        opened.append(get_observability_provider(config))
        return opened[-1]

    yield program
    for provider in opened:
        provider.shutdown()


def model(observability, *replies, price=1_000_000, name="big", **options):
    """With the default price, every token costs 1."""
    pricing = Pricing(input=price, output=price) if price else None
    config = LLMLayerConfig(provider="mock", model=name, pricing=pricing, **options)
    return MockLLMProvider(config, replies=replies, observability=observability)


def sent(project="shop", *, ago=0.0, trace="a", id="1", parent="", name="llm.call", **attributes):
    """One span, as a program would send it."""
    message = ExportTraceServiceRequest()
    source = message.resource_spans.add()
    pair = source.resource.attributes.add(key="service.name")
    pair.value.string_value = project
    span = source.scope_spans.add().spans.add(name=name)
    span.trace_id = trace.encode().rjust(16, b"0")
    span.span_id = id.encode().rjust(8, b"0")
    span.parent_span_id = parent.encode().rjust(8, b"0") if parent else b""
    span.start_time_unix_nano = int((time.time() - ago) * SECOND)
    span.end_time_unix_nano = span.start_time_unix_nano + SECOND
    for key, value in attributes.items():
        kind = {str: "string_value", float: "double_value", int: "int_value"}[type(value)]
        setattr(span.attributes.add(key=key).value, kind, value)
    return message.SerializeToString()


# --- runs


def test_steps_that_started_at_the_same_time(server, console, monkeypatch):
    """As with the coarse clock of Windows. The inner ones end first, so they arrive first."""
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    for id, parent, name in (
        ("2", "1", "llm.call"),
        ("3", "1", "tool.call"),
        ("1", "", "agent.run"),
    ):
        body = sent(id=id, parent=parent, name=name)
        assert request(server, "POST", "/v1/traces", body, **PROTOBUF)[0] == 200
    (row,) = console.runs()["runs"]
    names = [span["name"] for span in console.trace("shop", row["id"])["spans"]]
    assert names == ["agent.run", "llm.call", "tool.call"]


def test_an_agent_outside_a_workflow(console, program, pay):
    watched = program()
    llm = model(
        watched,
        [call(), ToolCall(id="2", name="made_up", arguments={})],
        "Done",
        record_content=True,
    )
    run = run_tools(llm, "Go", [pay], observability=watched, approve=lambda call: True)
    watched.shutdown()
    (row,) = console.runs()["runs"]
    assert (row["project"], row["kind"], row["state"]) == ("shop", "trace", "finished")
    assert row["cost"] == run.cost > 0
    found = console.trace("shop", row["id"])
    names = [(span["name"], span["tool"], span["error"]) for span in found["spans"]]
    assert names[:2] == [("agent.run", "", ""), ("llm.call", "", "")]
    assert ("tool.call", "pay", "") in names
    first = found["spans"][1]
    assert "Go" in json.dumps(first["attributes"]) and first["model"] == "big"
    assert [log["text"] for log in found["logs"]] == ["tool.rejected"]
    assert console.trace("shop", "nope") is None
    assert console.trace("other", row["id"]) is None


def test_a_workflow_has_the_costs_of_everything_inside_it(console, start, chats, program):
    watched = program()

    def agent(name, text):
        llm = model(watched, text)
        return agent_step(llm, "Go", [], chats=chats, name=name, observability=watched)

    child = DBOS.workflow(name="inner")(lambda: agent("helper", "One two").cost)

    def workflow():
        costs = [DBOS.start_workflow(child).get_result(), agent("writer", "One").cost]
        return costs + [agent("writer", "One two three").cost]

    costs = start(workflow).get_result()
    watched.shutdown()
    (row,) = console.runs()["runs"]  # the agents aren't listed once more by themselves
    assert (row["id"], row["cost"]) == ("w", sum(costs))
    run = console.run("shop", "w")
    assert run["cost"] == sum(costs)
    writers = [node for column in run["columns"] for node in column if node["name"] == "writer"]
    assert [node["cost"] for node in writers] == costs[1:]
    assert [len(node["calls"]) for node in writers] == [1, 1]
    assert run["columns"][0][0]["cost"] == costs[0]
    inner = console.run("shop", run["columns"][0][0]["child"])
    assert inner["cost"] == costs[0]
    assert console.dashboard()["costly"] == [
        {"project": "shop", "id": "w", "kind": "workflow", "cost": sum(costs)}
    ]


def test_money_spent_before_a_crash_counts(console, start, chats, program):
    """The step fails after its model was paid, which the workflow doesn't record as a cost."""
    watched = program()
    llm = model(watched, "One two", LLMRequestError("gone"))

    def workflow():
        run_tools_first = agent_step(llm, "Go", [], chats=chats, observability=watched)
        agent_step(llm, run_tools_first.text, [], chats=chats, observability=watched)

    with pytest.raises(LLMRequestError):
        start(workflow).get_result()
    watched.shutdown()
    assert console.run("shop", "w")["cost"] > 0
    board = console.dashboard()
    assert (board["failed"], board["finished"], board["failed_calls"]) == (1, 0, 1)
    assert board["failures"][0]["error"] == "LLMRequestError: gone"
    assert board["unpriced"] == 0  # a call that failed has no price to miss


def test_a_program_that_was_not_added(console, program):
    watched = program("elsewhere")
    run_tools(model(watched, "Hi"), "Go", [], observability=watched)
    watched.shutdown()
    projects = {p["name"]: p["place"] for p in console.overview()["projects"]}
    assert projects["elsewhere"] == "" and projects["shop"]
    assert len(console.runs(project="elsewhere")["runs"]) == 1
    assert console.runs(project="shop")["runs"] == []
    with pytest.raises(ConfigError, match="no project"):
        console.run("elsewhere", "w")


def test_a_trace_whose_workflow_is_not_known_stays_a_run(console):
    console.telemetry.add_traces(sent(workflow="gone", step="payer", name="agent.run"))
    (row,) = console.runs()["runs"]
    assert (row["kind"], row["project"]) == ("trace", "shop")


def test_a_run_that_is_still_busy(console):
    console.telemetry.add_traces(sent(id="2", parent="1", model="m", cost=1.0))
    (row,) = console.runs()["runs"]
    assert (row["state"], row["ended"], row["cost"]) == ("unfinished", None, 1.0)
    console.telemetry.add_traces(sent(id="1", name="agent.run"))
    assert console.runs(state="finished")["runs"][0]["name"] == "agent.run"


# --- dashboards


def test_spending_by_day_and_more(console):
    day = 24 * 3600
    add = console.telemetry.add_traces
    add(sent(trace="a", model="big", cost=2.0, agent="writer", input_tokens=5, output_tokens=2))
    add(sent(trace="b", model="small", cost=0.5, step="payer"))
    add(sent(trace="c", model="small"))  # no price
    add(sent("other", trace="d", model="big", cost=1.0, ago=2 * day))
    add(sent(trace="e", model="big", cost=100.0, ago=9 * day))
    add(sent(trace="f", name="tool.call", tool="pay"))
    board = console.dashboard(7)
    assert (board["spent"], board["calls"], board["unpriced"]) == (3.5, 4, 1)
    assert (board["input_tokens"], board["output_tokens"]) == (5, 2)
    today = date.today()
    assert [d["day"] for d in board["days"]] == [
        (today - timedelta(days=n)).isoformat() for n in range(6, -1, -1)
    ]
    assert board["days"][-1] == {"day": today.isoformat(), "cost": 2.5, "calls": 3}
    assert board["days"][-2]["cost"] is None
    assert sum(d["cost"] or 0 for d in board["days"]) == board["spent"]
    assert board["by_model"] == [
        {"name": "big", "cost": 3.0, "calls": 2},
        {"name": "small", "cost": 0.5, "calls": 2},
    ]
    assert [(r["name"], r["cost"]) for r in board["by_project"]] == [("shop", 2.5), ("other", 1.0)]
    assert [(r["name"], r["cost"]) for r in board["by_agent"]] == [
        ("writer", 2.0),
        ("", 1.0),
        ("payer", 0.5),
    ]
    assert [r["cost"] for r in board["costly"]] == [2.0, 1.0, 0.5]
    assert board["runs"] == 5
    assert console.dashboard(7, project="other")["spent"] == 1.0
    assert console.dashboard(30)["spent"] == 103.5
    two_days_ago = (today - timedelta(days=2)).isoformat()
    assert [r["project"] for r in console.runs(day=two_days_ago)["runs"]] == ["other"]


def test_an_empty_dashboard(console):
    board = console.dashboard()
    assert (board["runs"], board["calls"], board["spent"], board["costly"]) == (0, 0, None, [])
    assert len(board["days"]) == 7


# --- receiving


def test_sending_twice_counts_once(server):
    body = sent(model="m", cost=1.0)
    for data, more in ((body, {}), (gzip.compress(body), {"Content_Encoding": "gzip"})):
        status, reply, _ = request(server, "POST", "/v1/traces", data, **PROTOBUF, **more)
        assert (status, reply) == (200, b"")
    assert server.console.dashboard()["spent"] == 1.0
    assert request(server, "POST", "/v1/metrics", b"anything", **PROTOBUF)[0] == 200


def test_what_is_refused(server):
    def post(body, path="/v1/traces", **headers):
        return request(server, "POST", path, body, **{**PROTOBUF, **headers})[0]

    good = sent(model="m")
    assert post(b"not that") == post(b"not that", "/v1/logs") == 400
    assert post(b"not that", Content_Encoding="gzip") == 400
    assert post(gzip.compress(b"0" * 60_000_000), Content_Encoding="gzip") == 400
    assert post(good, Content_Length="99999999") == 413
    # What a website could send without being asked for permission first.
    assert post(good, Content_Type="text/plain") == 415
    assert post(good, Host="evil.example") == 403
    assert server.console.runs()["runs"] == []


def test_strange_values(console):
    console.telemetry.add_traces(
        sent(model="m", cost=float("nan"), input_tokens="many", note="x" * 30_000, big=2.0**1000)
    )
    (row,) = console.runs()["runs"]
    (span,) = console.trace("shop", row["id"])["spans"]
    assert (span["cost"], span["input_tokens"]) == (None, None)
    assert span["attributes"]["note"].endswith("x… (shortened)")
    json.dumps([row, span, console.dashboard()], allow_nan=False)


def test_old_traces_are_deleted(tmp_path):
    telemetry = Telemetry(tmp_path / "home")
    for days in (0, 5, 40):
        telemetry.add_traces(sent(trace=str(days), ago=days * 24 * 3600))
    assert len(telemetry.traces("shop", 0, 1e15)) == 3  # it looks once an hour
    again = Telemetry(tmp_path / "home", keep_days=30)
    assert len(again.traces("shop", 0, 1e15)) == 2


@pytest.mark.skipif(os.name == "nt", reason="Windows has no Unix permissions")
def test_only_you_can_read_the_traces(tmp_path):
    Telemetry(tmp_path / "home").add_traces(sent())
    for file in (tmp_path / "home").iterdir():
        assert file.stat().st_mode & 0o077 == 0, file.name
