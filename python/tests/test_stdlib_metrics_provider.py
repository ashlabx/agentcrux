import json
import logging

from agentcrux.config import MetricsLayerConfig
from agentcrux.metrics.stdlib_provider import StdlibMetricsProvider


def _provider(level: str = "INFO") -> StdlibMetricsProvider:
    return StdlibMetricsProvider(MetricsLayerConfig(provider="stdlib", level=level))


def test_increment_emits_one_json_line(caplog):
    with caplog.at_level(logging.INFO, logger="agentcrux"):
        _provider().increment("tool.calls", ok=False)

    assert len(caplog.records) == 1
    record = json.loads(caplog.records[0].message)
    assert record["event"] == "metric.increment"
    assert record["name"] == "tool.calls"
    assert record["value"] == 1
    assert record["ok"] is False
    assert record["level"] == "INFO"
    assert "timestamp" in record


def test_increment_default_value_is_one(caplog):
    with caplog.at_level(logging.INFO, logger="agentcrux"):
        _provider().increment("tool.calls")

    record = json.loads(caplog.records[0].message)
    assert record["value"] == 1


def test_gauge_emits_one_json_line(caplog):
    with caplog.at_level(logging.INFO, logger="agentcrux"):
        _provider().gauge("queue.depth", 3)

    record = json.loads(caplog.records[0].message)
    assert record["event"] == "metric.gauge"
    assert record["name"] == "queue.depth"
    assert record["value"] == 3


def test_observe_emits_one_json_line(caplog):
    with caplog.at_level(logging.INFO, logger="agentcrux"):
        _provider().observe("llm.output_tokens", 128)

    record = json.loads(caplog.records[0].message)
    assert record["event"] == "metric.observe"
    assert record["name"] == "llm.output_tokens"
    assert record["value"] == 128


def test_tags_cannot_clobber_reserved_keys(caplog):
    with caplog.at_level(logging.INFO, logger="agentcrux"):
        _provider().increment("tool.calls", event="not-the-real-event")

    record = json.loads(caplog.records[0].message)
    assert record["name"] == "tool.calls"
    assert record["event"] == "metric.increment"
    assert record["level"] == "INFO"


def test_level_controls_severity_and_output(caplog):
    with caplog.at_level(logging.DEBUG, logger="agentcrux"):
        _provider().increment("tool.calls", level="error")

    assert caplog.records[0].levelname == "ERROR"
    record = json.loads(caplog.records[0].message)
    assert record["level"] == "ERROR"


def test_level_threshold_drops_events_below_it(caplog):
    with caplog.at_level(logging.DEBUG, logger="agentcrux"):
        _provider(level="WARNING").increment("tool.calls")  # INFO by default

    assert caplog.records == []


def test_level_threshold_is_per_instance_not_shared_across_providers(caplog):
    # The logger is shared by every stdlib provider, so one provider's level must
    # not change another's.
    debug_provider = _provider(level="DEBUG")
    _provider(level="ERROR")  # constructed after, at a stricter level

    with caplog.at_level(logging.DEBUG, logger="agentcrux"):
        debug_provider.increment("tool.calls")  # INFO by default

    record = json.loads(caplog.records[0].message)
    assert record["name"] == "tool.calls"
