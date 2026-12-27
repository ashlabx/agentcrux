import json
import logging

import pytest

from agentcrux.config import ObservabilityLayerConfig
from agentcrux.observability.stdlib_provider import StdlibObservabilityProvider


def _provider(level: str = "INFO") -> StdlibObservabilityProvider:
    return StdlibObservabilityProvider(ObservabilityLayerConfig(provider="stdlib", level=level))


def test_log_event_emits_one_json_line_with_event_and_fields(caplog):
    with caplog.at_level(logging.INFO, logger="agentcrux"):
        _provider().log_event("llm.call", provider="mock", tokens=12)

    assert len(caplog.records) == 1
    record = json.loads(caplog.records[0].message)
    assert record["event"] == "llm.call"
    assert record["provider"] == "mock"
    assert record["tokens"] == 12
    assert record["level"] == "INFO"
    assert "timestamp" in record


def test_log_event_fields_cannot_clobber_reserved_keys(caplog):
    with caplog.at_level(logging.INFO, logger="agentcrux"):
        _provider().log_event("llm.call", timestamp="not-a-timestamp")

    record = json.loads(caplog.records[0].message)
    assert record["event"] == "llm.call"
    assert record["timestamp"] != "not-a-timestamp"


def test_log_event_level_controls_severity_and_output(caplog):
    with caplog.at_level(logging.DEBUG, logger="agentcrux"):
        _provider().log_event("llm.call", level="error")

    assert caplog.records[0].levelname == "ERROR"
    record = json.loads(caplog.records[0].message)
    assert record["level"] == "ERROR"


def test_level_threshold_drops_events_below_it(caplog):
    with caplog.at_level(logging.DEBUG, logger="agentcrux"):
        _provider(level="WARNING").log_event("llm.call")  # INFO by default

    assert caplog.records == []


def test_level_threshold_is_per_instance_not_shared_across_providers(caplog):
    # The logger is shared by every stdlib provider, so one provider's level must
    # not change another's.
    debug_provider = _provider(level="DEBUG")
    _provider(level="ERROR")  # constructed after, at a stricter level

    with caplog.at_level(logging.DEBUG, logger="agentcrux"):
        debug_provider.log_event("llm.call")  # INFO by default

    records = [json.loads(r.message) for r in caplog.records]
    assert [r["event"] for r in records] == ["llm.call"]


def test_start_span_error_is_logged_at_error_level(caplog):
    with caplog.at_level(logging.DEBUG, logger="agentcrux"):
        with pytest.raises(ValueError, match="boom"):
            with _provider(level="WARNING").start_span("agent.step"):
                raise ValueError("boom")

    # .start (INFO) is dropped by the WARNING threshold; .error (ERROR) gets through.
    records = [json.loads(r.message) for r in caplog.records]
    assert [r["event"] for r in records] == ["agent.step.error"]


def test_start_span_emits_start_and_end_with_duration(caplog):
    with caplog.at_level(logging.INFO, logger="agentcrux"):
        with _provider().start_span("agent.step", step=1):
            pass

    records = [json.loads(r.message) for r in caplog.records]
    assert [r["event"] for r in records] == ["agent.step.start", "agent.step.end"]
    assert records[0]["step"] == 1
    assert "duration_ms" in records[1]


def test_start_span_emits_error_event_and_reraises(caplog):
    with caplog.at_level(logging.INFO, logger="agentcrux"):
        with pytest.raises(ValueError, match="boom"):
            with _provider().start_span("agent.step"):
                raise ValueError("boom")

    records = [json.loads(r.message) for r in caplog.records]
    assert [r["event"] for r in records] == ["agent.step.start", "agent.step.error"]
    assert records[1]["error"] == "boom"
