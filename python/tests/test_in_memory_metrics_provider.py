from agentcrux.config import MetricsLayerConfig
from agentcrux.metrics.in_memory_provider import InMemoryMetricsProvider


def _provider(level: str = "INFO") -> InMemoryMetricsProvider:
    return InMemoryMetricsProvider(MetricsLayerConfig(provider="in_memory", level=level))


def test_increment_accumulates_without_tags():
    provider = _provider()
    provider.increment("tool.calls")
    provider.increment("tool.calls")
    provider.increment("tool.calls", value=3)
    assert provider.counters["tool.calls"] == 5


def test_increment_with_different_tags_creates_separate_series():
    provider = _provider()
    provider.increment("tool.results", ok=True)
    provider.increment("tool.results", ok=True)
    provider.increment("tool.results", ok=False)
    assert provider.counters["tool.results{ok=True}"] == 2
    assert provider.counters["tool.results{ok=False}"] == 1


def test_gauge_overwrites_rather_than_accumulates():
    provider = _provider()
    provider.gauge("queue.depth", 1)
    provider.gauge("queue.depth", 3)
    assert provider.gauges["queue.depth"] == 3


def test_observe_appends_each_sample():
    provider = _provider()
    provider.observe("llm.output_tokens", 10)
    provider.observe("llm.output_tokens", 20)
    assert provider.observations["llm.output_tokens"] == [10, 20]


def test_snapshot_is_a_plain_dict_of_everything_recorded():
    provider = _provider()
    provider.increment("a")
    provider.gauge("b", 2)
    provider.observe("c", 3)

    snapshot = provider.snapshot()

    assert snapshot == {
        "counters": {"a": 1},
        "gauges": {"b": 2},
        "observations": {"c": [3]},
    }


def test_no_config_defaults_to_info_threshold():
    provider = InMemoryMetricsProvider()  # no config at all
    provider.increment("tool.calls", level="debug")
    assert provider.counters == {}


def test_level_threshold_drops_calls_below_it():
    provider = _provider(level="WARNING")

    provider.increment("tool.calls")  # INFO by default
    provider.gauge("queue.depth", 1)
    provider.observe("llm.output_tokens", 10)
    provider.increment("tool.errors", level="error")

    assert provider.counters == {"tool.errors": 1}
    assert provider.gauges == {}
    assert provider.observations == {}
