from agentcrux.metrics.noop_provider import NoopMetricsProvider


def _provider() -> NoopMetricsProvider:
    return NoopMetricsProvider()


def test_increment_is_a_no_op():
    _provider().increment("some.counter", region="us")


def test_gauge_is_a_no_op():
    _provider().gauge("some.gauge", 42)


def test_observe_is_a_no_op():
    _provider().observe("some.histogram", 1.23)
