from agentcrux.observability.noop_provider import NoopObservabilityProvider


def _provider() -> NoopObservabilityProvider:
    return NoopObservabilityProvider()


def test_log_event_is_a_no_op():
    _provider().log_event("some.event", foo="bar")


def test_start_span_yields_and_swallows_nothing():
    provider = _provider()
    with provider.start_span("some.span", foo="bar"):
        pass


def test_start_span_still_propagates_exceptions():
    provider = _provider()
    try:
        with provider.start_span("some.span"):
            raise ValueError("boom")
    except ValueError as exc:
        assert str(exc) == "boom"
    else:
        raise AssertionError("expected ValueError to propagate")
