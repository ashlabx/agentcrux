"""Fields, attributes and tags named like credentials are rejected."""

import pytest

from agentcrux import (
    MetricsLayerConfig,
    ObservabilityLayerConfig,
    UnsafeTelemetryKeyError,
    get_metrics_provider,
    get_observability_provider,
)
from agentcrux._telemetry import check_keys

CREDENTIALS = [
    "token",
    "auth_token",
    "secret",
    "client_secret",
    "password",
    "db_password",
    "api_key",
    "apikey",
    "OPENAI_API_KEY",
    "dsn",
]
ALLOWED = ["tokens", "input_tokens", "output_tokens", "num_tokens", "provider", "run_id"]


@pytest.mark.parametrize("key", CREDENTIALS)
def test_credential_names_are_rejected(key):
    with pytest.raises(UnsafeTelemetryKeyError):
        check_keys({key: "value"})


@pytest.mark.parametrize("key", ALLOWED)
def test_ordinary_names_are_allowed(key):
    check_keys({key: "value"})


# At level CRITICAL these calls would be dropped, but the mistake must still surface.
@pytest.mark.parametrize("provider", ["noop", "stdlib", "otel"])
def test_every_observability_provider_checks_names(provider):
    config = ObservabilityLayerConfig(provider=provider, level="CRITICAL")
    observability = get_observability_provider(config)
    with pytest.raises(UnsafeTelemetryKeyError):
        observability.log_event("llm.call", api_key="value")
    with pytest.raises(UnsafeTelemetryKeyError):
        with observability.start_span("llm.call", api_key="value"):
            pass


@pytest.mark.parametrize("provider", ["noop", "in_memory", "stdlib", "otel"])
@pytest.mark.parametrize("method", ["increment", "gauge", "observe"])
def test_every_metrics_provider_checks_names(provider, method):
    metrics = get_metrics_provider(MetricsLayerConfig(provider=provider, level="CRITICAL"))
    with pytest.raises(UnsafeTelemetryKeyError):
        getattr(metrics, method)("llm.calls", 1, api_key="value")
