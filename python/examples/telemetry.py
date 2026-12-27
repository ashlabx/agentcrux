"""Record spans, events and metrics locally. Run: python examples/telemetry.py"""

from agentcrux import (
    MetricsLayerConfig,
    ObservabilityLayerConfig,
    get_metrics_provider,
    get_observability_provider,
)

observability = get_observability_provider(ObservabilityLayerConfig(provider="stdlib"))
metrics = get_metrics_provider(MetricsLayerConfig(provider="in_memory"))

with observability.start_span("tool.call", tool="search"):
    observability.log_event("tool.result", results=3)
    metrics.increment("tool.calls", tool="search")

print(metrics.snapshot())
