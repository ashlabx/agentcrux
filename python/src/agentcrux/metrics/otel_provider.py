"""Sends metrics to any OpenTelemetry backend over OTLP/HTTP.

Needs the `otel` extra.

Settings in `config.extra`:
    service_name         default "agentcrux"
    endpoint             default http://localhost:4318/v1/metrics
    export_interval_ms   default 5000
    headers              header name -> value
    headers_env          header name -> environment variable; use this for API keys
"""

from collections.abc import Callable
from threading import Lock
from typing import Any

from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource

from .._telemetry import check_keys, level_value, otel_attributes, otlp_headers
from ..config import MetricsLayerConfig
from .base import MetricsProvider


class OtelMetricsProvider(MetricsProvider):
    def __init__(
        self,
        config: MetricsLayerConfig | None = None,
        *,
        meter_provider: MeterProvider | None = None,
    ) -> None:
        """Pass `meter_provider` to use your own OTel setup."""
        config = config or MetricsLayerConfig()
        extra = config.extra
        if meter_provider is None:
            exporter = OTLPMetricExporter(
                endpoint=extra.get("endpoint", "http://localhost:4318/v1/metrics"),
                headers=otlp_headers(extra),
            )
            reader = PeriodicExportingMetricReader(
                exporter, export_interval_millis=extra.get("export_interval_ms", 5000)
            )
            meter_provider = MeterProvider(
                resource=Resource.create({"service.name": extra.get("service_name", "agentcrux")}),
                metric_readers=[reader],
            )
        self._meter_provider = meter_provider
        self._meter = meter_provider.get_meter("agentcrux")
        self._threshold = level_value(config.level)
        self._instruments: dict[tuple[str, str], Any] = {}
        self._lock = Lock()

    def _instrument(self, kind: str, name: str, create: Callable[[str], Any]) -> Any:
        """OTel wants each instrument created once, then reused."""
        with self._lock:
            key = (kind, name)
            if key not in self._instruments:
                self._instruments[key] = create(name)
            return self._instruments[key]

    def increment(self, name: str, value: float = 1, *, level: str = "INFO", **tags: Any) -> None:
        check_keys(tags)
        if level_value(level) >= self._threshold:
            counter = self._instrument("counter", name, self._meter.create_counter)
            counter.add(value, attributes=otel_attributes(tags))

    def gauge(self, name: str, value: float, *, level: str = "INFO", **tags: Any) -> None:
        check_keys(tags)
        if level_value(level) >= self._threshold:
            gauge = self._instrument("gauge", name, self._meter.create_gauge)
            gauge.set(value, attributes=otel_attributes(tags))

    def observe(self, name: str, value: float, *, level: str = "INFO", **tags: Any) -> None:
        check_keys(tags)
        if level_value(level) >= self._threshold:
            histogram = self._instrument("histogram", name, self._meter.create_histogram)
            histogram.record(value, attributes=otel_attributes(tags))

    def shutdown(self) -> None:
        self._meter_provider.shutdown()
