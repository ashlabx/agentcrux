"""Sends spans and logs to any OpenTelemetry backend over OTLP/HTTP.

Needs the `otel` extra. Events logged inside a span carry its trace and span IDs.

Settings in `config.extra`:
    service_name      default "agentcrux"
    traces_endpoint   default http://localhost:4318/v1/traces
    logs_endpoint     default http://localhost:4318/v1/logs
    optional          True to drop data while nothing listens there, instead of retrying
    headers           header name -> value
    headers_env       header name -> environment variable; use this for API keys
"""

import socket
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlsplit

from opentelemetry.exporter.otlp.proto.http.log_exporter import OTLPLogExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.logs import SeverityNumber
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import BatchLogRecordProcessor, LogRecordExportResult
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExportResult
from opentelemetry.trace import Span as NativeSpan
from opentelemetry.trace import Status, StatusCode

from .._telemetry import check_keys, level_value, otel_attributes, otlp_headers
from ..config import ObservabilityLayerConfig
from .base import ObservabilityProvider, Span

_SEVERITY = {
    "DEBUG": SeverityNumber.DEBUG,
    "INFO": SeverityNumber.INFO,
    "WARNING": SeverityNumber.WARN,
    "ERROR": SeverityNumber.ERROR,
    "CRITICAL": SeverityNumber.FATAL,
}


class _Optional:
    """An exporter that drops what it gets while nobody listens."""

    def __init__(self, exporter: Any, endpoint: str, dropped: Any) -> None:
        self._exporter, self._dropped = exporter, dropped
        url = urlsplit(endpoint)
        self._address = (url.hostname, url.port or (443 if url.scheme == "https" else 80))

    def export(self, batch: Sequence[Any], **options: Any) -> Any:
        try:
            socket.create_connection(self._address, timeout=2).close()
        except OSError:
            return self._dropped
        return self._exporter.export(batch, **options)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._exporter, name)


class _OtelSpan(Span):
    def __init__(self, native: NativeSpan) -> None:
        super().__init__()
        self._native = native

    def set(self, **attrs: Any) -> None:
        super().set(**attrs)
        self._native.set_attributes(otel_attributes(attrs))


class OtelObservabilityProvider(ObservabilityProvider):
    def __init__(
        self,
        config: ObservabilityLayerConfig | None = None,
        *,
        tracer_provider: TracerProvider | None = None,
        logger_provider: LoggerProvider | None = None,
    ) -> None:
        """Pass `tracer_provider`/`logger_provider` to use your own OTel setup."""
        config = config or ObservabilityLayerConfig()
        extra = config.extra
        headers = otlp_headers(extra)
        resource = Resource.create({"service.name": extra.get("service_name", "agentcrux")})

        if tracer_provider is None:
            endpoint = extra.get("traces_endpoint", "http://localhost:4318/v1/traces")
            tracer_provider = TracerProvider(resource=resource)
            spans: Any = OTLPSpanExporter(endpoint=endpoint, headers=headers)
            if extra.get("optional"):
                spans = _Optional(spans, endpoint, SpanExportResult.SUCCESS)
            tracer_provider.add_span_processor(BatchSpanProcessor(spans))
        if logger_provider is None:
            endpoint = extra.get("logs_endpoint", "http://localhost:4318/v1/logs")
            logger_provider = LoggerProvider(resource=resource)
            logs: Any = OTLPLogExporter(endpoint=endpoint, headers=headers)
            if extra.get("optional"):
                logs = _Optional(logs, endpoint, LogRecordExportResult.SUCCESS)
            logger_provider.add_log_record_processor(BatchLogRecordProcessor(logs))

        self._tracer_provider = tracer_provider
        self._logger_provider = logger_provider
        self._tracer = tracer_provider.get_tracer("agentcrux")
        self._logger = logger_provider.get_logger("agentcrux")
        self._threshold = level_value(config.level)

    def log_event(self, event: str, *, level: str = "INFO", **fields: Any) -> None:
        check_keys(fields)
        if level_value(level) < self._threshold:
            return
        self._logger.emit(
            body=event,
            event_name=event,
            attributes=otel_attributes(fields),
            severity_number=_SEVERITY.get(level.upper(), SeverityNumber.INFO),
        )

    @contextmanager
    def start_span(self, name: str, /, **attrs: Any) -> Iterator[Span]:
        check_keys(attrs)
        # OTel's own exception handling is off: it would miss task cancellation.
        with self._tracer.start_as_current_span(
            name,
            attributes=otel_attributes(attrs),
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                yield _OtelSpan(span)
            except BaseException as exc:
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc) or type(exc).__name__))
                raise

    def shutdown(self) -> None:
        self._tracer_provider.shutdown()
        self._logger_provider.shutdown()
