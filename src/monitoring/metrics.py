from __future__ import annotations

import atexit
import json
import logging
import os
from pathlib import Path
from typing import Any

from .config import settings

logger = logging.getLogger(__name__)


class MetricsCollector:
    """OpenTelemetry-based metrics collector for RAG pipeline observability.

    Records latency histograms (P50/P95), error counters, query counts,
    context usage, and cost estimates. Designed for Prometheus scraping.

    Usage:
        mc = MetricsCollector(enabled=settings.enabled, prefix="rag")
        mc.record_latency("retrieve", 0.342)
        mc.record_error("generate", "RateLimitError")
    """

    def __init__(self, enabled: bool = True, prefix: str = "rag") -> None:
        self.enabled = enabled
        self.prefix = prefix
        self._meter: Any = None
        # By name without the prefix. Empty when disabled, so recording does nothing.
        self._histograms: dict[str, Any] = {}
        self._counters: dict[str, Any] = {}

        self.latencies: list[float] = []
        self.costs: list[float] = []
        self.errors_count: int = 0
        self.queries_count: int = 0

        if enabled:
            self._init_meter()

    def _init_meter(self) -> None:
        logging.getLogger("opentelemetry").setLevel(logging.ERROR)
        try:
            from opentelemetry import metrics
            from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
            from opentelemetry.sdk.metrics import MeterProvider
            from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
        except ImportError as exc:
            logger.warning("OTel packages not installed, metrics disabled: %s", exc)
            self.enabled = False
            return

        reader = PeriodicExportingMetricReader(
            OTLPMetricExporter(
                endpoint=f"{settings.otel_exporter_otlp_endpoint}/v1/metrics",
                timeout=settings.otel_export_timeout_ms // 1000,
            ),
            export_interval_millis=settings.otel_export_interval_ms,
            export_timeout_millis=settings.otel_export_timeout_ms,
        )
        provider = MeterProvider(metric_readers=[reader])
        metrics.set_meter_provider(provider)
        atexit.register(provider.shutdown)
        self._meter = metrics.get_meter(settings.otel_service_name)

        for step in ("retrieve", "rerank", "generate", "query_total"):
            self._histogram(f"{step}_latency_seconds", f"Latency of {step} step in seconds", "s")
            self._counter(f"{step}_errors_total", f"Total errors in {step} step")
        self._counter("queries_total", "Total number of RAG queries")
        self._histogram("context_chunks_per_query", "Number of context chunks used per query")
        self._histogram("cost_per_query_dollars", "Estimated cost per query in USD", "$")
        for kind in ("prompt", "completion", "total"):
            self._histogram(f"tokens_{kind}", f"Number of {kind} tokens per query")
        self._histogram(
            "time_to_first_token_seconds", "Time to first token in streaming queries", "s"
        )
        logger.info("OTel meter initialised with prefix '%s'", self.prefix)

    def _histogram(self, name: str, description: str, unit: str = "1") -> None:
        self._histograms[name] = self._meter.create_histogram(
            name=f"{self.prefix}_{name}", description=description, unit=unit
        )

    def _counter(self, name: str, description: str) -> None:
        self._counters[name] = self._meter.create_counter(
            name=f"{self.prefix}_{name}", description=description, unit="1"
        )

    def _observe(self, name: str, value: float) -> None:
        if name in self._histograms:
            self._histograms[name].record(value)

    def _increment(self, name: str, attributes: dict[str, str] | None = None) -> None:
        if name in self._counters:
            self._counters[name].add(1, attributes)

    def record_latency(self, step: str, seconds: float) -> None:
        if step == "query_total":
            self.latencies.append(seconds)
        self._observe(f"{step}_latency_seconds", seconds)

    def record_error(self, step: str, error_type: str) -> None:
        self.errors_count += 1
        self._increment(f"{step}_errors_total", {"error_type": error_type})

    def record_query_count(self) -> None:
        self.queries_count += 1
        self._increment("queries_total")

    def record_context_count(self, count: int) -> None:
        self._observe("context_chunks_per_query", count)

    def record_cost(self, cost: float) -> None:
        self.costs.append(cost)
        self._observe("cost_per_query_dollars", cost)

    def record_tokens(self, tokens: dict[str, int]) -> None:
        for kind, count in tokens.items():
            self._observe(f"tokens_{kind}", count)

    def record_first_token(self, seconds: float) -> None:
        self._observe("time_to_first_token_seconds", seconds)

    def export_summary(self, path: str | Path) -> None:
        ordered = sorted(self.latencies)

        def percentile(share: float) -> float:
            return ordered[min(int(len(ordered) * share), len(ordered) - 1)] if ordered else 0.0

        summary = {
            "p50_latency": percentile(0.50),
            "p95_latency": percentile(0.95),
            "avg_cost": sum(self.costs) / len(self.costs) if self.costs else 0.0,
            "total_queries": self.queries_count,
            "errors": self.errors_count,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with open(fd, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info("Metrics summary exported to %s", path)
