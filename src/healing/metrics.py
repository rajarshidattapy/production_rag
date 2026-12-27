"""Healing metrics, exported to Prometheus and (when configured) OpenTelemetry.

Metric names (OTel name → Prometheus name):

    rag.healing.attempts           → rag_healing_attempts (histogram, per query)
    rag.healing.success            → rag_healing_success_total
    rag.healing.failures           → rag_healing_failures_total{failure_type}
    rag.healing.failure_type       → (same counter, the failure_type label)
    rag.healing.abstentions        → rag_healing_abstentions_total
    rag.healing.query_rewrites     → rag_healing_query_rewrites_total
    rag.healing.retrieval_retries  → rag_healing_retrieval_retries_total
    rag.healing.regenerations      → rag_healing_regenerations_total
    rag.healing.latency            → rag_healing_latency_seconds (histogram)

plus ``rag_healing_queries_total{outcome=passed|recovered|abstained}``.

The OTel meter is obtained lazily from the global meter provider; if
``src.monitoring`` never installed one (or OTel isn't installed), those calls
are no-ops and only Prometheus records.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Histogram

logger = logging.getLogger(__name__)

HEALING_REGISTRY = CollectorRegistry()


# Exported to OpenTelemetry too, as ``rag.healing.<name>``.
_OTEL_COUNTERS = (
    "success",
    "failures",
    "abstentions",
    "query_rewrites",
    "retrieval_retries",
    "regenerations",
)


class HealingMetrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()

        def counter(name: str, description: str, *labels: str) -> Counter:
            return Counter(f"rag_healing_{name}", description, labels, registry=self.registry)

        def histogram(name: str, description: str, *buckets: float) -> Histogram:
            return Histogram(
                f"rag_healing_{name}", description, buckets=buckets, registry=self.registry
            )

        self.queries = counter(
            "queries_total", "Healing-enabled queries by final outcome", "outcome"
        )
        self.attempts = histogram(
            "attempts",
            "Generate/verify attempts per healing-enabled query",
            *(1, 2, 3, 4, 5, 6, 8),
        )
        self.success = counter("success", "Queries that failed verification and were recovered")
        self.failures = counter(
            "failures", "Failed verifications by diagnosed failure type", "failure_type"
        )
        self.abstentions = counter("abstentions", "Queries that abstained after exhausting healing")
        self.query_rewrites = counter("query_rewrites", "Query rewrites performed")
        self.retrieval_retries = counter("retrieval_retries", "Retrieval retries performed")
        self.regenerations = counter("regenerations", "Answer regenerations performed")
        self.latency = histogram(
            "latency_seconds",
            "End-to-end latency of healing-enabled queries",
            *(0.25, 0.5, 1, 2, 4, 8, 16, 32, 64),
        )
        self._otel: dict[str, Any] | None = None
        self._otel_lock = threading.Lock()

    def _otel_instruments(self) -> dict[str, Any]:
        """Created on first use, once the meter provider is set. Best effort."""
        with self._otel_lock:
            if self._otel is None:
                self._otel = {}
                try:
                    from opentelemetry import metrics as otel_metrics

                    meter = otel_metrics.get_meter("rag.healing")
                    self._otel = {
                        name: meter.create_counter(f"rag.healing.{name}", unit="1")
                        for name in _OTEL_COUNTERS
                    }
                    for name, unit in (("attempts", "1"), ("latency", "s")):
                        self._otel[name] = meter.create_histogram(f"rag.healing.{name}", unit=unit)
                except Exception as exc:  # ImportError or SDK misconfiguration
                    logger.debug("OTel healing instruments unavailable: %s", exc)
            return self._otel

    def _otel_send(self, name: str, method: str, value: float, **attributes: str) -> None:
        instrument = self._otel_instruments().get(name)
        if instrument is None:
            return
        try:
            getattr(instrument, method)(value, attributes)
        except Exception as exc:
            logger.debug("OTel healing metric %s failed: %s", name, exc)

    def _increment(self, name: str, **labels: str) -> None:
        """Count one event, by the name of one of the counters above."""
        counter = getattr(self, name)
        (counter.labels(**labels) if labels else counter).inc()
        self._otel_send(name, "add", 1, **labels)

    def record_failure(self, failure_type: str) -> None:
        self._increment("failures", failure_type=failure_type)

    def record_query_rewrite(self) -> None:
        self._increment("query_rewrites")

    def record_retrieval_retry(self) -> None:
        self._increment("retrieval_retries")

    def record_regeneration(self) -> None:
        self._increment("regenerations")

    def record_outcome(self, outcome: str, attempts: int, latency: float) -> None:
        self.queries.labels(outcome=outcome).inc()
        self.attempts.observe(attempts)
        self.latency.observe(latency)
        self._otel_send("attempts", "record", attempts)
        self._otel_send("latency", "record", latency)
        if outcome == "recovered":
            self._increment("success")
        elif outcome == "abstained":
            self._increment("abstentions")

    def value(self, name: str, labels: dict[str, str] | None = None) -> float:
        """Current value of a Prometheus sample (0.0 if never recorded). Handy for tests."""
        v = self.registry.get_sample_value(name, labels or {})
        return float(v) if v is not None else 0.0


healing_metrics = HealingMetrics(HEALING_REGISTRY)
