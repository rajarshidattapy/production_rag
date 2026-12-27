from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

from .config import settings
from .metrics import MetricsCollector
from .tracing import Tracer

logger = logging.getLogger(__name__)


class BaseExtension:
    """Base class for monitoring extensions.

    Implement these lifecycle hooks to intercept and monitor queries, steps,
    and model generations.
    """

    def on_query_start(self, question: str, metadata: dict[str, Any]) -> None:
        """Called when a query execution begins."""

    def on_query_end(
        self,
        answer: str,
        citations: list[Any],
        elapsed: float,
        tokens: dict[str, int],
        cost: float,
    ) -> None:
        """Called when a query execution completes successfully."""

    def on_query_error(self, exc: Exception) -> None:
        """Called when a query execution raises an exception."""

    def on_step_start(
        self,
        step_name: str,
        input_data: dict[str, Any],
        metadata: dict[str, Any],
    ) -> None:
        """Called when a sub-step (e.g. retrieve, rerank, generate) starts."""

    def on_step_end(
        self,
        step_name: str,
        output_data: dict[str, Any],
        elapsed: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Called when a sub-step completes successfully."""

    def on_step_error(self, step_name: str, exc: Exception) -> None:
        """Called when a sub-step raises an exception."""

    def on_generation_llm_call(
        self,
        model: str,
        provider: str,
        prompt: str,
        query: str,
        response: str,
        usage: dict[str, int],
        cost: float,
    ) -> None:
        """Called when generator.generate completes a model call."""

    def on_first_token(self, ttft: float) -> None:
        """Called when the first token is received in a streaming query."""


def _safely(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call ``fn``. A telemetry failure must never break the query path."""
    try:
        return fn(*args, **kwargs)
    except Exception as e:
        logger.warning("Telemetry backend error: %s", e)
        return None


class _OpenSpans(threading.local):
    """This thread's open spans by step name, each with the context manager that closes it."""

    def __init__(self) -> None:
        self.spans: dict[str, tuple[Any, Any]] = {}


# The root span's key. A step could share the name "query", so it isn't that.
_ROOT = ""


class OTelTracingExtension(BaseExtension):
    """Extension to handle OpenTelemetry tracing for pipeline operations."""

    def __init__(self, tracer: Tracer | None = None) -> None:
        self.tracer = tracer or Tracer()
        self._open = _OpenSpans()

    def _start(self, key: str, name: str, input: dict[str, Any], metadata: dict[str, Any]) -> None:
        def start() -> None:
            context = self.tracer.trace_step(name, input=input, metadata=metadata)
            self._open.spans[key] = (context, context.__enter__())

        _safely(start)

    def _end(self, key: str, output: dict[str, Any], metadata: dict[str, Any] | None) -> None:
        context, span = self._open.spans.pop(key, (None, None))
        if context is None:
            return

        def end() -> None:
            span["output"] = output
            if metadata:
                # Reassigned rather than updated, so the OTel adapter records it.
                span["metadata"] = {**span["metadata"], **metadata}
            context.__exit__(None, None, None)

        _safely(end)

    def _fail(self, key: str, exc: Exception) -> None:
        context, _ = self._open.spans.pop(key, (None, None))
        if context is not None:
            _safely(context.__exit__, type(exc), exc, exc.__traceback__)

    def on_query_start(self, question: str, metadata: dict[str, Any]) -> None:
        self._start(_ROOT, "query", {"question": question}, metadata)

    def on_query_end(
        self,
        answer: str,
        citations: list[Any],
        elapsed: float,
        tokens: dict[str, int],
        cost: float,
    ) -> None:
        self._end(_ROOT, {"answer": answer, "citations_count": len(citations)}, None)

    def on_query_error(self, exc: Exception) -> None:
        self._fail(_ROOT, exc)

    def on_step_start(
        self, step_name: str, input_data: dict[str, Any], metadata: dict[str, Any]
    ) -> None:
        self._start(step_name, step_name, input_data, metadata)

    def on_step_end(
        self,
        step_name: str,
        output_data: dict[str, Any],
        elapsed: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._end(step_name, output_data, metadata)

    def on_step_error(self, step_name: str, exc: Exception) -> None:
        self._fail(step_name, exc)

    def on_generation_llm_call(
        self,
        model: str,
        provider: str,
        prompt: str,
        query: str,
        response: str,
        usage: dict[str, int],
        cost: float,
    ) -> None:
        if self.tracer._active_spans:
            _safely(
                self.tracer.capture_generation,
                span=self.tracer._active_spans[-1],
                model=model,
                provider=provider,
                prompt=prompt,
                query=query,
                response=response,
                cost=cost,
                **usage,
            )


class OTelMetricsExtension(BaseExtension):
    """Extension to publish metrics via OpenTelemetry collector."""

    def __init__(self, metrics: MetricsCollector | None = None) -> None:
        self.metrics = metrics or MetricsCollector(enabled=settings.enabled, prefix="rag")

    def on_query_end(
        self,
        answer: str,
        citations: list[Any],
        elapsed: float,
        tokens: dict[str, int],
        cost: float,
    ) -> None:
        _safely(self.metrics.record_latency, "query_total", elapsed)
        _safely(self.metrics.record_query_count)
        _safely(self.metrics.record_context_count, len(citations))
        _safely(self.metrics.record_tokens, tokens)
        _safely(self.metrics.record_cost, cost)

    def on_query_error(self, exc: Exception) -> None:
        _safely(self.metrics.record_error, "query_total", type(exc).__name__)

    def on_first_token(self, ttft: float) -> None:
        _safely(self.metrics.record_first_token, ttft)

    def on_step_end(
        self,
        step_name: str,
        output_data: dict[str, Any],
        elapsed: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        _safely(self.metrics.record_latency, step_name, elapsed)

    def on_step_error(self, step_name: str, exc: Exception) -> None:
        _safely(self.metrics.record_error, step_name, type(exc).__name__)


class GuardrailExtension(BaseExtension):
    """Custom pluggable extension validating content for real-time safety.

    If output toxicity or length violations are detected, raises a ValueError
    to block the query response instantly.
    """

    def __init__(self, max_length: int = 5000, blocked_keywords: list[str] | None = None) -> None:
        self.max_length = max_length
        self.blocked_keywords = blocked_keywords or [
            "restricted_secret_api_key",
            "internal_confidential",
        ]

    def on_query_start(self, question: str, metadata: dict[str, Any]) -> None:
        for keyword in self.blocked_keywords:
            if keyword in question:
                raise ValueError(f"Query contains blocked keyword: {keyword}")

    def on_query_end(
        self,
        answer: str,
        citations: list[Any],
        elapsed: float,
        tokens: dict[str, int],
        cost: float,
    ) -> None:
        if len(answer) > self.max_length:
            raise ValueError("Response length exceeds guardrail configuration limit")
        for keyword in self.blocked_keywords:
            if keyword in answer:
                raise ValueError(
                    "Response blocked by real-time output policy (contains restricted keywords)"
                )
