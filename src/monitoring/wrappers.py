from __future__ import annotations

import asyncio
import contextvars
import logging
import threading
import time
from collections.abc import AsyncGenerator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

from src.generation.generator import get_default_system_prompt
from src.pipeline import _detect_language
from src.utils.i18n import default_locale
from src.utils.usage import UsageTracker, request_usage

from .extensions import BaseExtension, OTelMetricsExtension, OTelTracingExtension
from .tracing import Tracer

logger = logging.getLogger(__name__)

_NO_TOKENS = {"prompt": 0, "completion": 0, "total": 0}


class _HookObserver:
    """Adapts the healing engine's observer protocol onto extension lifecycle hooks."""

    def __init__(self, run_hook: Callable[..., None]) -> None:
        self.on_step_start = partial(run_hook, "on_step_start")
        self.on_step_end = partial(run_hook, "on_step_end")
        self.on_step_error = partial(run_hook, "on_step_error")


def _count_tokens(text: str, model: str = "gpt-4") -> int:
    """Count tokens with tiktoken when available, else estimate from the length."""
    try:
        import tiktoken

        return len(tiktoken.encoding_for_model(model).encode(text))
    except Exception:
        return max(1, len(text) // 4)


def _query_metadata(
    top_k: int | None, use_hybrid: bool, use_reranker: bool, **extra: Any
) -> dict[str, Any]:
    return {"hybrid": use_hybrid, "reranker": use_reranker, "top_k": top_k, **extra}


class MonitoredRAGPipeline:
    """Instrumented wrapper around RAGPipeline.

    Adds OpenTelemetry traces and metrics to every pipeline step
    via a pluggable extension architecture.

    Trace nesting and per-query token totals are thread-local, because the HTTP service
    runs concurrent queries, each on its own worker thread.
    """

    def __init__(
        self,
        pipeline: Any,
        tracer: Tracer | None = None,
        metrics: Any | None = None,
        extensions: list[BaseExtension] | None = None,
    ) -> None:
        self._usage_local = threading.local()
        self._pipeline = pipeline
        self.extensions = extensions or []

        tracing = next((e for e in self.extensions if isinstance(e, OTelTracingExtension)), None)
        if tracing is None:
            tracing = OTelTracingExtension(tracer)
            self.extensions.append(tracing)
        self._tracer = tracing.tracer
        if not any(isinstance(e, OTelMetricsExtension) for e in self.extensions):
            self.extensions.append(OTelMetricsExtension(metrics))

        self._instrument_pipeline()

    @property
    def _last_query_tokens(self) -> dict[str, int]:
        return getattr(self._usage_local, "tokens", _NO_TOKENS)

    @_last_query_tokens.setter
    def _last_query_tokens(self, value: dict[str, int]) -> None:
        self._usage_local.tokens = value

    def __getattr__(self, name: str) -> Any:
        # The API reaches pipeline internals (stores, retrievers). Instrumented steps are
        # patched onto the wrapped pipeline itself, so delegation still goes through them.
        if name == "_pipeline":
            raise AttributeError(name)
        return getattr(self._pipeline, name)

    def _run_hook(self, hook_name: str, *args: Any, **kwargs: Any) -> None:
        for ext in self.extensions:
            hook = getattr(ext, hook_name, None)
            if hook is None:
                continue
            try:
                hook(*args, **kwargs)
            except ValueError:  # a guardrail refusing the query or answer
                raise
            except Exception as e:
                logger.warning(
                    "Extension hook %s failed on %s: %s", hook_name, type(ext).__name__, e
                )

    @contextmanager
    def _step(
        self, name: str, input_data: dict[str, Any], annotate: bool = False
    ) -> Iterator[dict[str, Any]]:
        """Report a step's start, then its end or error. The caller fills in the output.

        ``annotate`` also adds the output to the span's metadata.
        """
        self._run_hook("on_step_start", name, input_data, {})
        start = time.monotonic()
        output: dict[str, Any] = {}
        try:
            yield output
        except Exception as exc:
            self._run_hook("on_step_error", name, exc)
            raise
        metadata = {"metadata": output} if annotate else {}
        self._run_hook("on_step_end", name, output, time.monotonic() - start, **metadata)

    def _cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        generator = self._pipeline.generator
        return self._tracer._pricing.get_cost(
            generator.provider, generator.model, prompt_tokens, completion_tokens
        )

    def _instrument_pipeline(self) -> None:
        pipeline = self._pipeline
        if not hasattr(pipeline, "generator"):
            return
        original_retrieve = pipeline._retrieve
        original_rerank = pipeline._apply_reranker
        original_generate = pipeline.generator.generate

        def monitored_retrieve(query: str, **options: Any):
            # Self-healing retries pass overrides (fetch_k, alpha); record only those set.
            defaults = {"use_hybrid": False, "use_reranker": False, "k": 5, "lang": "en"}
            options = {**defaults, **{k: v for k, v in options.items() if v is not None}}
            with self._step("retrieve", {"query": query, **options}, annotate=True) as output:
                contexts = original_retrieve(query, **options)
                output["chunk_ids"] = [ctx.get("id") for ctx in contexts]
                output["chunks"] = []
                for ctx in contexts:
                    meta = ctx.get("metadata", {})
                    output["chunks"].append(
                        {
                            "id": ctx.get("id"),
                            "source": meta.get("source", meta.get("filename", "unknown")),
                            "title": meta.get("title", meta.get("source", "unknown")),
                            "score": ctx.get("score"),
                        }
                    )
            return contexts

        def monitored_rerank(query: str, contexts: list[dict[str, Any]], top_k: int = 5):
            input_data = {"query": query, "contexts_count": len(contexts), "top_k": top_k}
            with self._step("rerank", input_data, annotate=True) as output:
                reranked = original_rerank(query, contexts, top_k=top_k)
                reranker = pipeline._reranker
                output.update(
                    model=reranker.model_name if reranker is not None else "unknown",
                    pre_scores={ctx.get("id"): ctx.get("score") for ctx in contexts},
                    post_scores={ctx.get("id"): ctx.get("score") for ctx in reranked},
                    selected_ids=[ctx.get("id") for ctx in reranked],
                )
            return reranked

        def monitored_generate(
            query: str, contexts: list[dict[str, Any]], system_prompt: str | None = None
        ) -> str:
            generator = pipeline.generator
            prompt = (system_prompt or get_default_system_prompt()).format(
                context=generator._format_context(contexts)
            )
            input_data = {"query": query, "contexts_count": len(contexts)}
            with self._step("generate", input_data) as output:
                # A tracker of its own isolates this call's usage, which LLMClient records.
                # Its totals are added to the request's tracker, which feeds the
                # X-RAG-*-Tokens headers.
                outer_tracker = request_usage.get()
                call = UsageTracker()
                usage_token = request_usage.set(call)
                try:
                    answer = original_generate(query, contexts, system_prompt=system_prompt)
                finally:
                    request_usage.reset(usage_token)
                if outer_tracker is not None:
                    outer_tracker.add_call(
                        call.prompt_tokens, call.completion_tokens, call.total_latency
                    )
                cost = self._cost(call.prompt_tokens, call.completion_tokens)
                self._last_query_tokens = {
                    "prompt": call.prompt_tokens,
                    "completion": call.completion_tokens,
                    "total": call.total_tokens,
                }
                self._usage_local.cost = cost
                self._report_llm_call(prompt, query, answer, self._last_query_tokens, cost)
                output["answer"] = answer
            return answer

        pipeline._retrieve = monitored_retrieve
        pipeline._apply_reranker = monitored_rerank
        pipeline.generator.generate = monitored_generate
        # Self-healing steps (retrieve_attempt_N, query_rewrite, verify_attempt_N, ...) go
        # through the same hooks, so each attempt is its own span under the query trace.
        pipeline.set_healing_observer(_HookObserver(self._run_hook))

    def _report_llm_call(
        self, prompt: str, query: str, answer: str, tokens: dict[str, int], cost: float
    ) -> None:
        generator = self._pipeline.generator
        self._run_hook(
            "on_generation_llm_call",
            model=generator.model,
            provider=generator.provider,
            prompt=prompt,
            query=query,
            response=answer,
            usage={f"{kind}_tokens": count for kind, count in tokens.items()},
            cost=cost,
        )

    def ingest(self, source: Path | str, **options: Any) -> int:
        with self._step("ingest", {"source": str(source)}) as output:
            output["chunks_ingested"] = self._pipeline.ingest(source, **options)
        return output["chunks_ingested"]

    def _traced_query(
        self,
        question: str,
        metadata: dict[str, Any],
        run: Callable[[], Any],
        parts: Callable[[Any], tuple[str, list[Any]]],
    ) -> Any:
        """Run a query inside a root span. ``parts`` picks its answer and citations."""
        start = time.monotonic()
        self._last_query_tokens = _NO_TOKENS
        self._usage_local.cost = 0.0
        self._run_hook("on_query_start", question, metadata)
        try:
            result = run()
        except Exception as exc:
            self._run_hook("on_query_error", exc)
            raise
        self._run_hook(
            "on_query_end",
            *parts(result),
            time.monotonic() - start,
            self._last_query_tokens,
            self._usage_local.cost,
        )
        return result

    def query(
        self,
        question: str,
        top_k: int | None = None,
        use_hybrid: bool = False,
        use_reranker: bool = False,
        self_heal: bool | None = None,
    ) -> tuple[str, list[Any]]:
        healing = {} if self_heal is None else {"self_heal": self_heal}
        run = partial(
            self._pipeline.query,
            question,
            top_k=top_k,
            use_hybrid=use_hybrid,
            use_reranker=use_reranker,
            **healing,
        )
        metadata = _query_metadata(top_k, use_hybrid, use_reranker, **healing)
        return self._traced_query(question, metadata, run, lambda result: result)

    def query_with_healing(
        self,
        question: str,
        top_k: int | None = None,
        use_hybrid: bool = False,
        use_reranker: bool = False,
    ) -> Any:
        """Traced self-healing query.

        Produces a ``query`` root span whose children are the per-attempt
        healing steps (``retrieve_attempt_1``, ``verify_attempt_1``,
        ``query_rewrite``, ``retrieve_attempt_2``, ...).
        """
        run = partial(
            self._pipeline.query_with_healing,
            question,
            top_k=top_k,
            use_hybrid=use_hybrid,
            use_reranker=use_reranker,
        )
        metadata = _query_metadata(top_k, use_hybrid, use_reranker, self_heal=True)
        return self._traced_query(question, metadata, run, lambda r: (r.answer, r.citations))

    # On a worker thread, so the whole trace nests on that one thread.
    async def query_async(self, *args: Any, **options: Any) -> tuple[str, list[Any]]:
        return await asyncio.to_thread(self.query, *args, **options)

    async def query_with_healing_async(self, *args: Any, **options: Any) -> Any:
        return await asyncio.to_thread(self.query_with_healing, *args, **options)

    async def stream_answer(
        self,
        question: str,
        top_k: int | None = None,
        use_hybrid: bool = False,
        use_reranker: bool = False,
    ) -> AsyncGenerator[tuple[str, Any], None]:
        """Traced ``RAGPipeline.stream_answer``.

        Spans are nested per thread, so every hook and blocking step of one stream runs on
        its own single-thread executor, while tokens arrive on the event loop. Token counts
        are estimates because streaming responses do not report usage.
        """
        loop = asyncio.get_running_loop()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rag-stream-trace")

        async def run_blocking(fn: Any, *args: Any, **kwargs: Any) -> Any:
            context = contextvars.copy_context()
            return await loop.run_in_executor(executor, partial(context.run, fn, *args, **kwargs))

        hook = partial(run_blocking, self._run_hook)
        generator = self._pipeline.generator
        start = time.monotonic()
        contexts: list[Any] = []
        tokens: list[str] = []
        awaiting_first_token = True
        generation_started = False

        try:
            await hook(
                "on_query_start",
                question,
                _query_metadata(top_k, use_hybrid, use_reranker, streaming=True),
            )
            async for kind, value in self._pipeline.stream_answer(
                question,
                top_k=top_k,
                use_hybrid=use_hybrid,
                use_reranker=use_reranker,
                run_blocking=run_blocking,
            ):
                if kind == "contexts":
                    contexts = value
                    input_data = {"query": question, "contexts_count": len(contexts)}
                    await hook("on_step_start", "generate", input_data, {})
                    generation_started = True
                elif kind == "token":
                    if awaiting_first_token and value:
                        awaiting_first_token = False
                        await hook("on_first_token", time.monotonic() - start)
                    tokens.append(value)
                elif kind == "citations":
                    answer = "".join(tokens)
                    with default_locale(_detect_language(question)):  # as the pipeline does
                        prompt = get_default_system_prompt()
                    prompt = prompt.format(context=generator._format_context(contexts))
                    used = _count_tokens(f"{prompt}\n{question}", generator.model)
                    made = _count_tokens(answer, generator.model)
                    totals = {"prompt": used, "completion": made, "total": used + made}
                    cost = self._cost(used, made)
                    await run_blocking(
                        self._report_llm_call, prompt, question, answer, totals, cost
                    )
                    elapsed = time.monotonic() - start
                    await hook("on_step_end", "generate", {"answer": answer}, elapsed)
                    generation_started = False
                    elapsed = time.monotonic() - start
                    await hook("on_query_end", answer, value, elapsed, totals, cost)
                yield (kind, value)
        except Exception as exc:
            if generation_started:
                await hook("on_step_error", "generate", exc)
            await hook("on_query_error", exc)
            raise
        finally:
            executor.shutdown(wait=False)

    def reset(self) -> None:
        with self._step("reset", {}):
            self._pipeline.reset()
