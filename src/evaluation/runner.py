"""Evaluation runner — executes golden dataset against the pipeline and reports results."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from src.evaluation.dataset import EvalExample, GoldenDataset
from src.evaluation.metrics import (
    AnswerRelevanceScorer,
    ContextPrecisionScorer,
    ContextRecallScorer,
    FaithfulnessScorer,
)
from src.pipeline import RAGPipeline, retrieval_owners

logger = logging.getLogger(__name__)


@dataclass
class EvalResult:
    """Result of evaluating a single example against the pipeline."""

    example_id: str
    question: str
    generated_answer: str
    reference_answer: str
    faithfulness_score: float = 0.0
    is_faithful: bool = False
    unsupported_claims: list[str] = field(default_factory=list)
    answer_relevance_score: float = 0.0
    is_relevant: bool = False
    context_precision_score: float = 0.0
    context_recall_score: float = 0.0
    contexts_used: int = 0
    contexts: list[dict[str, Any]] = field(default_factory=list)
    passed: bool = False
    correctness_score: float | None = None
    correctness_reason: str | None = None


class EvaluationRunner:
    """Runs the golden evaluation dataset against the RAG pipeline and enforces quality gates.

    Designed for CI integration: returns a non-zero exit code when quality
    drops below the configured threshold.
    """

    def __init__(
        self,
        pipeline: RAGPipeline | None = None,
        dataset: GoldenDataset | None = None,
        faithfulness_threshold: float = 0.7,
        eval_model: str = "gpt-4o-mini",
        eval_provider: Literal["openai", "anthropic"] = "openai",
        results_dir: Path | str | None = None,
        max_workers: int = 4,
        owners: tuple[str, ...] | None = None,
        correctness_scorer: Any | None = None,
    ) -> None:
        self.pipeline = pipeline or RAGPipeline()
        self.dataset = dataset or GoldenDataset()
        self.faithfulness_threshold = faithfulness_threshold
        self.eval_model = eval_model
        self.eval_provider = eval_provider
        self.results_dir = Path(results_dir) if results_dir else Path("data/eval_results")
        self.max_workers = max_workers
        # Evaluation must use the same visibility boundary as the knowledge base it
        # measures. ``None`` preserves the trusted, all-documents behavior used by
        # local single-corpus deployments; service callers should pass one owner.
        self.owners = owners
        self.correctness_scorer = correctness_scorer

        self.scorer = FaithfulnessScorer(model=eval_model, provider=eval_provider)
        self.relevance_scorer = AnswerRelevanceScorer(model=eval_model, provider=eval_provider)
        self.context_precision_scorer = ContextPrecisionScorer(
            model=eval_model, provider=eval_provider
        )
        self.context_recall_scorer = ContextRecallScorer(model=eval_model, provider=eval_provider)

    # ------------------------------------------------------------------
    # Run evaluation
    # ------------------------------------------------------------------

    def run(
        self,
        use_hybrid: bool = False,
        use_reranker: bool = False,
        fail_on_threshold: bool = False,
        self_heal: bool | None = None,
    ) -> list[EvalResult]:
        """Run the full evaluation suite.

        Args:
            use_hybrid: Enable hybrid search (Phase 2).
            use_reranker: Enable cross-encoder re-ranking (Phase 2).
            fail_on_threshold: If True, raise EvaluationFailed when quality
                              drops below threshold (for CI use).
            self_heal: Run queries through the self-healing loop (None = config default).

        Returns:
            List of EvalResult objects.

        Raises:
            EvaluationFailed: When fail_on_threshold=True and scores are below threshold.
        """
        examples = self.dataset.examples
        if not examples:
            logger.warning("No evaluation examples found. Load the dataset first.")
            return []

        if self.max_workers > 1 and len(examples) > 1:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                results = list(
                    pool.map(
                        lambda ex: self._evaluate_single(ex, use_hybrid, use_reranker, self_heal),
                        examples,
                    )
                )
        else:
            results = [
                self._evaluate_single(example, use_hybrid, use_reranker, self_heal)
                for example in examples
            ]

        # Save results
        self._save_results(results)

        # Report summary
        summary = self.summarize(results)
        logger.info("Evaluation complete: %s", json.dumps(summary, indent=2))

        # Enforce quality gate
        if fail_on_threshold and not self._check_threshold(results):
            raise EvaluationFailed(
                f"Faithfulness threshold ({self.faithfulness_threshold}) not met. "
                f"Average: {summary['avg_faithfulness']:.2f}, "
                f"Pass rate: {summary['pass_rate']:.1%}"
            )

        return results

    def _evaluate_single(
        self,
        example: EvalExample,
        use_hybrid: bool,
        use_reranker: bool,
        self_heal: bool | None = None,
    ) -> EvalResult:
        """Evaluate a single example."""
        # Only pass self_heal when set so pipelines/wrappers without it still work.
        extra = {} if self_heal is None else {"self_heal": self_heal}
        owner_token = retrieval_owners.set(self.owners) if self.owners is not None else None
        try:
            answer, citations = self.pipeline.query(
                example.question,
                use_hybrid=use_hybrid,
                use_reranker=use_reranker,
                **extra,
            )
        finally:
            if owner_token is not None:
                retrieval_owners.reset(owner_token)

        # Build contexts from citations for faithfulness scoring
        contexts = [{"document": c.text, "metadata": {"source": c.source}} for c in citations]

        # Score faithfulness
        score_result = self.scorer.score(answer, contexts)
        faithfulness_score = score_result.get("faithfulness_score", 0.0)
        is_faithful = score_result.get("faithful", False)
        unsupported = score_result.get("unsupported_claims", [])

        # Score answer relevance
        relevance_result = self.relevance_scorer.score(example.question, answer)
        answer_relevance_score = relevance_result.get("relevance_score", 0.0)
        is_relevant = relevance_result.get("relevant", False)

        # Score context precision (are retrieved chunks relevant, ranked well?)
        precision_result = self.context_precision_scorer.score(example.question, contexts)
        context_precision_score = precision_result.get("context_precision_score", 0.0)

        # Score context recall (does retrieval cover the reference answer?)
        recall_result = self.context_recall_scorer.score(example.reference_answer, contexts)
        context_recall_score = recall_result.get("context_recall_score", 0.0)

        correctness = None
        if self.correctness_scorer is not None:
            correctness = self.correctness_scorer.score(
                example.question, answer, example.reference_answer
            )

        return EvalResult(
            example_id=example.id,
            question=example.question,
            generated_answer=answer,
            reference_answer=example.reference_answer,
            faithfulness_score=faithfulness_score,
            is_faithful=is_faithful,
            unsupported_claims=unsupported,
            answer_relevance_score=answer_relevance_score,
            is_relevant=is_relevant,
            context_precision_score=context_precision_score,
            context_recall_score=context_recall_score,
            contexts_used=len(citations),
            contexts=contexts,
            passed=faithfulness_score >= self.faithfulness_threshold,
            correctness_score=correctness[0] if correctness is not None else None,
            correctness_reason=correctness[1] if correctness is not None else None,
        )

    # ------------------------------------------------------------------
    # Results & Reporting
    # ------------------------------------------------------------------

    def _save_results(self, results: list[EvalResult]) -> None:
        """Persist evaluation results to a timestamped JSON file."""
        self.results_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.results_dir / f"eval_{timestamp}.json"

        data = {
            "timestamp": timestamp,
            "threshold": self.faithfulness_threshold,
            "dataset_path": str(self.dataset.path),
            "owners": list(self.owners) if self.owners is not None else None,
            "results": [asdict(r) for r in results],
            "summary": self.summarize(results),
        }

        with path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info("Results saved to %s", path)

    @staticmethod
    def summarize(results: list[EvalResult]) -> dict[str, Any]:
        """Compute aggregate statistics over evaluation results."""
        if not results:
            return {"count": 0}

        faith_scores = [r.faithfulness_score for r in results]
        rel_scores = [r.answer_relevance_score for r in results]
        precision_scores = [r.context_precision_score for r in results]
        recall_scores = [r.context_recall_score for r in results]
        passed = sum(1 for r in results if r.passed)
        faithful = sum(1 for r in results if r.is_faithful)
        relevant = sum(1 for r in results if r.is_relevant)

        summary = {
            "count": len(results),
            "passed": passed,
            "failed": len(results) - passed,
            "avg_faithfulness": round(sum(faith_scores) / len(faith_scores), 4),
            "min_faithfulness": round(min(faith_scores), 4),
            "max_faithfulness": round(max(faith_scores), 4),
            "pass_rate": round(passed / len(results), 4),
            "faithful_count": faithful,
            "avg_answer_relevance": round(sum(rel_scores) / len(rel_scores), 4),
            "relevant_count": relevant,
            "avg_context_precision": round(sum(precision_scores) / len(precision_scores), 4),
            "avg_context_recall": round(sum(recall_scores) / len(recall_scores), 4),
            "avg_contexts_used": round(sum(r.contexts_used for r in results) / len(results), 1),
        }
        correctness_scores = [
            r.correctness_score for r in results if r.correctness_score is not None
        ]
        if correctness_scores:
            summary["avg_correctness"] = round(sum(correctness_scores) / len(correctness_scores), 4)
        return summary

    def _check_threshold(self, results: list[EvalResult]) -> bool:
        """Check if aggregate scores meet the quality threshold."""
        summary = self.summarize(results)
        avg = summary["avg_faithfulness"]
        return avg >= self.faithfulness_threshold

    def print_report(self, results: list[EvalResult]) -> None:
        """Print a human-readable evaluation report to stdout."""
        summary = self.summarize(results)
        print("=" * 60)
        print("RAG EVALUATION REPORT")
        print("=" * 60)
        print(f"  Examples evaluated:  {summary['count']}")
        print(f"  Passed:              {summary['passed']}")
        print(f"  Failed:              {summary['failed']}")
        print(f"  Pass rate:           {summary['pass_rate']:.1%}")
        print(f"  Avg faithfulness:    {summary['avg_faithfulness']:.4f}")
        print(f"  Min faithfulness:    {summary['min_faithfulness']:.4f}")
        print(f"  Max faithfulness:    {summary['max_faithfulness']:.4f}")
        print(f"  Avg answer relevance:{summary['avg_answer_relevance']:.4f}")
        print(f"  Avg context precision:{summary['avg_context_precision']:.4f}")
        print(f"  Avg context recall: {summary['avg_context_recall']:.4f}")
        if "avg_correctness" in summary:
            print(f"  Avg correctness:     {summary['avg_correctness']:.4f}")
        print(f"  Threshold:           {self.faithfulness_threshold}")
        print()

        for i, r in enumerate(results, 1):
            status = "PASS" if r.passed else "FAIL"
            print(f"  {i}. [{status}] Q: {r.question[:60]}...")
            print(
                f"     Faithfulness: {r.faithfulness_score:.4f}  Relevance: {r.answer_relevance_score:.4f}  "
                f"Ctx Precision: {r.context_precision_score:.4f}  Ctx Recall: {r.context_recall_score:.4f}"
            )
            print()

    def export_ci_summary(
        self, results: list[EvalResult], output_path: str = "eval-summary.json"
    ) -> None:
        """Export a minimal CI-friendly summary (used by GitHub Actions)."""
        # Resolve symlinks and normalise the path before writing.
        # This eliminates any `..` components in the supplied string and
        # ensures the log message shows the real on-disk location.
        resolved = Path(output_path).resolve()

        summary = self.summarize(results)
        summary["threshold_met"] = self._check_threshold(results)
        summary["faithfulness_threshold"] = self.faithfulness_threshold
        resolved.parent.mkdir(parents=True, exist_ok=True)
        with resolved.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        logger.info("CI summary exported to %s", resolved)


class EvaluationFailed(Exception):
    """Raised when evaluation scores fall below the configured threshold."""

    pass
