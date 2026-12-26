#!/usr/bin/env python3
"""CLI script to run golden evaluation dataset against the RAG pipeline.

Usage:
    python scripts/evaluate.py --dataset tenant-a.jsonl # Run a corpus-specific evaluation
    python scripts/evaluate.py --demo-dataset           # Run the bundled sample-corpus demo
    python scripts/evaluate.py --hybrid --reranker       # With Phase 2 features
    python scripts/evaluate.py --fail-on-threshold       # Exit non-zero if below threshold (CI mode)
    python scripts/evaluate.py --create-sample-dataset   # Create a sample dataset first
    python scripts/evaluate.py --provider anthropic      # Use Anthropic as eval judge
    python scripts/evaluate.py --self-heal               # Standard eval with self-healing on
    python scripts/evaluate.py --healing-report --hybrid # Baseline vs. healing on the hard set
"""

from __future__ import annotations

import argparse
import atexit
import logging
import os
import sys
from typing import Any

from src.config import settings
from src.deploy.secret_files import secret_value
from src.evaluation.dataset import GoldenDataset
from src.evaluation.runner import EvaluationFailed, EvaluationRunner
from src.pipeline import RAGPipeline

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG evaluation suite")
    parser.add_argument(
        "--hybrid", action="store_true", help="Enable hybrid search during evaluation"
    )
    parser.add_argument("--reranker", action="store_true", help="Enable cross-encoder re-ranker")
    parser.add_argument(
        "--fail-on-threshold",
        action="store_true",
        help="Exit with non-zero code if faithfulness below threshold (CI mode)",
    )
    parser.add_argument(
        "--create-sample-dataset",
        action="store_true",
        help="Write the sample-corpus dataset to --dataset and exit",
    )
    dataset_group = parser.add_mutually_exclusive_group()
    dataset_group.add_argument(
        "--dataset",
        help="Golden JSONL curated for the corpus being evaluated (required outside demo mode)",
    )
    dataset_group.add_argument(
        "--demo-dataset",
        action="store_true",
        help="Explicitly use the bundled dataset for data/sample_docs only",
    )
    parser.add_argument(
        "--owner",
        help="Restrict evaluation retrieval to this document owner/account",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=settings.faithfulness_threshold,
        help=f"Faithfulness threshold (default: {settings.faithfulness_threshold})",
    )
    parser.add_argument(
        "--export-ci-summary",
        action="store_true",
        help="Export a JSON summary for CI consumption",
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "anthropic"],
        default=settings.llm_provider,
        help="LLM provider for the judge model (default: from RAG_LLM_PROVIDER env var)",
    )
    parser.add_argument(
        "--deepeval-correctness",
        action="store_true",
        help="Also score answer correctness against the reference with optional DeepEval",
    )
    parser.add_argument(
        "--deepeval-model",
        default=settings.llm_model,
        help="Judge model for DeepEval (default: RAG_LLM_MODEL)",
    )
    parser.add_argument(
        "--self-heal",
        action="store_true",
        help="Run the standard evaluation with the self-healing loop enabled",
    )
    parser.add_argument(
        "--healing-report",
        action="store_true",
        help=(
            "Run baseline vs. self-healing on the hard healing dataset "
            "(data/golden_dataset/healing_dataset.jsonl) and print healing metrics"
        ),
    )
    parser.add_argument(
        "--healing-dataset",
        help="Corpus-specific hard-case dataset used by --healing-report",
    )
    args = parser.parse_args()

    demo_dataset_path = "data/golden_dataset/dataset.jsonl"
    if args.create_sample_dataset and not args.dataset:
        parser.error(
            "--create-sample-dataset requires --dataset so it cannot overwrite the demo fixture"
        )
    if (
        not args.healing_report
        and not args.create_sample_dataset
        and not (args.dataset or args.demo_dataset)
    ):
        parser.error("--dataset is required; use --demo-dataset only for data/sample_docs")
    if args.healing_report and not args.healing_dataset:
        parser.error("--healing-report requires --healing-dataset")
    if args.healing_report and args.deepeval_correctness:
        parser.error("--deepeval-correctness is not supported with --healing-report")
    dataset_path = demo_dataset_path if args.demo_dataset else args.dataset

    # Create sample dataset if requested
    if args.create_sample_dataset:
        dataset = GoldenDataset(dataset_path)
        sample = dataset.create_sample_dataset()
        dataset.save(sample)
        print(f"Sample dataset created with {len(sample)} examples at {dataset.path}")
        return

    # Check for required API keys before instantiating the pipeline
    provider = args.provider or settings.llm_provider
    key_name = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
    configured = settings.openai_api_key if provider == "openai" else settings.anthropic_api_key
    if not secret_value(key_name, configured):
        print(f"WARNING: {key_name} is not set, in a secret file or the environment.")
        if os.environ.get("GITHUB_ACTIONS") == "true":
            print(
                "Running in CI context. Skipping evaluation because API keys are not available (e.g. pull request from fork)."
            )
            if args.export_ci_summary:
                import json

                summary = {
                    "count": 0,
                    "passed": 0,
                    "failed": 0,
                    "avg_faithfulness": 0.0,
                    "min_faithfulness": 0.0,
                    "max_faithfulness": 0.0,
                    "pass_rate": 1.0,
                    "faithful_count": 0,
                    "avg_answer_relevance": 0.0,
                    "relevant_count": 0,
                    "avg_context_precision": 0.0,
                    "avg_context_recall": 0.0,
                    "avg_contexts_used": 0.0,
                    "threshold_met": True,
                    "faithfulness_threshold": args.threshold,
                    "skipped_reason": f"Skipped because {key_name} is missing in fork PR/CI context.",
                }
                with open("eval-summary.json", "w") as f:
                    json.dump(summary, f, indent=2)
            sys.exit(0)
        else:
            print(f"Error: {key_name} must be set to run evaluation.", file=sys.stderr)
            sys.exit(1)

    # Run evaluation
    pipeline: Any = RAGPipeline()
    from src.monitoring.config import settings as monitoring_settings

    # Imported lazily: src.monitoring.wrappers patches the LLM clients on import.
    if monitoring_settings.enabled:
        from src.monitoring import MetricsCollector, MonitoredRAGPipeline, Tracer

        tracer = Tracer(enabled=True)
        metrics = MetricsCollector(enabled=True)
        pipeline = MonitoredRAGPipeline(pipeline, tracer=tracer, metrics=metrics)
        atexit.register(metrics.export_summary, "monitoring-summary.json")

    if args.healing_report:
        from src.evaluation.healing_eval import HealingEvaluator

        evaluator = HealingEvaluator(
            pipeline=pipeline,
            dataset=GoldenDataset(args.healing_dataset),
            eval_provider=args.provider,
            faithfulness_threshold=args.threshold,
            relevance_threshold=settings.relevance_threshold,
            owners=(args.owner,) if args.owner else None,
        )
        records = evaluator.run(use_hybrid=args.hybrid, use_reranker=args.reranker)
        if not records:
            print(f"No examples found in {args.healing_dataset}.")
            sys.exit(1)
        evaluator.print_report(records)
        if args.export_ci_summary:
            import json

            with open("healing-eval-summary.json", "w") as f:
                json.dump(evaluator.summarize(records), f, indent=2)
        return

    dataset = GoldenDataset(dataset_path)
    correctness_scorer = None
    if args.deepeval_correctness:
        from src.evaluation.deepeval_scorer import DeepEvalCorrectnessScorer

        try:
            correctness_scorer = DeepEvalCorrectnessScorer(args.provider, args.deepeval_model)
        except ImportError as exc:
            parser.error(str(exc))
    runner = EvaluationRunner(
        pipeline=pipeline,
        dataset=dataset,
        faithfulness_threshold=args.threshold,
        eval_provider=args.provider,
        owners=(args.owner,) if args.owner else None,
        correctness_scorer=correctness_scorer,
    )

    try:
        results = runner.run(
            use_hybrid=args.hybrid,
            use_reranker=args.reranker,
            fail_on_threshold=args.fail_on_threshold,
            self_heal=True if args.self_heal else None,
        )
    except EvaluationFailed as e:
        print(f"EVALUATION FAILED: {e}")
        sys.exit(1)

    if results:
        runner.print_report(results)
        if args.export_ci_summary:
            runner.export_ci_summary(results)
    else:
        print("No evaluation examples found. Use --create-sample-dataset to create some.")
        sys.exit(1)


if __name__ == "__main__":
    main()
