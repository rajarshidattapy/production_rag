"""DeepEval integration without network calls."""

import json
from unittest.mock import MagicMock, Mock

import pytest

from src.evaluation.dataset import EvalExample
from src.evaluation.runner import EvalResult, EvaluationRunner


def test_summary_includes_correctness_only_when_scored():
    result = EvalResult(example_id="1", question="q", generated_answer="a", reference_answer="a")
    assert "avg_correctness" not in EvaluationRunner.summarize([result])
    result.correctness_score = 0.8
    assert EvaluationRunner.summarize([result])["avg_correctness"] == 0.8


def test_runner_records_correctness_against_reference(tmp_path):
    pipeline = MagicMock()
    pipeline.query.return_value = ("answer", [])
    scorer = Mock()
    scorer.score.return_value = (0.8, "mostly correct")
    runner = EvaluationRunner(pipeline=pipeline, correctness_scorer=scorer, results_dir=tmp_path)
    runner.scorer.score = Mock(return_value={"faithfulness_score": 0.9})
    runner.relevance_scorer.score = Mock(return_value={})
    runner.context_precision_scorer.score = Mock(return_value={})
    runner.context_recall_scorer.score = Mock(return_value={})
    example = EvalExample(question="question", reference_answer="reference")
    result = runner._evaluate_single(example, False, False)
    scorer.score.assert_called_once_with("question", "answer", "reference")
    assert (result.correctness_score, result.correctness_reason) == (0.8, "mostly correct")


def test_actual_deepeval_metric_with_stubbed_llm():
    pytest.importorskip("deepeval")
    from src.evaluation.deepeval_scorer import DeepEvalCorrectnessScorer

    scorer = DeepEvalCorrectnessScorer("openai", "gpt-4o-mini")
    scorer.judge.client.complete = Mock(return_value=json.dumps({"score": 8, "reason": "Correct"}))
    score, reason = scorer.score("What is two plus two?", "Four", "Four")
    assert score == 0.8
    assert reason == "Correct"
    assert scorer.judge.client.complete.called


def test_missing_reference_rejected():
    pytest.importorskip("deepeval")
    from src.evaluation.deepeval_scorer import DeepEvalCorrectnessScorer

    with pytest.raises(ValueError, match="reference"):
        DeepEvalCorrectnessScorer("openai", "gpt-4o-mini").score("q", "a", " ")
