"""Cross-encoder re-ranker for improving retrieval precision."""

from __future__ import annotations

import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Re-ranks retrieval results using a cross-encoder model.

    Cross-encoders jointly encode query + document for more accurate relevance
    scoring than bi-encoder (vector similarity) approaches, at the cost of
    additional inference time per pair. Used as a final precision refinement step.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._load_lock = threading.Lock()

    def _lazy_load(self) -> Any:
        """Load the cross-encoder model on first use, once even under concurrent requests."""
        with self._load_lock:
            if self._model is None:
                try:
                    import torch
                    from sentence_transformers import CrossEncoder
                except ImportError as exc:
                    raise ImportError(
                        "sentence-transformers is required for re-ranking. "
                        "Install with: pip install sentence-transformers"
                    ) from exc

                torch.set_num_threads(1)
                logger.info("Loading cross-encoder model %s on 1 CPU thread", self.model_name)
                self._model = CrossEncoder(self.model_name)
            return self._model

    def rerank(
        self,
        query: str,
        results: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Re-rank retrieved results by cross-encoder relevance scoring.

        Args:
            query: The original search query.
            results: List of result dicts (must contain "document" key).
            top_k: Number of top results to return after re-ranking.

        Returns:
            Results sorted by cross-encoder relevance score (descending).
        """
        if not results:
            return []

        model = self._lazy_load()
        scores = model.predict([(query, r["document"]) for r in results])
        for result, score in zip(results, scores, strict=True):
            result["rerank_score"] = round(float(score), 4)
        reranked = sorted(results, key=lambda r: r["rerank_score"], reverse=True)

        logger.debug(
            "Re-ranked %d results. Top score: %.4f, bottom score: %.4f",
            len(reranked),
            reranked[0]["rerank_score"],
            reranked[-1]["rerank_score"],
        )

        return reranked[:top_k]
