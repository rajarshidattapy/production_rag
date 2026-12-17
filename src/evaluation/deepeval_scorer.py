"""Optional DeepEval G-Eval correctness metric using the existing LLM client."""

from __future__ import annotations

import json
from typing import Any, Literal

from src.generation.llm_client import LLMClient


class DeepEvalCorrectnessScorer:
    """Compare the generated answer with a reviewed reference answer."""

    def __init__(self, provider: Literal["openai", "anthropic"], model: str) -> None:
        try:
            from deepeval.models import DeepEvalBaseLLM
        except ImportError as exc:
            raise ImportError(
                "Install the optional dependency with: pip install -e '.[deepeval]'"
            ) from exc

        class Judge(DeepEvalBaseLLM):
            def __init__(self) -> None:
                self.client = LLMClient(provider=provider, model=model)

            def load_model(self) -> LLMClient:
                return self.client

            def get_model_name(self) -> str:
                return model

            @staticmethod
            def _parse(response: str, schema: Any) -> Any:
                if schema is None:
                    return response
                content = response.strip()
                if content.startswith("```"):
                    content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                return schema.model_validate_json(content)

            @staticmethod
            def _prompt(prompt: str, schema: Any) -> str:
                if schema is None:
                    return prompt
                return f"{prompt}\nReturn only valid JSON matching this schema: {json.dumps(schema.model_json_schema())}"

            def generate(self, prompt: str, schema: Any = None) -> Any:
                response = self.client.complete(self._prompt(prompt, schema), max_tokens=2048)
                return self._parse(response, schema)

            async def a_generate(self, prompt: str, schema: Any = None) -> Any:
                response = await self.client.complete_async(
                    self._prompt(prompt, schema), max_tokens=2048
                )
                return self._parse(response, schema)

        self.judge = Judge()

    def score(self, question: str, answer: str, reference: str) -> tuple[float, str | None]:
        from deepeval.metrics import GEval
        from deepeval.test_case import LLMTestCase, SingleTurnParams

        if not reference.strip():
            raise ValueError("DeepEval correctness requires a nonempty reference answer.")
        metric = GEval(
            name="Answer correctness",
            evaluation_steps=[
                "Check whether the actual answer contradicts facts in the expected answer.",
                "Assess whether the actual answer covers the important facts in the expected answer.",
                "Penalize incorrect or unsupported claims and missing important facts.",
            ],
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            model=self.judge,
            async_mode=False,
        )
        metric.measure(LLMTestCase(input=question, actual_output=answer, expected_output=reference))
        if metric.score is None:
            raise RuntimeError("DeepEval did not return a correctness score.")
        return float(metric.score), metric.reason
