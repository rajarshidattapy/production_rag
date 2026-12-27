"""Golden evaluation dataset management."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

SAMPLE_DATASET = Path(__file__).resolve().parents[2] / "data/golden_dataset/dataset.jsonl"


@dataclass
class EvalExample:
    """A single evaluation example with question, reference answer, and expected sources."""

    question: str
    reference_answer: str
    expected_sources: list[str] = field(default_factory=list)
    id: str = ""
    # Healing-evaluation fields (optional; ignored by the standard runner).
    # expected_behavior: "answer" (answerable from the corpus) or "abstain"
    # (not answerable — the correct outcome is a structured abstention).
    expected_behavior: str = "answer"
    category: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            self.id = hashlib.md5(self.question.encode()).hexdigest()[:12]


class GoldenDataset:
    """Manages a curated "golden" evaluation dataset.

    Each entry contains a question, a reference answer, and expected source documents.
    The dataset is stored as JSONL for easy versioning and CI integration.
    """

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else Path("data/golden_dataset/dataset.jsonl")
        self._examples: list[EvalExample] = []

    # ------------------------------------------------------------------
    # Loading / Saving
    # ------------------------------------------------------------------

    def load(self) -> list[EvalExample]:
        """Load the golden dataset from the JSONL file."""
        if not self.path.exists():
            logger.warning("Golden dataset not found at %s", self.path)
            self._examples = []
            return self._examples

        self._examples = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                self._examples.append(EvalExample(**data))

        logger.info("Loaded %d evaluation examples from %s", len(self._examples), self.path)
        return self._examples

    def save(self, examples: list[EvalExample] | None = None) -> None:
        """Save the dataset to a JSONL file."""
        if examples is not None:
            self._examples = examples

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as f:
            for ex in self._examples:
                f.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")

        logger.info("Saved %d examples to %s", len(self._examples), self.path)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def examples(self) -> list[EvalExample]:
        """Return loaded examples (auto-loads if needed)."""
        if not self._examples:
            self.load()
        return self._examples

    def add(self, example: EvalExample) -> None:
        """Add a single example and persist."""
        self.examples.append(example)
        self.save()

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> EvalExample:
        return self.examples[index]

    # ------------------------------------------------------------------
    # Built-in datasets
    # ------------------------------------------------------------------

    @staticmethod
    def create_sample_dataset() -> list[EvalExample]:
        """The bundled examples written for ``data/sample_docs``."""
        with SAMPLE_DATASET.open(encoding="utf-8") as f:
            return [EvalExample(**json.loads(line)) for line in f]
