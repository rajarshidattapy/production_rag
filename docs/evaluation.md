# Evaluation

Evaluation turns “it feels better” into a repeatable quality gate.

## What is measured

- Answer faithfulness and relevance against a golden dataset.
- Retrieval Recall@K, Precision@K, MRR, NDCG, and hit rate.
- Baseline versus self-healed outcomes, including abstentions and repair attempts.

## Run it

```bash
python -m scripts.evaluate --fail-on-threshold
python -m scripts.evaluate --healing-report --hybrid
python -m scripts.evaluate_retrieval --modes vector,hybrid,hybrid_reranked
```

## Why this is compelling

1. A golden dataset makes quality regressions observable before release.
2. Retrieval metrics separate “the right evidence was not found” from “the model answered poorly.”
3. Faithfulness scoring checks whether answers stay grounded in the cited passages.
4. Healing reports quantify whether retries improve outcomes rather than merely adding latency and cost.
5. Threshold-based commands can fail CI, making quality a release criterion instead of a dashboard afterthought.

Keep representative questions, expected answers, and expected sources under `data/golden_dataset/`. Update a baseline only after reviewing an intentional quality change.

`evaluate.py` needs the selected provider key and a populated knowledge base. `--fail-on-threshold` checks faithfulness against `--threshold`; it does not gate every reported metric. In GitHub Actions, a missing provider key causes this evaluation to exit successfully as skipped; inspect the CI summary or logs before treating it as a quality gate. `--create-sample-dataset` writes the configured dataset, so back up an existing dataset before using it. Retrieval evaluation uses a temporary index and the sample corpus by default; `--update-baseline` changes the baseline and should follow review. Use `--help` for options.
