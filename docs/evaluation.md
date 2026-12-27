# Evaluation

Evaluation turns “it feels better” into a repeatable quality gate.

## What is measured

- Answer faithfulness and relevance against a golden dataset.
- Optional DeepEval G-Eval answer correctness against reference answers.
- Retrieval Recall@K, Precision@K, MRR, NDCG, and hit rate.
- Baseline versus self-healed outcomes, including abstentions and repair attempts.

## Scope every evaluation to its corpus

A golden dataset is not universal: its questions, reference answers, and expected sources must describe one indexed corpus (and, for private documents, one owner/account). Embeddings make that corpus searchable; they do not supply stable evaluation questions. When documents, chunking, or retrieval behavior changes, review and version the matching dataset and its retrieval baseline.

The checked-in dataset is a demo fixture for `data/sample_docs` only. The commands require an explicit dataset so a service deployment cannot accidentally evaluate a customer's corpus with those sample questions.

Use stable document identifiers or source paths in `expected_sources`; do not use vector or chunk IDs, which can change on re-indexing.

## Run it

```bash
python -m scripts.evaluate --dataset tenant-a/golden.jsonl --owner tenant-a --fail-on-threshold
python -m scripts.evaluate_retrieval --dataset tenant-a/golden.jsonl --corpus tenant-a/documents --modes vector,hybrid,hybrid_reranked
```

For the repository's sample corpus only, use `--demo-dataset` for answer evaluation or `--demo-fixture` for retrieval evaluation. To copy the demo fixture for review, run `python -m scripts.evaluate --create-sample-dataset --dataset tenant-a/golden.jsonl`; it copies `data/golden_dataset/dataset.jsonl` and will not overwrite it. Baseline-vs-healing evaluation likewise requires `--healing-dataset <path>` and honors `--owner`.

## Optional DeepEval correctness

Install the optional extra into the evaluation environment, then run the normal evaluation with correctness enabled:

```bash
pip install -e ".[deepeval]"
python -m scripts.evaluate --dataset tenant-a/golden.jsonl --owner tenant-a --deepeval-correctness --deepeval-model gpt-4o-mini
```

The judge compares each generated answer with its nonempty `reference_answer` using DeepEval G-Eval. The score and reason are saved per example, and `avg_correctness` appears in reports and CI summaries. The selected `--provider` supplies the judge provider and credentials through the existing LLM client; `--deepeval-model` defaults to `RAG_LLM_MODEL`. Use a model supported by the chosen provider. Questions, generated answers, and reference answers are sent to that provider. This adds model calls, latency, and cost. Scores are LLM judgments, so calibrate the criteria on human-reviewed examples. Incorrect or malformed judge output fails evaluation; it is not silently scored as a pass.

Correctness does not change the existing pass/fail gate: `--fail-on-threshold` still gates only average faithfulness. DeepEval correctness is not available for `--healing-report`; the regular evaluation can use `--self-heal` with it.

## Why this is compelling

1. A golden dataset makes quality regressions observable before release.
2. Retrieval metrics separate “the right evidence was not found” from “the model answered poorly.”
3. Faithfulness scoring checks whether answers stay grounded in the cited passages.
4. Healing reports quantify whether retries improve outcomes rather than merely adding latency and cost.
5. Threshold-based commands can fail CI, making quality a release criterion instead of a dashboard afterthought.

Keep representative questions, expected answers, and expected sources with the tenant/corpus they evaluate. Update a baseline only after reviewing an intentional quality change. Generate candidate questions if useful, but require domain review before marking them golden; otherwise a system can validate its own errors.

`evaluate.py` needs the selected provider key and a populated knowledge base. `--owner` applies the service's normal document-visibility boundary; omit it only for a deliberately shared, single-corpus deployment. `--fail-on-threshold` checks faithfulness against `--threshold`; it does not gate every reported metric. In GitHub Actions, a missing provider key causes this evaluation to exit successfully as skipped; inspect the CI summary or logs before treating it as a quality gate. Retrieval evaluation builds a temporary embedded Chroma index from the supplied `--corpus`; `--update-baseline` changes the baseline and should follow review. Use `--help` for options.
