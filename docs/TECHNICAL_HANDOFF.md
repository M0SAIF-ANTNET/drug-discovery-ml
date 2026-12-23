# Technical Handoff

> **Superseded numbers.** This document describes the first partial run (a 12,000-record pull that yielded 5,911 compounds and a test ROC-AUC of 0.928).
> The committed dataset is now the complete ChEMBL extract: 26,600 raw records, 10,710 compounds after cleaning, and eight tuned models compared on one scaffold split.
> The authoritative numbers are in [`reports/report.md`](../reports/report.md) and the JSON files in
> `reports/results/`. Where this document disagrees with them, the report is right.


## Current status

| Area | State |
|---|---|
| Data acquisition | Implemented, executed, resumable |
| Cleaning and labelling | Implemented, executed |
| Featurization | Implemented, executed |
| Training | Implemented, executed |
| Evaluation | Implemented, executed |
| Prediction and ranking | Implemented, executed |
| Dashboard | Implemented, not deployed |
| Tests | 13 tests, all passing |
| Documentation | Complete for the current implementation |

## What was actually run

The pipeline was executed end to end on this codebase. The numbers in `MODEL_EVALUATION.md` come
from the committed run: 26,600 raw records, 10,710 unique compounds, ROC-AUC 0.920 on a scaffold-split test
set. No result in this repository was estimated or invented.

## Environment

Python 3.10 · pandas · numpy · RDKit · scikit-learn · joblib · matplotlib · streamlit · pytest.
Versions are pinned in `requirements.txt`.

## How to continue

1. Read `PROJECT_OVERVIEW.md` and `ML_PIPELINE.md` first. They explain the intent, which the code
   alone does not.
2. Reproduce the current state: `python run_pipeline.py`.
3. Confirm the baseline: `pytest tests -q` should pass before you change anything.
4. Pick a task from the list below and open a branch.

## Outstanding tasks, in priority order

1. **Applicability domain.** Compute maximum Tanimoto similarity between each test compound and the
   training set; flag predictions below a similarity cutoff. This is the single biggest correctness
   improvement available.
2. **Hyperparameter search.** A small `RandomizedSearchCV` over `n_estimators`, `max_features`, and
   `min_samples_leaf`, using the scaffold split for validation.
3. **Graph baseline.** A simple GIN or GCN on molecular graphs, compared against the fingerprint
   model on the identical split.
4. **Model interpretability.** Which fingerprint bits drive predictions; map the top bits back to
   substructures.
5. **Notebooks.** The three notebooks in `notebooks/` are scaffolds for exploration, not finished
   analyses.

## Rules to preserve

- Never change a cleaning rule or the activity threshold without documenting the change and
  regenerating every downstream number.
- Never commit the raw dataset, the trained model binary, or generated figures.
- Never write a performance number into documentation that was not produced by an actual run.
- Keep the featurization parameters inside the model artifact.

## Definition of done for the next phase

The model reports an applicability-domain check, hyperparameters are tuned against the scaffold
split, and every number in the docs is regenerated from a single reproducible run.
