# Implementation Plan

## Phases

| Phase | Work | Output | Est. effort |
|---|---|---|---|
| 1 | Environment, repository, configuration | working venv, `configs/config.yaml` | 0.5 day |
| 2a | Data acquisition from ChEMBL | `data/raw/chembl_activity_raw.csv` | 1 day |
| 2b | Cleaning, validation, labelling | `data/processed/chembl_egfr_clean.csv` | 2 days |
| 3 | Featurization | `data/processed/morgan_features.npz` | 1 day |
| 4 | Training and evaluation | model artifact, metrics, figures | 2 days |
| 5 | Prediction and ranking | ranked CSV | 1 day |
| 6 | Streamlit dashboard | `app/streamlit_app.py` | 2 days |
| 7 | Tests, docs, handoff | `tests/`, `docs/`, this file set | 2 days |

A solo developer working part time can complete this in roughly two weeks. A student team of
three can compress it to one week by running phases 2 and 4 in parallel once the data schema is
fixed.

## Critical path

Data acquisition → cleaning → featurization → training → evaluation. Everything downstream of
evaluation (prediction, dashboard, docs) can be built against a placeholder model artifact and
re-pointed once the real one exists. Nothing upstream can be skipped: a wrong cleaning rule
invalidates every number that follows.

## Dependencies between phases

```
download_data  ->  clean_data  ->  molecular_features  ->  train_model  ->  evaluate_model
                                                              |
                                                              v
                                                          predict
                                                              |
                                                              v
                                                     streamlit_app
```

## Definition of done

- `python run_pipeline.py` completes from a clean checkout.
- `pytest tests -q` passes with no failures.
- `reports/results/metrics.json` contains numbers produced by an actual run.
- The README, docs, and code agree with each other.
- No fabricated data, scores, or artifacts anywhere in the repository.

## Deliberately out of scope for the MVP

Graph neural networks, hyperparameter search at scale, applicability-domain checking, a REST API,
and cloud deployment. Each is a sensible next phase, not a gap in the current one.
