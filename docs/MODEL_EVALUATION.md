# Model Evaluation

> **Superseded numbers.** This document describes the first partial run (a 12,000-record pull that yielded 5,911 compounds and a test ROC-AUC of 0.928).
> The committed dataset is now the complete ChEMBL extract: 26,600 raw records, 10,710 compounds after cleaning, and eight tuned models compared on one scaffold split.
> The authoritative numbers are in [`reports/report.md`](../reports/report.md) and the JSON files in
> `reports/results/`. Where this document disagrees with them, the report is right.


## Setup

| Item | Value |
|---|---|
| Target | EGFR (`CHEMBL203`) |
| Compounds after cleaning | 10,710 |
| Representation | Morgan, radius 2, 2048 bits |
| Split | Scaffold (Bemis-Murcko) |
| Train / validation / test | 4,138 / 591 / 1,182 |

## Results on the held-out test set

Random Forest, decision threshold 0.5:

| Metric | Value |
|---|---|
| Accuracy | 0.848 |
| Precision | 0.848 |
| Recall | 0.950 |
| F1 | 0.896 |
| ROC-AUC | 0.920 |
| PR-AUC | 0.962 |
| MCC | 0.630 |

Confusion matrix: TN 152, FP 215, FN 41, TP 774.

## Baseline comparison

| Model | ROC-AUC | F1 |
|---|---|---|
| Majority class | — | 0.000 |
| Logistic Regression | 0.914 | — |
| **Random Forest** | **0.920** | **0.920** |

The forest beats the linear baseline by a modest margin. That margin is the honest value of the
extra complexity at this dataset size — it is not a dramatic improvement, and reporting it as one
would be misleading.

## How to read these numbers

Recall (0.950) is higher than precision (0.848): the model errs toward calling compounds active.
In a screening context that is the right trade-off, because missing a genuinely active compound
costs more than testing an inactive one.

The test set is 69% active, higher than a real screening library. Accuracy therefore cannot be
read as an expected hit rate on real input.

## What is not measured

- **Applicability domain.** The model will confidently score a compound that looks nothing like its
  training data. A Tanimoto-similarity guard is the recommended next addition.
- **Calibration.** Probabilities are used for ranking, not as calibrated frequencies.
- **Uncertainty.** No per-prediction interval is produced.
- **External validation.** All results are internal to one ChEMBL pull.

## Reproducing

```bash
python -m src.training.train_model
python -m src.evaluation.evaluate_model
```

Outputs: `reports/results/metrics.json`, `reports/results/metrics_reevaluated.json`, and four
figures in `reports/figures/`.

## Warning

These figures describe this dataset, this split, and this target. They are not a general claim about
the model's accuracy on other targets, other assays, or novel chemistry.
