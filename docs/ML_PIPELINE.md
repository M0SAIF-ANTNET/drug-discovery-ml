# ML Pipeline

> **Current state (December 2026).** The pipeline has grown since this document was
> written. It now adds a 33-descriptor block next to the Morgan fingerprint, tunes
> eight classifiers with `GridSearchCV`, selects the best by cross-validated ROC-AUC,
> and includes a graph-neural-network bonus. The sections below still describe the
> reasoning behind the original single-model design, which remains accurate; for what
> the code does today see [`reports/report.md`](../reports/report.md) and
> `src/training/model_zoo.py`.

## Problem formulation

Binary classification: is this compound active against EGFR, or not?

Classification was chosen over regression because the operational question is ranking candidates
for the lab, and a binary label with a documented threshold is easier for a review committee to
interrogate than a continuous potency model.

## Representation

**Morgan fingerprints**, radius 2, 2048 bits.

Each bit encodes the presence of a substructure within two bonds of a central atom. The result is a
sparse binary vector that scikit-learn models handle without scaling. It is the standard baseline
representation for QSAR work and the right starting point before attempting graph neural networks.

## Splitting

**Bemis-Murcko scaffold split.** Molecules are grouped by their ring-and-linker scaffold, and whole
scaffold families are assigned to a single subset, largest families first.

Why: a random split places near-identical analogues of a test compound in the training set, which
inflates every metric and hides poor generalisation. The scaffold split measures performance on
chemical series the model has never encountered — the situation the model will actually face.

## Model

**Random Forest**, 500 trees, `class_weight="balanced"`, fixed random seed.

Chosen because it handles thousands of sparse binary features without feature scaling, is robust to
irrelevant bits, produces probabilities suitable for ranking, and trains in seconds on a laptop.

A **Logistic Regression** baseline is trained on the identical split. If the forest cannot beat it,
the added complexity is not justified.

## Training workflow

```
load features -> scaffold split -> fit baseline -> fit forest -> score test set
              -> write metrics.json -> write figures -> save artifact
```

The saved artifact contains the model, the featurization parameters, the decision threshold, and the
target metadata. Prediction loads the artifact and never re-derives the fingerprint settings.

## Evaluation

Metrics: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Matthews correlation coefficient, and the
full confusion matrix. ROC and PR curves, the confusion matrix, and the score-separation histogram
are written as PNGs.

Accuracy alone is not reported as a headline number, because with imbalanced classes a model that
predicts "inactive" for everything can score well while being useless.

## Prediction and ranking

New SMILES are validated, featurized with the artifact's stored parameters, scored, sorted
descending by probability, and exported with a `confidence` column (`|p - 0.5| * 2`) so that
uncertain predictions are visible rather than hidden behind a label.

## Reproducibility

- One seed, set in `configs/config.yaml` and applied everywhere.
- ChEMBL returns records in a stable `activity_id` order, so a capped pull is deterministic.
- Library versions are pinned in `requirements.txt`.
