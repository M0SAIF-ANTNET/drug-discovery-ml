# Project Overview

> **Superseded numbers.** This document describes the first partial run (a 12,000-record pull that yielded 5,911 compounds and a test ROC-AUC of 0.928).
> The committed dataset is now the complete ChEMBL extract: 26,600 raw records, 10,710 compounds after cleaning, and eight tuned models compared on one scaffold split.
> The authoritative numbers are in [`reports/report.md`](../reports/report.md) and the JSON files in
> `reports/results/`. Where this document disagrees with them, the report is right.


## What this is

A machine learning system that predicts whether a small molecule is likely to be **active**
against a biological target, using only its chemical structure. It is a research prioritisation
tool: it orders a list of candidate compounds so that the ones most worth testing appear first.

## Problem statement

Developing a drug takes years and costs enormous amounts of money, and most candidate compounds
fail. Computational screening reduces how many compounds ever reach a wet lab. The practical
question this project answers is narrow and measurable:

> Given only a molecular structure, can compounds be ordered so that genuinely active ones rank
> above inactive ones more often than chance?

## Objectives

| # | Objective | Status |
|---|---|---|
| 1 | Acquire real bioactivity data from a public source | Done — ChEMBL REST API |
| 2 | Select and document one biological target | Done — EGFR, `CHEMBL203` |
| 3 | Validate structures and clean the dataset | Done — 10,710 unique compounds |
| 4 | Represent molecules numerically | Done — Morgan fingerprints, radius 2, 2048 bits |
| 5 | Train a classifier with a scaffold split | Done — Random Forest |
| 6 | Evaluate honestly against a baseline | Done — ROC-AUC 0.920 vs 0.507 for the dummy |
| 7 | Predict and rank unseen compounds | Done |
| 8 | Provide an interactive dashboard | Done — Streamlit |

## What the system does not do

- It does not prove a compound is active. Only a wet-lab assay does that.
- It does not predict toxicity, selectivity, solubility, or clinical efficacy.
- It is not transferable to another target without retraining on that target's data.

## Chosen target

**Epidermal Growth Factor Receptor (EGFR), ChEMBL ID `CHEMBL203`.** Chosen because it has one of
the largest bodies of homogeneous IC50 measurements in the public domain, which makes it possible
to build a dataset large enough to train and evaluate a model properly.

## Headline result

On a scaffold-split test set — chemical series the model has never seen:

| Metric | Value |
|---|---|
| ROC-AUC | 0.920 |
| PR-AUC | 0.962 |
| F1 | 0.896 |
| MCC | 0.630 |

These numbers come from an actual run of this code. They are not estimates.
