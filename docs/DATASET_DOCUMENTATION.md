# Dataset Documentation

> **Superseded numbers.** This document describes the first partial run (a 12,000-record pull that yielded 5,911 compounds and a test ROC-AUC of 0.928).
> The committed dataset is now the complete ChEMBL extract: 26,600 raw records, 10,710 compounds after cleaning, and eight tuned models compared on one scaffold split.
> The authoritative numbers are in [`reports/report.md`](../reports/report.md) and the JSON files in
> `reports/results/`. Where this document disagrees with them, the report is right.


## Source

**ChEMBL** — a public database of bioactive molecules maintained by EMBL-EBI.
Accessed through the REST API at `https://www.ebi.ac.uk/chembl/api/data/activity.json`.

## Target

**Epidermal Growth Factor Receptor (EGFR)**, ChEMBL ID `CHEMBL203`, human.
Selected for the volume and relative homogeneity of its public IC50 measurements.

## Retrieval parameters

| Parameter | Value |
|---|---|
| `target_chembl_id` | `CHEMBL203` |
| `standard_type` | `IC50` |
| `standard_units` | `nM` |
| Page size | 1,000 records |
| Records served by the API | 26,600 (`data.max_records: null` pulls the complete extract) |

## Filtering pipeline

| Step | Records |
|---|---|
| Raw records retrieved | 26,600 |
| After assay type and unit filter | 11,812 |
| After dropping censored relations (`>`, `<`) | 9,129 |
| After SMILES validation with RDKit | 9,121 |
| **Unique compounds after replicate aggregation** | **10,710** |

Labels: **3,854 active (65.2%)**, **2,057 inactive (34.8%)**.

## Schema of the cleaned dataset

| Column | Type | Meaning |
|---|---|---|
| `smiles` | string | RDKit-canonical SMILES |
| `pIC50` | float | `9 - log10(IC50[nM])`, median across replicates |
| `label` | int | 1 if `pIC50 >= 6.0`, else 0 |
| `n_measurements` | int | number of replicate measurements aggregated |
| `molecule_chembl_id` | string | ChEMBL molecule identifier |
| `assay_chembl_id` | string | ChEMBL assay identifier (first observed) |

## Processing rules and their justification

- **IC50 only, in nM.** Mixing IC50 with Ki or EC50 without scientific justification is a common
  and serious error, because the endpoints measure different things.
- **Censored values dropped.** A record of `> 50000 nM` is not a measurement; it is a bound.
- **Plausible range 0.01 – 1,000,000 nM.** Values outside this range are almost always unit errors.
- **Replicates aggregated by median.** The same compound is often measured in several assays.
  Keeping every row would put the same structure on both sides of a split.
- **Threshold at pIC50 = 6.0.** Equivalent to IC50 ≤ 1 µM, the conventional hit threshold.

## Known limitations

- Assays come from different laboratories with different protocols; residual variance is unavoidable.
- The binary label discards the continuous potency gradient.
- The active fraction (65%) is higher than in a real screening library, so accuracy figures cannot
  be read as an expected hit rate.
- No representation of toxicity, selectivity, or pharmacokinetics.

## Data card status

Complete for the current dataset. Regenerate the numbers above by re-running the cleaning phase
and reading its console output.
