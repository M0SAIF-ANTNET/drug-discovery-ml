# System Architecture

## High-level view

The system is a linear pipeline. Every stage reads a file from disk and writes a file to disk, so
any stage can be re-run in isolation and inspected independently.

```mermaid
flowchart LR
  A[ChEMBL REST API] --> B[Data Collection]
  B --> C[Cleaning and Labelling]
  C --> D[Featurization]
  D --> E[Scaffold Split]
  E --> F[Model Training]
  F --> G[Evaluation]
  F --> H[Model Artifact]
  H --> I[Prediction and Ranking]
  I --> J[Ranked CSV]
  H --> K[Streamlit Dashboard]
```

## Components

| Component | Module | Responsibility |
|---|---|---|
| Configuration | `src/config.py` | Load `configs/config.yaml`, resolve paths relative to the project root |
| Data collection | `src/data_collection/download_data.py` | Page through the ChEMBL API, retry with backoff, resume after interruption |
| Cleaning | `src/preprocessing/clean_data.py` | Filter by assay type and unit, drop censored values, validate SMILES with RDKit, aggregate replicates, compute pIC50, assign labels |
| Featurization | `src/featurization/molecular_features.py` | Morgan fingerprints as a `uint8` matrix, aligned to labels |
| Splitting | `src/training/split.py` | Bemis-Murcko scaffold split and a random split for comparison |
| Training | `src/training/train_model.py` | Fit Random Forest plus a Logistic Regression baseline, persist the artifact |
| Evaluation | `src/evaluation/evaluate_model.py` | Metrics, figures, and re-scoring a saved model |
| Prediction | `src/prediction/predict.py` | Load the artifact, score SMILES, rank, export CSV |
| Dashboard | `app/streamlit_app.py` | Interactive scoring and download |

## Data contracts

| Boundary | Format | Key columns |
|---|---|---|
| raw → clean | CSV | `canonical_smiles`, `standard_value`, `standard_units`, `standard_relation` |
| clean → features | CSV → NPZ | `smiles`, `label`, `pIC50` |
| features → model | NPZ | `X`, `y`, `smiles`, `molecule_chembl_id` |
| model → prediction | joblib | `model`, `feature_params`, `decision_threshold`, `target` |

## Architecture decisions

**ADR-001 — Files, not a database.** At this scale (thousands of rows) a database adds operational
cost without benefit. CSV and NPZ files are inspectable with standard tools.

**ADR-002 — Feature parameters travel with the model.** The fingerprint radius and bit count are
saved inside the model artifact. Loading a model without its featurization settings is the most
common way to silently produce garbage predictions.

**ADR-003 — Scaffold split by default.** A random split leaks near-duplicate analogues between
train and test and inflates every metric. The scaffold split answers the question that matters.

**ADR-004 — One module per stage, no shared mutable state.** Stages communicate only through files.
