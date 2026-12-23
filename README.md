# Drug Discovery with Machine Learning — EGFR bioactivity prediction

Predict whether a small molecule inhibits the epidermal growth factor receptor
(EGFR) from its SMILES string, then rank unseen compounds by predicted
probability of activity.

A university machine-learning course project: real public data, an auditable
cleaning stage, eight tuned classifiers compared on one scaffold split, a graph
neural network as a bonus, and a two-screen interface.

---

## What it does

1. Downloads every IC50 measurement for human EGFR (ChEMBL target `CHEMBL203`)
   from the ChEMBL REST API.
2. Cleans it: measurement type and unit, censored values, salts and mixtures,
   duplicate measurements, implausible molecules, class balance, label encoding.
   Every decision is counted in `reports/results/cleaning_audit.json`.
3. Featurises each molecule as 2048 Morgan fingerprint bits (radius 2) plus 33
   RDKit physicochemical descriptors.
4. Tunes eight classifiers with `GridSearchCV` on an identical Bemis-Murcko
   scaffold split and compares them with cross-validated and held-out metrics.
5. Selects the best model by cross-validated ROC-AUC, saves it, and serves it
   through a Streamlit app.

## Dataset

| | |
|---|---|
| Source | ChEMBL REST API — `https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id=CHEMBL203&standard_type=IC50` |
| Target | CHEMBL203, human epidermal growth factor receptor (erbB1) |
| Licence | ChEMBL data is released under [CC BY-SA 3.0 Unported](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/LICENSE) by EMBL-EBI. The extracts in `data/` are redistributed under the same licence with attribution. |
| Raw records | 26,600 IC50 measurements |
| Compounds after cleaning | **10,710** unique compounds |
| Class balance | 7,987 active / 2,723 inactive (74.6% active at pIC50 ≥ 6.0, i.e. IC50 ≤ 1 µM) |
| Features | 2,048 Morgan bits (radius 2) + 33 RDKit descriptors = 2,081 |
| Split | 7,497 train / 1,071 validation / 2,142 test, scaffold split |

The dataset is a literature extract, so it is skewed towards active compounds —
the opposite of a random screening library. See `reports/report.md` section 1 for
why that matters for how the metrics should be read.

## Results

Cross-validated (GridSearchCV, stratified folds of the training split) and
held-out test metrics, all on the same features and the same split:

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Test MCC |
|---|---|---|---|---|---|---|
| **Random Forest** (selected) | 0.9247 ± 0.0020 | 0.9718 | 0.9197 | 0.9719 | 0.9201 | 0.5997 |
| LightGBM | 0.9189 ± 0.0026 | 0.9679 | 0.9207 | 0.9730 | 0.9194 | 0.6355 |
| Logistic Regression | 0.9037 ± 0.0058 | 0.9620 | 0.9106 | 0.9687 | 0.9094 | 0.6191 |
| SVM (RBF) | 0.8867 ± 0.0033 | 0.9546 | 0.9223 | 0.9708 | 0.9240 | 0.6637 |
| k-NN (Jaccard) | 0.8770 ± 0.0058 | 0.9470 | 0.9060 | 0.9589 | 0.9162 | 0.5798 |
| Naive Bayes | 0.8460 ± 0.0160 | 0.9349 | 0.8592 | 0.9471 | 0.8948 | 0.5426 |
| Decision Tree | 0.8165 ± 0.0137 | 0.9006 | 0.8214 | 0.9130 | 0.9008 | 0.5654 |
| Dummy (prior) | 0.5012 ± 0.0008 | 0.7480 | 0.5071 | 0.7747 | 0.7615 | 0.0137 |
| Graph neural network (bonus) | — | — | 0.8714 | 0.9536 | 0.8902 | 0.5194 |

The selected model is the **Random Forest** (highest cross-validated ROC-AUC).
On the test set: ROC-AUC 0.9197, PR-AUC 0.9719, F1 0.9201, MCC 0.5997, with
confusion matrix TN 264 / FP 224 / FN 54 / TP 1,600. It is tuned towards recall:
it finds 96.7% of true actives and over-calls 224 inactive compounds, which is the
right trade-off for a screening shortlist.

Full report with the cleaning audit, EDA, grids, best parameters, curves and the
justification of the choice: [`reports/report.md`](reports/report.md).

## Screenshots

The interface as it runs locally with `streamlit run app/streamlit_app.py`, one
image per state. Every prediction and metric below is live output from the app,
read from `reports/results/app_model_summary.json`, not a mock-up.

**Predict, first screen.** One SMILES box, three example molecules and the batch
panel below it.

![Predict screen](docs/images/app-home.png)

**Single prediction.** Gefitinib, a known EGFR inhibitor, scored at 0.943 and
called active at the 0.50 threshold, with the structure that was scored.

![Gefitinib prediction](docs/images/app-prediction.png)

**The other verdict.** Aspirin, which does not inhibit EGFR, scored at 0.167 and
called inactive.

![Aspirin prediction](docs/images/app-prediction-inactive.png)

**Batch input.** A pasted list of six SMILES, one per line, ready to be ranked.

![Batch panel](docs/images/app-batch-input.png)

**Ranked shortlist.** The same six compounds ordered by predicted probability,
with the active or inactive call for each.

![Ranked shortlist](docs/images/app-ranking.png)

**Model screen.** The selected model, its hyperparameters, the held-out test
metrics and the ROC and precision-recall curves.

![Model metrics](docs/images/app-model.png)

**Confusion matrix.** The test-set confusion matrix at the 0.50 threshold, with
precision, recall and the error counts.

![Confusion matrix](docs/images/app-model-details.png)

## Repository layout

```
data/
  raw/chembl_activity_raw.csv        raw ChEMBL extract (26,600 records)
  processed/chembl_egfr_clean.csv    cleaned modelling table (10,710 compounds)
  processed/*.npz                    featurised matrices (regenerable)
  README.md                          dataset card: source, licence, counts
src/
  config.py                          config loading
  data_collection/download_data.py   resumable ChEMBL download
  preprocessing/clean_data.py        cleaning + audit
  featurization/
    molecular_features.py            Morgan fingerprints
    descriptor_features.py           33 RDKit descriptors + combined bundle
  training/
    split.py                         scaffold / random split
    model_zoo.py                     the eight pipelines and their grids
    tune_models.py                   GridSearchCV per model
    gnn_model.py                     bonus graph neural network (PyTorch)
    train_model.py                   original single-model MVP (kept, superseded)
  evaluation/
    metrics.py, plots.py             metric panel and figures
    eda.py                           exploratory analysis + figures
    compare_models.py                comparison table, best model, figures
    export_app_artifacts.py          summary + curves for the app
    build_report.py                  generates reports/report.md from the JSONs
  prediction/predict.py              CLI ranking of SMILES
app/
  streamlit_app.py                   two-screen interface (Predict, Model)
  services/                          model loading and scoring
models/
  best_model_egfr.joblib             selected pipeline + metadata (committed, ~15 MB,
                                     so a fresh clone can run the app with no retrain)
  candidates/*.joblib                every tuned model
reports/
  report.md                          the written report
  figures/                           EDA, comparison, ROC/PR, confusion matrix
  results/                           every JSON the report is generated from
docs/
  discussion.md                      per-section talking points for the discussion
  DATASET_DOCUMENTATION.md           dataset card (older, superseded by data/README.md)
  ML_PIPELINE.md, MODEL_EVALUATION.md, ...
tests/                               46 tests (pytest)
run_pipeline.py                      end-to-end runner
configs/config.yaml                  every setting, one place
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

`requirements.txt` pins the libraries used: `rdkit`, `scikit-learn`, `pandas`,
`numpy`, `lightgbm`, `matplotlib`, `streamlit`, `joblib`, `PyYAML`, `requests`,
`pytest`. The bonus GNN additionally needs `torch` (CPU build is fine); the rest
of the pipeline does not import it.

## Running the pipeline

```bash
python -m src.data_collection.download_data      # ~26,600 records, resumable
python -m src.preprocessing.clean_data           # -> 10,710 compounds + audit
python -m src.featurization.molecular_features   # Morgan fingerprints
python -m src.featurization.descriptor_features  # descriptors + combined bundle
python -m src.evaluation.eda                     # exploration figures
python -m src.training.tune_models               # GridSearchCV, resumable per model
python -m src.evaluation.compare_models          # comparison + best model
python -m src.training.gnn_model                 # bonus GNN (repeat until it finishes)
python -m src.evaluation.export_app_artifacts    # figures + summary for the app
python -m src.evaluation.build_report            # regenerates reports/report.md
```

`python run_pipeline.py` runs the data, cleaning, featurization, tuning,
comparison and report steps in sequence. On a single CPU core the whole thing
takes roughly an hour; the tuning step is the slow part and can be resumed model
by model (`python -m src.training.tune_models --model svm`).

## The interface

```bash
streamlit run app/streamlit_app.py
```

Two screens, nothing else:

* **Predict** — one SMILES box, three example molecules, a Predict button, and the
  result as a probability, an active/inactive call at the model's threshold, and
  the structure drawn. An optional panel on the same screen ranks a pasted list
  of SMILES by predicted probability.
* **Model** — the selected model and its hyperparameters, the held-out test
  metrics, the ROC and PR curves and the confusion matrix.

Every number on the Model screen comes from
`reports/results/app_model_summary.json`, written by the same evaluation step
that produces the report, so the app cannot display numbers the report lacks.

The selected model is committed on purpose, so a fresh clone can run the app with
no training step. The artifact is a scikit-learn `Pipeline` — a `SimpleImputer`
step plus the tuned `RandomForestClassifier` — pickled with scikit-learn 1.7.2,
RDKit 2026.09 and numpy 2.x. That exact version matters, because the pickle holds
scikit-learn's own tree objects and the class layout changed after 1.7.2:

* **scikit-learn 1.7.2** (Python 3.12): loads and predicts correctly.
* **1.8.0 and 1.9.1**: the artifact loads, then the first prediction fails with
  `AttributeError: 'SimpleImputer' object has no attribute '_fill_dtype'`.
* **1.10.0**: the artifact does not load at all —
  `TypeError: __cinit__() takes exactly 4 positional arguments (3 given)`.

So install the version it was built with:

```bash
pip install "scikit-learn==1.7.2"
```

To regenerate the artifact instead, tune the candidates first and compare them
second — `models/candidates/` is empty on a fresh clone, so `compare_models` has
nothing to compare until `tune_models` has written them:

```bash
python -m src.training.tune_models
python -m src.evaluation.compare_models
```

## Testing

```bash
pytest tests -q
```

46 tests cover the cleaning decisions and the audit, the featurizer, the scaffold
split, every model in the zoo (fit + score on toy data), the tuning helpers, and
the app service layer. Tests that need a trained artifact skip cleanly when none
exists. CI runs the suite and byte-compiles every module
(`.github/workflows/test.yml`).

## Reproducibility

* `configs/config.yaml` holds the seed (`42`), target, thresholds, grids and paths.
* The scaffold split is deterministic; the same seed reproduces the same splits.
* Every figure and table in `reports/report.md` is generated from the JSON files
  in `reports/results/`, never typed by hand.
* The numbers in this README were produced on a single-CPU machine with
  RDKit 2026.09, scikit-learn 1.7.2, LightGBM 4.7.0 and PyTorch 2.14 (CPU).

## Limitations

* One target (EGFR) and one measurement type (IC50). No transfer to other
  targets, no selectivity prediction.
* A literature extract with 74.6% actives. Precision on a real screening library
  of mostly inactive compounds would be far lower than the 0.88 reported here.
* IC50 is potency in an assay, not efficacy in an organism: no solubility,
  permeability, metabolism, toxicity or selectivity information is modelled.
* The model interpolates within ChEMBL EGFR chemistry. Novel chemotypes are an
  extrapolation, and the scaffold-split test score (0.92 ROC-AUC) is the honest
  estimate of how well it generalises.
* Nothing here has been validated prospectively in a lab.

## Licence and references

Code: MIT (see the repository's licence file). Data: ChEMBL, CC BY-SA 3.0,
© EMBL-EBI.

* Gaulton et al., *ChEMBL: a large-scale bioactivity database for drug discovery*,
  Nucleic Acids Research 40, D1100–D1107 (2012).
* Wu et al., *MoleculeNet: a benchmark for molecular machine learning*,
  Chemical Science 9, 513–530 (2018) — for the scaffold-split and featurisation
  conventions used here.
* Rogers & Hahn, *Extended-connectivity fingerprints*, J. Chem. Inf. Model. 50,
  742–754 (2010) — Morgan fingerprints.
* Bemis & Murcko, *The properties of known drugs. 1. Molecular frameworks*,
  J. Med. Chem. 39, 2887–2893 (1996) — the scaffold definition behind the split.
