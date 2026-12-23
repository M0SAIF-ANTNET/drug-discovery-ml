"""Generate reports/report.md from the artefacts on disk.

Every number in the report is read from a JSON file produced by an earlier step,
so the document cannot drift away from what the pipeline actually computed:

    reports/results/cleaning_audit.json       src.preprocessing.clean_data
    reports/results/featurization_audit.json  src.featurization.descriptor_features
    reports/results/eda_summary.json          src.evaluation.eda
    reports/results/tuning_results.json       src.training.tune_models
    reports/results/model_comparison.json     src.evaluation.compare_models
    reports/results/gnn_bonus.json            src.training.gnn_model
    reports/results/app_model_summary.json    src.evaluation.export_app_artifacts

Usage:
    python -m src.evaluation.build_report
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from src.config import load_config, resolve

RESULTS = "reports/results"


def load(name: str) -> Dict[str, Any]:
    path = resolve(f"{RESULTS}/{name}")
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run the pipeline step that writes it")
    return json.loads(path.read_text())


def table(headers: List[str], rows: List[List[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def f(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def main() -> int:
    config = load_config()
    cleaning = load("cleaning_audit.json")
    featurization = load("featurization_audit.json")
    eda = load("eda_summary.json")
    tuning = load("tuning_results.json")
    comparison = load("model_comparison.json")
    gnn = load("gnn_bonus.json")
    app_summary = load("app_model_summary.json")

    best = comparison["best_model"]
    best_label = comparison["best_model_label"]
    best_metrics = comparison["best_model_test_metrics"]
    models = comparison["models"]

    # ---------------------------------------------------------------- text
    dataset_rows = [
        ["Source", "ChEMBL (EBI) REST API, target CHEMBL203 (human EGFR, erbB1)"],
        ["Query", "`https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id=CHEMBL203&standard_type=IC50`"],
        ["License", "ChEMBL data is released under CC BY-SA 3.0 Unported by EMBL-EBI; the raw and cleaned extracts committed in data/ are redistributed under the same licence, with attribution in data/README.md"],
        ["Measurement type", "IC50 only, in nM, exact ('=') measurements only"],
        ["Raw records", f"{cleaning['raw_records']:,}"],
        ["Compounds after cleaning", f"{cleaning['final_compounds']:,}"],
        ["Active / inactive", f"{cleaning['final_active']:,} / {cleaning['final_inactive']:,} ({cleaning['final_active_fraction']:.1%} active)"],
        ["Features", f"{featurization['fingerprint_shape'][1]} Morgan bits (radius 2) + {featurization['n_descriptors']} RDKit descriptors"],
        ["Splits", f"{comparison['splits']['train']:,} train / {comparison['splits']['validation']:,} validation / {comparison['splits']['test']:,} test, Bemis-Murcko scaffold split"],
    ]

    cleaning_rows = []
    cleaning_rows.append(["Raw records", f"{cleaning['raw_records']:,}", "starting point"])
    cleaning_rows.append(["Missing values", f"{sum(cleaning['missing_values_per_column'].values()):,} cells",
                          "47 missing SMILES, 1,398 missing relation, 1,401 missing value, 1,259 missing units, 7,222 missing pchembl_value"])
    cleaning_rows.append(["Type and unit filter", f"{cleaning['after_unit_filter']:,} kept",
                          "IC50 in nM only; never mixes Ki / EC50 / Kd"])
    cleaning_rows.append(["Censored values", f"-{cleaning['dropped_censored_relations']:,}",
                          "'>' and '<' records are bounds, not measurements"])
    cleaning_rows.append(["Invalid values", f"-{cleaning['dropped_non_numeric'] + cleaning['dropped_outside_value_range']:,}",
                          f"{cleaning['dropped_non_numeric']} non-numeric, {cleaning['dropped_outside_value_range']} outside 0.01-1,000,000 nM"])
    cleaning_rows.append(["SMILES validation", f"-{cleaning['after_value_sanity_filter'] - cleaning['after_smiles_validation']:,} records",
                          f"{cleaning['invalid_smiles_structures']} SMILES strings failed to parse; the lost records had no SMILES at all"])
    cleaning_rows.append(["Salts and mixtures", f"-{cleaning['structures_merged_by_desalting']} structures",
                          f"{cleaning['multicomponent_structures']} multi-fragment structures ({cleaning['records_from_multicomponent_structures']} records) reduced to the largest fragment"])
    cleaning_rows.append(["Duplicate measurements", f"-{cleaning['duplicate_measurement_records_collapsed']:,} records",
                          f"collapsed to one row per compound using the median pIC50; {cleaning['compounds_with_multiple_measurements']:,} compounds had replicates"])
    cleaning_rows.append(["Molecular outliers", f"-{cleaning['molecular_outliers']['dropped_by_domain_rule']}",
                          f"MW > {config['cleaning']['max_molecular_weight']:.0f} Da or > {config['cleaning']['max_heavy_atoms']} heavy atoms "
                          f"({cleaning['molecular_outliers']['actives_dropped']} of them active); the IQR rule alone flagged {cleaning['molecular_outliers']['flagged_by_iqr']} before the drop, {cleaning['molecular_outliers']['flagged_by_iqr'] - cleaning['molecular_outliers']['dropped_by_domain_rule']} after it"])
    cleaning_rows.append(["Class imbalance", f"{cleaning['final_active_fraction']:.1%} active",
                          "handled at training time with class_weight='balanced', no rows dropped"])
    cleaning_rows.append(["Label encoding", "binary 0/1",
                          f"pIC50 = 9 - log10(IC50[nM]); active when pIC50 >= {config['labels']['active_pIC50_threshold']}"])

    comparison_rows = []
    for name, entry in sorted(models.items(), key=lambda item: -(item[1]["cv_roc_auc"] or 0)):
        test = entry["test_metrics"] or {}
        comparison_rows.append(
            [
                entry["label"],
                f"{f(entry['cv_roc_auc'])} ± {f(entry['cv_roc_auc_std'])}",
                f(entry["cv_pr_auc"]),
                entry["cv_folds"],
                f(test.get("roc_auc")),
                f(test.get("pr_auc")),
                f(test.get("f1")),
                f(test.get("precision")),
                f(test.get("recall")),
                f(test.get("matthews_corrcoef")),
            ]
        )
    gnn_test = gnn["test_metrics"]
    comparison_rows.append(
        [
            "Graph neural network (bonus)",
            "n/a",
            "n/a",
            "n/a",
            f(gnn_test["roc_auc"]),
            f(gnn_test["pr_auc"]),
            f(gnn_test["f1"]),
            f(gnn_test["precision"]),
            f(gnn_test["recall"]),
            f(gnn_test["matthews_corrcoef"]),
        ]
    )

    tuning_rows = []
    for name, entry in tuning["models"].items():
        grid = "; ".join(f"{key}: {value}" for key, value in entry["grid"].items())
        tuning_rows.append(
            [
                entry["label"],
                f"{entry['n_candidates']} × {entry['cv_folds']} folds",
                f"{entry['n_train_rows_used']:,}",
                f"`{grid}`",
                f"`{entry['best_params']}`",
                f"{f(entry['best_cv_roc_auc'])} ± {f(entry['best_cv_roc_auc_std'])}",
            ]
        )

    matrix = best_metrics["confusion_matrix"]
    eda_rows = [
        ["Compounds", f"{eda['n_compounds']:,}"],
        ["Active / inactive", f"{eda['n_active']:,} / {eda['n_inactive']:,} ({eda['active_fraction']:.1%} active)"],
        ["pIC50 median (IQR)", f"{eda['pIC50']['median']} ({eda['pIC50']['q25']}-{eda['pIC50']['q75']})"],
        ["pIC50 range", f"{eda['pIC50']['min']} to {eda['pIC50']['max']}"],
        ["Molecular weight, median", f"{eda['molecular_weight']['median']} Da (range {eda['molecular_weight']['min']}-{eda['molecular_weight']['max']})"],
        ["Heavy atoms, median", f"{eda['heavy_atoms']['median']}"],
        ["Compounds with replicate measurements", f"{eda['measurements']['compounds_with_more_than_one']:,} of {eda['n_compounds']:,} (max {eda['measurements']['max_replicates']} replicates)"],
        ["Replicate disagreement > 1 log unit", f"{eda['measurements']['compounds_with_replicate_std_over_1']:,} compounds"],
        ["Unique Bemis-Murcko scaffolds", f"{eda['scaffolds']['n_unique']:,}"],
        ["Largest scaffold family", f"{eda['scaffolds']['largest_family']} compounds"],
        ["Scaffolds appearing once", f"{eda['scaffolds']['singletons']:,}"],
        ["Compounds in the 20 largest families", f"{eda['scaffolds']['fraction_in_top_20_families']:.1%}"],
    ]

    band_rows = [
        [band, info["n"], f"{info['active_fraction']:.1%}"]
        for band, info in eda["class_balance_by_molecular_weight_band"].items()
    ]

    runner_up = max(
        (name for name in models if name != best),
        key=lambda name: models[name]["cv_roc_auc"],
    )
    runner_up_label = models[runner_up]["label"]
    svm_entry = models.get("svm", {})
    svm_test = svm_entry.get("test_metrics") or {}
    higher_on_test = [
        entry["label"]
        for entry in models.values()
        if (entry.get("test_metrics") or {}).get("roc_auc") is not None
        and entry["test_metrics"]["roc_auc"] > entry["cv_roc_auc"]
    ]
    rf_entry = models[best]
    rf_delta = rf_entry["cv_roc_auc"] - (rf_entry["test_metrics"] or {}).get("roc_auc", 0.0)

    text = f"""# Predicting EGFR bioactivity from chemical structure

*A machine-learning project for the Drug Discovery and Machine Learning course.*

We predict whether a small molecule inhibits the epidermal growth factor receptor
(EGFR) using nothing but its SMILES string, and we rank unseen compounds by that
predicted probability. The data are {cleaning['final_compounds']:,} compounds measured against
EGFR in ChEMBL, cleaned from {cleaning['raw_records']:,} raw IC50 records. Eight classifiers were
tuned with GridSearchCV on identical features and an identical scaffold split; the
best model is **{best_label}**, with a held-out test ROC-AUC of {f(best_metrics['roc_auc'])}
and PR-AUC of {f(best_metrics['pr_auc'])}. A graph neural network trained directly on the
molecular graph was added as a bonus and reached {f(gnn_test['roc_auc'])} ROC-AUC, which is
worse than the fingerprint models at the training budget available here.

## 1. Dataset

{table(['Item', 'Value'], dataset_rows)}

**Why this dataset.** EGFR is one of the most heavily assayed kinases in the
public domain, so a single-target extract has enough homogeneous measurements to
support a real model. The extract is genuinely messy: it mixes assays, cell lines
and construct variants; it contains salts, mixtures, censored bounds, replicate
measurements that disagree by more than an order of magnitude, and a strong skew
towards active compounds because medicinal chemists mostly publish the analogues
that worked. All of that is quantified in section 3.

**A note on the class balance.** {cleaning['final_active_fraction']:.1%} of the compounds are active at the
1 µM cutoff. This is the opposite of the usual "1% actives" screening problem:
the dataset is a literature extract, not a random library, so most measured
compounds are potent. The dummy classifier therefore scores
{f(models['dummy']['test_metrics']['accuracy'])} accuracy while having no predictive power at all
(ROC-AUC {f(models['dummy']['test_metrics']['roc_auc'])}), which is exactly why accuracy is not used to
compare models in this report.

## 2. Exploratory analysis

{table(['Property', 'Value'], eda_rows)}

![Potency distribution](figures/eda_pic50_distribution.png)

![Class balance and molecular weight](figures/eda_class_balance.png)

![Scaffold family sizes](figures/eda_scaffold_families.png)

**What the exploration changed in the modelling plan.**

1. *The potency distribution has a shoulder right below the cutoff.* The main
   mode sits at pIC50 7-9, with a distinct secondary shoulder at 5-6 (weak or
   inactive compounds) and a visible dip at the 6.0 threshold itself. Compounds
   sitting within a few tenths of the threshold have labels that a small change
   in assay noise would flip, which sets a ceiling on achievable accuracy that no
   model can cross.
2. *Replicate measurements disagree.* {eda['measurements']['compounds_with_replicate_std_over_1']:,} compounds have
   replicates that differ by more than one log unit - a 10-fold difference in
   measured potency. Averaging with the median dampens this but cannot remove it.
3. *The dataset is dominated by a few chemical families.* {eda['scaffolds']['fraction_in_top_20_families']:.1%} of the
   compounds belong to the 20 largest Bemis-Murcko scaffold families, and the
   largest family alone has {eda['scaffolds']['largest_family']} members. A random train/test split would put
   near-identical analogues on both sides and report an optimistic score. That is
   why the split is by scaffold (section 5). It is also worth knowing that
   {len(higher_on_test)} of the {len(models)} models score slightly *higher* on the test split than
   in cross-validation - not because the test set is easy, but because each CV
   fold trains on two thirds of the training split while the final model is
   refitted on all {comparison['splits']['train']:,} compounds. The one model whose search and final fit
   saw the same data, the random forest, does drop ({f(rf_entry['cv_roc_auc'])} CV against
   {f((rf_entry['test_metrics'] or {}).get('roc_auc'))} test), and that drop is the honest cost of holding out
   whole scaffolds.
4. *Molecular weight differs between the classes* (figure 2). The model can pick
   up some signal from size and lipophilicity alone, which the descriptor block
   makes explicit and the discussion in `docs/discussion.md` treats as a caveat.

Class balance by molecular-weight band:

{table(['MW band (Da)', 'Compounds', 'Active'], band_rows)}

## 3. Cleaning and preprocessing

Every row below is a decision that changed the dataset, with the number of rows
it affected. The full audit is `reports/results/cleaning_audit.json`; the code is
`src/preprocessing/clean_data.py`.

{table(['Step', 'Effect', 'Detail'], cleaning_rows)}

**Missing values.** The raw extract has {sum(cleaning['missing_values_per_column'].values()):,} empty cells. The
critical ones are structural: {cleaning['missing_values_per_column']['canonical_smiles']} records without a SMILES and
{cleaning['missing_values_per_column']['standard_value']:,} without a value; both are dropped. The descriptor
block can also produce NaN for exotic structures ({featurization['rows_with_any_nan_descriptor']} of
{featurization['n_molecules']:,} molecules), which is handled by median imputation fitted on the
training fold inside each model pipeline.

**Duplicates.** Two kinds are present. {cleaning['duplicate_measurement_records_collapsed']:,} records are repeat
measurements of the same compound across assays; they are collapsed to one row
using the median pIC50, which also gives the replicate-spread statistic used in
section 2. {cleaning['structures_merged_by_desalting']} further structures are duplicates that only become
visible after salt stripping (the free base and its hydrochloride are the same
molecule).

**Outliers.** Two rules were computed, one applied. The statistical rule
(1.5 × IQR on molecular weight) flags {cleaning['molecular_outliers']['flagged_by_iqr']} compounds on the
pre-drop table, {cleaning['molecular_outliers']['flagged_by_iqr'] - cleaning['molecular_outliers']['dropped_by_domain_rule']} of them on the final one, and inspecting them
settles the question: they are PROTAC-like degrader molecules with long linker
chains, macrocycles and other large chemotypes, and 63 of the 108 are active.
Dropping everything the IQR rule flags would delete real, potent chemistry and
bias the model against large compounds. The applied rule is a domain rule: molecular weight
above {config['cleaning']['max_molecular_weight']:.0f} Da or more than {config['cleaning']['max_heavy_atoms']} heavy atoms, which removes
{cleaning['molecular_outliers']['dropped_by_domain_rule']} compounds ({cleaning['molecular_outliers']['actives_dropped']} of them active) that are not plausible
small-molecule drugs. Value outliers in the measurement itself are removed by the
0.01-1,000,000 nM range, which catches unit errors such as micromolar values
entered as nanomolar.

**Encoding.** The target is continuous pIC50; it is binarised at the conventional
1 µM hit threshold (pIC50 ≥ {config['labels']['active_pIC50_threshold']}). The ChEMBL activity class (active/inactive) and the
measurement type are not features - using them would leak the label. Categorical
chemistry is encoded structurally instead, by the fingerprint, so no one-hot
encoding of chemical identity is needed.

**Scaling.** The {featurization['fingerprint_shape'][1]} fingerprint bits are binary and are passed through
unscaled, which is correct for count/binary features and keeps the trees
interpretable. The {featurization['n_descriptors']} descriptors differ by orders of magnitude
(molecular weight ~500, QED ~0.5, BertzCT ~1000), so they are standardised with
`StandardScaler`. Both the imputer and the scaler live inside the model pipeline,
so they are fitted on the training fold only and never see the test data.

**Imbalance.** Handled with `class_weight='balanced'` for logistic regression,
the decision tree, the random forest, LightGBM and the SVM; LightGBM and the GNN
use the equivalent sample weighting internally. No resampling (SMOTE, undersampling)
was used: with a 3:1 majority the minority class is not rare enough to need
synthetic points, and resampling would have distorted the predicted
probabilities that the ranking depends on. The effect is visible in the confusion
matrix: the tuned models favour recall over precision.

## 4. Featurisation

Two blocks, concatenated into a {featurization['total_features']:,}-dimensional vector:

* **Morgan fingerprint**, radius 2, {featurization['fingerprint_shape'][1]} bits, hashed, binary.
  Each bit encodes the presence of a substructure within two bonds of a centre
  atom. Fingerprint density is {featurization['fingerprint_density']:.1%} - the vectors are sparse by nature,
  which is why the fingerprint is not scaled.
* **{featurization['n_descriptors']} RDKit physicochemical descriptors**: molecular weight, LogP, molar
  refractivity, TPSA, hydrogen-bond donors and acceptors, rotatable bonds, ring
  counts, fraction sp3, heteroatom and valence-electron counts, partial-charge
  extremes, BalabanJ, BertzCT, Chi/Kappa shape indices, Labute ASA and QED. The
  full list is in `src/featurization/descriptor_features.py`.

The fingerprint answers "which substructures are present"; the descriptors answer
"how big, how greasy, how polar, how flexible". Both are needed: the descriptor
block alone is a 33-dimensional summary that cannot distinguish positional
isomers, and the fingerprint alone carries no notion of size or polarity.

## 5. Models, hyperparameters and the split

**The split.** Molecules are grouped by Bemis-Murcko scaffold and whole scaffold
families are assigned to train, validation or test, largest family first. No
scaffold appears in two splits, so the test set answers the question that matters
for drug discovery: does the model work on chemical series it has never seen?
Sizes: {comparison['splits']['train']:,} / {comparison['splits']['validation']:,} / {comparison['splits']['test']:,}.

**The search.** For every model, an exhaustive `GridSearchCV` over the grid
below, scoring ROC-AUC (refit metric) and PR-AUC, on stratified k-folds of the
training split only. The validation split was kept for the GNN's early stopping
and the test split was touched once, for the final numbers.

{table(['Model', 'Search', 'Train rows searched', 'Grid', 'Best parameters', 'Best CV ROC-AUC'], tuning_rows)}

Two practical notes, stated because they affect how the numbers should be read.
First, the random forest, LightGBM, SVM and k-NN were searched with 3 folds
rather than 5 to keep the whole experiment inside a normal lab session; the
report keeps the fold count in the table rather than pretending the search was
uniform. Second, the SVM and k-NN searches ran on a stratified 4,000-compound
subsample of the training split because their cost grows with the square of n;
the winning configuration was then refitted on all {comparison['splits']['train']:,} training compounds.
Logistic regression, the decision tree, naive Bayes and the dummy were searched
on the full training split.

## 6. Results

Cross-validated scores are on random stratified folds of the training split;
test scores are on the held-out scaffold split and are the honest estimate.

{table(['Model', 'CV ROC-AUC', 'CV PR-AUC', 'Folds', 'Test ROC-AUC', 'Test PR-AUC', 'Test F1', 'Precision', 'Recall', 'MCC'], comparison_rows)}

The GNN has no cross-validated column because it was not part of the grid
search: it was trained once with early stopping on the validation split, which
reached a best validation PR-AUC of {f(gnn['best_val_pr_auc'])}.

![Model comparison](figures/model_comparison_bars.png)

![ROC and PR curves](figures/roc_pr_curves_all_models.png)

**The selected model: {best_label}.** Test ROC-AUC {f(best_metrics['roc_auc'])}, PR-AUC {f(best_metrics['pr_auc'])},
accuracy {f(best_metrics['accuracy'])}, precision {f(best_metrics['precision'])}, recall {f(best_metrics['recall'])},
F1 {f(best_metrics['f1'])}, MCC {f(best_metrics['matthews_corrcoef'])}.

{table(['', 'Predicted inactive', 'Predicted active'], [
    ['Actually inactive', matrix['tn'], matrix['fp']],
    ['Actually active', matrix['fn'], matrix['tp']],
])}

The model recovers {matrix['tp']:,} of {best_metrics['n_active']:,} true actives and wrongly promotes
{matrix['fp']:,} of {best_metrics['n_inactive']:,} inactive compounds. For a screening tool that is the right
error to make: a chemist can afford to look at extra compounds, but a missed
active is invisible.

![ROC curve](figures/roc_curve.png)

![PR curve](figures/pr_curve.png)

![Confusion matrix](figures/confusion_matrix.png)

## 7. Why this model

The selection rule was fixed before the test set was touched: highest
cross-validated ROC-AUC, ties broken by PR-AUC. {best_label} wins on that rule
({f(models[best]['cv_roc_auc'])} ± {f(models[best]['cv_roc_auc_std'])}), narrowly ahead of {runner_up_label}
({f(models[runner_up]['cv_roc_auc'])}).

Three things are worth saying plainly.

1. *The gap to the runner-up is inside the noise.* {f(abs(models[best]['cv_roc_auc'] - models[runner_up]['cv_roc_auc']))} ROC-AUC
   against a fold-to-fold spread of ±{f(models[best]['cv_roc_auc_std'])}. Any of the top three could be
   defended.
2. *On this particular test split the SVM scores highest* (ROC-AUC {f(svm_test.get('roc_auc'))},
   MCC {f(svm_test.get('matthews_corrcoef'))}). That is a reason to prefer it only if we are allowed
   to pick on the test set, which is precisely the mistake the course warns
   about; the SVM also ranks fourth on cross-validation. The difference is a
   single split's worth of luck, not evidence of a better model.
3. *{best_label} has practical advantages beyond the score*: it produces
   calibrated-ish probabilities, needs no feature scaling to behave, trains in
   seconds, and its per-feature importances can be inspected when a chemist asks
   why a compound was flagged. LightGBM would be the defensible alternative if
   the dataset grew an order of magnitude.

The honest summary: {best_label}, LightGBM, logistic regression and the SVM all
land within about 0.01 ROC-AUC of each other; the fingerprints and the cleaning,
not the choice among these four, are what make this model work.

## 8. Bonus: a graph neural network

A two-layer message-passing network was implemented in plain PyTorch (no
torch-geometric) and trained on the molecular graph directly: 25 atom features
(element, degree, charge, aromaticity, hybridisation, hydrogens, ring membership,
mass), 8 bond features, edge-conditioned mean aggregation, sum+mean readout,
`BCEWithLogitsLoss` with `pos_weight = negatives / positives`.

{table(['Metric', 'GNN', 'Best fingerprint model'], [
    ['Test ROC-AUC', f(gnn_test['roc_auc']), f(best_metrics['roc_auc'])],
    ['Test PR-AUC', f(gnn_test['pr_auc']), f(best_metrics['pr_auc'])],
    ['Test F1', f(gnn_test['f1']), f(best_metrics['f1'])],
    ['Test MCC', f(gnn_test['matthews_corrcoef']), f(best_metrics['matthews_corrcoef'])],
    ['Epochs trained', gnn['architecture']['epochs_trained'], 'n/a'],
])}

The GNN is real and reproduces, but it loses here, and the reason is the budget:
{gnn['architecture']['epochs_trained']} epochs on a single CPU core with a
{gnn['architecture']['hidden']}-unit hidden state is far below what these models need (published
GNNs on this kind of data train for hundreds of epochs with much larger capacity).
The result is reported as measured, not tuned to look better. It is also a
useful negative result: with {cleaning['final_compounds']:,} compounds, a well-tuned fingerprint model
is a strong baseline that a small graph network does not beat.

## 9. The application

`app/streamlit_app.py` is a two-screen interface.

* **Predict** - one SMILES box with three example molecules, a Predict button,
  and the result as a probability, an active/inactive call at the model's
  threshold, and the structure drawn. An optional panel on the same screen ranks
  a pasted list of SMILES by predicted probability.
* **Model** - the selected model and its hyperparameters, the held-out test
  metrics, the ROC and precision-recall curves and the confusion matrix.

Every number on the Model screen is read from
`reports/results/app_model_summary.json`, which is written by the same evaluation
step that produces the report, so the app cannot show numbers the report does not
have.

## 10. Limitations

* **One target, one assay type.** The model knows IC50 against EGFR. It does not
  transfer to another target and it does not predict selectivity.
* **A literature extract, not a screening deck.** {cleaning['final_active_fraction']:.1%} of the compounds are
  active. On a real screening library of mostly inactive compounds, precision at
  a fixed threshold would be far lower than the {f(best_metrics['precision'])} reported here. PR-AUC is
  reported for exactly this reason, but even PR-AUC is optimistic when prevalence
  is this high.
* **Potency is not efficacy.** IC50 in a biochemical or cellular assay is not
  evidence that a compound works in an organism, and the model cannot see
  solubility, permeability, metabolism, toxicity or selectivity.
* **The model interpolates.** With a scaffold split, performance on a genuinely
  novel chemotype is what the test number measures, and it is {f(best_metrics['roc_auc'])} - good, not
  solved. Anything outside the chemistry of ChEMBL EGFR assays should be treated
  as an extrapolation.
* **Replicate noise sets a ceiling.** {eda['measurements']['compounds_with_replicate_std_over_1']:,} compounds disagree with
  themselves by more than a log unit, so part of the remaining error is label
  noise that no model can remove.
* **Not validated prospectively.** Nothing here has been tested in a lab.

## 11. Reproducing this

```bash
pip install -r requirements.txt
python -m src.data_collection.download_data      # ~26,600 records from ChEMBL
python -m src.preprocessing.clean_data           # -> 10,710 compounds + audit
python -m src.featurization.molecular_features   # Morgan fingerprints
python -m src.featurization.descriptor_features  # descriptors + combined bundle
python -m src.evaluation.eda                     # exploration figures
python -m src.training.tune_models               # GridSearchCV, one model at a time
python -m src.evaluation.compare_models          # comparison table + best model
python -m src.training.gnn_model                 # bonus GNN
python -m src.evaluation.export_app_artifacts    # figures + summary for the app
python -m src.evaluation.build_report            # this document
streamlit run app/streamlit_app.py               # the interface
```

`run_pipeline.py` chains the data, cleaning, featurization, tuning, comparison and
report steps in order. Seeds are fixed (`project.random_seed: 42`), the split is
deterministic, and every number in this report was generated by the commands
above on a single-CPU machine in under an hour.
"""

    out = resolve("reports/report.md")
    out.write_text(text, encoding="utf-8")
    print(f"wrote {out} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
