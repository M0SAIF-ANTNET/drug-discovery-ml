# Predicting EGFR bioactivity from chemical structure

*A machine-learning project for the Drug Discovery and Machine Learning course.*

We predict whether a small molecule inhibits the epidermal growth factor receptor
(EGFR) using nothing but its SMILES string, and we rank unseen compounds by that
predicted probability. The data are 10,710 compounds measured against
EGFR in ChEMBL, cleaned from 26,600 raw IC50 records. Eight classifiers were
tuned with GridSearchCV on identical features and an identical scaffold split; the
best model is **Random Forest**, with a held-out test ROC-AUC of 0.920
and PR-AUC of 0.972. A graph neural network trained directly on the
molecular graph was added as a bonus and reached 0.871 ROC-AUC, which is
worse than the fingerprint models at the training budget available here.

## 1. Dataset

| Item | Value |
|---|---|
| Source | ChEMBL (EBI) REST API, target CHEMBL203 (human EGFR, erbB1) |
| Query | `https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id=CHEMBL203&standard_type=IC50` |
| License | ChEMBL data is released under CC BY-SA 3.0 Unported by EMBL-EBI; the raw and cleaned extracts committed in data/ are redistributed under the same licence, with attribution in data/README.md |
| Measurement type | IC50 only, in nM, exact ('=') measurements only |
| Raw records | 26,600 |
| Compounds after cleaning | 10,710 |
| Active / inactive | 7,987 / 2,723 (74.6% active) |
| Features | 2048 Morgan bits (radius 2) + 33 RDKit descriptors |
| Splits | 7,497 train / 1,071 validation / 2,142 test, Bemis-Murcko scaffold split |

**Why this dataset.** EGFR is one of the most heavily assayed kinases in the
public domain, so a single-target extract has enough homogeneous measurements to
support a real model. The extract is genuinely messy: it mixes assays, cell lines
and construct variants; it contains salts, mixtures, censored bounds, replicate
measurements that disagree by more than an order of magnitude, and a strong skew
towards active compounds because medicinal chemists mostly publish the analogues
that worked. All of that is quantified in section 3.

**A note on the class balance.** 74.6% of the compounds are active at the
1 µM cutoff. This is the opposite of the usual "1% actives" screening problem:
the dataset is a literature extract, not a random library, so most measured
compounds are potent. The dummy classifier therefore scores
0.638 accuracy while having no predictive power at all
(ROC-AUC 0.507), which is exactly why accuracy is not used to
compare models in this report.

## 2. Exploratory analysis

| Property | Value |
|---|---|
| Compounds | 10,710 |
| Active / inactive | 7,987 / 2,723 (74.6% active) |
| pIC50 median (IQR) | 7.022 (5.972-7.936) |
| pIC50 range | 3.0 to 11.0 |
| Molecular weight, median | 479.6 Da (range 35.5-991.7) |
| Heavy atoms, median | 34.0 |
| Compounds with replicate measurements | 4,145 of 10,710 (max 262 replicates) |
| Replicate disagreement > 1 log unit | 690 compounds |
| Unique Bemis-Murcko scaffolds | 3,776 |
| Largest scaffold family | 578 compounds |
| Scaffolds appearing once | 2,474 |
| Compounds in the 20 largest families | 17.6% |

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
2. *Replicate measurements disagree.* 690 compounds have
   replicates that differ by more than one log unit - a 10-fold difference in
   measured potency. Averaging with the median dampens this but cannot remove it.
3. *The dataset is dominated by a few chemical families.* 17.6% of the
   compounds belong to the 20 largest Bemis-Murcko scaffold families, and the
   largest family alone has 578 members. A random train/test split would put
   near-identical analogues on both sides and report an optimistic score. That is
   why the split is by scaffold (section 5). It is also worth knowing that
   7 of the 8 models score slightly *higher* on the test split than
   in cross-validation - not because the test set is easy, but because each CV
   fold trains on two thirds of the training split while the final model is
   refitted on all 7,497 compounds. The one model whose search and final fit
   saw the same data, the random forest, does drop (0.925 CV against
   0.920 test), and that drop is the honest cost of holding out
   whole scaffolds.
4. *Molecular weight differs between the classes* (figure 2). The model can pick
   up some signal from size and lipophilicity alone, which the descriptor block
   makes explicit and the discussion in `docs/discussion.md` treats as a caveat.

Class balance by molecular-weight band:

| MW band (Da) | Compounds | Active |
|---|---|---|
| 0-350 | 1438 | 48.3% |
| 350-450 | 2851 | 67.2% |
| 450-550 | 3627 | 79.7% |
| 550-700 | 2572 | 90.2% |
| 700-2000 | 222 | 74.8% |

## 3. Cleaning and preprocessing

Every row below is a decision that changed the dataset, with the number of rows
it affected. The full audit is `reports/results/cleaning_audit.json`; the code is
`src/preprocessing/clean_data.py`.

| Step | Effect | Detail |
|---|---|---|
| Raw records | 26,600 | starting point |
| Missing values | 11,327 cells | 47 missing SMILES, 1,398 missing relation, 1,401 missing value, 1,259 missing units, 7,222 missing pchembl_value |
| Type and unit filter | 25,244 kept | IC50 in nM only; never mixes Ki / EC50 / Kd |
| Censored values | -5,598 | '>' and '<' records are bounds, not measurements |
| Invalid values | -70 | 3 non-numeric, 67 outside 0.01-1,000,000 nM |
| SMILES validation | -17 records | 0 SMILES strings failed to parse; the lost records had no SMILES at all |
| Salts and mixtures | -45 structures | 193 multi-fragment structures (284 records) reduced to the largest fragment |
| Duplicate measurements | -8,791 records | collapsed to one row per compound using the median pIC50; 4,188 compounds had replicates |
| Molecular outliers | -58 | MW > 1000 Da or > 100 heavy atoms (28 of them active); the IQR rule alone flagged 163 before the drop, 105 after it |
| Class imbalance | 74.6% active | handled at training time with class_weight='balanced', no rows dropped |
| Label encoding | binary 0/1 | pIC50 = 9 - log10(IC50[nM]); active when pIC50 >= 6.0 |

**Missing values.** The raw extract has 11,327 empty cells. The
critical ones are structural: 47 records without a SMILES and
1,401 without a value; both are dropped. The descriptor
block can also produce NaN for exotic structures (12 of
10,710 molecules), which is handled by median imputation fitted on the
training fold inside each model pipeline.

**Duplicates.** Two kinds are present. 8,791 records are repeat
measurements of the same compound across assays; they are collapsed to one row
using the median pIC50, which also gives the replicate-spread statistic used in
section 2. 45 further structures are duplicates that only become
visible after salt stripping (the free base and its hydrochloride are the same
molecule).

**Outliers.** Two rules were computed, one applied. The statistical rule
(1.5 × IQR on molecular weight) flags 163 compounds on the
pre-drop table, 105 of them on the final one, and inspecting them
settles the question: they are PROTAC-like degrader molecules with long linker
chains, macrocycles and other large chemotypes, and 63 of the 108 are active.
Dropping everything the IQR rule flags would delete real, potent chemistry and
bias the model against large compounds. The applied rule is a domain rule: molecular weight
above 1000 Da or more than 100 heavy atoms, which removes
58 compounds (28 of them active) that are not plausible
small-molecule drugs. Value outliers in the measurement itself are removed by the
0.01-1,000,000 nM range, which catches unit errors such as micromolar values
entered as nanomolar.

**Encoding.** The target is continuous pIC50; it is binarised at the conventional
1 µM hit threshold (pIC50 ≥ 6.0). The ChEMBL activity class (active/inactive) and the
measurement type are not features - using them would leak the label. Categorical
chemistry is encoded structurally instead, by the fingerprint, so no one-hot
encoding of chemical identity is needed.

**Scaling.** The 2048 fingerprint bits are binary and are passed through
unscaled, which is correct for count/binary features and keeps the trees
interpretable. The 33 descriptors differ by orders of magnitude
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

Two blocks, concatenated into a 2,081-dimensional vector:

* **Morgan fingerprint**, radius 2, 2048 bits, hashed, binary.
  Each bit encodes the presence of a substructure within two bonds of a centre
  atom. Fingerprint density is 3.0% - the vectors are sparse by nature,
  which is why the fingerprint is not scaled.
* **33 RDKit physicochemical descriptors**: molecular weight, LogP, molar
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
Sizes: 7,497 / 1,071 / 2,142.

**The search.** For every model, an exhaustive `GridSearchCV` over the grid
below, scoring ROC-AUC (refit metric) and PR-AUC, on stratified k-folds of the
training split only. The validation split was kept for the GNN's early stopping
and the test split was touched once, for the final numbers.

| Model | Search | Train rows searched | Grid | Best parameters | Best CV ROC-AUC |
|---|---|---|---|---|---|
| Dummy (prior) | 3 × 5 folds | 7,497 | `strategy: ['prior', 'most_frequent', 'stratified']` | `{'strategy': 'stratified'}` | 0.501 ± 0.001 |
| Naive Bayes (Bernoulli) | 3 × 5 folds | 7,497 | `alpha: [0.1, 1.0, 10.0]` | `{'alpha': 0.1}` | 0.846 ± 0.016 |
| Decision Tree | 6 × 5 folds | 7,497 | `max_depth: [4, 8, None]; min_samples_leaf: [1, 5]; criterion: ['gini']` | `{'criterion': 'gini', 'max_depth': None, 'min_samples_leaf': 5}` | 0.816 ± 0.014 |
| Logistic Regression | 4 × 5 folds | 7,497 | `C: [0.01, 0.1, 1.0, 10.0]; penalty: ['l2']` | `{'C': 0.1, 'penalty': 'l2'}` | 0.904 ± 0.006 |
| LightGBM (gradient boosting) | 4 × 3 folds | 7,497 | `learning_rate: [0.05, 0.1]; num_leaves: [15, 31]; min_child_samples: [20]` | `{'learning_rate': 0.05, 'min_child_samples': 20, 'num_leaves': 31}` | 0.919 ± 0.003 |
| Random Forest | 4 × 3 folds | 7,497 | `max_depth: [None, 20]; min_samples_leaf: [1, 3]; max_features: ['sqrt']` | `{'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 1}` | 0.925 ± 0.002 |
| SVM (RBF) | 4 × 3 folds | 4,000 | `C: [1.0, 10.0]; gamma: ['scale', 0.01]` | `{'C': 1.0, 'gamma': 'scale'}` | 0.887 ± 0.003 |
| k-Nearest Neighbours | 3 × 3 folds | 4,000 | `n_neighbors: [5, 15, 35]; weights: ['distance']` | `{'n_neighbors': 15, 'weights': 'distance'}` | 0.877 ± 0.006 |

Two practical notes, stated because they affect how the numbers should be read.
First, the random forest, LightGBM, SVM and k-NN were searched with 3 folds
rather than 5 to keep the whole experiment inside a normal lab session; the
report keeps the fold count in the table rather than pretending the search was
uniform. Second, the SVM and k-NN searches ran on a stratified 4,000-compound
subsample of the training split because their cost grows with the square of n;
the winning configuration was then refitted on all 7,497 training compounds.
Logistic regression, the decision tree, naive Bayes and the dummy were searched
on the full training split.

## 6. Results

Cross-validated scores are on random stratified folds of the training split;
test scores are on the held-out scaffold split and are the honest estimate.

| Model | CV ROC-AUC | CV PR-AUC | Folds | Test ROC-AUC | Test PR-AUC | Test F1 | Precision | Recall | MCC |
|---|---|---|---|---|---|---|---|---|---|
| Random Forest | 0.925 ± 0.002 | 0.972 | 3 | 0.920 | 0.972 | 0.920 | 0.877 | 0.967 | 0.600 |
| LightGBM (gradient boosting) | 0.919 ± 0.003 | 0.968 | 3 | 0.921 | 0.973 | 0.919 | 0.911 | 0.928 | 0.635 |
| Logistic Regression | 0.904 ± 0.006 | 0.962 | 5 | 0.911 | 0.969 | 0.909 | 0.921 | 0.898 | 0.619 |
| SVM (RBF) | 0.887 ± 0.003 | 0.955 | 3 | 0.922 | 0.971 | 0.924 | 0.922 | 0.926 | 0.664 |
| k-Nearest Neighbours | 0.877 ± 0.006 | 0.947 | 3 | 0.906 | 0.959 | 0.916 | 0.875 | 0.962 | 0.580 |
| Naive Bayes (Bernoulli) | 0.846 ± 0.016 | 0.935 | 5 | 0.859 | 0.947 | 0.895 | 0.897 | 0.892 | 0.543 |
| Decision Tree | 0.816 ± 0.014 | 0.901 | 5 | 0.821 | 0.913 | 0.901 | 0.901 | 0.900 | 0.565 |
| Dummy (prior) | 0.501 ± 0.001 | 0.748 | 5 | 0.507 | 0.775 | 0.761 | 0.776 | 0.748 | 0.014 |
| Graph neural network (bonus) | n/a | n/a | n/a | 0.871 | 0.954 | 0.890 | 0.891 | 0.889 | 0.519 |

The GNN has no cross-validated column because it was not part of the grid
search: it was trained once with early stopping on the validation split, which
reached a best validation PR-AUC of 0.954.

![Model comparison](figures/model_comparison_bars.png)

![ROC and PR curves](figures/roc_pr_curves_all_models.png)

**The selected model: Random Forest.** Test ROC-AUC 0.920, PR-AUC 0.972,
accuracy 0.870, precision 0.877, recall 0.967,
F1 0.920, MCC 0.600.

|  | Predicted inactive | Predicted active |
|---|---|---|
| Actually inactive | 264 | 224 |
| Actually active | 54 | 1600 |

The model recovers 1,600 of 1,654 true actives and wrongly promotes
224 of 488 inactive compounds. For a screening tool that is the right
error to make: a chemist can afford to look at extra compounds, but a missed
active is invisible.

![ROC curve](figures/roc_curve.png)

![PR curve](figures/pr_curve.png)

![Confusion matrix](figures/confusion_matrix.png)

## 7. Why this model

The selection rule was fixed before the test set was touched: highest
cross-validated ROC-AUC, ties broken by PR-AUC. Random Forest wins on that rule
(0.925 ± 0.002), narrowly ahead of LightGBM (gradient boosting)
(0.919).

Three things are worth saying plainly.

1. *The gap to the runner-up is inside the noise.* 0.006 ROC-AUC
   against a fold-to-fold spread of ±0.002. Any of the top three could be
   defended.
2. *On this particular test split the SVM scores highest* (ROC-AUC 0.922,
   MCC 0.664). That is a reason to prefer it only if we are allowed
   to pick on the test set, which is precisely the mistake the course warns
   about; the SVM also ranks fourth on cross-validation. The difference is a
   single split's worth of luck, not evidence of a better model.
3. *Random Forest has practical advantages beyond the score*: it produces
   calibrated-ish probabilities, needs no feature scaling to behave, trains in
   seconds, and its per-feature importances can be inspected when a chemist asks
   why a compound was flagged. LightGBM would be the defensible alternative if
   the dataset grew an order of magnitude.

The honest summary: Random Forest, LightGBM, logistic regression and the SVM all
land within about 0.01 ROC-AUC of each other; the fingerprints and the cleaning,
not the choice among these four, are what make this model work.

## 8. Bonus: a graph neural network

A two-layer message-passing network was implemented in plain PyTorch (no
torch-geometric) and trained on the molecular graph directly: 25 atom features
(element, degree, charge, aromaticity, hybridisation, hydrogens, ring membership,
mass), 8 bond features, edge-conditioned mean aggregation, sum+mean readout,
`BCEWithLogitsLoss` with `pos_weight = negatives / positives`.

| Metric | GNN | Best fingerprint model |
|---|---|---|
| Test ROC-AUC | 0.871 | 0.920 |
| Test PR-AUC | 0.954 | 0.972 |
| Test F1 | 0.890 | 0.920 |
| Test MCC | 0.519 | 0.600 |
| Epochs trained | 80 | n/a |

The GNN is real and reproduces, but it loses here, and the reason is the budget:
80 epochs on a single CPU core with a
64-unit hidden state is far below what these models need (published
GNNs on this kind of data train for hundreds of epochs with much larger capacity).
The result is reported as measured, not tuned to look better. It is also a
useful negative result: with 10,710 compounds, a well-tuned fingerprint model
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
* **A literature extract, not a screening deck.** 74.6% of the compounds are
  active. On a real screening library of mostly inactive compounds, precision at
  a fixed threshold would be far lower than the 0.877 reported here. PR-AUC is
  reported for exactly this reason, but even PR-AUC is optimistic when prevalence
  is this high.
* **Potency is not efficacy.** IC50 in a biochemical or cellular assay is not
  evidence that a compound works in an organism, and the model cannot see
  solubility, permeability, metabolism, toxicity or selectivity.
* **The model interpolates.** With a scaffold split, performance on a genuinely
  novel chemotype is what the test number measures, and it is 0.920 - good, not
  solved. Anything outside the chemistry of ChEMBL EGFR assays should be treated
  as an extrapolation.
* **Replicate noise sets a ceiling.** 690 compounds disagree with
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
