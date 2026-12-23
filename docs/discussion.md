# Discussion notes

Talking points for an individual discussion of this project, organised by
section. Each entry says what was done, why, and what the honest limitation is.
Numbers come from `reports/report.md` and `reports/results/*.json`; if a figure
here ever disagrees with the report, the report is right — it is generated from
the JSON, this document is prose.

---

## 1. Why this problem and this dataset

**What we built.** A binary classifier that reads a SMILES string and predicts
whether the compound inhibits EGFR, trained on 10,710 unique compounds extracted
from ChEMBL (26,600 raw IC50 records for target CHEMBL203).

**Why EGFR.** It is one of the most heavily assayed kinases in the public domain,
so a single-target extract has enough homogeneous measurements to train and test
a model honestly. A target with 500 measurements would not support a five-fold
search plus a held-out test.

**Why ChEMBL and not a clean benchmark.** MoleculeNet-style benchmark sets are
convenient but pre-curated. Pulling from the ChEMBL API gives the raw mess the
course asks for: censored values, salts, replicate measurements that disagree,
mixed assay formats. Every one of those problems is then a decision we can
defend with a number.

**What to say about size.** 10,710 compounds is small by ML standards and normal
for QSAR. It is enough for a fingerprint model with ~2,000 features; it is not
enough for a large graph network to show its advantage (section 9).

---

## 2. Cleaning: the decisions that matter

The audit (`reports/results/cleaning_audit.json`) records 26,600 → 10,710 with
every intermediate count. The decisions worth defending:

* **One measurement type.** IC50 only, in nM. Mixing IC50, Ki, EC50 and Kd would
  put four different physical quantities on one label scale.
* **Censored values dropped (5,598 records).** A record of "IC50 > 50,000 nM" is
  a bound, not a measurement. Keeping it would mean inventing a number;
  dropping it loses information about weak compounds. We dropped them, which
  biases the dataset slightly towards potent compounds — an honest cost, stated
  in the report.
* **Salts stripped (193 structures, 284 records).** The free base and its
  hydrochloride are the same molecule biologically. Keeping both would let the
  same compound appear in train and test, which inflates the score.
* **Duplicate measurements collapsed with the median (8,791 records).** The
  median resists a single bad replicate. It also gives us the disagreement
  statistic: 690 compounds on the final table (701 before the outlier drop) have
  replicates more than one log unit apart, i.e. the label itself is noisy for
  those compounds.
* **Outliers: a domain rule, not the IQR rule.** The IQR rule flagged 163
  compounds before the drop (108 on the final table); we dropped only the 58
  that are not plausible small molecules (> 1,000 Da or > 100 heavy atoms).
  Inspecting the flagged set settles it: PROTAC-like degraders with long linker
  chains, macrocycles and other large chemotypes, 63 of the 108 active. Dropping
  everything the IQR flagged would delete real, potent chemistry and bias the
  model against large compounds.
* **Labels from pIC50 at 1 µM.** The conventional hit threshold. Worth saying
  out loud: moving the threshold changes the class balance and therefore every
  metric, so the threshold is a modelling decision, not a fact.

**Likely question:** "Why not impute the censored values as the bound?" —
Answer: that assumes every censored compound is exactly at the bound, which
systematically understates weak compounds; treating them as a separate censored
class is the statistically correct route and is future work, not a shortcut we
took silently.

---

## 3. Featurisation: fingerprint plus descriptors

Two blocks, 2,081 features in total:

* **Morgan fingerprint, radius 2, 2048 bits.** Encodes substructure presence
  within two bonds. This is the standard QSAR representation and it is what makes
  a linear model competitive at all.
* **33 RDKit descriptors.** Molecular weight, LogP, TPSA, H-bond donors and
  acceptors, rotatable bonds, ring counts, fraction sp3, partial-charge extremes,
  shape indices, QED. They carry size, polarity and flexibility, which the
  fingerprint cannot express.

**Why both.** The fingerprint cannot distinguish "big" from "small" beyond which
substructures appear; the descriptors cannot distinguish positional isomers at
all. Concatenating them gave the trees and the SVM the best of both.

**Scaling.** The fingerprint is binary and passed through unscaled; the
descriptors are standardised. Both the imputer and the scaler sit inside each
model's pipeline, so they are fitted on the training fold of every CV split. If
you fitted the scaler on the whole dataset first, the test set's mean and
variance would leak into training — a subtle mistake worth being able to explain.

**What we did not do.** No feature selection. With 2,081 features and 7,497
training rows, selection could help the linear model slightly, but it also
invites selection leakage if done outside the CV loop.

---

## 4. Class imbalance: 74.6% active

This dataset is skewed towards actives, which is unusual and worth explaining
rather than hiding. ChEMBL is a literature extract: chemists publish the
analogues that worked, so most measured compounds are potent. It is not a
screening deck.

Consequences:

* The dummy classifier scores 0.7615 F1 and 0.7747 PR-AUC while being useless
  (ROC-AUC 0.507). Any metric that looks good for the dummy is the wrong metric.
* We used `class_weight='balanced'` for logistic regression, the decision tree,
  the random forest, LightGBM and the SVM. LightGBM applies the same weighting
  internally; the GNN uses `pos_weight = negatives / positives`.
* We did **not** use SMOTE or undersampling. With a 3:1 majority the minority is
  not rare enough to need synthetic points, and both techniques distort
  predicted probabilities — which we need intact, because the app ranks compounds
  by probability rather than only labelling them.

**Effect of the class weights.** They push the decision boundary towards the
minority class: the selected model reaches 96.7% recall against 87.7% precision.
That is a deliberate choice for screening (a missed active is invisible; an extra
inactive compound costs one assay), and it should be stated as a choice, not
presented as a neutral default.

**Likely question:** "Would you handle it differently on a real screening deck?"
— Answer: there, actives would be ~1% and PR-AUC would be the primary metric,
with threshold selection driven by the cost of an assay.

---

## 5. The split: scaffold, not random

A random split puts close analogues of test compounds into the training set, so
the model can memorise a chemical series and the score looks excellent. That is
the classic QSAR leakage trap.

We group molecules by Bemis-Murcko scaffold and assign whole families to train,
validation or test, largest family first. No scaffold appears in two splits. The
test set then answers the question that matters: does the model work on chemical
series it has never seen?

**How to read CV against test here.** Seven of the eight models actually score
slightly *higher* on the test split than in cross-validation, which sounds
backwards and is worth being able to explain: each CV fold trains on two thirds
of the training split, while the final model is refitted on all 7,497 compounds,
and the SVM and k-NN were refitted on 7,497 rows after being searched on a
4,000-row subsample (hence their +0.036 and +0.029 jumps). The one model whose
search and final fit saw the same data is the random forest, and it does drop:
0.9247 CV against 0.9197 test. That drop is the cost of holding out whole
scaffolds, and it is the number to quote when asked whether the model generalises.

**Honest caveat:** hyperparameter search used random stratified folds inside the
training split, not scaffold folds. A stricter protocol would nest the scaffold
grouping inside the search. The test set is untouched either way, so the reported
test numbers are clean; the CV numbers are slightly optimistic as a result, and
the report says so.

---

## 6. GridSearchCV: what we searched and what we learned

Eight models, each with an explicit grid, `scoring={"roc_auc", "pr_auc"}`,
`refit="roc_auc"`. Grids, best parameters and every candidate's score are in
`reports/results/tuning_results.json` and in the report's table.

What the search actually showed:

* **Logistic regression's best C is 0.1**, the most regularised option in the
  grid — the fingerprint features are highly correlated, so strong L2 helps.
* **The random forest prefers fully grown trees** (`max_depth=None`,
  `min_samples_leaf=1`), with `class_weight='balanced'` doing the regularisation
  that depth would otherwise do.
* **LightGBM prefers a slow learning rate (0.05) and more leaves (31)** — the
  usual direction on this kind of sparse binary input.
* **The SVM prefers C=1 with `gamma='scale'`**; the wider grid was not needed.
* **k-NN prefers 15 neighbours with distance weighting and the Jaccard metric**,
  which is the right metric for binary fingerprints (it counts shared bits, not
  shared zeros).

**Cost, stated honestly.** Random forest, LightGBM, SVM and k-NN were searched
with 3 folds instead of 5, and the SVM and k-NN searches ran on a stratified
4,000-compound subsample because their cost grows with the square of n. The
winner was refitted on the full training split. This is a lab-session concession,
and the report states it rather than implying a uniform protocol.

---

## 7. Metrics: why ROC-AUC and PR-AUC come first

* **ROC-AUC** measures ranking quality across all thresholds and is insensitive
  to the decision threshold. It is the headline number for a ranking task.
* **PR-AUC (average precision)** focuses on the positive class and is sensitive
  to prevalence. Because our prevalence is 74.6%, the PR-AUC baseline is 0.746,
  not 0.5 — so 0.9719 has to be read against that baseline, not against 0.5.
* **F1, precision, recall** at a fixed threshold (0.50) describe what the tool
  does in practice. They are the numbers a chemist will ask about.
* **MCC** summarises all four confusion-matrix cells on a −1…+1 scale and does
  not reward predicting the majority class. It is why the SVM's advantage shows
  up here (0.6637 against the random forest's 0.5997) even though its ROC-AUC is
  only marginally higher on this split.
* **Accuracy is reported but never used to choose a model**: the dummy reaches
  0.7615 accuracy with no signal.

---

## 8. Why the random forest, and why the answer is "it barely matters"

The selection rule was fixed before the test set was touched: highest
cross-validated ROC-AUC, ties broken by PR-AUC. The random forest wins
(0.9247 ± 0.0020), with LightGBM second (0.9189) and logistic regression third
(0.9037). The margin over LightGBM is 0.0058 against a fold-to-fold spread of
±0.002 — inside the noise.

On the test split the SVM is actually the best model (ROC-AUC 0.9223, MCC 0.6637),
and LightGBM has the best MCC of the top three. If we had chosen on the test set
we would have picked the SVM, and we would have been wrong for the right reason:
choosing on the test set is exactly the leakage the course warns about, and a
single split's difference of 0.003 is luck.

**The defensible position:** the random forest, LightGBM, logistic regression and
SVM are statistically indistinguishable here. The random forest is chosen because
it won the pre-registered rule, trains in seconds, needs no scaling to behave,
produces usable probabilities for ranking, and can explain itself through feature
importances. If the dataset grew tenfold, LightGBM would be the better bet.

---

## 9. The GNN bonus: why it lost

A two-layer message-passing network in plain PyTorch, reading the molecular graph
(25 atom features, 8 bond features, edge-conditioned mean aggregation, sum+mean
readout, weighted BCE loss). It reached test ROC-AUC 0.8714 and PR-AUC 0.9536,
against the random forest's 0.9197 / 0.9719.

The reason is budget, and it should be said plainly rather than dressed up: 80
epochs on one CPU core with a 64-unit hidden state is far below what published
molecular GNNs use (hundreds of epochs, much larger capacity, often pretraining).
The validation curve was still improving when training stopped.

The useful lesson: with ~10,000 compounds, a well-tuned fingerprint model is a
strong baseline that a small graph network does not beat. A GNN earns its
complexity when data are plentiful or when the task needs 3-D geometry.

---

## 10. What the model does not do

Say these out loud; they are the difference between an honest project and an
overclaim.

* It does not predict efficacy. IC50 in an assay is potency against a target, not
  a working drug. Solubility, permeability, metabolism, toxicity, selectivity and
  in-vivo exposure are all invisible to it.
* It does not transfer. It knows EGFR IC50 from ChEMBL assays; it says nothing
  about another target, another assay format, or another organism.
* It does not validate. Nothing here was tested in a lab; the "active" call is a
  prioritisation signal for a chemist, not a result.
* Its precision is inflated by the dataset. 74.6% of the training compounds are
  active, so a precision of 0.88 on this test set does not mean 0.88 on a real
  screening library, where most compounds are inactive.
* It interpolates. The scaffold-split test score measures performance on unseen
  chemical series within ChEMBL EGFR chemistry; a genuinely new chemotype is an
  extrapolation.
* It cannot explain chemistry. Feature importances point at fingerprint bits,
  which are hashed substructures — useful for debugging, not for medicinal
  chemistry reasoning.

---

## 11. If there were more time

* Nested cross-validation with scaffold folds inside the search, so the CV
  numbers are as clean as the test number.
* Calibration (isotonic or Platt) so probabilities can be read as probabilities,
  not just as a ranking.
* A prospective-style evaluation: train on data before a date, test on assays
  published after it.
* Multi-task learning across several kinase targets, which usually helps when
  single-target data are this size.
* A GNN trained properly (more epochs, larger capacity, or a pretrained chemical
  language model) to give the bonus a fair fight.

---

## 12. Questions to expect, with short answers

**"Why not just use accuracy?"** Because 74.6% of the data is one class; the dummy
gets 0.7615 accuracy and has no signal.

**"Why is your test score lower than your CV score?"** The CV folds are random
within the training split, so analogues sit on both sides; the test split holds
out whole scaffolds. The gap is the cost of measuring generalisation honestly.

**"Why 2,048 bits and radius 2?"** Radius 2 captures substructures up to two
bonds from a centre atom, the standard ECFP4-equivalent setting; 2,048 bits keeps
collisions low for this vocabulary size. We did not tune it — a fair criticism,
and a cheap experiment to run next.

**"How do you know the app uses the same model as the report?"** The app loads
`models/best_model_egfr.joblib`, and every number it displays is read from
`reports/results/app_model_summary.json`, which is written by the evaluation step
that also writes the report. There is one source of truth.

**"What happens if I paste a SMILES with a stereocentre or a salt?"** The app
featurises the structure as given; training data were salt-stripped to the
largest fragment, so a salt form is scored as its full multi-component structure,
which is a mild distribution shift. Worth mentioning as a known gap.

**"Is 0.92 ROC-AUC good?"** For a scaffold-split QSAR task on a literature
extract, it is a normal, believable number — comparable to published EGFR
benchmarks. Anything above 0.98 on a scaffold split would be a reason to suspect
leakage, not a reason to celebrate.