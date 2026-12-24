"""The model zoo: every classifier compared in this project, as one pipeline.

Each model is a scikit-learn ``Pipeline`` of

    [ preprocessor ] -> [ classifier ]

where the preprocessor passes the 2048 Morgan bits through untouched and
imputes + standardises the 33 physicochemical descriptors. Keeping imputation
and scaling inside the pipeline means they are fitted on the training fold of
every cross-validation split, so no test information leaks into the features.

Why these models (the standard tabular classifier set):
    dummy               the floor. Always predicts the majority class / prior.
    logistic_regression linear baseline, L2, balanced class weights
    decision_tree       single tree, the interpretable non-linear baseline
    random_forest       bagged trees, the team's original model
    lightgbm            gradient boosting, usually the strongest tabular learner
    svm                 RBF kernel SVM, margin-based learner
    knn                 k nearest neighbours in fingerprint space
    naive_bayes         BernoulliNB, the classic count-feature baseline
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:  # LightGBM is the gradient-boosting implementation used here.
    from lightgbm import LGBMClassifier

    HAS_LIGHTGBM = True
except Exception:  # pragma: no cover - fallback keeps the zoo importable
    HAS_LIGHTGBM = False


# --------------------------------------------------------------------------- #
# feature matrix
# --------------------------------------------------------------------------- #
def build_matrix(X_fp: np.ndarray, X_desc: np.ndarray) -> np.ndarray:
    """Stack the fingerprint and descriptor blocks into one float32 matrix.

    Dense float32 is deliberate: ``StandardScaler`` cannot mean-centre a sparse
    matrix, and this dataset (10,710 x 2,081) fits comfortably in memory as
    float32 (~89 MB), so the descriptors get a real standardisation.
    """
    return np.hstack([X_fp.astype(np.float32), X_desc.astype(np.float32)])


def build_preprocessor(n_fp: int, n_desc: int, mode: str = "combined") -> ColumnTransformer:
    """Fingerprint passthrough + imputed/scaled descriptor block."""
    fp_columns = list(range(n_fp))
    descriptor_columns = list(range(n_fp, n_fp + n_desc))
    if mode == "fp_only":
        return ColumnTransformer([("fingerprint", "passthrough", fp_columns)])
    if mode == "desc_only":
        return ColumnTransformer(
            [
                (
                    "descriptors",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median")),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    descriptor_columns,
                )
            ]
        )
    return ColumnTransformer(
        [
            ("fingerprint", "passthrough", fp_columns),
            (
                "descriptors",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                descriptor_columns,
            ),
        ]
    )


# --------------------------------------------------------------------------- #
# model specifications
# --------------------------------------------------------------------------- #
def model_specs(seed: int = 42) -> Dict[str, Dict[str, Any]]:
    """Return every model: factory, grid, feature mode, CV folds, subsample cap.

    ``cv_folds`` is 5 for the cheap learners and 3 for the ones whose cost grows
    with n (SVM, k-NN) so that the whole search stays inside a normal lab
    session; the report states this explicitly. ``subsample`` caps the number of
    training rows a model sees during the *search*; the winner is then refitted
    on the full training split.
    """
    specs: Dict[str, Dict[str, Any]] = {
        "dummy": {
            "label": "Dummy (prior)",
            "factory": lambda: DummyClassifier(strategy="prior", random_state=seed),
            "grid": {"classifier__strategy": ["prior", "most_frequent", "stratified"]},
            "feature_mode": "combined",
            "cv_folds": 5,
            "subsample": None,
            "uses_class_weight": False,
        },
        "logistic_regression": {
            "label": "Logistic Regression",
            "factory": lambda: LogisticRegression(
                max_iter=3000, class_weight="balanced", random_state=seed
            ),
            "grid": {
                "classifier__C": [0.01, 0.1, 1.0, 10.0],
                "classifier__penalty": ["l2"],
            },
            "feature_mode": "combined",
            "cv_folds": 5,
            "subsample": None,
            "uses_class_weight": True,
        },
        "decision_tree": {
            "label": "Decision Tree",
            "factory": lambda: DecisionTreeClassifier(
                class_weight="balanced", random_state=seed
            ),
            "grid": {
                "classifier__max_depth": [4, 8, None],
                "classifier__min_samples_leaf": [1, 5],
                "classifier__criterion": ["gini"],
            },
            "feature_mode": "combined",
            "cv_folds": 5,
            "subsample": None,
            "uses_class_weight": True,
        },
        "random_forest": {
            "label": "Random Forest",
            "factory": lambda: RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=seed,
                n_jobs=1,
            ),
            "grid": {
                "classifier__max_depth": [None, 20],
                "classifier__min_samples_leaf": [1, 3],
                "classifier__max_features": ["sqrt"],
            },
            "feature_mode": "combined",
            "cv_folds": 3,
            "subsample": None,
            "uses_class_weight": True,
        },
        "svm": {
            "label": "SVM (RBF)",
            "factory": lambda: SVC(
                kernel="rbf", class_weight="balanced", probability=False, random_state=seed
            ),
            "grid": {
                "classifier__C": [1.0, 10.0],
                "classifier__gamma": ["scale", 0.01],
            },
            "feature_mode": "combined",
            "cv_folds": 3,
            "subsample": 4000,
            "uses_class_weight": True,
        },
        "knn": {
            "label": "k-Nearest Neighbours",
            "factory": lambda: KNeighborsClassifier(metric="jaccard", algorithm="brute"),
            "grid": {
                "classifier__n_neighbors": [5, 15, 35],
                "classifier__weights": ["distance"],
            },
            "feature_mode": "fp_only",
            "cv_folds": 3,
            "subsample": 4000,
            "uses_class_weight": False,
        },
        "naive_bayes": {
            "label": "Naive Bayes (Bernoulli)",
            "factory": lambda: BernoulliNB(),
            "grid": {"classifier__alpha": [0.1, 1.0, 10.0]},
            "feature_mode": "fp_only",
            "cv_folds": 5,
            "subsample": None,
            "uses_class_weight": False,
        },
    }

    if HAS_LIGHTGBM:
        specs["lightgbm"] = {
            "label": "LightGBM (gradient boosting)",
            "factory": lambda: LGBMClassifier(
                n_estimators=400,
                class_weight="balanced",
                random_state=seed,
                n_jobs=1,
                verbose=-1,
            ),
            "grid": {
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__num_leaves": [15, 31],
                "classifier__min_child_samples": [20],
            },
            "feature_mode": "combined",
            "cv_folds": 3,
            "subsample": None,
            "uses_class_weight": True,
        }
    return specs


def build_pipeline(name: str, spec: Dict[str, Any], n_fp: int, n_desc: int) -> Pipeline:
    """Assemble the pipeline for one model."""
    return Pipeline(
        [
            ("preprocess", build_preprocessor(n_fp, n_desc, spec.get("feature_mode", "combined"))),
            ("classifier", spec["factory"]()),
        ]
    )


def cv_splitter(folds: int, seed: int = 42) -> StratifiedKFold:
    """Stratified k-fold, shuffled with a fixed seed so every model sees the same folds."""
    return StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)


def positive_scores(pipeline: Pipeline, X: np.ndarray) -> np.ndarray:
    """Probability of the active class, falling back to the decision function.

    SVM is trained without ``probability=True`` (Platt scaling multiplies its
    training cost by ~5). Its decision function is a monotone score, which is
    all ROC-AUC / PR-AUC need; for the app the winning SVM - if it ever wins -
    is refitted with probability=True.
    """
    if hasattr(pipeline, "predict_proba"):
        try:
            return pipeline.predict_proba(X)[:, 1]
        except Exception:
            pass
    scores = pipeline.decision_function(X)
    return 1.0 / (1.0 + np.exp(-scores))


def describe_specs(specs: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compact description of the zoo, used in the report tables."""
    rows = []
    for name, spec in specs.items():
        grid_size = 1
        for values in spec["grid"].values():
            grid_size *= len(values)
        rows.append(
            {
                "model": name,
                "label": spec["label"],
                "feature_mode": spec.get("feature_mode", "combined"),
                "cv_folds": spec["cv_folds"],
                "grid_size": grid_size,
                "subsample": spec.get("subsample"),
                "grid": {key.split("__")[-1]: value for key, value in spec["grid"].items()},
            }
        )
    return rows
