"""Phase 4 - train and evaluate the bioactivity classifier.

Model: Random Forest on Morgan fingerprints.

Why a Random Forest for the MVP?
    * handles ~2000 sparse binary features without feature scaling
    * robust to irrelevant bits and to the class imbalance (class_weight)
    * gives calibrated-ish probabilities out of the box, so compounds can be
      ranked rather than only labelled
    * trains in seconds, which keeps the project reproducible on a laptop

A Logistic Regression baseline is trained on exactly the same split so the
report can show that the Random Forest is actually earning its complexity.

Usage:
    python -m src.training.train_model
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.config import ensure_parent, load_config, resolve
from src.evaluation.evaluate_model import compute_classification_metrics
from src.evaluation.evaluate_model import (
    save_confusion_matrix,
    save_pr_curve,
    save_probability_histogram,
    save_roc_curve,
)
from src.training.split import random_split, scaffold_split


def load_features(path: Path) -> Dict[str, np.ndarray]:
    """Load the featurized dataset bundle."""
    if not path.exists():
        raise FileNotFoundError(
            f"Features not found at {path}. Run `python -m src.featurization.molecular_features` first."
        )
    with np.load(path, allow_pickle=True) as bundle:
        return {key: bundle[key] for key in bundle.files}


def make_model(model_cfg: Dict[str, Any]) -> RandomForestClassifier:
    """Build the Random Forest from config."""
    return RandomForestClassifier(
        n_estimators=int(model_cfg.get("n_estimators", 500)),
        max_depth=model_cfg.get("max_depth"),
        min_samples_leaf=int(model_cfg.get("min_samples_leaf", 1)),
        class_weight=model_cfg.get("class_weight"),
        random_state=int(model_cfg.get("random_seed", 42)),
        n_jobs=int(model_cfg.get("n_jobs", -1)),
    )


def describe_split(name: str, y: np.ndarray, indices: np.ndarray) -> Dict[str, Any]:
    labels = y[indices]
    return {
        "name": name,
        "n": int(len(indices)),
        "n_active": int(labels.sum()),
        "active_fraction": float(labels.mean()) if len(labels) else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the bioactivity classifier.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config["project"]["random_seed"])
    model_cfg = dict(config["model"])
    model_cfg.setdefault("random_seed", seed)
    split_cfg = config["split"]

    bundle = load_features(resolve(config["data"]["features_path"]))
    X, y, smiles = bundle["X"], bundle["y"].astype(int), bundle["smiles"]
    print(f"Loaded features: X={X.shape}, actives={int(y.sum())}/{len(y)}")

    # ---- split ----------------------------------------------------------
    if split_cfg["strategy"] == "scaffold":
        train_idx, val_idx, test_idx = scaffold_split(
            smiles, test_size=float(split_cfg["test_size"]), val_size=float(split_cfg["val_size"]), seed=seed
        )
    else:
        train_idx, val_idx, test_idx = random_split(
            len(y), test_size=float(split_cfg["test_size"]), val_size=float(split_cfg["val_size"]), seed=seed
        )

    split_summary = [
        describe_split("train", y, train_idx),
        describe_split("validation", y, val_idx),
        describe_split("test", y, test_idx),
    ]
    for entry in split_summary:
        print(f"  {entry['name']:>10}: n={entry['n']:<6} actives={entry['n_active']:<5} ({entry['active_fraction']:.1%})")

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # ---- baselines ------------------------------------------------------
    baselines: Dict[str, Dict[str, Any]] = {}

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    baselines["majority_class"] = compute_classification_metrics(y_test, dummy.predict_proba(X_test)[:, 1])

    logistic = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    logistic.fit(X_train, y_train)
    baselines["logistic_regression"] = compute_classification_metrics(y_test, logistic.predict_proba(X_test)[:, 1])
    print(f"  logistic regression test ROC-AUC: {baselines['logistic_regression']['roc_auc']}")

    # ---- main model -----------------------------------------------------
    model = make_model(model_cfg)
    started = time.time()
    model.fit(X_train, y_train)
    training_seconds = time.time() - started
    print(f"  random forest trained in {training_seconds:.1f}s")

    test_prob = model.predict_proba(X_test)[:, 1]
    test_metrics = compute_classification_metrics(y_test, test_prob)

    val_metrics = None
    if len(val_idx):
        val_prob = model.predict_proba(X[val_idx])[:, 1]
        val_metrics = compute_classification_metrics(y[val_idx], val_prob)

    # ---- figures --------------------------------------------------------
    figures_dir = resolve(config["paths"]["figures_dir"])
    save_confusion_matrix(
        y_test, (test_prob >= 0.5).astype(int), figures_dir / "confusion_matrix.png", "Random Forest - test set"
    )
    save_roc_curve(y_test, test_prob, figures_dir / "roc_curve.png")
    save_pr_curve(y_test, test_prob, figures_dir / "pr_curve.png")
    save_probability_histogram(y_test, test_prob, figures_dir / "score_separation.png")

    # ---- persist --------------------------------------------------------
    model_path = ensure_parent(resolve(config["paths"]["model_path"]))
    joblib.dump(
        {
            "model": model,
            "feature_params": {
                "fingerprint": config["features"]["fingerprint"],
                "radius": int(config["features"]["radius"]),
                "n_bits": int(config["features"]["n_bits"]),
            },
            "decision_threshold": 0.5,
            "target": {
                "chembl_id": config["data"]["target_chembl_id"],
                "name": config["data"]["target_name"],
                "standard_type": config["data"]["standard_type"],
                "active_pIC50_threshold": config["labels"]["active_pIC50_threshold"],
            },
            "trained_at": datetime.now(timezone.utc).isoformat(),
        },
        model_path,
        compress=3,
    )

    metrics_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target": config["data"]["target_chembl_id"],
        "target_name": config["data"]["target_name"],
        "dataset": {
            "n_compounds": int(len(y)),
            "n_active": int(y.sum()),
            "n_inactive": int(len(y) - y.sum()),
            "fingerprint": f"morgan_r{config['features']['radius']}_{config['features']['n_bits']}bits",
            "split_strategy": split_cfg["strategy"],
        },
        "splits": split_summary,
        "test_metrics": test_metrics,
        "validation_metrics": val_metrics,
        "baselines": baselines,
        "training_seconds": round(training_seconds, 2),
    }

    metrics_path = ensure_parent(resolve(config["paths"]["metrics_path"]))
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\nTest metrics")
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "matthews_corrcoef"):
        print(f"  {key:<20} {test_metrics[key]}")
    print(f"\nModel      -> {model_path}")
    print(f"Metrics    -> {metrics_path}")
    print(f"Figures    -> {figures_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
