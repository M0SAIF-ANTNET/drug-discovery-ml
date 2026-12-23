"""Evaluation entry point.

The metric and figure implementations live in ``metrics`` and ``plots`` inside
this package; this module is the single place the rest of the project imports
from, and it also exposes a small CLI for re-scoring a saved model against the
held-out test split without retraining.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np

from src.config import load_config, resolve
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.plots import (
    save_confusion_matrix,
    save_pr_curve,
    save_probability_histogram,
    save_roc_curve,
)
from src.training.split import random_split, scaffold_split
from src.utils.helpers import save_json

__all__ = [
    "compute_classification_metrics",
    "save_confusion_matrix",
    "save_pr_curve",
    "save_probability_histogram",
    "save_roc_curve",
    "evaluate_saved_model",
]


def evaluate_saved_model(model_path: Path, config: dict) -> dict:
    """Re-evaluate a saved model on a freshly rebuilt test split."""
    bundle = joblib.load(model_path)
    features_path = resolve(config["data"]["features_path"])
    if not features_path.exists():
        raise FileNotFoundError(
            f"Features not found at {features_path}. Run the featurization phase first."
        )

    with np.load(features_path, allow_pickle=True) as data:
        X, y, smiles = data["X"], data["y"].astype(int), data["smiles"]

    split_cfg = config["split"]
    if split_cfg["strategy"] == "scaffold":
        _, _, test_idx = scaffold_split(
            smiles,
            test_size=float(split_cfg["test_size"]),
            val_size=float(split_cfg["val_size"]),
            seed=int(config["project"]["random_seed"]),
        )
    else:
        _, _, test_idx = random_split(
            len(y),
            test_size=float(split_cfg["test_size"]),
            val_size=float(split_cfg["val_size"]),
            seed=int(config["project"]["random_seed"]),
        )

    probabilities = bundle["model"].predict_proba(X[test_idx])[:, 1]
    return compute_classification_metrics(y[test_idx], probabilities)


def main() -> int:
    parser = argparse.ArgumentParser(description="Re-evaluate a saved model.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    model_path = resolve(config["paths"]["model_path"])
    metrics = evaluate_saved_model(model_path, config)

    output = save_json(metrics, resolve(config["paths"]["metrics_path"]).with_name("metrics_reevaluated.json"))
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "matthews_corrcoef"):
        print(f"{key:<20} {metrics[key]}")
    print(f"Written -> {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
