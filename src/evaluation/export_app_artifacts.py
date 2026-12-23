"""Export the artefacts the Streamlit app needs.

The app should not recompute anything: it reads one small JSON summary and three
figures, and loads the model artifact to score SMILES. This script produces them
from the same data and the same split used for the report, so the numbers on
screen and the numbers in reports/report.md cannot drift apart.

Usage:
    python -m src.evaluation.export_app_artifacts
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)

from src.config import ensure_parent, load_config, resolve
from src.evaluation.metrics import compute_classification_metrics
from src.training.model_zoo import positive_scores
from src.training.tune_models import load_split
from src.utils.helpers import save_json

plt.rcParams.update({"figure.dpi": 140, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def plot_roc(y_true: np.ndarray, y_prob: np.ndarray, label: str, path: Path) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    fig, axis = plt.subplots(figsize=(4.6, 3.8))
    axis.plot(fpr, tpr, color="#2E6F9E", linewidth=2, label=f"{label} (AUC = {roc_auc:.3f})")
    axis.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="chance")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("ROC curve - held-out test set")
    axis.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return float(roc_auc)


def plot_pr(y_true: np.ndarray, y_prob: np.ndarray, label: str, path: Path) -> float:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    baseline = float(np.mean(y_true))
    fig, axis = plt.subplots(figsize=(4.6, 3.8))
    axis.plot(recall, precision, color="#B5543F", linewidth=2, label=f"{label} (AP = {pr_auc:.3f})")
    axis.axhline(baseline, color="k", linestyle="--", linewidth=0.8, label=f"prevalence = {baseline:.3f}")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Precision-recall curve - held-out test set")
    axis.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return float(pr_auc)


def main() -> int:
    config = load_config()
    arrays, splits = load_split(config)

    artifact_path = resolve(config["paths"]["best_model_path"])
    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Best-model artifact missing at {artifact_path}. Run `python -m src.evaluation.compare_models` first."
        )
    artifact = joblib.load(artifact_path)
    model = artifact["model"]

    X = np.hstack([arrays["X_fp"].astype(np.float32), arrays["X_desc"].astype(np.float32)])
    y = arrays["y"].astype(int)
    test_idx = splits["test"]

    test_prob = positive_scores(model, X[test_idx])
    test_metrics = compute_classification_metrics(y[test_idx], test_prob)

    figures_dir = resolve(config["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)
    label = artifact.get("label", artifact.get("model_name", "model"))
    roc_auc = plot_roc(y[test_idx], test_prob, label, figures_dir / "roc_curve.png")
    pr_auc = plot_pr(y[test_idx], test_prob, label, figures_dir / "pr_curve.png")

    summary: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": {
            "name": artifact.get("model_name", "unknown"),
            "label": label,
            "best_params": artifact.get("best_params", {}),
            "decision_threshold": float(artifact.get("decision_threshold", 0.5)),
            "feature_params": artifact.get("feature_params", {}),
            "n_features": int(getattr(model, "n_features_in_", 0)),
            "trained_at": artifact.get("trained_at"),
        },
        "target": artifact.get("target", {}),
        "dataset": {
            "n_compounds": int(len(y)),
            "n_active": int(y.sum()),
            "n_inactive": int(len(y) - y.sum()),
            "n_train": int(len(splits["train"])),
            "n_validation": int(len(splits["validation"])),
            "n_test": int(len(test_idx)),
        },
        "cross_validation": {
            "roc_auc": artifact.get("cv_roc_auc"),
            "pr_auc": artifact.get("cv_pr_auc"),
        },
        "test_metrics": test_metrics,
        "figures": {
            "roc": str(figures_dir / "roc_curve.png"),
            "pr": str(figures_dir / "pr_curve.png"),
            "confusion_matrix": str(figures_dir / "confusion_matrix.png"),
        },
    }
    save_json(summary, resolve("reports/results/app_model_summary.json"))

    print(f"model      : {label}")
    print(f"test ROC-AUC {roc_auc:.4f} | PR-AUC {pr_auc:.4f}")
    print(f"summary    : reports/results/app_model_summary.json")
    print(f"figures    : {figures_dir}/roc_curve.png, pr_curve.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
