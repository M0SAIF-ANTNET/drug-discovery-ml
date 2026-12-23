"""Phase 4b - compare every tuned model on the held-out scaffold split.

What this script does
    1. loads the fitted candidate models from ``models/candidates/``
    2. scores each one on the validation and the test split
    3. builds the comparison table (cross-validated + test metrics)
    4. selects the best model **using cross-validated scores only** - the test
       set is never used to choose the winner, only to report it
    5. writes figures (metric bars, ROC/PR overlays, confusion matrix) and the
       best-model artifact used by the app

Usage:
    python -m src.evaluation.compare_models
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import ensure_parent, load_config, resolve
from src.evaluation.metrics import compute_classification_metrics
from src.training.model_zoo import positive_scores
from src.training.tune_models import load_split
from src.utils.helpers import save_json

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


def collect_predictions(
    config: dict,
    arrays: Dict[str, np.ndarray],
    splits: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, Any]]:
    """Load every candidate model and score it on validation and test."""
    tuning_path = resolve(config["paths"]["tuning_path"])
    if not tuning_path.exists():
        raise FileNotFoundError(f"Tuning results not found at {tuning_path}. Run tune_models first.")
    tuning = json.loads(tuning_path.read_text())

    X = np.hstack([arrays["X_fp"].astype(np.float32), arrays["X_desc"].astype(np.float32)])
    y = arrays["y"].astype(int)

    results: Dict[str, Dict[str, Any]] = {}
    for name, record in tuning["models"].items():
        artifact_path = resolve(record["artifact"])
        if not artifact_path.exists():
            print(f"  skipping {name}: artifact missing at {artifact_path}")
            continue
        bundle = joblib.load(artifact_path)
        model = bundle["model"]

        scores = {}
        for split_name in ("validation", "test"):
            index = splits[split_name]
            if len(index) == 0:
                continue
            probability = positive_scores(model, X[index])
            scores[split_name] = {
                "y_true": y[index],
                "y_prob": probability,
                "metrics": compute_classification_metrics(y[index], probability),
            }

        results[name] = {
            "label": record["label"],
            "feature_mode": record["feature_mode"],
            "best_params": record["best_params"],
            "cv_folds": record["cv_folds"],
            "n_train_rows_used": record["n_train_rows_used"],
            "n_train_rows_final_fit": record.get("n_train_rows_final_fit"),
            "cv_roc_auc": record["best_cv_roc_auc"],
            "cv_roc_auc_std": record["best_cv_roc_auc_std"],
            "cv_pr_auc": record["best_cv_pr_auc"],
            "cv_pr_auc_std": record["best_cv_pr_auc_std"],
            "search_seconds": record["search_seconds"],
            "scores": scores,
        }
        test_metrics = scores.get("test", {}).get("metrics", {})
        print(
            f"  {name:<20} CV ROC-AUC {record['best_cv_roc_auc']:.4f} | "
            f"test ROC-AUC {test_metrics.get('roc_auc', float('nan')):.4f} | "
            f"test PR-AUC {test_metrics.get('pr_auc', float('nan')):.4f}"
        )
    return results


def build_table(results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """One row per model, cross-validated and test metrics side by side."""
    rows = []
    for name, entry in results.items():
        test = entry["scores"].get("test", {}).get("metrics", {})
        rows.append(
            {
                "model": name,
                "label": entry["label"],
                "features": entry["feature_mode"],
                "cv_folds": entry["cv_folds"],
                "n_train": entry["n_train_rows_final_fit"],
                "cv_roc_auc": entry["cv_roc_auc"],
                "cv_roc_auc_std": entry["cv_roc_auc_std"],
                "cv_pr_auc": entry["cv_pr_auc"],
                "cv_pr_auc_std": entry["cv_pr_auc_std"],
                "test_roc_auc": test.get("roc_auc"),
                "test_pr_auc": test.get("pr_auc"),
                "test_accuracy": test.get("accuracy"),
                "test_precision": test.get("precision"),
                "test_recall": test.get("recall"),
                "test_f1": test.get("f1"),
                "test_mcc": test.get("matthews_corrcoef"),
                "test_tn": test.get("confusion_matrix", {}).get("tn"),
                "test_fp": test.get("confusion_matrix", {}).get("fp"),
                "test_fn": test.get("confusion_matrix", {}).get("fn"),
                "test_tp": test.get("confusion_matrix", {}).get("tp"),
                "search_seconds": entry["search_seconds"],
                "best_params": json.dumps(entry["best_params"]),
            }
        )
    frame = pd.DataFrame(rows)
    return frame.sort_values("cv_roc_auc", ascending=False).reset_index(drop=True)


def plot_metric_bars(table: pd.DataFrame, path: Path) -> None:
    """ROC-AUC and PR-AUC per model with the cross-validation spread as error bars."""
    frame = table.sort_values("cv_roc_auc")
    positions = np.arange(len(frame))
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(frame) + 1.6))
    for axis, cv_col, std_col, test_col, title in (
        (axes[0], "cv_roc_auc", "cv_roc_auc_std", "test_roc_auc", "ROC-AUC"),
        (axes[1], "cv_pr_auc", "cv_pr_auc_std", "test_pr_auc", "PR-AUC"),
    ):
        axis.barh(
            positions,
            frame[cv_col],
            xerr=frame[std_col],
            color="#4C72B0",
            alpha=0.75,
            label="cross-validated (mean +/- std)",
            capsize=2,
        )
        axis.scatter(frame[test_col], positions, color="#C44E52", zorder=3, s=26, label="test (scaffold split)")
        axis.set_yticks(positions)
        axis.set_yticklabels(frame["label"])
        axis.set_xlim(0.5, 1.0)
        axis.set_title(f"{title}: cross-validation vs held-out test")
        axis.set_xlabel(title)
        axis.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_curves(results: Dict[str, Dict[str, Any]], path: Path) -> None:
    """ROC and PR curves of every model on the test split."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for name, entry in results.items():
        test = entry["scores"].get("test")
        if not test:
            continue
        y_true, y_prob = test["y_true"], test["y_prob"]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        label = f"{entry['label']} ({test['metrics']['roc_auc']:.3f} / {test['metrics']['pr_auc']:.3f})"
        axes[0].plot(fpr, tpr, linewidth=1.4, label=label)
        axes[1].plot(recall, precision, linewidth=1.4, label=label)
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.8, label="chance")
    axes[0].set_xlabel("false positive rate")
    axes[0].set_ylabel("true positive rate")
    axes[0].set_title("ROC curves - test set")
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_title("Precision-recall curves - test set")
    for axis in axes:
        axis.legend(fontsize=6.5, loc="lower left" if axis is axes[1] else "lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(matrix: Dict[str, int], title: str, path: Path) -> None:
    """Confusion matrix heat map for the selected model."""
    grid = np.array([[matrix["tn"], matrix["fp"]], [matrix["fn"], matrix["tp"]]])
    fig, axis = plt.subplots(figsize=(3.4, 3.0))
    image = axis.imshow(grid, cmap="Blues")
    for (row, column), value in np.ndenumerate(grid):
        axis.text(
            column,
            row,
            f"{value}",
            ha="center",
            va="center",
            color="white" if value > grid.max() / 2 else "black",
            fontsize=11,
        )
    axis.set_xticks([0, 1], ["pred inactive", "pred active"])
    axis.set_yticks([0, 1], ["true inactive", "true active"])
    axis.set_title(title)
    fig.colorbar(image, ax=axis, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare tuned models on the scaffold split.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    arrays, splits = load_split(config)
    figures_dir = resolve(config["paths"]["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("Scoring every candidate model")
    results = collect_predictions(config, arrays, splits)
    table = build_table(results)

    # ---- selection: cross-validated scores only -------------------------
    best_name = table.sort_values(["cv_roc_auc", "cv_pr_auc"], ascending=False).iloc[0]["model"]
    best_entry = results[best_name]

    comparison = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "n_compounds": int(len(arrays["y"])),
            "n_active": int(arrays["y"].sum()),
            "n_inactive": int(len(arrays["y"]) - arrays["y"].sum()),
            "n_features": int(arrays["X_fp"].shape[1] + arrays["X_desc"].shape[1]),
            "n_fingerprint_bits": int(arrays["X_fp"].shape[1]),
            "n_descriptors": int(arrays["X_desc"].shape[1]),
        },
        "splits": {name: int(len(index)) for name, index in splits.items()},
        "selection_rule": "highest cross-validated ROC-AUC, then PR-AUC; test set not used for selection",
        "best_model": best_name,
        "best_model_label": best_entry["label"],
        "best_model_params": best_entry["best_params"],
        "best_model_cv_roc_auc": best_entry["cv_roc_auc"],
        "best_model_cv_pr_auc": best_entry["cv_pr_auc"],
        "best_model_test_metrics": best_entry["scores"]["test"]["metrics"],
        "best_model_validation_metrics": best_entry["scores"].get("validation", {}).get("metrics"),
        "models": {
            name: {
                "label": entry["label"],
                "feature_mode": entry["feature_mode"],
                "best_params": entry["best_params"],
                "cv_roc_auc": entry["cv_roc_auc"],
                "cv_roc_auc_std": entry["cv_roc_auc_std"],
                "cv_pr_auc": entry["cv_pr_auc"],
                "cv_pr_auc_std": entry["cv_pr_auc_std"],
                "cv_folds": entry["cv_folds"],
                "test_metrics": entry["scores"].get("test", {}).get("metrics"),
                "validation_metrics": entry["scores"].get("validation", {}).get("metrics"),
                "search_seconds": entry["search_seconds"],
            }
            for name, entry in results.items()
        },
    }
    save_json(comparison, resolve(config["paths"]["comparison_path"]))

    csv_path = ensure_parent(resolve("reports/results/model_comparison.csv"))
    table.to_csv(csv_path, index=False, float_format="%.4f")

    # ---- figures --------------------------------------------------------
    plot_metric_bars(table, figures_dir / "model_comparison_bars.png")
    plot_curves(results, figures_dir / "roc_pr_curves_all_models.png")
    best_test = best_entry["scores"]["test"]
    plot_confusion(
        best_test["metrics"]["confusion_matrix"],
        f"{best_entry['label']} - test confusion matrix",
        figures_dir / "confusion_matrix.png",
    )

    # ---- persist the winner --------------------------------------------
    candidate = joblib.load(resolve(f"models/candidates/{best_name}.joblib"))
    best_path = ensure_parent(resolve(config["paths"]["best_model_path"]))
    joblib.dump(
        {
            "model": candidate["model"],
            "model_name": best_name,
            "label": best_entry["label"],
            "best_params": best_entry["best_params"],
            "cv_roc_auc": best_entry["cv_roc_auc"],
            "cv_pr_auc": best_entry["cv_pr_auc"],
            "test_metrics": best_test["metrics"],
            "decision_threshold": 0.5,
            "feature_params": {
                "fingerprint": config["features"]["fingerprint"],
                "radius": int(config["features"]["radius"]),
                "n_bits": int(config["features"]["n_bits"]),
                "descriptors": bool(config["features"].get("descriptors", True)),
            },
            "target": {
                "chembl_id": config["data"]["target_chembl_id"],
                "name": config["data"]["target_name"],
                "standard_type": config["data"]["standard_type"],
                "active_pIC50_threshold": config["labels"]["active_pIC50_threshold"],
            },
            "trained_at": datetime.now(timezone.utc).isoformat(),
        },
        best_path,
        compress=3,
    )

    print("\nComparison table (sorted by cross-validated ROC-AUC)")
    columns = ["label", "cv_roc_auc", "cv_roc_auc_std", "cv_pr_auc", "test_roc_auc", "test_pr_auc", "test_f1", "test_mcc"]
    print(table[columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nBest model (by CV ROC-AUC): {best_entry['label']} [{best_name}]")
    print(f"  params      : {best_entry['best_params']}")
    print(f"  test metrics: ROC-AUC {best_test['metrics']['roc_auc']:.4f}, "
          f"PR-AUC {best_test['metrics']['pr_auc']:.4f}, F1 {best_test['metrics']['f1']:.4f}, "
          f"MCC {best_test['metrics']['matthews_corrcoef']:.4f}")
    print(f"  artifact    : {best_path}")
    print(f"  table       : {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
