"""Diagnostic figures: confusion matrix, ROC curve, PR curve, probability spread."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: no display needed on a server

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve


def save_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, path: Path, title: str) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(4.5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    for (row, column), value in np.ndenumerate(matrix):
        axis.text(column, row, f"{value:d}", ha="center", va="center", fontsize=12)
    axis.set_xticks([0, 1], ["Predicted inactive", "Predicted active"])
    axis.set_yticks([0, 1], ["Actual inactive", "Actual active"])
    axis.set_title(title)
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_roc_curve(y_true: np.ndarray, y_prob: np.ndarray, path: Path) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    false_positive, true_positive, _ = roc_curve(y_true, y_prob)
    area = auc(false_positive, true_positive)
    figure, axis = plt.subplots(figsize=(4.5, 4))
    axis.plot(false_positive, true_positive, label=f"AUC = {area:.3f}")
    axis.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title("ROC curve (test set)")
    axis.legend(loc="lower right")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return float(area)


def save_pr_curve(y_true: np.ndarray, y_prob: np.ndarray, path: Path) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    area = auc(recall, precision)
    figure, axis = plt.subplots(figsize=(4.5, 4))
    axis.plot(recall, precision, label=f"PR-AUC = {area:.3f}")
    axis.set_xlabel("Recall")
    axis.set_ylabel("Precision")
    axis.set_title("Precision-recall curve (test set)")
    axis.legend(loc="lower left")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return float(area)


def save_probability_histogram(y_true: np.ndarray, y_prob: np.ndarray, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.hist(y_prob[y_true == 0], bins=40, alpha=0.65, label="Inactive", color="#8c8c8c")
    axis.hist(y_prob[y_true == 1], bins=40, alpha=0.65, label="Active", color="#2b6cb0")
    axis.set_xlabel("Predicted probability of being active")
    axis.set_ylabel("Number of compounds")
    axis.set_title("Score separation (test set)")
    axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
