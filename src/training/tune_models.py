"""Phase 4a - GridSearchCV hyperparameter search for every model in the zoo.

For each model this script runs an exhaustive ``GridSearchCV`` over the grid
declared in ``src/training/model_zoo.py``, scoring ROC-AUC (refit metric) and
PR-AUC (average precision) on the same stratified folds, then refits the best
configuration and stores it in ``models/candidates/``.

Everything is written to ``reports/results/tuning_results.json`` after each
model finishes, so an interrupted run can be resumed with the same command
(models already present are skipped unless ``--force`` is given).

Usage:
    python -m src.training.tune_models                 # every model not yet done
    python -m src.training.tune_models --model svm     # one model
    python -m src.training.tune_models --force         # redo everything
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.model_selection import GridSearchCV

from src.config import ensure_parent, load_config, resolve
from src.training.model_zoo import (
    build_matrix,
    build_pipeline,
    cv_splitter,
    describe_specs,
    model_specs,
)
from src.training.split import random_split, scaffold_split
from src.utils.helpers import save_json, set_seed

CANDIDATE_DIR = Path("models/candidates")


def jsonable(value: Any) -> Any:
    """Convert numpy / sklearn objects to plain JSON types."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return [jsonable(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def load_split(config: dict) -> tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Load the combined feature bundle and rebuild the exact same split."""
    bundle_path = resolve(config["data"]["features_combined_path"])
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Combined features not found at {bundle_path}. "
            "Run `python -m src.featurization.molecular_features` then "
            "`python -m src.featurization.descriptor_features`."
        )
    with np.load(bundle_path, allow_pickle=True) as data:
        arrays = {key: data[key] for key in data.files}

    seed = int(config["project"]["random_seed"])
    split_cfg = config["split"]
    if split_cfg["strategy"] == "scaffold":
        train_idx, val_idx, test_idx = scaffold_split(
            arrays["smiles"],
            test_size=float(split_cfg["test_size"]),
            val_size=float(split_cfg["val_size"]),
            seed=seed,
        )
    else:
        train_idx, val_idx, test_idx = random_split(
            len(arrays["y"]),
            test_size=float(split_cfg["test_size"]),
            val_size=float(split_cfg["val_size"]),
            seed=seed,
        )
    return arrays, {"train": train_idx, "validation": val_idx, "test": test_idx}


def stratified_subsample(indices: np.ndarray, y: np.ndarray, cap: int, seed: int = 0) -> np.ndarray:
    """Take a stratified subsample of ``indices`` with at most ``cap`` rows."""
    if cap is None or cap >= len(indices):
        return indices
    rng = np.random.default_rng(seed)
    positives = indices[y[indices] == 1]
    negatives = indices[y[indices] == 0]
    fraction = cap / len(indices)
    take_pos = max(2, int(round(len(positives) * fraction)))
    take_neg = max(2, int(round(len(negatives) * fraction)))
    chosen = np.concatenate(
        [rng.choice(positives, size=min(take_pos, len(positives)), replace=False),
         rng.choice(negatives, size=min(take_neg, len(negatives)), replace=False)]
    )
    return np.sort(chosen)


def run_model(
    name: str,
    spec: Dict[str, Any],
    X: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    seed: int,
) -> Dict[str, Any]:
    """GridSearchCV one model and return its result record."""
    n_fp = 2048
    n_desc = X.shape[1] - n_fp
    pipeline = build_pipeline(name, spec, n_fp, n_desc)

    search_idx = stratified_subsample(train_idx, y, spec.get("subsample"), seed=seed)
    X_search, y_search = X[search_idx], y[search_idx]

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=spec["grid"],
        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
        refit="roc_auc",
        cv=cv_splitter(spec["cv_folds"], seed),
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
    )

    started = time.time()
    search.fit(X_search, y_search)
    elapsed = time.time() - started

    results = search.cv_results_
    candidates: List[Dict[str, Any]] = []
    for index in range(len(results["params"])):
        candidates.append(
            {
                "params": jsonable(results["params"][index]),
                "mean_roc_auc": jsonable(results["mean_test_roc_auc"][index]),
                "std_roc_auc": jsonable(results["std_test_roc_auc"][index]),
                "mean_pr_auc": jsonable(results["mean_test_pr_auc"][index]),
                "std_pr_auc": jsonable(results["std_test_pr_auc"][index]),
                "mean_fit_seconds": jsonable(results["mean_fit_time"][index]),
                "rank": jsonable(results["rank_test_roc_auc"][index]),
            }
        )
    candidates.sort(key=lambda row: row["rank"])

    record = {
        "model": name,
        "label": spec["label"],
        "feature_mode": spec.get("feature_mode", "combined"),
        "cv_folds": spec["cv_folds"],
        "n_train_rows_available": int(len(train_idx)),
        "n_train_rows_used": int(len(search_idx)),
        "subsample_applied": bool(spec.get("subsample") and len(search_idx) < len(train_idx)),
        "grid": {key.split("__")[-1]: jsonable(value) for key, value in spec["grid"].items()},
        "n_candidates": len(candidates),
        "best_params": {key.split("__")[-1]: jsonable(value) for key, value in search.best_params_.items()},
        "best_cv_roc_auc": jsonable(search.best_score_),
        "best_cv_roc_auc_std": jsonable(
            results["std_test_roc_auc"][search.best_index_]
        ),
        "best_cv_pr_auc": jsonable(results["mean_test_pr_auc"][search.best_index_]),
        "best_cv_pr_auc_std": jsonable(results["std_test_pr_auc"][search.best_index_]),
        "search_seconds": round(elapsed, 1),
        "candidates": candidates,
    }

    # Refit the winning configuration on the full training split (not just the
    # search subsample) and persist it.
    final = search.best_estimator_
    if record["subsample_applied"]:
        final = build_pipeline(name, spec, n_fp, n_desc)
        final.set_params(**search.best_params_)
        started = time.time()
        final.fit(X[train_idx], y[train_idx])
        record["refit_seconds_full_train"] = round(time.time() - started, 1)
        record["n_train_rows_final_fit"] = int(len(train_idx))
    else:
        record["n_train_rows_final_fit"] = int(len(search_idx))

    model_path = ensure_parent(resolve(str(CANDIDATE_DIR / f"{name}.joblib")))
    joblib.dump(
        {
            "model": final,
            "model_name": name,
            "label": spec["label"],
            "best_params": record["best_params"],
            "cv_roc_auc": record["best_cv_roc_auc"],
            "cv_pr_auc": record["best_cv_pr_auc"],
            "feature_mode": record["feature_mode"],
            "trained_at": datetime.now(timezone.utc).isoformat(),
        },
        model_path,
        compress=3,
    )
    record["artifact"] = str(model_path)
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="GridSearchCV for the model zoo.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", default="all", help="model name, or 'all'")
    parser.add_argument("--force", action="store_true", help="re-run models that already have results")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config["project"]["random_seed"])
    set_seed(seed)

    arrays, splits = load_split(config)
    X = build_matrix(arrays["X_fp"], arrays["X_desc"])
    y = arrays["y"].astype(int)
    train_idx = splits["train"]
    print(f"X={X.shape}, train={len(train_idx)}, actives in train={int(y[train_idx].sum())}")

    specs = model_specs(seed)
    results_path = resolve(config["paths"]["tuning_path"])
    store: Dict[str, Any] = {"models": {}, "zoo": describe_specs(specs)}
    if results_path.exists():
        existing = json.loads(results_path.read_text())
        store["models"] = existing.get("models", {})

    if args.model == "all":
        targets = [name for name in specs if args.force or name not in store["models"]]
    else:
        if args.model not in specs:
            raise SystemExit(f"unknown model {args.model!r}; choose from {sorted(specs)}")
        targets = [args.model]

    if not targets:
        print("nothing to do: every model already has tuning results (use --force to redo)")
        return 0

    for name in targets:
        print(f"\n=== {name} ({specs[name]['label']}) ===")
        record = run_model(name, specs[name], X, y, train_idx, seed)
        store["models"][name] = record
        store["updated_at"] = datetime.now(timezone.utc).isoformat()
        save_json(jsonable(store), results_path)
        print(
            f"  best {record['best_params']} -> CV ROC-AUC {record['best_cv_roc_auc']:.4f} "
            f"+/- {record['best_cv_roc_auc_std']:.4f}, PR-AUC {record['best_cv_pr_auc']:.4f} "
            f"({record['n_candidates']} candidates x {record['cv_folds']} folds, "
            f"{record['search_seconds']}s)"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
