"""Model artifact access for the interface.

One job: load ``models/best_model_egfr.joblib`` and the JSON summary written by
``src.evaluation.export_app_artifacts``, and raise an actionable error when
either is missing instead of letting the interface show invented numbers.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib

from src.config import load_config, resolve

CONFIG = load_config()
SUMMARY_PATH = "reports/results/app_model_summary.json"


class ModelUnavailable(RuntimeError):
    """Raised when the trained model artifact is missing or unreadable."""

    def __init__(self, message: str, remedy: str) -> None:
        super().__init__(message)
        self.message = message
        self.remedy = remedy


@dataclass(frozen=True)
class ModelBundle:
    """The predictor plus the few facts the interface needs about it."""

    predictor: Any
    label: str
    model_name: str
    decision_threshold: float
    n_features: int
    feature_params: Dict[str, Any]
    target: Dict[str, Any]


def artifact_path() -> Path:
    return resolve(CONFIG["paths"]["best_model_path"])


def load_bundle() -> ModelBundle:
    """Load the selected model. Raises ModelUnavailable with a remedy."""
    path = artifact_path()
    if not path.exists():
        raise ModelUnavailable(
            f"No trained model found at {path}.",
            "Run `python -m src.training.tune_models` then `python -m src.evaluation.compare_models`.",
        )
    try:
        artifact = joblib.load(path)
    except Exception as error:  # joblib raises several unrelated types on corrupt files
        raise ModelUnavailable(
            f"The model artifact could not be loaded: {error}",
            "Re-run `python -m src.evaluation.compare_models` to regenerate it.",
        ) from error

    model = artifact["model"]
    return ModelBundle(
        predictor=model,
        label=artifact.get("label", type(model).__name__),
        model_name=artifact.get("model_name", "model"),
        decision_threshold=float(artifact.get("decision_threshold", 0.5)),
        n_features=int(getattr(model, "n_features_in_", 0)),
        feature_params=artifact.get("feature_params", {}),
        target=artifact.get("target", {}),
    )


def load_summary() -> Dict[str, Any]:
    """The evaluation summary the Model screen displays."""
    path = resolve(SUMMARY_PATH)
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def summary_available() -> Optional[bool]:
    return resolve(SUMMARY_PATH).exists()
