"""End-to-end test: train a tiny model on synthetic-but-valid molecules, then predict."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.featurization.molecular_features import featurize_smiles
from src.prediction.predict import BioactivityPredictor

SMILES = ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "c1ccncc1", "CCCCO", "CCCl", "CCBr"]


@pytest.fixture()
def tiny_model(tmp_path: Path) -> Path:
    features, _ = featurize_smiles(SMILES, radius=2, n_bits=128)
    labels = np.array([1, 0, 0, 1, 0, 0, 1, 0])
    model = RandomForestClassifier(n_estimators=10, random_state=0)
    model.fit(features, labels)
    path = tmp_path / "tiny.joblib"
    joblib.dump(
        {
            "model": model,
            "feature_params": {"radius": 2, "n_bits": 128},
            "decision_threshold": 0.5,
            "target": {"name": "test target"},
        },
        path,
    )
    return path


def test_prediction_ranks_by_probability(tiny_model: Path):
    predictor = BioactivityPredictor(model_path=tiny_model)
    ranked, invalid = predictor.predict(SMILES + ["not-a-molecule"])
    assert invalid == ["not-a-molecule"]
    assert len(ranked) == len(SMILES)
    probabilities = ranked["activity_probability"].tolist()
    assert probabilities == sorted(probabilities, reverse=True)
    assert ranked["rank"].tolist() == list(range(1, len(SMILES) + 1))


def test_missing_model_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        BioactivityPredictor(model_path=tmp_path / "does-not-exist.joblib")
