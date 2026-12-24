"""Tests for the interface service layer.

These call exactly what the Streamlit screens call, without a browser. Tests
that need the trained artifact skip when it is absent instead of being faked.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.services import model_service, prediction_service

pytestmark = pytest.mark.skipif(
    not model_service.artifact_path().exists(),
    reason="no trained model artifact on disk; run tune_models + compare_models first",
)


@pytest.fixture(scope="module")
def bundle():
    return model_service.load_bundle()


# ------------------------------------------------------------------ model
def test_bundle_reports_a_real_model(bundle):
    assert bundle.n_features > 2048  # fingerprint bits + descriptor block
    assert 0.0 < bundle.decision_threshold <= 1.0
    assert bundle.feature_params.get("n_bits", 0) == 2048


def test_missing_artifact_raises_actionable_error(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(model_service, "artifact_path", lambda: tmp_path / "nope.joblib")
    with pytest.raises(model_service.ModelUnavailable) as error:
        model_service.load_bundle()
    assert "tune_models" in error.value.remedy


def test_summary_matches_the_artifact(bundle):
    summary = model_service.load_summary()
    assert summary["model"]["name"] == bundle.model_name
    assert summary["test_metrics"]["roc_auc"] > 0.5


# ------------------------------------------------------------- prediction
def test_valid_smiles_returns_a_probability(bundle):
    result = prediction_service.predict_smiles("CCO", bundle)
    assert 0.0 <= result.probability <= 1.0
    assert result.canonical_smiles == "CCO"


def test_invalid_smiles_raises(bundle):
    with pytest.raises(ValueError):
        prediction_service.predict_smiles("this-is-not-a-molecule", bundle)


def test_batch_returns_predictions_and_errors(bundle):
    predictions, errors = prediction_service.predict_smiles(
        ["CCO", "bad!!", "c1ccccc1"], bundle, return_errors=True
    )
    assert len(predictions) == 2
    assert errors == ["bad!!"]
    assert all(0.0 <= item.probability <= 1.0 for item in predictions)


def test_draw_molecule_returns_png_bytes(bundle):
    result = prediction_service.predict_smiles("CC(=O)Oc1ccccc1C(=O)O", bundle)
    image = prediction_service.draw_molecule(result.molecule)
    assert image[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(image) > 1000


def test_known_egfr_inhibitor_scores_above_a_placeholder_fragment(bundle):
    """Sanity check, not a biological claim: a known EGFR inhibitor should outscore ethane."""
    gefitinib = prediction_service.predict_smiles(
        "COc1cc2ncnc(Nc3cccc(Cl)c3F)c2cc1N1CCN(C)CC1", bundle
    ).probability
    ethane = prediction_service.predict_smiles("CC", bundle).probability
    assert gefitinib > ethane


def test_matrix_matches_model_input_width(bundle):
    matrix = prediction_service._matrix(["CCO", "c1ccccc1"], bundle)
    assert matrix.shape == (2, bundle.n_features)
    assert matrix.dtype == np.float32
