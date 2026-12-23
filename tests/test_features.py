"""Unit tests for fingerprint generation."""
from __future__ import annotations

import numpy as np
import pytest

from src.featurization.molecular_features import featurize_smiles


def test_feature_shape_and_dtype():
    features, keep = featurize_smiles(["CCO", "c1ccccc1"], radius=2, n_bits=256)
    assert features.shape == (2, 256)
    assert features.dtype == np.uint8
    assert keep.tolist() == [True, True]


def test_invalid_smiles_is_skipped_but_indices_are_preserved():
    features, keep = featurize_smiles(["CCO", "not-a-molecule", "c1ccccc1"], radius=2, n_bits=128)
    assert features.shape[0] == 2
    assert keep.tolist() == [True, False, True]


def test_all_invalid_raises():
    with pytest.raises(ValueError):
        featurize_smiles(["nope", ""], radius=2, n_bits=64)


def test_fingerprints_are_not_all_zero():
    features, _ = featurize_smiles(["CCO"], radius=2, n_bits=256)
    assert features.sum() > 0
