"""Unit tests for the cleaning logic."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.clean_data import clean_activities, pIC50_from_nM, smiles_to_canonical


def make_raw(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "molecule_chembl_id",
            "canonical_smiles",
            "standard_type",
            "standard_relation",
            "standard_value",
            "standard_units",
            "assay_chembl_id",
        ],
    )


def base_config():
    return {
        "data": {
            "standard_type": "IC50",
            "standard_units": "nM",
            "min_value_nM": 0.01,
            "max_value_nM": 1000000.0,
        },
        "labels": {"active_pIC50_threshold": 6.0},
    }


def test_pic50_conversion_is_monotonic():
    assert pIC50_from_nM(1.0) == pytest.approx(9.0)
    assert pIC50_from_nM(1000.0) == pytest.approx(6.0)
    assert pIC50_from_nM(1000000.0) == pytest.approx(3.0)


def test_smiles_validation_rejects_garbage():
    assert smiles_to_canonical("CCO") is not None
    assert smiles_to_canonical("not-a-molecule") is None
    assert smiles_to_canonical("") is None
    assert smiles_to_canonical(None) is None


def test_cleaning_drops_censored_and_invalid_rows():
    raw = make_raw(
        [
            ["M1", "CCO", "IC50", "=", 10.0, "nM", "A1"],        # active
            ["M2", "CCN", "IC50", ">", 50000.0, "nM", "A1"],     # censored -> dropped
            ["M3", "bad_smiles", "IC50", "=", 100.0, "nM", "A1"],  # invalid -> dropped
            ["M4", "c1ccccc1", "IC50", "=", 100000.0, "nM", "A1"],  # inactive
            ["M5", "CCCCCCCC", "Ki", "=", 5.0, "nM", "A1"],      # wrong type -> dropped
        ]
    )
    cleaned = clean_activities(raw, base_config())
    assert set(cleaned["smiles"]) == {"CCO", "c1ccccc1"}
    assert cleaned.loc[cleaned["smiles"] == "CCO", "label"].item() == 1
    assert cleaned.loc[cleaned["smiles"] == "c1ccccc1", "label"].item() == 0


def test_duplicate_measurements_are_aggregated():
    raw = make_raw(
        [
            ["M1", "CCO", "IC50", "=", 10.0, "nM", "A1"],
            ["M1", "CCO", "IC50", "=", 1000.0, "nM", "A2"],
        ]
    )
    config = base_config()
    config["labels"]["active_pIC50_threshold"] = 6.0
    cleaned = clean_activities(raw, config)
    assert len(cleaned) == 1
    assert cleaned["n_measurements"].item() == 2
