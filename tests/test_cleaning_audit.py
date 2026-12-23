"""Tests for the cleaning decisions and the audit they produce."""
from __future__ import annotations

import pandas as pd
import pytest

from src.preprocessing.clean_data import clean_activities, desalt_smiles
from rdkit import Chem

COLUMNS = [
    "molecule_chembl_id",
    "canonical_smiles",
    "standard_type",
    "standard_relation",
    "standard_value",
    "standard_units",
    "assay_chembl_id",
]


def make_raw(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


def base_config(drop_outliers=False):
    return {
        "data": {
            "standard_type": "IC50",
            "standard_units": "nM",
            "min_value_nM": 0.01,
            "max_value_nM": 1000000.0,
        },
        "labels": {"active_pIC50_threshold": 6.0},
        "cleaning": {
            "drop_molecular_outliers": drop_outliers,
            "max_molecular_weight": 1000.0,
            "max_heavy_atoms": 100,
            "iqr_k": 1.5,
        },
    }


def test_desalt_keeps_the_largest_fragment():
    parent, n_fragments = desalt_smiles(Chem.MolFromSmiles("CC(=O)[O-].[Na+]"))
    assert n_fragments == 2
    assert parent == "CC(=O)[O-]"


def test_desalt_leaves_single_fragment_untouched():
    parent, n_fragments = desalt_smiles(Chem.MolFromSmiles("CCO"))
    assert n_fragments == 1
    assert parent == "CCO"


def test_salt_form_and_free_base_merge_into_one_compound():
    raw = make_raw(
        [
            ["M1", "CCN", "IC50", "=", 10.0, "nM", "A1"],
            ["M2", "CCN.Cl", "IC50", "=", 100.0, "nM", "A2"],
        ]
    )
    audit = {}
    cleaned = clean_activities(raw, base_config(), audit=audit)
    assert len(cleaned) == 1
    assert cleaned["n_measurements"].item() == 2
    assert audit["multicomponent_structures"] == 1
    assert audit["structures_merged_by_desalting"] == 1


def test_audit_records_every_cleaning_step():
    raw = make_raw(
        [
            ["M1", "CCO", "IC50", "=", 10.0, "nM", "A1"],
            ["M2", "CCN", "IC50", ">", 50000.0, "nM", "A1"],      # censored
            ["M3", "not-a-molecule", "IC50", "=", 100.0, "nM", "A1"],  # unparsable
            ["M4", "c1ccccc1", "Ki", "=", 5.0, "nM", "A1"],        # wrong type
            ["M5", "CCCCO", "IC50", "=", 5000000.0, "nM", "A1"],   # out of range
        ]
    )
    audit = {}
    cleaned = clean_activities(raw, base_config(), audit=audit)

    assert audit["raw_records"] == 5
    assert audit["dropped_censored_relations"] == 1
    assert audit["dropped_outside_value_range"] == 1
    assert audit["invalid_smiles_structures"] == 1
    assert audit["final_compounds"] == len(cleaned) == 1
    assert audit["labels"]["n_active"] == 1
    assert "missing_values_per_column" in audit
    assert "ic50_log10_iqr" in audit
    assert "molecular_outliers" in audit


def test_outlier_rule_drops_oversized_molecules_only():
    heavy_smiles = "C" * 120  # 120 carbons -> far above the heavy-atom rule
    raw = make_raw(
        [
            ["M1", "CCO", "IC50", "=", 10.0, "nM", "A1"],
            ["M2", heavy_smiles, "IC50", "=", 10.0, "nM", "A1"],
        ]
    )
    audit = {}
    cleaned = clean_activities(raw, base_config(drop_outliers=True), audit=audit)
    assert len(cleaned) == 1
    assert cleaned["smiles"].item() == "CCO"
    assert audit["molecular_outliers"]["dropped_by_domain_rule"] == 1


def test_outliers_are_kept_when_the_rule_is_off():
    heavy_smiles = "C" * 120
    raw = make_raw(
        [
            ["M1", "CCO", "IC50", "=", 10.0, "nM", "A1"],
            ["M2", heavy_smiles, "IC50", "=", 10.0, "nM", "A1"],
        ]
    )
    cleaned = clean_activities(raw, base_config(drop_outliers=False))
    assert len(cleaned) == 2


def test_label_threshold_is_respected():
    raw = make_raw(
        [
            ["M1", "CCO", "IC50", "=", 999.0, "nM", "A1"],     # pIC50 6.0004 -> active
            ["M2", "CCN", "IC50", "=", 1001.0, "nM", "A1"],    # pIC50 5.9996 -> inactive
        ]
    )
    cleaned = clean_activities(raw, base_config())
    labels = dict(zip(cleaned["smiles"], cleaned["label"]))
    assert labels["CCO"] == 1
    assert labels["CCN"] == 0
