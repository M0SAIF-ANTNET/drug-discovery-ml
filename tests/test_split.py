"""Unit tests for the scaffold split."""
from __future__ import annotations

from src.training.split import generate_scaffold, scaffold_split

SMILES = [
    "Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1",          # toluene family
    "Oc1ccncc1", "COc1ccncc1",                          # pyridine family
    "CC(=O)Oc1ccccc1C(=O)O",                            # aspirin
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",                       # caffeine
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",                       # ibuprofen
    "NCCc1ccc(O)c(O)c1",                                # dopamine
    "Clc1ccc(cc1)C(=O)Nc1ccccc1",                       # amide
]


def test_scaffold_extraction():
    assert generate_scaffold("Cc1ccccc1") == "c1ccccc1"
    assert generate_scaffold("not-a-molecule") == ""


def test_no_scaffold_overlap_between_splits():
    train, val, test = scaffold_split(SMILES, test_size=0.3, val_size=0.2, seed=0)
    train_scaffolds = {generate_scaffold(SMILES[i]) for i in train}
    test_scaffolds = {generate_scaffold(SMILES[i]) for i in test}
    assert train_scaffolds.isdisjoint(test_scaffolds)
    assert len(train) + len(val) + len(test) == len(SMILES)


def test_split_is_deterministic():
    first = scaffold_split(SMILES, 0.3, 0.2, 0)
    second = scaffold_split(SMILES, 0.3, 0.2, 0)
    assert [a.tolist() for a in first] == [b.tolist() for b in second]
