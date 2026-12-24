"""Dataset splitting strategies.

A random split leaks information: near-identical analogues of a test compound
often sit in the training set, which inflates every metric. A **scaffold
split** groups molecules by their Bemis-Murcko scaffold (the ring systems plus
linkers, with side chains removed) and keeps whole scaffold families in one
split. It answers the question that actually matters for drug discovery:
*does the model generalise to chemical series it has never seen?*
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import train_test_split

RDLogger.DisableLog("rdApp.*")


def generate_scaffold(smiles: str, include_chirality: bool = False) -> str:
    """Return the Bemis-Murcko scaffold SMILES for a molecule."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return ""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=molecule, includeChirality=include_chirality)


def scaffold_split(
    smiles: Sequence[str],
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split indices so that no scaffold appears in more than one subset.

    Scaffolds are assigned largest-first (the standard DeepChem-style
    heuristic) so that big chemical families stay intact rather than being
    fragmented across train and test.

    Returns:
        (train_idx, val_idx, test_idx)
    """
    scaffold_to_indices: Dict[str, List[int]] = {}
    for index, smiles_string in enumerate(smiles):
        scaffold = generate_scaffold(smiles_string)
        scaffold_to_indices.setdefault(scaffold, []).append(index)

    # Deterministic ordering: biggest families first, ties broken by scaffold.
    ordered = sorted(scaffold_to_indices.items(), key=lambda item: (-len(item[1]), item[0]))

    n_total = len(smiles)
    n_test = int(round(test_size * n_total))
    n_val = int(round(val_size * n_total))

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for _, indices in ordered:
        if len(test_idx) + len(indices) <= n_test:
            test_idx.extend(indices)
        elif len(val_idx) + len(indices) <= n_val:
            val_idx.extend(indices)
        else:
            train_idx.extend(indices)

    if not train_idx:
        raise ValueError("Scaffold split produced an empty training set - check the dataset size.")
    if not val_idx:
        print("  warning: validation split is empty (scaffold families too large); continuing without it")
    if not test_idx:
        raise ValueError("Scaffold split produced an empty test set - check the dataset size.")

    return (
        np.array(sorted(train_idx)),
        np.array(sorted(val_idx)),
        np.array(sorted(test_idx)),
    )


def random_split(
    n_samples: int,
    test_size: float = 0.2,
    val_size: float = 0.1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plain stratified random split, kept only as a comparison baseline."""
    indices = np.arange(n_samples)
    train_val_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=seed)
    relative_val = val_size / max(1e-9, (1.0 - test_size))
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=relative_val, random_state=seed
    )
    return np.array(sorted(train_idx)), np.array(sorted(val_idx)), np.array(sorted(test_idx))
