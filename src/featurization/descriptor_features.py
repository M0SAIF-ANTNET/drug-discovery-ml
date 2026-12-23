"""Phase 3b - physicochemical descriptor block and the combined feature bundle.

The fingerprint alone answers "which substructures are present". It says nothing
about size, lipophilicity, polarity or flexibility, which is where most of the
medicinal-chemistry intuition about bioavailability sits. This module adds a
compact, interpretable descriptor block and stitches it to the Morgan
fingerprint:

    features_combined.npz
        X_fp    (n, 2048) uint8   Morgan r2, 2048 bits - untouched by scaling
        X_desc  (n, 33)   float32 33 RDKit descriptors - may contain NaN
        y, pIC50, smiles, molecule_chembl_id

NaN is preserved on purpose. Imputation and scaling are fitted inside each
model pipeline on the training fold only, so nothing leaks from the test set.

Usage:
    python -m src.featurization.descriptor_features
"""
from __future__ import annotations

import argparse
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski, QED, rdMolDescriptors

from src.config import ensure_parent, load_config, resolve
from src.utils.helpers import save_json

RDLogger.DisableLog("rdApp.*")

# (name, callable) - explicit so the report can list exactly what was computed.
DESCRIPTOR_FUNCS = [
    ("MolWt", Descriptors.MolWt),
    ("MolLogP", Descriptors.MolLogP),
    ("MolMR", Descriptors.MolMR),
    ("TPSA", Descriptors.TPSA),
    ("NumHDonors", Lipinski.NumHDonors),
    ("NumHAcceptors", Lipinski.NumHAcceptors),
    ("NumRotatableBonds", Descriptors.NumRotatableBonds),
    ("RingCount", rdMolDescriptors.CalcNumRings),
    ("NumAromaticRings", rdMolDescriptors.CalcNumAromaticRings),
    ("NumAliphaticRings", rdMolDescriptors.CalcNumAliphaticRings),
    ("NumSaturatedRings", rdMolDescriptors.CalcNumSaturatedRings),
    ("NumAromaticHeterocycles", rdMolDescriptors.CalcNumAromaticHeterocycles),
    ("FractionCSP3", rdMolDescriptors.CalcFractionCSP3),
    ("HeavyAtomCount", Descriptors.HeavyAtomCount),
    ("NumHeteroatoms", Descriptors.NumHeteroatoms),
    ("NumValenceElectrons", Descriptors.NumValenceElectrons),
    ("NumRadicalElectrons", Descriptors.NumRadicalElectrons),
    ("NumAmideBonds", rdMolDescriptors.CalcNumAmideBonds),
    ("NHOHCount", Lipinski.NHOHCount),
    ("NOCount", Lipinski.NOCount),
    ("MaxPartialCharge", Descriptors.MaxPartialCharge),
    ("MinPartialCharge", Descriptors.MinPartialCharge),
    ("MaxAbsPartialCharge", Descriptors.MaxAbsPartialCharge),
    ("BalabanJ", Descriptors.BalabanJ),
    ("BertzCT", Descriptors.BertzCT),
    ("Chi0", Descriptors.Chi0),
    ("Chi1", Descriptors.Chi1),
    ("HallKierAlpha", Descriptors.HallKierAlpha),
    ("Kappa1", Descriptors.Kappa1),
    ("Kappa2", Descriptors.Kappa2),
    ("Kappa3", Descriptors.Kappa3),
    ("LabuteASA", Descriptors.LabuteASA),
    ("QED", QED.qed),
]
DESCRIPTOR_NAMES: List[str] = [name for name, _ in DESCRIPTOR_FUNCS]


def compute_descriptors(smiles: List[str]) -> np.ndarray:
    """Return a (n_molecules, n_descriptors) float32 matrix; NaN where RDKit fails."""
    matrix = np.full((len(smiles), len(DESCRIPTOR_FUNCS)), np.nan, dtype=np.float32)
    for row, smiles_string in enumerate(smiles):
        molecule = Chem.MolFromSmiles(smiles_string) if isinstance(smiles_string, str) else None
        if molecule is None:
            continue
        for column, (_, function) in enumerate(DESCRIPTOR_FUNCS):
            try:
                value = float(function(molecule))
            except Exception:  # RDKit raises for a handful of exotic structures
                value = np.nan
            matrix[row, column] = value if np.isfinite(value) else np.nan
    return matrix


def descriptor_summary(matrix: np.ndarray) -> Dict[str, object]:
    """Small summary used in the report: NaN counts and the ranges."""
    return {
        "n_descriptors": len(DESCRIPTOR_NAMES),
        "descriptor_names": DESCRIPTOR_NAMES,
        "nan_per_descriptor": {
            name: int(np.isnan(matrix[:, index]).sum())
            for index, name in enumerate(DESCRIPTOR_NAMES)
        },
        "ranges": {
            name: {
                "min": float(np.nanmin(matrix[:, index])),
                "median": float(np.nanmedian(matrix[:, index])),
                "max": float(np.nanmax(matrix[:, index])),
            }
            for index, name in enumerate(DESCRIPTOR_NAMES)
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the descriptor block and combined features.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    fingerprint_path = resolve(config["data"]["features_path"])
    if not fingerprint_path.exists():
        raise FileNotFoundError(
            f"Fingerprints not found at {fingerprint_path}. Run `python -m src.featurization.molecular_features` first."
        )

    with np.load(fingerprint_path, allow_pickle=True) as bundle:
        X_fp = bundle["X"]
        y = bundle["y"].astype(np.int8)
        pIC50 = bundle["pIC50"]
        smiles = bundle["smiles"]
        molecule_ids = bundle["molecule_chembl_id"]

    print(f"Computing {len(DESCRIPTOR_NAMES)} descriptors for {len(smiles)} molecules")
    X_desc = compute_descriptors([str(smiles_string) for smiles_string in smiles])

    out_path = ensure_parent(resolve(config["data"]["features_combined_path"]))
    np.savez_compressed(
        out_path,
        X_fp=X_fp,
        X_desc=X_desc,
        y=y,
        pIC50=pIC50,
        smiles=smiles,
        molecule_chembl_id=molecule_ids,
        descriptor_names=np.array(DESCRIPTOR_NAMES, dtype=object),
    )

    summary = descriptor_summary(X_desc)
    summary["combined_path"] = str(out_path)
    summary["n_molecules"] = int(len(smiles))
    summary["fingerprint_shape"] = list(X_fp.shape)
    summary["total_features"] = int(X_fp.shape[1] + X_desc.shape[1])
    summary["fingerprint_density"] = round(float(X_fp.sum() / (X_fp.shape[0] * X_fp.shape[1])), 5)
    summary["rows_with_any_nan_descriptor"] = int(np.isnan(X_desc).any(axis=1).sum())
    save_json(summary, resolve("reports/results/featurization_audit.json"))

    print(f"Saved combined features {X_fp.shape} + {X_desc.shape} -> {out_path}")
    print(f"Rows with at least one NaN descriptor: {summary['rows_with_any_nan_descriptor']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
