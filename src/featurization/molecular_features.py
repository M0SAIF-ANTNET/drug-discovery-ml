"""Phase 3 - turn molecules into numeric feature vectors.

The MVP uses Morgan fingerprints (circular substructure fingerprints), the
standard baseline representation for QSAR / bioactivity modelling:

    radius 2  -> each bit encodes a substructure up to 2 bonds from a centre atom
    2048 bits -> fixed-length binary vector, cheap for scikit-learn models

The output is a single .npz bundle so later phases never have to recompute it.

Usage:
    python -m src.featurization.molecular_features
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import DataStructs, rdFingerprintGenerator

from src.config import ensure_parent, load_config, resolve

RDLogger.DisableLog("rdApp.*")


def build_generator(radius: int, n_bits: int) -> rdFingerprintGenerator.MorganFeatureGenerator:
    """Create a reusable Morgan fingerprint generator."""
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def featurize_smiles(
    smiles: List[str], radius: int = 2, n_bits: int = 2048
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert SMILES strings into a (n_molecules, n_bits) uint8 matrix.

    Invalid or unparsable SMILES are skipped. The returned ``keep`` mask tells
    the caller which input rows survived so labels stay aligned.

    Returns:
        (features, keep_mask)
    """
    generator = build_generator(radius, n_bits)
    rows: List[np.ndarray] = []
    keep = np.zeros(len(smiles), dtype=bool)

    for position, smiles_string in enumerate(smiles):
        if not isinstance(smiles_string, str) or not smiles_string.strip():
            continue
        molecule = Chem.MolFromSmiles(smiles_string)
        if molecule is None:
            continue
        fingerprint = generator.GetFingerprint(molecule)
        vector = np.zeros((n_bits,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fingerprint, vector)
        rows.append(vector)
        keep[position] = True

    if not rows:
        raise ValueError("No valid molecules to featurize - every SMILES failed to parse.")

    return np.vstack(rows).astype(np.uint8), keep


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Morgan fingerprints.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    feature_cfg = config["features"]

    processed_path = resolve(config["data"]["processed_path"])
    output_path = ensure_parent(resolve(config["data"]["features_path"]))

    if not processed_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {processed_path}. Run `python -m src.preprocessing.clean_data` first."
        )

    frame = pd.read_csv(processed_path)
    print(f"Featurizing {len(frame)} compounds from {processed_path}")

    features, keep = featurize_smiles(
        frame["smiles"].astype(str).tolist(),
        radius=int(feature_cfg["radius"]),
        n_bits=int(feature_cfg["n_bits"]),
    )

    frame = frame.loc[keep].reset_index(drop=True)
    if len(frame) != features.shape[0]:
        raise RuntimeError("Feature / label alignment failed - this is a bug, not a data problem.")

    np.savez_compressed(
        output_path,
        X=features,
        y=frame["label"].to_numpy(dtype=np.int8),
        pIC50=frame["pIC50"].to_numpy(dtype=np.float32),
        smiles=frame["smiles"].to_numpy(dtype=object),
        molecule_chembl_id=frame["molecule_chembl_id"].astype(str).to_numpy(dtype=object),
    )
    print(f"Saved features {features.shape} -> {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
