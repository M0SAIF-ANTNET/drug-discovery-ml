"""Scoring service for the interface.

Turns SMILES strings into the exact feature matrix the trained pipeline expects
(Morgan bits + RDKit descriptors), scores them, and renders the structure. No
model logic lives here.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Draw import rdMolDraw2D

from app.services.model_service import ModelBundle
from src.featurization.descriptor_features import compute_descriptors
from src.featurization.molecular_features import featurize_smiles
from src.preprocessing.clean_data import smiles_to_canonical

RDLogger.DisableLog("rdApp.*")


@dataclass
class Prediction:
    """One scored compound."""

    smiles: str
    canonical_smiles: str
    probability: float
    molecule: Any


def _matrix(smiles: Sequence[str], bundle: ModelBundle) -> np.ndarray:
    """Build the float32 feature matrix in the order the pipeline expects."""
    radius = int(bundle.feature_params.get("radius", 2))
    n_bits = int(bundle.feature_params.get("n_bits", 2048))
    fingerprints, keep = featurize_smiles(list(smiles), radius=radius, n_bits=n_bits)
    descriptors = compute_descriptors([str(item) for item in smiles])
    matrix = np.hstack([fingerprints.astype(np.float32), descriptors.astype(np.float32)])
    if bundle.n_features and matrix.shape[1] != bundle.n_features:
        raise ValueError(
            f"The model expects {bundle.n_features} features but the featurizer produced "
            f"{matrix.shape[1]}. Retrain with the current configs/config.yaml."
        )
    return matrix


def predict_smiles(
    smiles: Any,
    bundle: ModelBundle,
    return_errors: bool = False,
) -> Any:
    """Score one SMILES string, or a list of them.

    Args:
        smiles: a single SMILES string or a sequence of them.
        bundle: the loaded model bundle.
        return_errors: when True and a list is given, return
            ``(predictions, unparsable_smiles)``.

    Raises:
        ValueError: for a single invalid SMILES string.
    """
    single = isinstance(smiles, str)
    items: List[str] = [smiles] if single else [str(item) for item in smiles]

    valid: List[str] = []
    canonical: List[str] = []
    invalid: List[str] = []
    for item in items:
        canonical_smiles = smiles_to_canonical(item)
        if canonical_smiles is None:
            invalid.append(item)
        else:
            valid.append(item)
            canonical.append(canonical_smiles)

    if single and not valid:
        raise ValueError(f"RDKit cannot parse this SMILES string: {items[0]!r}")

    predictions: List[Prediction] = []
    if valid:
        probabilities = bundle.predictor.predict_proba(_matrix(valid, bundle))[:, 1]
        for item, canonical_smiles, probability in zip(valid, canonical, probabilities):
            predictions.append(
                Prediction(
                    smiles=item,
                    canonical_smiles=canonical_smiles,
                    probability=float(probability),
                    molecule=Chem.MolFromSmiles(item),
                )
            )

    if single:
        return predictions[0]
    if return_errors:
        return predictions, invalid
    return predictions


def draw_molecule(molecule: Any, width: int = 460, height: int = 320) -> bytes:
    """Render a molecule to PNG bytes for ``st.image``."""
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    drawer.drawOptions().bondLineWidth = 2
    drawer.drawOptions().padding = 0.08
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, molecule)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def describe(molecule: Any) -> Dict[str, Any]:
    """A few structure facts, used nowhere critical but handy for the UI."""
    from rdkit.Chem import Descriptors

    if molecule is None:
        return {}
    return {
        "molecular_weight": round(Descriptors.MolWt(molecule), 2),
        "heavy_atoms": molecule.GetNumHeavyAtoms(),
        "rings": molecule.GetRingInfo().NumRings(),
    }
