"""Phase 5 - score and rank new compounds.

Two ways to call it:

    # a CSV with a smiles column
    python -m src.prediction.predict --input-csv my_compounds.csv --column smiles

    # a handful of SMILES on the command line
    python -m src.prediction.predict --smiles "CCO,Cc1ccccc1"

The output is a ranked CSV: highest predicted probability of being active
first, with invalid structures reported separately instead of silently dropped.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config import ensure_parent, load_config, resolve
from src.featurization.molecular_features import featurize_smiles


class BioactivityPredictor:
    """Load a trained model bundle and score SMILES strings."""

    def __init__(self, model_path: Path | str | None = None, config: dict | None = None):
        self.config = config or load_config()
        resolved_path = Path(model_path) if model_path else resolve(self.config["paths"]["model_path"])
        if not resolved_path.exists():
            raise FileNotFoundError(
                f"Model not found at {resolved_path}. Run `python -m src.training.train_model` first."
            )
        bundle = joblib.load(resolved_path)
        self.model = bundle["model"]
        self.feature_params = bundle["feature_params"]
        self.threshold = float(bundle.get("decision_threshold", 0.5))
        self.target = bundle.get("target", {})

    def predict(self, smiles: Sequence[str]) -> Tuple[pd.DataFrame, List[str]]:
        """Return a ranked dataframe of valid compounds plus the invalid inputs."""
        smiles_list = [str(item).strip() for item in smiles]
        valid_mask = np.zeros(len(smiles_list), dtype=bool)

        features, keep = featurize_smiles(
            smiles_list,
            radius=int(self.feature_params["radius"]),
            n_bits=int(self.feature_params["n_bits"]),
        )
        valid_mask[keep] = True

        probabilities = self.model.predict_proba(features)[:, 1]
        valid_smiles = [smiles_list[i] for i in np.flatnonzero(valid_mask)]

        frame = pd.DataFrame(
            {
                "smiles": valid_smiles,
                "activity_probability": probabilities,
                "predicted_label": np.where(probabilities >= self.threshold, "Active", "Inactive"),
                "confidence": np.abs(probabilities - 0.5) * 2.0,
            }
        ).sort_values("activity_probability", ascending=False, ignore_index=True)
        frame.insert(0, "rank", np.arange(1, len(frame) + 1))

        invalid = [smiles_list[i] for i in np.flatnonzero(~valid_mask)]
        return frame, invalid


def main() -> int:
    parser = argparse.ArgumentParser(description="Predict and rank compound activity.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--model", default=None, help="override model path")
    parser.add_argument("--input-csv", default=None, help="CSV file of compounds to score")
    parser.add_argument("--column", default="smiles", help="SMILES column name in --input-csv")
    parser.add_argument("--smiles", default=None, help="comma separated SMILES strings")
    parser.add_argument("--top-n", type=int, default=20, help="how many candidates to print")
    parser.add_argument("--output", default=None, help="output CSV path")
    args = parser.parse_args()

    config = load_config(args.config)
    predictor = BioactivityPredictor(args.model, config)

    if args.input_csv:
        input_path = Path(args.input_csv)
        if not input_path.exists():
            raise FileNotFoundError(f"Input CSV not found: {input_path}")
        source = pd.read_csv(input_path)
        if args.column not in source.columns:
            raise ValueError(f"Column '{args.column}' not found. Available: {list(source.columns)}")
        smiles = source[args.column].dropna().astype(str).tolist()
    elif args.smiles:
        smiles = [chunk.strip() for chunk in args.smiles.split(",") if chunk.strip()]
    else:
        parser.error("provide either --input-csv or --smiles")

    if not smiles:
        raise ValueError("No SMILES strings supplied.")

    ranked, invalid = predictor.predict(smiles)

    output_path = ensure_parent(
        Path(args.output) if args.output else resolve(config["paths"]["ranking_path"])
    )
    ranked.to_csv(output_path, index=False)

    print(f"Scored {len(ranked)} valid compounds, skipped {len(invalid)} invalid")
    if invalid:
        for bad in invalid[:10]:
            print(f"  invalid SMILES: {bad[:80]}")
    print(f"\nTop {min(args.top_n, len(ranked))} candidates for {predictor.target.get('name', 'target')}:")
    print(ranked.head(args.top_n).to_string(index=False))
    print(f"\nRanked results -> {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
