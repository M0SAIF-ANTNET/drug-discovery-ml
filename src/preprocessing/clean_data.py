"""Phase 2b - clean, validate and label the raw ChEMBL data.

Every decision that changes the row set is counted and written to
``reports/results/cleaning_audit.json`` so the numbers quoted in the report can
be traced back to a single run of this script.

Steps performed (in order):
    1. load the raw CSV, record missing values per column
    2. keep one measurement type and one unit (IC50 in nM)
    3. drop censored values ('>' / '<') because they are not exact measurements
    4. drop missing / non-numeric / implausible values, report value outliers
    5. validate every SMILES with RDKit and canonicalise it
    6. strip salts and mixtures down to the largest fragment
    7. collapse duplicate measurements per compound (median pIC50)
    8. convert IC50 to pIC50 and assign the Active / Inactive label
    9. flag statistical outliers, drop implausible molecules (domain rule)
   10. save the cleaned dataset

Usage:
    python -m src.preprocessing.clean_data
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

from src.config import ensure_parent, load_config, resolve
from src.utils.helpers import save_json

# RDKit prints a warning for every unparsable SMILES; we count them ourselves.
RDLogger.DisableLog("rdApp.*")


def smiles_to_canonical(smiles: str) -> str | None:
    """Return the canonical SMILES, or None if RDKit cannot parse it."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def desalt_smiles(mol: Chem.Mol) -> tuple[str, int]:
    """Return (canonical SMILES of the largest fragment, number of fragments).

    A ChEMBL structure can be a salt or a mixture ('CCN.Cl', 'CC(=O)[O-].[Na+]').
    The biologically relevant entity for a bioactivity model is the parent
    molecule, so the largest organic fragment is kept and the counter-ions are
    dropped. Fragments are counted so the audit can report how many records were
    affected.
    """
    fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(fragments) == 1:
        return Chem.MolToSmiles(mol), 1
    parent = max(fragments, key=lambda fragment: fragment.GetNumHeavyAtoms())
    return Chem.MolToSmiles(parent), len(fragments)


def pIC50_from_nM(value_nM: float) -> float:
    """Convert an IC50 in nanomolar to pIC50 = -log10(IC50 in molar)."""
    return 9.0 - np.log10(float(value_nM))


def clean_activities(raw: pd.DataFrame, config: dict, audit: Dict[str, Any] | None = None) -> pd.DataFrame:
    """Apply the full cleaning workflow and return the modelling table.

    Args:
        raw: the raw activity table as downloaded from ChEMBL.
        config: parsed configs/config.yaml.
        audit: optional dict that is filled with the row counts of every step.
    """
    data_cfg = config["data"]
    label_cfg = config["labels"]
    clean_cfg = config.get("cleaning", {}) or {}
    audit = audit if audit is not None else {}

    required = {"canonical_smiles", "standard_value", "standard_units", "standard_relation"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Raw data is missing required columns: {sorted(missing)}")

    frame = raw.copy()
    audit["raw_records"] = int(len(frame))
    audit["missing_values_per_column"] = {
        column: int(frame[column].isna().sum()) for column in frame.columns
    }
    print(f"  raw records: {len(frame)}")

    # 2. one measurement type, one unit ------------------------------------
    frame = frame[frame["standard_type"].astype(str).str.upper() == data_cfg["standard_type"].upper()]
    audit["after_type_filter"] = int(len(frame))
    frame = frame[frame["standard_units"].astype(str) == data_cfg["standard_units"]]
    audit["after_unit_filter"] = int(len(frame))
    print(f"  after type/unit filter ({data_cfg['standard_type']}, {data_cfg['standard_units']}): {len(frame)}")

    # 3. exact measurements only -------------------------------------------
    relation = frame["standard_relation"].astype(str).str.strip()
    exact = relation.isin(["=", "=="])
    audit["dropped_censored_relations"] = int((~exact).sum())
    print(f"  dropped censored / unknown relations ('>', '<'): {int((~exact).sum())}")
    frame = frame[exact]

    # 4. numeric and physically plausible values ---------------------------
    values = pd.to_numeric(frame["standard_value"], errors="coerce")
    audit["dropped_non_numeric"] = int(values.isna().sum())
    frame = frame.assign(standard_value=values)
    frame = frame[frame["standard_value"].notna()]
    audit["dropped_non_positive"] = int((frame["standard_value"] <= 0).sum())
    frame = frame[frame["standard_value"] > 0]

    in_range = (
        (frame["standard_value"] >= float(data_cfg["min_value_nM"]))
        & (frame["standard_value"] <= float(data_cfg["max_value_nM"]))
    )
    audit["dropped_outside_value_range"] = int((~in_range).sum())
    frame = frame[in_range]
    audit["after_value_sanity_filter"] = int(len(frame))

    # statistical view of the same values (reported, not used to drop rows:
    # the domain range above already removes unit errors)
    log_values = np.log10(frame["standard_value"].to_numpy(dtype=float))
    q1, q3 = np.percentile(log_values, [25, 75])
    iqr = q3 - q1
    k = float(clean_cfg.get("iqr_k", 1.5))
    audit["ic50_log10_iqr"] = {
        "q1": float(q1),
        "q3": float(q3),
        "lower_bound": float(q1 - k * iqr),
        "upper_bound": float(q3 + k * iqr),
        "records_flagged": int(((log_values < q1 - k * iqr) | (log_values > q3 + k * iqr)).sum()),
    }
    print(f"  after value sanity filter: {len(frame)}")

    # 5. SMILES validation -------------------------------------------------
    unique_smiles = frame["canonical_smiles"].dropna().astype(str).unique()
    parsed: Dict[str, Any] = {}
    for smiles in unique_smiles:
        parsed[smiles] = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    invalid = sum(1 for mol in parsed.values() if mol is None)
    audit["unique_structures_before_desalting"] = int(len(unique_smiles))
    audit["invalid_smiles_structures"] = int(invalid)
    print(f"  invalid SMILES removed: {invalid} of {len(unique_smiles)} unique structures")

    frame = frame[frame["canonical_smiles"].astype(str).map(lambda s: parsed.get(s) is not None)]
    audit["after_smiles_validation"] = int(len(frame))

    # 6. salt / mixture stripping -----------------------------------------
    parent_map: Dict[str, str] = {}
    n_fragments: Dict[str, int] = {}
    for smiles, mol in parsed.items():
        if mol is None:
            continue
        parent, count = desalt_smiles(mol)
        parent_map[smiles] = parent
        n_fragments[smiles] = count

    frame = frame.assign(parent_smiles=frame["canonical_smiles"].astype(str).map(parent_map))
    frame = frame[frame["parent_smiles"].notna()]
    multi = sum(1 for count in n_fragments.values() if count > 1)
    audit["multicomponent_structures"] = int(multi)
    audit["records_from_multicomponent_structures"] = int(
        frame["canonical_smiles"].astype(str).map(lambda s: n_fragments.get(s, 1) > 1).sum()
    )
    audit["unique_structures_after_desalting"] = int(frame["parent_smiles"].nunique())
    audit["structures_merged_by_desalting"] = int(
        len(unique_smiles) - invalid - frame["parent_smiles"].nunique()
    )
    print(
        f"  salts / mixtures: {multi} structures, {audit['records_from_multicomponent_structures']} records; "
        f"{audit['structures_merged_by_desalting']} structures merged into a parent"
    )

    # 7. one row per compound ---------------------------------------------
    frame["pIC50"] = frame["standard_value"].map(pIC50_from_nM)
    n_before_group = len(frame)
    grouped = (
        frame.groupby("parent_smiles", as_index=False)
        .agg(
            pIC50=("pIC50", "median"),
            pIC50_std=("pIC50", "std"),
            n_measurements=("pIC50", "size"),
            molecule_chembl_id=("molecule_chembl_id", "first"),
            assay_chembl_id=("assay_chembl_id", "first"),
        )
        .rename(columns={"parent_smiles": "smiles"})
    )
    audit["duplicate_measurement_records_collapsed"] = int(n_before_group - len(grouped))
    audit["compounds_with_multiple_measurements"] = int((grouped["n_measurements"] > 1).sum())
    audit["measurement_replicates"] = {
        "max": int(grouped["n_measurements"].max()),
        "mean": round(float(grouped["n_measurements"].mean()), 2),
        "pIC50_std_median": round(float(grouped["pIC50_std"].median(skipna=True) or 0.0), 3),
        "pIC50_std_max": round(float(grouped["pIC50_std"].max(skipna=True) or 0.0), 3),
        "compounds_with_std_over_1_log": int((grouped["pIC50_std"].fillna(0) > 1.0).sum()),
    }
    print(f"  unique compounds after aggregation: {len(grouped)}")

    # 8. label + class balance --------------------------------------------
    threshold = float(label_cfg["active_pIC50_threshold"])
    grouped["label"] = (grouped["pIC50"] >= threshold).astype(int)
    n_active = int(grouped["label"].sum())
    n_inactive = int(len(grouped) - n_active)
    audit["labels"] = {
        "definition": f"active if pIC50 >= {threshold} (IC50 <= {10 ** (9 - threshold):.0f} nM)",
        "encoding": "label = 1 for active, 0 for inactive (binary, from a continuous pIC50)",
        "n_active": n_active,
        "n_inactive": n_inactive,
        "active_fraction": round(n_active / max(len(grouped), 1), 4),
        "imbalance_ratio_inactive_to_active": round(n_inactive / max(n_active, 1), 3),
    }
    print(f"  active: {n_active} ({n_active / len(grouped):.1%}), inactive: {n_inactive}")

    # 9. molecular outliers ------------------------------------------------
    molecules = [Chem.MolFromSmiles(smiles) for smiles in grouped["smiles"]]
    grouped["mol_wt"] = [Descriptors.MolWt(mol) for mol in molecules]
    grouped["heavy_atoms"] = [mol.GetNumHeavyAtoms() for mol in molecules]

    q1_mw, q3_mw = grouped["mol_wt"].quantile([0.25, 0.75])
    iqr_mw = q3_mw - q1_mw
    lower, upper = q1_mw - k * iqr_mw, q3_mw + k * iqr_mw
    flagged = (grouped["mol_wt"] < lower) | (grouped["mol_wt"] > upper)
    audit["molecular_outliers"] = {
        "mol_wt_summary": {name: round(float(value), 2) for name, value in grouped["mol_wt"].describe().items()},
        "iqr_bounds": {"lower": round(float(lower), 2), "upper": round(float(upper), 2), "k": k},
        "flagged_by_iqr": int(flagged.sum()),
        "flagged_by_iqr_fraction": round(float(flagged.mean()), 4),
        "rule_applied": (
            f"drop molecular weight > {clean_cfg.get('max_molecular_weight')} Da "
            f"or > {clean_cfg.get('max_heavy_atoms')} heavy atoms"
        ),
    }
    if clean_cfg.get("drop_molecular_outliers", False):
        max_mw = float(clean_cfg.get("max_molecular_weight", 1000.0))
        max_ha = float(clean_cfg.get("max_heavy_atoms", 100))
        outlier_mask = (grouped["mol_wt"] > max_mw) | (grouped["heavy_atoms"] > max_ha)
        audit["molecular_outliers"]["dropped_by_domain_rule"] = int(outlier_mask.sum())
        audit["molecular_outliers"]["actives_dropped"] = int(grouped.loc[outlier_mask, "label"].sum())
        grouped = grouped[~outlier_mask].copy()
        print(f"  molecular outliers dropped (domain rule): {int(outlier_mask.sum())}")

    grouped = grouped.sort_values("pIC50", ascending=False).reset_index(drop=True)
    audit["final_compounds"] = int(len(grouped))
    audit["final_active"] = int(grouped["label"].sum())
    audit["final_inactive"] = int(len(grouped) - grouped["label"].sum())
    audit["final_active_fraction"] = round(float(grouped["label"].mean()), 4)
    return grouped


def main() -> int:
    parser = argparse.ArgumentParser(description="Clean raw ChEMBL activity data.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--audit-out", default="reports/results/cleaning_audit.json")
    args = parser.parse_args()

    config = load_config(args.config)
    raw_path = resolve(config["data"]["raw_path"])
    output_path = ensure_parent(resolve(config["data"]["processed_path"]))

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {raw_path}. Run `python -m src.data_collection.download_data` first."
        )

    raw = pd.read_csv(raw_path, low_memory=False)
    print(f"Cleaning {raw_path}")
    audit: Dict[str, Any] = {}
    cleaned = clean_activities(raw, config, audit=audit)

    # Pipeline-level guard: a real dataset must support a usable classifier.
    n_active = int(cleaned["label"].sum())
    n_inactive = int(len(cleaned) - n_active)
    if n_active < 50 or n_inactive < 50:
        raise ValueError(
            f"Class balance is unusable for modelling (active={n_active}, inactive={n_inactive}). "
            "Adjust labels.active_pIC50_threshold, or download more records for this target."
        )

    cleaned.to_csv(output_path, index=False)
    audit["output_path"] = str(output_path)
    save_json(audit, resolve(args.audit_out))
    print(f"Saved {len(cleaned)} clean compounds -> {output_path}")
    print(f"Cleaning audit -> {resolve(args.audit_out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
