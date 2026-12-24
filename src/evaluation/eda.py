"""Exploratory data analysis on the cleaned dataset.

Writes ``reports/results/eda_summary.json`` and three figures. Everything here
runs on the cleaned table, so the numbers describe exactly what the models see.

Usage:
    python -m src.evaluation.eda
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from src.config import load_config, resolve
from src.utils.helpers import save_json

RDLogger.DisableLog("rdApp.*")
plt.rcParams.update({"figure.dpi": 140, "font.size": 9.5, "axes.grid": True, "grid.alpha": 0.3})


def scaffold_counts(smiles: pd.Series) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for value in smiles:
        molecule = Chem.MolFromSmiles(value)
        if molecule is None:
            continue
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=molecule)
        counts[scaffold] = counts.get(scaffold, 0) + 1
    return counts


def main() -> int:
    config = load_config()
    frame = pd.read_csv(resolve(config["data"]["processed_path"]))
    threshold = float(config["labels"]["active_pIC50_threshold"])
    figures = resolve(config["paths"]["figures_dir"])
    figures.mkdir(parents=True, exist_ok=True)

    scaffolds = scaffold_counts(frame["smiles"])
    sizes = sorted(scaffolds.values(), reverse=True)
    n_compounds = len(frame)
    n_active = int(frame["label"].sum())

    summary: Dict[str, Any] = {
        "n_compounds": n_compounds,
        "n_active": n_active,
        "n_inactive": int(n_compounds - n_active),
        "active_fraction": round(n_active / n_compounds, 4),
        "pIC50": {
            "mean": round(float(frame["pIC50"].mean()), 3),
            "std": round(float(frame["pIC50"].std()), 3),
            "median": round(float(frame["pIC50"].median()), 3),
            "min": round(float(frame["pIC50"].min()), 3),
            "q25": round(float(frame["pIC50"].quantile(0.25)), 3),
            "q75": round(float(frame["pIC50"].quantile(0.75)), 3),
            "max": round(float(frame["pIC50"].max()), 3),
            "threshold": threshold,
        },
        "molecular_weight": {
            "mean": round(float(frame["mol_wt"].mean()), 1),
            "median": round(float(frame["mol_wt"].median()), 1),
            "min": round(float(frame["mol_wt"].min()), 1),
            "max": round(float(frame["mol_wt"].max()), 1),
        },
        "heavy_atoms": {
            "mean": round(float(frame["heavy_atoms"].mean()), 1),
            "median": round(float(frame["heavy_atoms"].median()), 1),
            "max": int(frame["heavy_atoms"].max()),
        },
        "measurements": {
            "compounds_with_one_measurement": int((frame["n_measurements"] == 1).sum()),
            "compounds_with_more_than_one": int((frame["n_measurements"] > 1).sum()),
            "max_replicates": int(frame["n_measurements"].max()),
            "median_replicate_std": round(float(frame["pIC50_std"].median(skipna=True) or 0.0), 3),
            "compounds_with_replicate_std_over_1": int((frame["pIC50_std"].fillna(0) > 1.0).sum()),
        },
        "scaffolds": {
            "n_unique": len(scaffolds),
            "largest_family": int(sizes[0]) if sizes else 0,
            "median_family": int(np.median(sizes)) if sizes else 0,
            "singletons": int(sum(1 for size in sizes if size == 1)),
            "fraction_in_top_20_families": round(sum(sizes[:20]) / n_compounds, 3),
            "top_20": [
                {"scaffold": scaffold or "(acyclic)", "n": int(count)}
                for scaffold, count in sorted(scaffolds.items(), key=lambda item: -item[1])[:20]
            ],
        },
        "class_balance_by_molecular_weight_band": {},
    }

    bands = [(0, 350), (350, 450), (450, 550), (550, 700), (700, 2000)]
    for low, high in bands:
        subset = frame[(frame["mol_wt"] >= low) & (frame["mol_wt"] < high)]
        if len(subset):
            summary["class_balance_by_molecular_weight_band"][f"{low}-{high}"] = {
                "n": int(len(subset)),
                "active_fraction": round(float(subset["label"].mean()), 3),
            }

    # ---- figure 1: pIC50 distribution with the activity threshold --------
    fig, axis = plt.subplots(figsize=(5.4, 3.4))
    axis.hist(frame["pIC50"], bins=60, color="#4C72B0", alpha=0.85)
    axis.axvline(threshold, color="#C44E52", linestyle="--", linewidth=1.4,
                 label=f"active threshold pIC50 = {threshold:.1f}")
    axis.set_xlabel("pIC50 (higher = more potent)")
    axis.set_ylabel("compounds")
    axis.set_title(f"Potency distribution, {n_compounds:,} compounds")
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "eda_pic50_distribution.png")
    plt.close(fig)

    # ---- figure 2: class balance and molecular weight by class ----------
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    axes[0].bar(["inactive", "active"], [n_compounds - n_active, n_active],
                color=["#C44E52", "#55A868"])
    axes[0].set_ylabel("compounds")
    axes[0].set_title(f"Class balance: {n_active / n_compounds:.1%} active")
    for position, value in enumerate([n_compounds - n_active, n_active]):
        axes[0].text(position, value, f"{value:,}", ha="center", va="bottom", fontsize=9)
    axes[1].hist(frame.loc[frame["label"] == 0, "mol_wt"], bins=40, alpha=0.6, label="inactive", color="#C44E52")
    axes[1].hist(frame.loc[frame["label"] == 1, "mol_wt"], bins=40, alpha=0.6, label="active", color="#55A868")
    axes[1].set_xlabel("molecular weight (Da)")
    axes[1].set_ylabel("compounds")
    axes[1].set_title("Molecular weight by class")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "eda_class_balance.png")
    plt.close(fig)

    # ---- figure 3: scaffold family sizes --------------------------------
    fig, axis = plt.subplots(figsize=(5.4, 3.4))
    axis.plot(np.arange(1, min(len(sizes), 200) + 1), sizes[:200], color="#4C72B0")
    axis.set_xlabel("scaffold family rank")
    axis.set_ylabel("compounds in family")
    axis.set_title("Bemis-Murcko scaffold family sizes (top 200)")
    fig.tight_layout()
    fig.savefig(figures / "eda_scaffold_families.png")
    plt.close(fig)

    save_json(summary, resolve("reports/results/eda_summary.json"))
    print(f"compounds {n_compounds:,} | active {n_active:,} ({n_active / n_compounds:.1%})")
    print(f"pIC50 median {summary['pIC50']['median']} | MW median {summary['molecular_weight']['median']} Da")
    print(f"scaffolds {len(scaffolds):,} | largest family {sizes[0]} | singletons {summary['scaffolds']['singletons']:,}")
    print("figures -> reports/figures/eda_*.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
