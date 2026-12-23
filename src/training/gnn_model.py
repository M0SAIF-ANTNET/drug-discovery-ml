"""Bonus model - a small message-passing graph neural network on raw molecules.

Everything else in this project featurises a molecule into a fixed fingerprint
and then treats it as a flat vector. A graph neural network instead reads the
molecular graph directly: atoms are nodes, bonds are edges, and the model learns
its own substructure representation by passing messages along bonds.

This is a deliberately small, dependency-light implementation (plain PyTorch,
no torch-geometric) so that it runs on a CPU-only machine:

    atom features    element one-hot, degree, formal charge, aromaticity,
                     hybridisation, number of hydrogens, ring membership  (30 dims)
    bond features    bond type one-hot, conjugation, ring membership       (6 dims)
    message passing  2 x (message MLP on edge features, mean aggregation,
                     gated residual update, batch norm, dropout)
    readout          sum + mean pooling -> MLP -> single logit
    loss             BCEWithLogitsLoss with pos_weight for the class imbalance

Training is resumable: each invocation trains for a wall-clock budget
(``--max-seconds``) and checkpoints, because the search box is a single CPU core
and a full run does not fit in one shell call.

Usage:
    python -m src.training.gnn_model --max-seconds 100      # repeat until it says done
    python -m src.training.gnn_model --reset                # start over
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger

from src.config import ensure_parent, load_config, resolve
from src.evaluation.metrics import compute_classification_metrics
from src.training.tune_models import load_split
from src.utils.helpers import save_json, set_seed

RDLogger.DisableLog("rdApp.*")

ELEMENTS = ["C", "N", "O", "S", "F", "Cl", "Br", "P", "I", "B", "Si", "Se"]
HYBRIDISATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

# Vector sizes: each one_hot() block contributes len(choices) + 1 (the "other" slot).
ATOM_DIM = (len(ELEMENTS) + 1) + 1 + 1 + 1 + (len(HYBRIDISATIONS) + 1) + 1 + 1 + 1  # 25
BOND_DIM = (len(BOND_TYPES) + 1) + 1 + 1 + 1  # 8


def one_hot(value, choices) -> List[float]:
    vector = [0.0] * (len(choices) + 1)
    if value in choices:
        vector[choices.index(value)] = 1.0
    else:
        vector[-1] = 1.0
    return vector


def atom_features(atom) -> List[float]:
    features: List[float] = []
    features += one_hot(atom.GetSymbol(), ELEMENTS)
    features.append(atom.GetDegree() / 4.0)
    features.append(atom.GetFormalCharge() / 2.0)
    features.append(float(atom.GetIsAromatic()))
    features += one_hot(atom.GetHybridization(), HYBRIDISATIONS)
    features.append(atom.GetTotalNumHs() / 4.0)
    features.append(float(atom.IsInRing()))
    features.append(float(atom.GetMass() / 100.0))
    return features


def bond_features(bond) -> List[float]:
    features: List[float] = []
    features += one_hot(bond.GetBondType(), BOND_TYPES)
    features.append(float(bond.GetIsConjugated()))
    features.append(float(bond.IsInRing()))
    features.append(float(bond.GetStereo() != Chem.rdchem.BondStereo.STEREONONE))
    return features


def molecule_to_graph(smiles: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (node_features, edge_index[2, E], edge_features) for one molecule."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"unparsable SMILES: {smiles!r}")
    node = np.array([atom_features(atom) for atom in molecule.GetAtoms()], dtype=np.float32)
    edges: List[List[int]] = []
    edge_attr: List[List[float]] = []
    for bond in molecule.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        features = bond_features(bond)
        edges.append([i, j])
        edge_attr.append(features)
        edges.append([j, i])  # message passing runs both ways
        edge_attr.append(features)
    if not edges:
        edge_index = np.zeros((2, 0), dtype=np.int64)
        edge_attr_array = np.zeros((0, BOND_DIM), dtype=np.float32)
    else:
        edge_index = np.array(edges, dtype=np.int64).T
        edge_attr_array = np.array(edge_attr, dtype=np.float32)
    return node, edge_index, edge_attr_array


def build_graphs(smiles: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    graphs = []
    for index, smiles_string in enumerate(smiles):
        try:
            graphs.append(molecule_to_graph(str(smiles_string)))
        except ValueError:
            graphs.append(
                (
                    np.zeros((1, ATOM_DIM), dtype=np.float32),
                    np.zeros((2, 0), dtype=np.int64),
                    np.zeros((0, BOND_DIM), dtype=np.float32),
                )
            )
    return graphs


def collate(graphs, indices) -> Dict[str, torch.Tensor]:
    """Build one block-diagonal batch from a list of molecule graphs."""
    node_blocks, edge_blocks, edge_attr_blocks, batch_index, sizes = [], [], [], [], []
    offset = 0
    for position, graph_index in enumerate(indices):
        node, edge_index, edge_attr = graphs[graph_index]
        node_blocks.append(torch.from_numpy(node))
        if edge_index.shape[1]:
            edge_blocks.append(torch.from_numpy(edge_index) + offset)
            edge_attr_blocks.append(torch.from_numpy(edge_attr))
        batch_index.append(torch.full((node.shape[0],), position, dtype=torch.long))
        sizes.append(node.shape[0])
        offset += node.shape[0]
    return {
        "x": torch.cat(node_blocks),
        "edge_index": torch.cat(edge_blocks, dim=1) if edge_blocks else torch.zeros((2, 0), dtype=torch.long),
        "edge_attr": torch.cat(edge_attr_blocks) if edge_attr_blocks else torch.zeros((0, BOND_DIM)),
        "batch": torch.cat(batch_index),
        "batch_size": len(indices),
    }


class MessageLayer(nn.Module):
    """One round of edge-conditioned mean-aggregation message passing."""

    def __init__(self, hidden: int, edge_dim: int, dropout: float) -> None:
        super().__init__()
        self.edge_encoder = nn.Linear(edge_dim, hidden)
        self.message = nn.Linear(hidden, hidden)
        self.update = nn.Linear(hidden, hidden)
        self.gate = nn.Linear(hidden, hidden)
        self.norm = nn.BatchNorm1d(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr, batch, n_graphs):
        source, target = edge_index[0], edge_index[1]
        messages = self.message(x[source]) * torch.sigmoid(self.edge_encoder(edge_attr))
        aggregated = torch.zeros_like(x).index_add_(0, target, messages)
        degree = torch.zeros(x.shape[0], 1).index_add_(
            0, target, torch.ones(messages.shape[0], 1)
        ).clamp(min=1.0)
        aggregated = aggregated / degree
        gate = torch.sigmoid(self.gate(aggregated))
        updated = F.relu(self.norm(self.update(aggregated)) * gate + x)
        return self.dropout(updated)


class GNNClassifier(nn.Module):
    """Graph neural network for binary bioactivity classification."""

    def __init__(self, hidden: int = 64, layers: int = 2, dropout: float = 0.2) -> None:
        super().__init__()
        self.input_projection = nn.Linear(ATOM_DIM, hidden)
        self.layers = nn.ModuleList(
            [MessageLayer(hidden, BOND_DIM, dropout) for _ in range(layers)]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = self.input_projection(batch["x"])
        for layer in self.layers:
            x = layer(x, batch["edge_index"], batch["edge_attr"], batch["batch"], batch["batch_size"])
        summed = torch.zeros(batch["batch_size"], x.shape[1]).index_add_(0, batch["batch"], x)
        counts = torch.zeros(batch["batch_size"], 1).index_add_(
            0, batch["batch"], torch.ones(x.shape[0], 1)
        ).clamp(min=1.0)
        pooled = torch.cat([summed, summed / counts], dim=1)
        return self.head(pooled).squeeze(-1)


@torch.no_grad()
def predict(model: nn.Module, graphs, indices, batch_size: int = 256) -> np.ndarray:
    model.eval()
    scores = []
    for start in range(0, len(indices), batch_size):
        chunk = indices[start : start + batch_size]
        logits = model(collate(graphs, chunk))
        scores.append(torch.sigmoid(logits).numpy())
    return np.concatenate(scores)


def main() -> int:
    parser = argparse.ArgumentParser(description="Graph neural network bonus model.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--max-seconds", type=float, default=100.0)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    config = load_config(args.config)
    seed = int(config["project"]["random_seed"])
    set_seed(seed)
    torch.manual_seed(seed)

    state_path = resolve("models/gnn_state.pt")
    result_path = resolve("reports/results/gnn_bonus.json")

    arrays, splits = load_split(config)
    y = arrays["y"].astype(np.float32)
    smiles = arrays["smiles"]

    cache_path = resolve("data/processed/gnn_graphs.npz")
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        node_array = cached["node"]
        edge_array = cached["edge"]
        attribute_array = cached["edge_attr"]
        graphs = [
            (node_array[i], edge_array[i], attribute_array[i]) for i in range(len(smiles))
        ]
        print(f"loaded {len(graphs)} cached graphs")
    else:
        started = time.time()
        graphs = build_graphs(smiles)
        print(f"built {len(graphs)} graphs in {time.time() - started:.1f}s")
        node = np.empty(len(graphs), dtype=object)
        edge = np.empty(len(graphs), dtype=object)
        edge_attr = np.empty(len(graphs), dtype=object)
        for i, (n, e, a) in enumerate(graphs):
            node[i], edge[i], edge_attr[i] = n, e, a
        ensure_parent(cache_path)
        np.savez_compressed(cache_path, node=node, edge=edge, edge_attr=edge_attr)

    train_idx = splits["train"]
    val_idx = splits["validation"]
    test_idx = splits["test"]

    model = GNNClassifier(hidden=args.hidden, layers=args.layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    n_pos = float(y[train_idx].sum())
    n_neg = float(len(train_idx) - n_pos)
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    history: List[Dict[str, float]] = []
    best_val_pr = -1.0
    best_epoch = 0
    epochs_done = 0
    best_state = None

    if state_path.exists() and not args.reset:
        state = torch.load(state_path, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best_val_pr = state["best_val_pr"]
        best_epoch = state["best_epoch"]
        epochs_done = state["epochs_done"]
        best_state = state["best_state"]
        print(f"resumed from epoch {epochs_done} (best val PR-AUC {best_val_pr:.4f})")

    started = time.time()
    rng = np.random.default_rng(seed + epochs_done)
    while epochs_done < args.epochs:
        if time.time() - started > args.max_seconds:
            print(f"time budget reached after {epochs_done} epochs; rerun to continue")
            break
        model.train()
        order = rng.permutation(train_idx)
        epoch_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            chunk = order[start : start + args.batch_size]
            if len(chunk) < 2:
                continue
            batch = collate(graphs, chunk)
            target = torch.from_numpy(y[chunk])
            optimizer.zero_grad()
            logits = model(batch)
            loss = criterion(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            epoch_loss += float(loss) * len(chunk)

        epochs_done += 1
        val_prob = predict(model, graphs, val_idx)
        val_metrics = compute_classification_metrics(y[val_idx].astype(int), val_prob)
        record = {
            "epoch": epochs_done,
            "train_loss": round(epoch_loss / len(order), 4),
            "val_roc_auc": round(float(val_metrics["roc_auc"]), 4),
            "val_pr_auc": round(float(val_metrics["pr_auc"]), 4),
        }
        history.append(record)
        print(f"  epoch {epochs_done:>2} loss {record['train_loss']:.4f} "
              f"val ROC-AUC {record['val_roc_auc']:.4f} val PR-AUC {record['val_pr_auc']:.4f}")
        if val_metrics["pr_auc"] > best_val_pr:
            best_val_pr = float(val_metrics["pr_auc"])
            best_epoch = epochs_done
            best_state = {key: value.clone() for key, value in model.state_dict().items()}

        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "best_val_pr": best_val_pr,
                "best_epoch": best_epoch,
                "epochs_done": epochs_done,
                "best_state": best_state,
                "config": vars(args),
            },
            state_path,
        )

    finished = epochs_done >= args.epochs
    if not finished:
        print(f"not finished: {epochs_done}/{args.epochs} epochs")
        return 0

    if best_state is not None:
        model.load_state_dict(best_state)
    test_prob = predict(model, graphs, test_idx)
    val_prob = predict(model, graphs, val_idx)
    test_metrics = compute_classification_metrics(y[test_idx].astype(int), test_prob)
    val_metrics = compute_classification_metrics(y[val_idx].astype(int), val_prob)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "gnn",
        "label": "Graph neural network (2-layer message passing)",
        "architecture": {
            "hidden": args.hidden,
            "layers": args.layers,
            "atom_features": ATOM_DIM,
            "bond_features": BOND_DIM,
            "dropout": 0.2,
            "batch_size": args.batch_size,
            "epochs_trained": epochs_done,
            "best_epoch": best_epoch,
            "optimizer": f"Adam lr={args.lr}, weight_decay=1e-5",
            "loss": "BCEWithLogits with pos_weight = n_negative / n_positive",
        },
        "n_train": int(len(train_idx)),
        "n_validation": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "best_val_pr_auc": round(best_val_pr, 4),
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "train_seconds_total": None,
    }
    save_json(payload, result_path)
    np.save(resolve("reports/results/gnn_test_probabilities.npy"), test_prob)
    print(f"\nGNN test ROC-AUC {test_metrics['roc_auc']:.4f} PR-AUC {test_metrics['pr_auc']:.4f} "
          f"F1 {test_metrics['f1']:.4f} MCC {test_metrics['matthews_corrcoef']:.4f}")
    print(f"results -> {result_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
