"""Run the whole pipeline end to end.

    python run_pipeline.py

Each phase runs in its own process so a failure stops the pipeline at the phase
that broke instead of leaving a half-written model behind. The slow phase is the
hyperparameter search; it is resumable, so a rerun skips models that already have
results.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

PHASES = [
    ("Phase 1   download data", ["-m", "src.data_collection.download_data"]),
    ("Phase 2   clean data", ["-m", "src.preprocessing.clean_data"]),
    ("Phase 3a  Morgan fingerprints", ["-m", "src.featurization.molecular_features"]),
    ("Phase 3b  descriptors + combined features", ["-m", "src.featurization.descriptor_features"]),
    ("Phase 3c  exploratory analysis", ["-m", "src.evaluation.eda"]),
    ("Phase 4a  GridSearchCV over the model zoo", ["-m", "src.training.tune_models"]),
    ("Phase 4b  compare models, select the best", ["-m", "src.evaluation.compare_models"]),
    ("Phase 4c  export app artefacts", ["-m", "src.evaluation.export_app_artifacts"]),
    ("Phase 5   build the report", ["-m", "src.evaluation.build_report"]),
]


def run(command: list[str]) -> None:
    print(f"\n$ python {' '.join(command)}")
    result = subprocess.run([sys.executable, *command], cwd=PROJECT_ROOT)
    if result.returncode != 0:
        raise SystemExit(f"FAILED: python {' '.join(command)}")


def main() -> int:
    started = time.time()
    for label, command in PHASES:
        print(f"\n{'=' * 70}\n{label}\n{'=' * 70}")
        run(command)
    print(f"\nPipeline finished in {time.time() - started:.1f}s")
    print("Optional extras:")
    print("  python -m src.training.gnn_model          # bonus graph neural network")
    print("  streamlit run app/streamlit_app.py        # the interface")
    return 0


if __name__ == "__main__":
    sys.exit(main())
