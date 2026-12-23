"""Small shared helpers used across the pipeline."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np


def set_seed(seed: int = 42) -> None:
    """Fix every random source we rely on so a run is reproducible."""
    random.seed(seed)
    np.random.seed(seed)


def save_json(payload: Any, path: Path) -> Path:
    """Write a dictionary to disk as indented JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_json(path: Path) -> Any:
    """Read a JSON file, raising a clear error when it is missing."""
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


class Timer:
    """Context manager that records how long a block took, in seconds."""

    def __init__(self) -> None:
        self.elapsed: float = 0.0
        self._started: float = 0.0

    def __enter__(self) -> "Timer":
        self._started = time.perf_counter()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.elapsed = time.perf_counter() - self._started
