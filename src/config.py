"""Configuration loading and path resolution.

Every script reads its settings from ``configs/config.yaml`` so that the
pipeline is reproducible and the target / thresholds can be changed in one
place instead of being scattered through the source code.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml

# src/config.py -> project root is two levels up
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load the YAML configuration file.

    Args:
        path: optional path to a config file. Defaults to configs/config.yaml.

    Returns:
        The parsed configuration as a nested dictionary.

    Raises:
        FileNotFoundError: if the config file does not exist.
        ValueError: if the file is empty or not a mapping.
    """
    config_path = Path(path) if path else PROJECT_ROOT / "configs" / "config.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict) or not config:
        raise ValueError(f"Config file is empty or malformed: {config_path}")
    return config


def resolve(path_like: str) -> Path:
    """Resolve a config path relative to the project root."""
    candidate = Path(path_like)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def ensure_parent(path: Path) -> Path:
    """Create the parent directory of ``path`` if it does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
