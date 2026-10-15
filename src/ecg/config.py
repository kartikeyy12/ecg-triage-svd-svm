"""Config loading, config hashing and global seeding."""
from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = ROOT / "configs" / "default.yaml") -> dict[str, Any]:
    """Load the YAML config into a dict."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def config_hash(cfg: dict[str, Any]) -> str:
    """Stable short hash of a config dict (stored inside the fitted pipeline later)."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def set_seeds(seed: int) -> None:
    """Seed python, numpy and the hash seed."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
