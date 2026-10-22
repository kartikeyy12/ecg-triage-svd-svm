"""configs/default.yaml -> baseline must hold the parameters chosen by scripts/tune_baseline.py (like final_model)."""
import json
from pathlib import Path

import pytest

from ecg.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_baseline_config_matches_tuning_result():
    res = ROOT / "results" / "tune_baseline.json"
    if not res.exists():
        pytest.skip("results/tune_baseline.json not present")
    chosen = json.loads(res.read_text())["chosen"]
    b = load_config()["baseline"]
    for k, v in chosen.items():
        assert b[k] == v, f"baseline.{k} is {b[k]} but the DS1-sim tuning chose {v}"
    assert b["t_base"] is None
