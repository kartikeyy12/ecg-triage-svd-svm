"""Helpers for the saved pipeline bundle (models/ecg_pipeline.joblib).

swap_gate replaces the embedded quality gate WITHOUT touching the SVM pipeline (no retraining).

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .beats import BEAT_LEN
from .quality import QualityGate

N_RR_FEATURES = 5


def _same_gate(a: QualityGate, b: QualityGate) -> bool:
    return (a.k == b.k and a.score_type == b.score_type and a.threshold is not None and b.threshold is not None
            and bool(np.isclose(a.threshold, b.threshold)) and a.components_.shape == b.components_.shape
            and bool(np.allclose(a.components_, b.components_)) and bool(np.allclose(a.mean_, b.mean_)))


def swap_gate(bundle_path: str | Path, gate_path: str | Path, label: str = "M5 gate (N template)",
              backup: bool = True) -> dict[str, Any]:
    """Load the bundle, set bundle['quality_gate'] from `gate_path` (a QualityGate .npz), save atomically.

    The SVM pipeline object is not modified; a fixed random probe must give identical predict_proba before and
    after the round trip. The previous bundle is copied to <name>_oldgate.joblib once (gitignored with models/*.joblib).
    """
    bundle_path, gate_path = Path(bundle_path), Path(gate_path)
    bundle = joblib.load(bundle_path)
    old = bundle.get("quality_gate")
    new = QualityGate.load(gate_path)
    if new.threshold is None:
        raise ValueError(f"{gate_path} has no threshold")
    pipe = bundle["pipeline"]
    n_feat = getattr(pipe, "n_features_in_", BEAT_LEN + N_RR_FEATURES)
    probe = np.random.default_rng(0).normal(size=(6, n_feat))
    before = pipe.predict_proba(probe)
    info: dict[str, Any] = {"already_swapped": False, "backup": None}
    if old is not None and _same_gate(old, new) and bundle.get("quality_gate_note"):
        info["already_swapped"] = True
    else:
        if backup and not bundle_path.with_name(bundle_path.stem + "_oldgate.joblib").exists():
            dst = bundle_path.with_name(bundle_path.stem + "_oldgate.joblib")
            shutil.copy2(bundle_path, dst)
            info["backup"] = str(dst)
        old_desc = ("none" if old is None else f"k={old.k}, score={old.score_type}, threshold={old.threshold:.4f}")
        bundle["quality_gate"] = new
        bundle["quality_gate_source"] = gate_path.name
        bundle["quality_gate_note"] = (f"{label}: k={new.k}, score={new.score_type}, threshold={new.threshold:.4f}, from {gate_path.name}. "
                                       f"Swapped in without retraining the SVM; replaces the earlier M3 gate ({old_desc}).")
        fd, tmp = tempfile.mkstemp(dir=bundle_path.parent, suffix=".tmp")
        os.close(fd)
        try:
            joblib.dump(bundle, tmp)
            os.replace(tmp, bundle_path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    after = joblib.load(bundle_path)
    if not np.allclose(after["pipeline"].predict_proba(probe), before):
        raise RuntimeError("SVM pipeline output changed after the gate swap; do not use this bundle")
    g = after["quality_gate"]
    info.update({"k": g.k, "score_type": g.score_type, "threshold": float(g.threshold), "note": after["quality_gate_note"],
                 "t_svm": after["t_svm"]})
    return info
