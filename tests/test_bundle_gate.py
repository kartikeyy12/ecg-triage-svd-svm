"""Gate swap in the saved bundle: logic on a toy bundle, plus a check of the real bundle when it exists."""
import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ecg.beats import BEAT_LEN
from ecg.bundle import swap_gate
from ecg.config import ROOT
from ecg.quality import QualityGate


def _gate(seed, k, thr):
    rng = np.random.default_rng(seed)
    return QualityGate(k, "abs", thr).fit(rng.normal(size=(80, BEAT_LEN)))


def _toy_bundle(path):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 7))
    y = np.arange(60) % 3
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=200))]).fit(X, y)
    joblib.dump({"pipeline": pipe, "t_svm": 0.43, "quality_gate": _gate(0, 20, 0.24)}, path)


def test_swap_gate_replaces_gate_keeps_model_and_is_idempotent(tmp_path):
    bpath, gpath = tmp_path / "b.joblib", tmp_path / "g.npz"
    _toy_bundle(bpath)
    new = _gate(5, 30, 0.633)
    new.save(gpath, template_classes="N")
    before = joblib.load(bpath)["pipeline"]
    info = swap_gate(bpath, gpath)
    assert not info["already_swapped"] and info["k"] == 30 and info["threshold"] == pytest.approx(0.633)
    assert (tmp_path / "b_oldgate.joblib").exists()
    after = joblib.load(bpath)
    assert after["quality_gate"].k == 30 and after["quality_gate"].score_type == "abs"
    assert "without retraining" in after["quality_gate_note"] and "k=20" in after["quality_gate_note"]
    X = np.random.default_rng(2).normal(size=(5, 7))
    np.testing.assert_allclose(after["pipeline"].predict_proba(X), before.predict_proba(X))
    assert after["t_svm"] == 0.43
    np.testing.assert_allclose(after["quality_gate"].score(np.ones((2, BEAT_LEN))), new.score(np.ones((2, BEAT_LEN))))
    again = swap_gate(bpath, gpath)
    assert again["already_swapped"]


def test_real_bundle_carries_the_m5_gate_when_present():
    bundle, npz = ROOT / "models" / "ecg_pipeline.joblib", ROOT / "models" / "quality_gate_m5_N.npz"
    if not (bundle.exists() and npz.exists()):
        pytest.skip("real bundle or M5 gate not present")
    b, ref = joblib.load(bundle), QualityGate.load(npz)
    g = b["quality_gate"]
    assert (g.k, g.score_type) == (ref.k, ref.score_type) and g.threshold == pytest.approx(ref.threshold)
    np.testing.assert_allclose(g.components_, ref.components_)
    assert "M5" in b["quality_gate_note"]
