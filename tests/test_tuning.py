"""Tests for the DS1-only re-tune helpers (src/ecg/tuning.py) and the no-DS2 rule for scripts/tune_ds1.py."""
from pathlib import Path

import numpy as np

from ecg.beats import BEAT_LEN
from ecg.tuning import (balanced_group_folds, make_rr_only_pipeline, prior_correct, prior_weights,
                        record_median_removed)


def _toy(n_rec=12, per=40, seed=0):
    rng = np.random.default_rng(seed)
    rec = np.repeat(np.arange(100, 100 + n_rec), per)
    y = np.array(["N"] * len(rec), dtype="<U1")
    for i, r in enumerate(np.unique(rec)):
        idx = np.flatnonzero(rec == r)
        k = (i * 3) % 7
        y[idx[:k]] = "V" if i % 2 else "S"
    return y, rec, rng


def test_folds_are_record_grouped_and_balanced():
    y, rec, _ = _toy()
    folds = balanced_group_folds(y, rec, 4, seed=1)
    assert len(folds) == 4
    seen = []
    for tr, te in folds:
        assert len(te) > 0 and len(np.intersect1d(tr, te)) == 0
        assert len(np.intersect1d(np.unique(rec[tr]), np.unique(rec[te]))) == 0
        assert np.any(y[te] != "N")
        seen.append(te)
    assert sorted(np.concatenate(seen)) == list(range(len(y)))


def test_folds_change_with_seed():
    y, rec, _ = _toy()
    assigns = {tuple(tuple(np.unique(rec[te]).tolist()) for _, te in balanced_group_folds(y, rec, 4, s)) for s in range(6)}
    assert len(assigns) > 1


def test_record_median_removed():
    y, rec, rng = _toy()
    beats = rng.normal(size=(len(rec), BEAT_LEN)) + rec[:, None] * 0.1
    before = beats.copy()
    out = record_median_removed(beats, rec)
    assert np.array_equal(beats, before)
    for r in np.unique(rec):
        assert np.allclose(np.median(out[rec == r], axis=0), 0.0)


def test_prior_correction_rows_sum_to_one_and_preserve_abnormal_ranking():
    rng = np.random.default_rng(3)
    p = rng.dirichlet([1, 1, 1], size=500)
    y_true = np.array(["N"] * 900 + ["S"] * 20 + ["V"] * 80)
    y_train = np.array(["N"] * 100 + ["S"] * 20 + ["V"] * 80)
    w = prior_weights(y_true, y_train)
    assert np.allclose(w, [0.9 / 0.5, 0.02 / 0.1, 0.08 / 0.4])
    q = prior_correct(p, w)
    assert np.allclose(q.sum(axis=1), 1.0)
    assert np.array_equal(np.argsort(p[:, 1] + p[:, 2]), np.argsort(q[:, 1] + q[:, 2]))
    assert np.allclose(prior_correct(p, np.ones(3)), p)


def test_rr_only_pipeline_runs():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(120, BEAT_LEN + 5))
    y = np.array(["N", "S", "V"] * 40)
    X[y == "V", BEAT_LEN] += 3.0
    pipe = make_rr_only_pipeline(4.0, 0.5).fit(X, y)
    assert pipe.predict(X).shape == (120,) and pipe.decision_function(X).shape == (120, 3)


def test_tune_script_never_loads_ds2():
    src = (Path(__file__).resolve().parents[1] / "scripts" / "tune_ds1.py").read_text()
    assert "beats_DS2" not in src
    assert "beats_DS1" in src
