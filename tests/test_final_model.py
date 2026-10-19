"""Tests for the second-pass M4 pieces: median-beat helpers, repeated out-of-fold scoring, per-record tables, frozen config."""
import json
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from ecg.beats import BEAT_LEN
from ecg.config import load_config
from ecg.metrics import CLASSES, per_record_table
from ecg.modeling import make_pipeline
from ecg.tuning import (balanced_group_folds, oof_scores, record_median_beat, record_median_removed,
                        subtract_median_beat)


def _data(n_rec=8, per=90, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(BEAT_LEN) - 90.0
    shapes = {"N": np.exp(-0.5 * (t / 4) ** 2), "S": 0.8 * np.exp(-0.5 * ((t + 6) / 5) ** 2),
              "V": -1.2 * np.exp(-0.5 * (t / 12) ** 2)}
    X, rr, y, rec = [], [], [], []
    for r in range(n_rec):
        for _ in range(per):
            k = rng.choice(["N", "S", "V"], p=[0.7, 0.15, 0.15])
            X.append(shapes[k] + rng.normal(0, 0.05, BEAT_LEN))
            rp = {"N": 0.85, "S": 0.55, "V": 0.65}[k] * rng.normal(1, 0.03)
            rr.append([rp, 0.85, 0.85, rp / 0.85, 1.0])
            y.append(k)
            rec.append(100 + r)
    return np.hstack([np.array(X), np.array(rr)]), np.array(y), np.array(rec)


def test_median_beat_helpers_match_per_record_removal():
    X, y, rec = _data()
    beats = X[:, :BEAT_LEN]
    one = rec == rec[0]
    via_helpers = subtract_median_beat(beats[one], record_median_beat(beats[one]))
    np.testing.assert_allclose(via_helpers, record_median_removed(beats, rec)[one])
    good = np.arange(one.sum()) % 2 == 0                      # median over good beats only
    np.testing.assert_allclose(record_median_beat(beats[one], good), np.median(beats[one][good], axis=0))
    with pytest.raises(ValueError):
        record_median_beat(beats[one], np.zeros(one.sum(), bool))


def test_oof_scores_cover_every_beat_and_give_valid_probabilities():
    X, y, rec = _data()
    mask = np.ones(len(y), bool)
    folds = [balanced_group_folds(y, rec, 4, 1 + r) for r in range(2)]
    factory = partial(make_pipeline, "pca", 3, True, "rbf", 4.0, gamma_mult=1.0, probability=True, seed=0)
    outs = oof_scores(factory, X, y, mask, folds, proba=True, n_jobs=1)
    assert len(outs) == 2
    for o in outs:
        assert set(np.unique(o["pred"])) <= set(CLASSES)
        assert o["dec"].shape == (len(y), 3)
        np.testing.assert_allclose(o["proba"].sum(axis=1), 1.0, atol=1e-6)
        np.testing.assert_allclose(o["proba_corr"].sum(axis=1), 1.0, atol=1e-6)
        assert np.mean(o["pred"] == y) > 0.9
    lin = oof_scores(partial(make_pipeline, "pca", 3, True, "linear", 0.1, seed=0), X, y, mask, folds[:1])[0]
    assert "proba" not in lin and lin["pred"].shape == y.shape


def test_per_record_table_counts():
    y = np.array(["N", "N", "S", "V", "V", "N"])
    pred = np.array(["N", "S", "S", "V", "N", "N"])
    rec = np.array([1, 1, 1, 2, 2, 2])
    flag = np.array([False, True, True, True, False, False])
    rows = {r["record"]: r for r in per_record_table(y, pred, rec, flag, "toy")}
    a, b = rows[1], rows[2]
    assert (a["n"], a["n_N"], a["n_S"], a["S_tp"], a["S_fn"], a["S_fp"]) == (3, 2, 1, 1, 0, 1)
    assert (a["abn_tp"], a["abn_fn"], a["abn_fp"]) == (1, 0, 1)
    assert (b["n_V"], b["V_tp"], b["V_fn"], b["V_fp"], b["abn_tp"], b["abn_fn"], b["abn_fp"]) == (2, 1, 1, 0, 1, 1, 0)
    assert a["split"] == "toy"


def test_final_model_config_is_complete_and_matches_frozen_tune_result():
    fm = load_config()["final_model"]
    assert fm["kind"] == "pca" and fm["record_normalisation"] in ("median_beat", "none")
    for k in ("n_components", "C", "gamma_mult", "train_n_per_record"):
        assert fm[k] > 0
    res = Path(__file__).resolve().parents[1] / fm["source"]
    if not res.exists():
        pytest.skip("frozen tune result file not present")
    w = json.loads(res.read_text())
    assert (w["n_components"], w["rbf_C"], w["rbf_gamma_mult"], w["train_n_per_record"]) == (
        fm["n_components"], fm["C"], fm["gamma_mult"], fm["train_n_per_record"])
    assert w["recnorm"] == (fm["record_normalisation"] == "median_beat")
