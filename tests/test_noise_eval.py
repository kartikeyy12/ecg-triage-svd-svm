"""Tests for the noise-robustness helpers (src/ecg/noise_eval.py)."""
from functools import partial

import numpy as np

from ecg.beats import BEAT_LEN
from ecg.modeling import make_pipeline
from ecg.noise_eval import classify_beats, flag_metrics, normalise_per_record, reject_rates
from ecg.tuning import prior_correct


def test_normalise_per_record_uses_only_selected_beats_for_the_median():
    beats = np.zeros((6, BEAT_LEN))
    beats[:3] = [[1.0], [1.0], [9.0]]                  # record 0: two good beats at 1, one corrupted at 9
    beats[3:] = 2.0                                    # record 1
    rec = np.array([0, 0, 0, 1, 1, 1])
    all_use = normalise_per_record(beats, rec, np.ones(6, bool))
    good_only = normalise_per_record(beats, rec, np.array([1, 1, 0, 1, 1, 1], bool))
    np.testing.assert_allclose(all_use[0], 0.0)        # median of (1, 1, 9) is 1
    np.testing.assert_allclose(good_only[2], 8.0)      # the corrupted beat still gets the good-beat median subtracted
    np.testing.assert_allclose(good_only[3:], 0.0)
    none = normalise_per_record(beats, rec, np.array([0, 0, 0, 1, 1, 1], bool))
    np.testing.assert_allclose(none[:3], beats[:3])    # a record without usable beats is left unchanged


def test_flag_metrics_and_reject_rates_known_counts():
    y = np.array(["N", "N", "N", "S", "V", "V", "N", "S"])
    flag = np.array([0, 1, 0, 1, 1, 0, 0, 0], bool)
    acc = np.array([1, 1, 1, 1, 1, 1, 0, 0], bool)      # the last N and the last S are rejected
    m = flag_metrics(y, flag, acc)
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 1)
    assert m["se_remaining"] == 2 / 3 and m["ppv_remaining"] == 2 / 3
    assert m["se_overall"] == 2 / 4                      # 4 abnormal beats in total, rejected ones count as missed
    assert m["false_flag_rate_N"] == 1 / 3
    r = reject_rates(y, acc)
    assert r["reject_rate"] == 2 / 8 and r["reject_rate_N"] == 1 / 4 and r["reject_rate_S"] == 1 / 2 and r["reject_rate_V"] == 0.0


def test_classify_beats_matches_manual_prior_correction():
    rng = np.random.default_rng(0)
    t = np.arange(BEAT_LEN) - 90.0
    shapes = {"N": np.exp(-0.5 * (t / 4) ** 2), "S": 0.8 * np.exp(-0.5 * ((t + 8) / 5) ** 2), "V": -1.2 * np.exp(-0.5 * (t / 12) ** 2)}
    y = np.array(rng.choice(["N", "S", "V"], 300, p=[0.6, 0.2, 0.2]))
    beats = np.array([shapes[c] + rng.normal(0, 0.03, BEAT_LEN) for c in y])
    rr = np.column_stack([np.where(y == "N", 0.85, 0.55), np.full(300, 0.85), np.full(300, 0.85), np.where(y == "N", 1.0, 0.65), np.ones(300)])
    pipe = partial(make_pipeline, "pca", 3, True, "rbf", 4.0, gamma_mult=1.0, probability=True, seed=0)().fit(np.hstack([beats, rr]), y)
    w = np.array([1.5, 0.3, 0.3])
    out = classify_beats(pipe, w, 0.5, beats, rr)
    np.testing.assert_allclose(out["proba"], prior_correct(pipe.predict_proba(np.hstack([beats, rr])), w))
    np.testing.assert_array_equal(out["flag"], (out["proba"][:, 1] + out["proba"][:, 2]) > 0.5)
    assert np.mean(out["label"] == y) > 0.9
