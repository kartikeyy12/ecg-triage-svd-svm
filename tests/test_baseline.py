"""Personal baseline: synthetic beats only (no dataset needed)."""
import numpy as np
import pytest

from ecg.baseline import BaselineParams, PersonalBaseline, self_validation, window_mask
from ecg.beats import BEAT_LEN

T = np.arange(BEAT_LEN) - 90.0


def _normal(n, seed, noise=0.03):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        amp = rng.normal(1.0, 0.04)
        b = amp * np.exp(-0.5 * (T / 4.0) ** 2) + 0.25 * np.exp(-0.5 * ((T - 60) / 14.0) ** 2)
        out.append(b + rng.normal(0, noise, BEAT_LEN))
    return np.array(out)


def _ectopic(n, seed):
    rng = np.random.default_rng(seed)
    b = -0.9 * np.exp(-0.5 * (T / 11.0) ** 2) + 0.35 * np.exp(-0.5 * ((T - 55) / 18.0) ** 2)
    return b + rng.normal(0, 0.03, (n, BEAT_LEN))


def test_params_from_cfg_ignores_unknown_and_null_keys():
    p = BaselineParams.from_cfg({"baseline": {"k": 4, "t_base": None, "calibration_seconds": 60, "margin": None}})
    assert p.k == 4 and p.margin == 1.5
    assert BaselineParams.from_cfg(None).k == 3


def test_flags_ectopic_shape_but_few_clean_beats():
    bl = PersonalBaseline().fit(_normal(70, 0))
    assert bl.t_base >= bl.p.t_floor and len(bl.calibration_dev_) == 70
    clean = bl.flag(_normal(400, 1))
    ect = bl.flag(_ectopic(40, 2))
    assert clean.mean() <= 0.10
    assert ect.mean() >= 0.95


def test_false_flag_rate_is_low_across_seeds():
    rates = [PersonalBaseline().fit(_normal(47, s)).flag(_normal(300, 100 + s)).mean() for s in range(10)]
    assert np.mean(rates) <= 0.08 and max(rates) <= 0.20


def test_scores_have_expected_keys_and_dev_is_max_of_z():
    bl = PersonalBaseline().fit(_normal(60, 3))
    s = bl.scores(_normal(20, 4))
    assert set(s) == {"recon", "mahal", "z_recon", "z_mahal", "dev"}
    np.testing.assert_allclose(s["dev"], np.maximum(s["z_recon"], s["z_mahal"]))


def test_too_few_beats_raises_and_unfitted_scores_raise():
    with pytest.raises(ValueError):
        PersonalBaseline().fit(_normal(10, 0))
    with pytest.raises(RuntimeError):
        PersonalBaseline().scores(_normal(3, 0))


def test_fixed_threshold_is_used():
    bl = PersonalBaseline(t_base=7.5).fit(_normal(50, 5))
    assert bl.t_base == 7.5 and bl.summary()["fixed_threshold"]


def test_window_mask_and_self_validation():
    n = 160
    t = np.arange(n) * 0.75                       # 80 bpm-ish, 120 s
    beats = _normal(n, 6)
    good = np.ones(n, bool)
    good[5] = False
    m = window_mask(t, good, 0.0, 40.0)
    assert m.sum() == int(np.sum(t < 40.0)) - 1 and not m[5]
    res = self_validation(beats, t, good, fit_s=40.0, holdout_s=20.0)
    assert res["ok"] and res["n_fit"] == m.sum() and res["n_holdout"] == int(np.sum((t >= 40) & (t < 60)))
    assert res["fp_per_hour"] == pytest.approx(res["n_flagged"] / 20.0 * 3600.0)
    beats[55:60] = _ectopic(5, 7)                 # ectopic beats inside the holdout window must show up as flags
    res2 = self_validation(beats, t, good, fit_s=40.0, holdout_s=20.0)
    assert res2["n_flagged"] >= res["n_flagged"] + 4
    short = self_validation(beats[:20], t[:20], good[:20])
    assert not short["ok"] and "reason" in short
