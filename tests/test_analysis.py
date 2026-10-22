"""Analysis stages on a synthetic ECG (no dataset needed): wiring, quality handling, flags, injection helpers."""
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ecg.analysis import NoUsableSignal, copy_table, extract_beats, judge_beats, analyse_recording
from ecg.baseline import self_validation
from ecg.beats import BEAT_LEN
from ecg.quality import QualityGate
from ecg.validation import choose_hosts, inject_ectopy, label_beats

FS = 360.0
CFG = {"preprocess": {"highpass_hz": 0.5, "lowpass_hz": 40.0, "notch_hz": 50.0, "filter_order": 4},
       "pan_tompkins": {}, "rr_features": {"local_mean_beats": 10}, "quality": {},
       "baseline": {"calibration_seconds": 60, "fit_seconds": 40, "holdout_seconds": 20, "t_base": None}}


def _g(t, mu, sd, a):
    return a * np.exp(-0.5 * ((t - mu) / sd) ** 2)


def synth(seconds=150.0, bpm=75.0, seed=0, ectopic_beats=(), leads_off=None):
    """Raw-ADC-like synthetic ECG; ectopic_beats = beat numbers replaced by a wide inverted complex."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    t = np.arange(n) / FS
    mv = np.zeros(n)
    rr = 60.0 / bpm
    centres = np.arange(1.0, seconds - 1.0, rr)
    for i, c in enumerate(centres):
        w = (t > c - 0.5) & (t < c + 0.6)
        tt = t[w] - c
        if i in ectopic_beats:
            mv[w] += _g(tt, 0.0, 0.045, -1.1) + _g(tt, 0.22, 0.07, 0.4)
        else:
            mv[w] += _g(tt, -0.16, 0.025, 0.12) + _g(tt, 0.0, 0.011, 1.0) + _g(tt, 0.25, 0.045, 0.25)
    mv += 0.4 * np.sin(2 * np.pi * 0.3 * t) + 0.03 * np.sin(2 * np.pi * 50 * t) + rng.normal(0, 0.012, n)
    lo = np.zeros(n, dtype=bool)
    if leads_off is not None:
        lo[int(leads_off[0] * FS): int(leads_off[1] * FS)] = True
    x = np.clip(2048 + 124 * mv, 0, 4095)
    x[lo] = 4095
    return SimpleNamespace(fs=FS, x=x, valid=np.ones(n, bool), leads_off=lo, duration_s=seconds), centres


def _bundle(seed=1):
    """Toy bundle: permissive gate refitted on clean synthetic beats, logistic model on record-normalised beats + RR."""
    rec, _ = synth(150, seed=seed)
    loose = QualityGate(10, "abs", np.inf).fit(np.random.default_rng(0).normal(size=(40, BEAT_LEN)))
    tab = extract_beats(rec.x, FS, loose, CFG)
    good = np.isfinite(tab.beats).all(axis=1)
    gate = QualityGate(10, "abs").fit(tab.beats[good])
    s = gate.score(tab.beats[good])
    # synthetic normal beats score ~0.1-0.2 and wide ectopic complexes ~6.7; a threshold of 10 keeps ectopic beats (as the real
    # gate mostly does) and still rejects absurd waveforms
    gate.threshold = 10.0
    med = np.median(tab.beats[good], axis=0)
    rng = np.random.default_rng(3)
    t = np.arange(BEAT_LEN) - 90.0
    Xn = tab.beats[good] - med
    rrn = np.nan_to_num(tab.rr[good], nan=0.8)
    v = _g(t, 0, 16, -1.1) + _g(t, 80, 25, 0.4) - med
    Xv = v + rng.normal(0, 0.03, (len(Xn), BEAT_LEN))
    rrv = np.column_stack([np.full(len(Xn), 0.55), np.full(len(Xn), 1.0), np.full(len(Xn), 0.8), np.full(len(Xn), 0.69), np.full(len(Xn), 1.25)])
    X = np.vstack([np.hstack([Xn, rrn]), np.hstack([Xv, rrv])])
    y = np.r_[np.zeros(len(Xn), int), 2 * np.ones(len(Xv), int)]
    # include a few S-like rows so the classifier has all three classes
    Xs = Xn[:15] + 0.2 * np.sin(np.arange(BEAT_LEN) / 9.0)
    X = np.vstack([X, np.hstack([Xs, rrn[:15] * 0.8])])
    y = np.r_[y, np.ones(15, int)]
    pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=500, C=1.0))]).fit(X, np.array(["N", "S", "V"])[y])
    return {"pipeline": pipe, "classes": ["N", "S", "V"], "t_svm": 0.5, "prior_weights": [1.0, 1.0, 1.0],
            "quality_gate": gate, "quality_gate_note": "toy gate"}


@pytest.fixture(scope="module")
def bundle():
    return _bundle()


def test_extract_beats_clean_signal(bundle):
    rec, centres = synth(120, seed=2)
    tab = extract_beats(rec.x, FS, bundle["quality_gate"], CFG)
    assert abs(len(tab.r) - len(centres)) <= 2
    assert tab.good.mean() > 0.9 and tab.beats.shape == (len(tab.r), BEAT_LEN) and tab.rr.shape == (len(tab.r), 5)
    assert np.isnan(tab.rr[0, 0]) and np.isfinite(tab.rr[5]).all()


def test_leads_off_stretch_is_not_good_and_segment_unreadable(bundle):
    rec, _ = synth(120, seed=3, leads_off=(50.0, 57.0))
    res = analyse_recording(rec, bundle, CFG)
    b, seg = res["beats"], res["segments"]
    inside = (b.time_s > 50.5) & (b.time_s < 56.5)
    assert not inside.any() or not b.good[inside].any()
    assert b.good[(b.time_s < 45) | (b.time_s > 65)].mean() > 0.9
    assert not seg.readable[5] and seg.readable[2]            # segment 5 = 50-60 s: only 30% of its samples are usable
    assert seg.coverage[5] < 0.5 and seg.coverage[2] == 1.0 and seg.readable_beats[5]   # the beat-based rule alone would pass it
    assert (b.svm_class[~b.good] == "artifact").all() and not b.flag[~b.good].any()


def test_end_to_end_flags_injected_ectopic_beats_and_few_normals(bundle):
    ect = {95, 100, 106, 112, 118, 124, 130, 136}           # beats after the 60 s calibration window
    rec, centres = synth(150, seed=4, ectopic_beats=ect)
    res = analyse_recording(rec, bundle, CFG)
    b, info = res["beats"], res["info"]
    assert info["baseline"]["available"] and info["n_good"] >= 0.9 * info["n_detected"]
    ect_t = np.array([centres[i] for i in ect])
    is_ect = np.array([np.min(np.abs(ect_t - t)) < 0.1 for t in b.time_s])
    post = b.good & (b.time_s > 60)
    near = np.array([np.min(np.abs(ect_t - t)) < 1.0 for t in b.time_s])      # ectopic beat or its direct neighbours
    assert is_ect.sum() >= 6
    assert b.flag[is_ect & post].mean() >= 0.8
    assert b.flag[~near & post & b.judged].mean() <= 0.06
    # the zero-phase filter rings before a wide complex, which makes the preceding beat deviate too (seen here, so documented)
    assert b.flag_base[near & ~is_ect & post].any()
    assert set(b.flag_reason.unique()) <= {"", "svm", "baseline", "svm+baseline"}
    assert b.flag_base[b.in_calibration].mean() <= 0.10        # cross-fitted calibration scores
    assert (b.flag == (b.flag_svm | b.flag_base)).all()
    assert info["n_flag_any"] == int(b.flag.sum())


def test_short_recording_has_no_baseline_but_svm_still_runs(bundle):
    rec, _ = synth(20, seed=5)                                # ~25 beats, fewer than min_beats (30)
    res = analyse_recording(rec, bundle, CFG)
    assert not res["baseline"]["available"] and "need" in res["baseline"]["reason"]
    assert not res["beats"].flag_base.any() and res["beats"].base_dev.isna().all()
    assert res["beats"].p_abnormal.notna().sum() > 15


def test_flat_signal_raises_no_usable_signal(bundle):
    with pytest.raises(NoUsableSignal):
        extract_beats(np.full(int(20 * FS), 2048.0), FS, bundle["quality_gate"], CFG)


def test_label_beats_and_choose_hosts():
    ann = np.array([100, 460, 820, 1180])
    cls = np.array(["N", "V", "N", "S"])
    lab = label_beats(np.array([103, 455, 700, 1190, 2000]), ann, cls, 20)
    assert list(lab) == ["N", "V", "unmatched", "S", "unmatched"]
    rng = np.random.default_rng(0)
    el = np.ones(200, bool)
    el[:50] = False
    h = choose_hosts(el, 12, rng, min_gap=5)
    assert len(h) == 12 and (h >= 50).all() and (np.diff(h) > 5).all()
    assert len(choose_hosts(np.zeros(10, bool), 3, rng)) == 0


def test_inject_ectopy_changes_only_hosts_and_reapplies_gate(bundle):
    rec, _ = synth(100, seed=6)
    gate = bundle["quality_gate"]
    tab = extract_beats(rec.x, FS, gate, CFG)
    rng = np.random.default_rng(1)
    idx = choose_hosts(tab.good & (tab.r / FS > 60), 4, rng)
    t = np.arange(BEAT_LEN) - 90.0
    pool = np.vstack([_g(t, 0, 16, -1.1) + _g(t, 80, 25, 0.4), np.full(BEAT_LEN, 50.0)])   # 2nd row: absurd, gate must reject it
    pool_rr = np.tile([0.5, 1.0, 0.8, 0.6, 1.2], (2, 1))
    before = copy_table(tab)
    new, rej, pick = inject_ectopy(tab, idx, pool, pool_rr, gate, rng, use_pool_rr=True)
    np.testing.assert_array_equal(tab.beats, before.beats)               # input untouched
    other = np.setdiff1d(np.arange(len(tab.r)), idx)
    np.testing.assert_array_equal(new.beats[other], tab.beats[other])
    np.testing.assert_allclose(new.beats[idx], pool[pick])
    assert (rej == (pick == 1)).all() and (new.good[idx] == ~rej).all()
    np.testing.assert_allclose(new.rr[idx], pool_rr[pick])
    same_rr, _, _ = inject_ectopy(tab, idx, pool, pool_rr, gate, np.random.default_rng(1), use_pool_rr=False)
    np.testing.assert_allclose(same_rr.rr[idx], tab.rr[idx])


def test_self_validation_holdout_mask_restricts_to_selected_beats():
    t = np.arange(120) * 0.75
    rng = np.random.default_rng(0)
    base = np.exp(-0.5 * ((np.arange(BEAT_LEN) - 90.0) / 5) ** 2)
    beats = base + rng.normal(0, 0.03, (120, BEAT_LEN))
    beats[60:64] = -base + rng.normal(0, 0.03, (4, BEAT_LEN))     # four odd beats inside the 40-60 s holdout
    good = np.ones(120, bool)
    all_hold = self_validation(beats, t, good)
    normal_only = np.ones(120, bool)
    normal_only[60:64] = False
    sel = self_validation(beats, t, good, holdout_good=normal_only)
    assert all_hold["n_flagged"] >= 4 and sel["n_holdout"] == all_hold["n_holdout"] - 4
    assert sel["n_flagged"] <= all_hold["n_flagged"] - 4 + 1


# ---- baseline tuning core --------------------------------------------------------------------------------------------

def _sim(bundle, name, seed):
    from ecg.baseline_tuning import SimRecord
    rec, centres = synth(150, seed=seed)
    tab = extract_beats(rec.x, FS, bundle["quality_gate"], CFG)
    labels = label_beats(tab.r, np.round(centres * FS).astype(int), np.full(len(centres), "N"), 54)
    return SimRecord(name, tab, labels)


def test_baseline_tuning_core_on_synthetic_sims(bundle):
    from ecg.baseline import BaselineParams
    from ecg.baseline_tuning import choose_params, evaluate_params, param_grid, precompute_injections
    sims = [_sim(bundle, "a", 11), _sim(bundle, "b", 12)]
    t = np.arange(BEAT_LEN) - 90.0
    pool = np.vstack([_g(t, 0, 16, -1.1) + _g(t, 80, 25, 0.4) + np.random.default_rng(i).normal(0, 0.03, BEAT_LEN) for i in range(6)])
    pool_rr = np.tile([0.55, 1.0, 0.8, 0.69, 1.25], (6, 1))
    inj = precompute_injections(sims, pool, pool_rr, bundle["quality_gate"], reps=2, fraction=0.08, cal_s=60.0, seed=5)
    assert set(inj) == {("a", 0), ("a", 1), ("b", 0), ("b", 1)}
    inj2 = precompute_injections(sims, pool, pool_rr, bundle["quality_gate"], reps=2, fraction=0.08, cal_s=60.0, seed=5)
    np.testing.assert_array_equal(inj[("a", 1)]["hosts"], inj2[("a", 1)]["hosts"])        # reproducible
    assert (sims[0].tab.r[inj[("a", 0)]["hosts"]] / FS >= 60.0).all()                       # never inside the calibration window
    grid = param_grid(BaselineParams())
    assert len(grid) == 12 and {(g.k, g.n_mahal) for g in grid} == {(2, 2), (3, 3), (5, 5)}
    rows = [evaluate_params(sims, inj, bundle, CFG, g, 60.0) for g in grid[:3]]
    for r in rows:
        assert r["n_injected"] == sum(len(v["hosts"]) for v in inj.values()) and r["n_normal_beats"] > 100
        assert r["sens_overall"] >= 0.9 and r["fp_rate"] <= 0.12
    best, why = choose_params(rows, fp_budget=0.5)
    assert best in rows and "highest overall sensitivity" in why
    best2, why2 = choose_params(rows, fp_budget=-1.0)
    assert "lowest false-flag rate" in why2
