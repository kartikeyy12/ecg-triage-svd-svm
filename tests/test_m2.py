import numpy as np
import pytest
import wfdb

from ecg.beats import BEAT_LEN, POST_SAMPLES, PRE_SAMPLES, rr_features, segment_beats
from ecg.frontend import analyse_signal
from ecg.mitdb import load_record
from ecg.preprocess import design_sos, mask_runs, normalise_by_median_r, preprocess
from ecg.qrs import match_peaks, pan_tompkins, score_detections

FS = 360.0


def synth_ecg(dur=60.0, hr=70.0, seed=0, noise=0.02, wander=0.4, mains=0.05, hrv=0.06, pvc_every=0):
    """Gaussian-sum ECG (P, Q, R, S, T) with RR variability, baseline wander and 50 Hz pickup."""
    rng = np.random.default_rng(seed)
    n = int(dur * FS)
    t = np.arange(n) / FS
    beat_t, cur = [], 0.6
    while cur < dur - 0.6:
        beat_t.append(cur)
        cur += max(0.35, rng.normal(60.0 / hr, hrv * 60.0 / hr))
    x = np.zeros(n)
    for k, bt in enumerate(beat_t):
        pvc = pvc_every and (k % pvc_every == pvc_every - 1)
        parts = ([(-0.18, 0.12, 0.025), (-0.03, -0.12, 0.010), (0.0, 1.0, 0.011), (0.03, -0.25, 0.012), (0.25, 0.30, 0.045)]
                 if not pvc else [(0.0, 1.6, 0.040), (0.20, -0.5, 0.060)])
        for off, amp, sd in parts:
            x += amp * np.exp(-0.5 * ((t - bt - off) / sd) ** 2)
    x += wander * np.sin(2 * np.pi * 0.25 * t) + 0.5 * wander * np.sin(2 * np.pi * 0.1 * t + 1)
    x += mains * np.sin(2 * np.pi * 50 * t) + rng.normal(0, noise, n)
    return x, np.round(np.array(beat_t) * FS).astype(int)


# ---- preprocessing ---------------------------------------------------------------------

def _gain(freq_hz):
    t = np.arange(int(20 * FS)) / FS
    x = np.sin(2 * np.pi * freq_hz * t)
    y = preprocess(x, FS)
    mid = slice(int(5 * FS), int(15 * FS))
    return np.sqrt(np.mean(y[mid] ** 2) / np.mean(x[mid] ** 2))


def test_filter_gains():
    assert 0.95 < _gain(10.0) < 1.05
    assert _gain(50.0) < 0.01          # mains removed (> 40 dB)
    assert _gain(0.1) < 0.05           # baseline wander removed
    assert _gain(100.0) < 0.01
    assert design_sos(FS).shape[1] == 6


def test_filter_is_zero_phase_and_removes_offset():
    t = np.arange(int(20 * FS)) / FS
    pulse = 2000 + 500 * np.exp(-0.5 * ((t - 10) / 0.02) ** 2)       # raw-ADC-like offset
    y = preprocess(pulse, FS)
    assert abs(np.argmax(y) - np.argmax(pulse)) <= 1                 # no peak shift
    assert abs(np.median(y)) < 5


def test_mask_runs_and_normalise():
    m = np.array([1, 1, 1, 0, 0, 1, 1, 0, 1], dtype=bool)
    assert mask_runs(m, 1) == [(0, 3), (5, 7), (8, 9)]
    assert mask_runs(m, 2) == [(0, 3), (5, 7)]
    y = np.zeros(100)
    y[[10, 40, 70]] = [2.0, -3.0, 4.0]
    yn, s = normalise_by_median_r(y, np.array([10, 40, 70]))
    assert s == 3.0 and yn[40] == -1.0
    with pytest.raises(ValueError):
        normalise_by_median_r(y, np.array([], dtype=int))


# ---- Pan-Tompkins on synthetic ECG -------------------------------------------------------

@pytest.mark.parametrize("hr,seed", [(55, 0), (75, 1), (110, 2)])
def test_pan_tompkins_synthetic(hr, seed):
    x, truth = synth_ecg(hr=hr, seed=seed)
    res = pan_tompkins(preprocess(x, FS), FS)
    s = score_detections(truth, res.r_peaks, FS)
    assert s["sensitivity"] >= 0.99 and s["ppv"] >= 0.99, s
    assert s["mean_abs_err_ms"] < 15


def test_pan_tompkins_is_scale_and_polarity_independent():
    x, truth = synth_ecg(seed=3)
    base = pan_tompkins(preprocess(x, FS), FS).r_peaks
    scaled = pan_tompkins(preprocess(1000.0 * x + 2000.0, FS), FS).r_peaks
    inverted = pan_tompkins(preprocess(-x, FS), FS).r_peaks
    assert np.array_equal(base, scaled)
    s = score_detections(truth, inverted, FS)
    assert s["sensitivity"] >= 0.98 and s["ppv"] >= 0.98


def test_pan_tompkins_with_wide_ectopic_beats_and_noise():
    x, truth = synth_ecg(dur=90, seed=4, pvc_every=7, noise=0.05)
    s = score_detections(truth, pan_tompkins(preprocess(x, FS), FS).r_peaks, FS)
    assert s["sensitivity"] >= 0.97 and s["ppv"] >= 0.97, s


def test_pan_tompkins_flat_and_short_input():
    assert len(pan_tompkins(np.zeros(100), FS).r_peaks) == 0
    assert len(pan_tompkins(np.zeros(int(30 * FS)), FS).r_peaks) == 0


def test_match_peaks_counts_and_tolerance():
    m = match_peaks(np.array([100, 500, 900]), np.array([104, 520, 1500]), tol=10)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 2, 2)
    assert list(m["errors_samples"]) == [4]
    # one detection can only match one reference
    m = match_peaks(np.array([100, 105]), np.array([102]), tol=10)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 0, 1)
    assert match_peaks(np.array([100]), np.array([110]), tol=10)["tp"] == 1
    assert match_peaks(np.array([100]), np.array([111]), tol=10)["tp"] == 0


# ---- beats and RR features ---------------------------------------------------------------

def test_segment_beats_window_content_and_edges():
    x = np.arange(2000, dtype=float)
    r = np.array([50, 300, 1000, 1990])            # first and last do not fit the window
    beats, kept = segment_beats(x, r)
    assert beats.shape == (2, BEAT_LEN) and BEAT_LEN == 234 and list(kept) == [1, 2]
    assert beats[0, PRE_SAMPLES] == 300 and beats[0, 0] == 300 - PRE_SAMPLES
    assert beats[1, -1] == 1000 + POST_SAMPLES - 1


def test_segment_beats_skips_unusable_and_nan():
    x = np.zeros(2000)
    usable = np.ones(2000, dtype=bool)
    usable[1000:1010] = False
    x[1500] = np.nan
    beats, kept = segment_beats(x, np.array([300, 1000, 1500, 1800]), usable=usable)
    assert list(kept) == [0, 3]


def test_rr_features_known_values():
    r = np.array([0, 360, 720, 1260, 1620])       # RR = 1.0, 1.0, 1.5, 1.0 s
    f = rr_features(r, 360.0, local_n=10)
    assert np.isnan(f["rr_prev"][0]) and np.isnan(f["rr_next"][-1])
    assert np.allclose(f["rr_prev"][1:], [1.0, 1.0, 1.5, 1.0])
    assert np.allclose(f["rr_next"][:-1], [1.0, 1.0, 1.5, 1.0])
    assert f["local_mean"][2] == pytest.approx(1.0)            # mean of RR 1.0, 1.0 (ends at rr_prev)
    assert f["local_mean"][3] == pytest.approx((1.0 + 1.0 + 1.5) / 3)
    assert f["local_mean"][4] == pytest.approx((1.0 + 1.0 + 1.5 + 1.0) / 4)
    assert f["ratio_next"][2] == pytest.approx(1.5 / 1.0)


def test_rr_features_nan_across_unusable_stretch():
    r = np.array([0, 360, 720, 1080])
    usable = np.ones(1100, dtype=bool)
    usable[400:500] = False
    f = rr_features(r, 360.0, usable=usable)
    assert np.isnan(f["rr_next"][1]) and np.isnan(f["rr_prev"][2])
    assert f["rr_next"][0] == pytest.approx(1.0) and f["rr_next"][2] == pytest.approx(1.0)


# ---- front end and MIT-BIH loader --------------------------------------------------------

def test_frontend_normalises_and_handles_gap():
    x, truth = synth_ecg(dur=60, seed=5)
    raw = 2048 + 300 * x                                   # ADC-like counts
    usable = np.ones(len(raw), dtype=bool)
    usable[int(25 * FS):int(27 * FS)] = False              # 2 s gap
    fe = analyse_signal(raw, FS, usable)
    assert fe.n_runs == 2 and np.isnan(fe.y[int(26 * FS)])
    assert not np.any((fe.r_peaks > 25 * FS) & (fe.r_peaks < 27 * FS))
    assert np.median(np.abs(fe.y[fe.r_peaks])) == pytest.approx(1.0)
    assert fe.scale > 0
    inside = truth[(truth < 24 * FS) | (truth > 28 * FS)]
    det = fe.r_peaks[(fe.r_peaks < 24 * FS) | (fe.r_peaks > 28 * FS)]
    s = score_detections(inside, det, FS)
    assert s["sensitivity"] >= 0.98 and s["ppv"] >= 0.98


def test_mitdb_loader_picks_mlii_by_name_and_beats_only(tmp_path):
    n = 3600
    t = np.arange(n) / FS
    mlii = np.sin(2 * np.pi * 1.0 * t)
    other = 5 + 0 * t
    wfdb.wrsamp("114", fs=360, units=["mV", "mV"], sig_name=["V5", "MLII"],
                p_signal=np.column_stack([other, mlii]), fmt=["212", "212"], write_dir=str(tmp_path))
    wfdb.wrann("114", "atr", np.array([100, 200, 300, 400, 500]), ["N", "+", "V", "~", "A"], write_dir=str(tmp_path))
    rec = load_record(tmp_path, "114")
    assert rec.channel == 1 and abs(rec.signal_mv.mean()) < 0.1          # MLII, not the V5 constant
    assert list(rec.ann_symbols) == ["N", "V", "A"] and list(rec.ann_classes) == ["N", "V", "S"]
    assert list(rec.ann_samples) == [100, 300, 500]
