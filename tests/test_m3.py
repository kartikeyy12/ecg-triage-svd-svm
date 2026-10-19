import numpy as np
import pytest

from ecg.beats import segment_beats
from ecg.frontend import analyse_signal
from ecg.noise import add_noise_at_snr, snr_db
from ecg.quality import QualityGate, QualityParams, assess_beats, segment_quality
from test_m2 import FS, synth_ecg


def _fit_gate(seed=7, k=8):
    x, _ = synth_ecg(dur=120, seed=seed)
    fe = analyse_signal(2048 + 300 * x, FS)
    r, y = fe.r_peaks, fe.y
    train = r < 60 * FS
    beats, _ = segment_beats(y, r[train])
    g = QualityGate(k, "abs").fit(beats)
    g.threshold = 1.5 * float(g.score(beats).max())            # small training set: generous margin
    return g, y, r


def test_add_noise_hits_requested_snr_exactly():
    rng = np.random.default_rng(0)
    clean = np.sin(np.linspace(0, 200, 20000)) + 0.3 * rng.normal(size=20000)
    noise = rng.normal(size=5000) + 0.5                       # shorter than clean and with an offset
    for snr in (24, 6, 0, -6):
        noisy, scaled = add_noise_at_snr(clean, noise, snr, shift=123)
        assert snr_db(clean, scaled) == pytest.approx(snr, abs=1e-9)
        assert np.allclose(noisy - clean, scaled) and abs(scaled.mean()) < 1e-9


def test_gate_scores_separate_noise_and_roundtrip(tmp_path):
    g, y, r = _fit_gate()
    test = r >= 60 * FS
    beats, _ = segment_beats(y, r[test])
    rng = np.random.default_rng(1)
    noisy = beats + rng.normal(0, 0.5, beats.shape)
    assert g.score(noisy).mean() > 4 * g.score(beats).mean()
    assert (g.score(beats) > g.threshold).mean() < 0.1 and (g.score(noisy) > g.threshold).mean() > 0.9
    g.save(tmp_path / "g.npz", template_classes="N")
    g2 = QualityGate.load(tmp_path / "g.npz")
    assert g2.k == g.k and g2.score_type == "abs" and g2.threshold == pytest.approx(g.threshold)
    np.testing.assert_allclose(g2.score(noisy), g.score(noisy))
    rel = QualityGate(8, "rel").fit(beats)
    assert np.all(rel.score(noisy) > 0)
    with pytest.raises(RuntimeError):
        QualityGate(4).fit(beats).is_artifact(beats)
    with pytest.raises(ValueError):
        QualityGate(4, "bogus")


def test_assess_beats_svd_and_rule_flags():
    g, y, r = _fit_gate()
    y = y.copy()
    rng = np.random.default_rng(2)
    burst = slice(int(80 * FS), int(85 * FS))
    y[burst] += rng.normal(0, 0.8, burst.stop - burst.start)
    leads = np.zeros(len(y), dtype=bool)
    leads[int(100 * FS):int(102 * FS)] = True
    raw = np.full(len(y), 2000.0)
    raw[int(105 * FS):int(106 * FS)] = 4095.0
    y[int(110 * FS):int(112 * FS)] = 0.0                       # flat stretch
    r2 = np.sort(np.r_[r, r[r > 90 * FS][0] + int(0.1 * FS)])  # spurious extra peak 100 ms after a real one
    out = assess_beats(y, r2, FS, g, leads_off=leads, raw=raw)

    def flagged(key, lo, hi):
        m = (r2 > lo * FS) & (r2 < hi * FS)
        return out[key][m]

    assert flagged("flag_svd", 80.5, 84.5).mean() > 0.8
    assert flagged("flag_leads_off", 100.5, 101.5).all()
    assert flagged("flag_saturated", 105.4, 105.6).all() or flagged("flag_saturated", 105.0, 106.0).any()
    assert flagged("flag_flatline", 110.5, 111.5).all()
    spur = np.flatnonzero(np.diff(r2) < int(0.15 * FS))
    assert out["flag_rr"][spur].all() and out["flag_rr"][spur + 1].all()
    clean = (r2 > 62 * FS) & (r2 < 78 * FS) & ~out["flag_rr"]
    assert out["good"][clean].mean() > 0.9
    assert np.array_equal(out["good"], ~out["artifact"])
    assert "leads_off" in out["reason"][np.flatnonzero(out["flag_leads_off"])[0]]


def test_segment_quality_rules():
    fs = 360.0
    p = QualityParams()
    r, good = [], []
    for seg, (n, ng) in enumerate([(10, 8), (10, 6), (2, 2)]):
        r += [int(seg * 3600 + 100 + i * 300) for i in range(n)]
        good += [True] * ng + [False] * (n - ng)
    out = segment_quality(np.array(r), np.array(good), fs, n_samples=4 * 3600, params=p)
    assert list(out["n_beats"]) == [10, 10, 2, 0] and list(out["n_good"]) == [8, 6, 2, 0]
    assert list(out["readable"]) == [True, False, False, False]    # 80% ok; 60% bad; too few beats; no beats
    assert out["good_fraction"][0] == pytest.approx(0.8) and list(out["start_s"]) == [0, 10, 20, 30]
