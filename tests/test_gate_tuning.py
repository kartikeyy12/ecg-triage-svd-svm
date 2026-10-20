"""Tests for the distortion-label gate tuning (src/ecg/gate_tuning.py)."""
import numpy as np
import pytest

from ecg.beats import BEAT_LEN
from ecg.gate_tuning import (GateData, choose, distortion_table, gate_oof_scores, multik_scores, record_folds,
                             rel_distortion, scalar_features, scalar_feature_auc, tune_arm)
from ecg.quality import QualityGate
from ecg.svdpca import SVDPCA


def _synthetic(n_rec=12, per=60, seed=0):
    """Clean beats with record-specific shape offsets, noisy copies: 'ma' strong, 'em' moderate, 'bw' negligible."""
    rng = np.random.default_rng(seed)
    t = np.arange(BEAT_LEN) - 90.0
    base = np.exp(-0.5 * (t / 5) ** 2) + 0.25 * np.exp(-0.5 * ((t - 70) / 18) ** 2)
    clean, classes, rec = [], [], []
    for r in range(n_rec):
        shape = rng.normal(0, 0.03, BEAT_LEN).cumsum() * 0.05           # smooth record-specific morphology
        for _ in range(per):
            k = rng.choice(["N", "S", "V"], p=[0.8, 0.1, 0.1])
            b = base + shape + rng.normal(0, 0.01, BEAT_LEN)
            if k == "S":
                b = np.roll(b, -4) * 0.9
            if k == "V":
                b = -0.8 * np.exp(-0.5 * (t / 14) ** 2) + 0.1 * shape
            clean.append(b)
            classes.append(k)
            rec.append(r)
    clean, classes, rec = np.array(clean), np.array(classes), np.array(rec)
    sel = np.flatnonzero(classes == "N")
    eval_clean, rec_eval = clean[sel], rec[sel]
    noisy = {}
    for typ, amp in (("ma", 0.35), ("em", 0.12), ("bw", 0.005)):
        for snr in (12, 0):
            scale = amp * (3.0 if snr == 0 else 1.0)
            noisy[(typ, snr)] = eval_clean + rng.normal(0, scale, eval_clean.shape)
    return GateData(clean, classes, rec, eval_clean, rec_eval, noisy)


def test_multik_scores_match_quality_gate():
    d = _synthetic()
    tmpl = d.clean[d.classes == "N"]
    pca = SVDPCA(8).fit(tmpl)
    abs_, rel = multik_scores(d.noisy[("em", 0)], pca.mean_, pca.components_, [3, 5, 8])
    for j, k in enumerate((3, 5, 8)):
        np.testing.assert_allclose(abs_[:, j], QualityGate(k, "abs").fit(tmpl).score(d.noisy[("em", 0)]), atol=1e-8)
        np.testing.assert_allclose(rel[:, j], QualityGate(k, "rel").fit(tmpl).score(d.noisy[("em", 0)]), atol=1e-8)


def test_rel_distortion_and_scalar_features():
    c = np.tile(np.sin(np.linspace(0, 6, BEAT_LEN)), (4, 1))
    np.testing.assert_allclose(rel_distortion(c, c), 0.0)
    np.testing.assert_allclose(rel_distortion(1.1 * c, c), 0.1)
    f = scalar_features(np.zeros((3, BEAT_LEN)) + 0.4)
    np.testing.assert_allclose(f["edge_offset"], 0.4)
    np.testing.assert_allclose(f["hf_energy"], 0.0)
    np.testing.assert_allclose(f["peak_abs"], 0.4)


def test_record_folds_partition_records():
    rec = np.repeat(np.arange(10), 5)
    folds = record_folds(rec, 4, seed=1)
    allr = np.concatenate(folds)
    assert sorted(allr.tolist()) == list(range(10)) and len(folds) == 4
    with pytest.raises(ValueError):
        record_folds(rec, 11, seed=1)


def test_oof_scores_are_out_of_record_and_complete():
    d = _synthetic()
    folds = record_folds(d.rec_clean, 4, 0)
    oof = gate_oof_scores(d, ("N",), [10, 20], folds, np.random.default_rng(0))
    for st in ("abs", "rel"):
        assert not np.isnan(oof.eval[st]).any() and not np.isnan(oof.abn[st]).any()
        assert all(not np.isnan(v[st]).any() for v in oof.noisy.values())
    # a template that has seen the records (in-sample) fits them better than the out-of-record template does
    in_sample = QualityGate(20, "abs").fit(d.clean[d.classes == "N"]).score(d.eval_clean)
    assert oof.eval["abs"][:, 1].mean() > 1.05 * in_sample.mean()


def test_tune_arm_end_to_end_detects_strong_noise_and_respects_false_reject():
    d = _synthetic()
    folds = record_folds(d.rec_clean, 4, 0)
    taus = [0.2, 0.5]
    dt = distortion_table(d, taus)
    assert dt[dt.noise == "ma"].distortion_median.min() > dt[dt.noise == "bw"].distortion_median.max()
    oof, search, best, gate, reject = tune_arm(d, "N", ("N",), [5, 10, 20], taus, 0.2, folds, 0.05, np.random.default_rng(0))
    assert best.det_ma > 0.8 and best.J > 0.5
    assert best.clean_false_reject <= 0.06
    assert gate.threshold == pytest.approx(best.threshold) and gate.k == int(best.k)
    assert (reject[reject.noise == "ma"].detect_among_distorted.dropna() > 0.8).all()
    assert choose(search, 0.2).J >= search[np.isclose(search.tau, 0.2)].J.max() - 1e-12
    fa = scalar_feature_auc(d, 0.2)
    assert set(fa.feature) == {"edge_offset", "hf_energy", "peak_abs"} and fa[(fa.noise == "ma") & (fa.feature == "hf_energy")].auc.iloc[0] > 0.9
