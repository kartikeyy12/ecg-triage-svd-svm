"""Tests for the edge-offset rule and the combined gate (src/ecg/gate_tuning.py)."""
import numpy as np

from ecg.beats import BEAT_LEN
from ecg.gate_tuning import (CombinedGate, GateData, edge_rule_reject_by_condition, edge_values, fit_final_gate, gate_oof_scores,
                             record_folds, search_edge_rule)


def _data(n_rec=12, per=60, seed=1):
    """Clean beats with a visible noise floor. 'em' shifts the LAST 20 samples (an edge-visible baseline step that is too
    small for the beat subspace to notice), 'ma' adds strong white noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(BEAT_LEN) - 90.0
    base = np.exp(-0.5 * (t / 5) ** 2) + 0.25 * np.exp(-0.5 * ((t - 70) / 18) ** 2)
    clean, classes, rec = [], [], []
    for r in range(n_rec):
        for _ in range(per):
            clean.append(base + rng.normal(0, 0.05, BEAT_LEN))
            classes.append("N")
            rec.append(r)
    clean, classes, rec = np.array(clean), np.array(classes), np.array(rec)
    noisy = {}
    for snr, a in ((12, 0.06), (0, 0.12)):
        em = clean.copy()
        em[:, -20:] += a * rng.choice([-1, 1], size=(len(em), 1))
        noisy[("em", snr)] = em
        noisy[("ma", snr)] = clean + rng.normal(0, a * 6, clean.shape)
    ect = clean[:30] * 0.9                                           # ectopic-like beats close to the normal template
    return GateData(np.vstack([clean, ect]), np.r_[classes, np.array(["V"] * 30)], np.r_[rec, np.arange(30) % n_rec], clean, rec, noisy)


def test_edge_values_picks_window_edges():
    b = np.zeros((2, BEAT_LEN))
    b[0, :15] = 0.3
    b[1, -15:] = -0.5
    np.testing.assert_allclose(edge_values(b), [0.3, 0.5])


def test_edge_rule_improves_detection_for_edge_visible_distortion_and_respects_budget():
    d = _data()
    folds = record_folds(d.rec_clean, 4, 0)
    oof = gate_oof_scores(d, ("N",), [10, 20], folds, np.random.default_rng(0))
    budgets = [(0.02, 0.0), (0.01, 0.01), (0.0, 0.02)]
    tab = search_edge_rule(oof, d, 20, "abs", budgets, 0.05)
    assert (tab.clean_false_reject <= 0.02 + 3.0 / len(d.eval_clean)).all()      # quantile ties allow a few beats of slack
    svd_only, edge_only = tab.iloc[0], tab.iloc[2]
    assert np.isinf(edge_only.svd_threshold) and np.isinf(svd_only.edge_threshold)
    assert edge_only.det_em > svd_only.det_em
    assert tab.J.max() >= svd_only.J
    by = edge_rule_reject_by_condition(oof, d, 20, "abs", float(tab.svd_threshold[1]), float(tab.edge_threshold[1]), 0.05)
    assert set(by.noise) == {"em", "ma"} and (by.n == len(d.eval_clean)).all()


def test_combined_gate_roundtrip_and_reasons(tmp_path):
    d = _data()
    g = fit_final_gate(d, ("N",), 10, "abs", 0.2, np.random.default_rng(0))
    cg = CombinedGate(g, edge_threshold=0.15, edge_samples=15)
    cg.save(tmp_path / "g.npz")
    again = CombinedGate.load(tmp_path / "g.npz")
    beats = d.noisy[("em", 0)]
    r = cg.reasons(beats)
    np.testing.assert_array_equal(again.is_artifact(beats), cg.is_artifact(beats))
    np.testing.assert_array_equal(cg.is_artifact(beats), r["svd"] | r["edge"])
    assert again.edge_threshold == 0.15 and again.gate.k == 10
    assert not CombinedGate(g, float("inf")).reasons(d.eval_clean[:5])["edge"].any()
