import joblib
import numpy as np
import pytest

from ecg.beats import BEAT_LEN
from ecg.features import FeatureExtractor, KINDS, RR_COLS, n_features_out, wavelet_band_powers
from ecg.metrics import aami_report, binary_report
from ecg.modeling import group_folds, make_pipeline, oof_predict, subsample_mask


def synth_beats(n_per_rec=120, recs=("a", "b", "c", "d"), seed=0):
    """Three easily separable beat shapes (N narrow, S narrow + short RR, V wide inverted) over several records."""
    rng = np.random.default_rng(seed)
    t = np.arange(BEAT_LEN) - 90.0
    shapes = {"N": np.exp(-0.5 * (t / 4) ** 2), "S": 0.8 * np.exp(-0.5 * (t / 4) ** 2),
              "V": -1.4 * np.exp(-0.5 * (t / 12) ** 2) + 0.4 * np.exp(-0.5 * ((t - 60) / 20) ** 2)}
    rr_prev = {"N": 0.85, "S": 0.55, "V": 0.6}
    X, RR, Y, REC = [], [], [], []
    for r in recs:
        for _ in range(n_per_rec):
            c = rng.choice(["N", "S", "V"], p=[0.8, 0.1, 0.1])
            X.append(shapes[c] + rng.normal(0, 0.03, BEAT_LEN))
            rp = rr_prev[c] * rng.normal(1, 0.03)
            RR.append([rp, 0.85, 0.85, rp / 0.85, 1.0])
            Y.append(c)
            REC.append(r)
    return np.array(X), np.array(RR), np.array(Y), np.array(REC)


def design(X, RR):
    return np.hstack([X, RR])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("use_rr", [True, False])
def test_feature_extractor_shapes(kind, use_rr):
    X, RR, _, _ = synth_beats()
    fe = FeatureExtractor(kind, 12, use_rr).fit(design(X, RR))
    F = fe.transform(design(X, RR))
    assert F.shape == (len(X), n_features_out(kind, 12, use_rr))
    if use_rr:
        np.testing.assert_allclose(F[:, -len(RR_COLS):], RR)
    if kind == "raw":
        np.testing.assert_allclose(F[:, :BEAT_LEN], X)


def test_feature_extractor_learns_basis_from_fit_data_only():
    X, RR, _, rec = synth_beats()
    A = design(X, RR)
    fe = FeatureExtractor("pca", 5, True).fit(A[rec == "a"])
    ref = FeatureExtractor("pca", 5, True).fit(A[rec == "a"])
    np.testing.assert_allclose(fe.proj_.components_, ref.proj_.components_)
    fe_b = FeatureExtractor("pca", 5, True).fit(A[rec == "b"])
    assert not np.allclose(fe.proj_.mean_, fe_b.proj_.mean_)       # a different fit set gives a different basis
    with pytest.raises(ValueError):
        FeatureExtractor("bogus").fit(A)


def test_wavelet_band_powers_shape_and_energy_ordering():
    t = np.arange(BEAT_LEN)
    slow = np.sin(2 * np.pi * t / 117)[None]
    fast = np.sin(2 * np.pi * t / 6)[None]
    ws, wf = wavelet_band_powers(slow)[0], wavelet_band_powers(fast)[0]
    assert ws.shape == (5,) and np.argmax(ws) == 0 and np.argmax(wf) > 1   # coarse band vs fine bands


def test_aami_report_known_confusion():
    y_true = np.array(["N"] * 6 + ["S"] * 2 + ["V"] * 2)
    y_pred = np.array(["N", "N", "N", "N", "S", "V", "S", "N", "V", "V"])
    r = aami_report(y_true, y_pred)
    assert r["confusion"].tolist() == [[4, 1, 1], [1, 1, 0], [0, 0, 2]]
    assert r["N"]["se"] == pytest.approx(4 / 6) and r["N"]["ppv"] == pytest.approx(4 / 5)
    assert r["S"]["se"] == pytest.approx(1 / 2) and r["S"]["ppv"] == pytest.approx(1 / 2)
    assert r["V"]["se"] == 1.0 and r["V"]["ppv"] == pytest.approx(2 / 3)
    assert r["accuracy"] == pytest.approx(0.7)
    assert r["macro_f1"] == pytest.approx(np.mean([r[c]["f1"] for c in "NSV"]))
    b = r["abnormal"]                                          # truth S/V = 4; flagged S/V = 5; both = 3
    assert (b["tp"], b["fp"], b["fn"], b["tn"]) == (3, 2, 1, 4)
    assert binary_report(np.array([1, 0]), np.array([1, 1]))["ppv"] == 0.5


def test_subsample_and_group_folds():
    X, RR, y, rec = synth_beats(n_per_rec=400)
    mask = subsample_mask(y, rec, 50, np.random.default_rng(0))
    assert mask[y != "N"].all()
    for r in np.unique(rec):
        assert ((y == "N") & (rec == r) & mask).sum() == 50
    for tr, te in group_folds(rec, 4):
        assert not set(rec[tr]) & set(rec[te])                 # whole records are held out


def test_oof_pipeline_and_bundle_roundtrip(tmp_path):
    X, RR, y, rec = synth_beats(n_per_rec=150)
    A = design(X, RR)
    mask = subsample_mask(y, rec, 80, np.random.default_rng(0))
    factory = lambda: make_pipeline("pca", 6, True, "rbf", 4.0, 1.0, probability=True)  # noqa: E731
    pred, proba = oof_predict(factory, A, y, rec, mask, 4, proba=True)
    assert pred.shape == y.shape and not np.isnan(proba).any()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    assert aami_report(y, pred)["macro_f1"] > 0.9
    pipe = factory().fit(A[mask], y[mask])
    assert list(pipe.classes_) == ["N", "S", "V"]
    joblib.dump({"pipeline": pipe, "t_svm": 0.5}, tmp_path / "p.joblib")
    again = joblib.load(tmp_path / "p.joblib")["pipeline"]
    np.testing.assert_array_equal(again.predict(A), pipe.predict(A))
    lin = make_pipeline("tsvd", 6, False, "linear", 0.1).fit(A[mask], y[mask])
    assert lin.predict(A[:5]).shape == (5,)
