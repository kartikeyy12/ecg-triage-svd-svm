import numpy as np
import pandas as pd
import pytest

from ecg.hrv import hrv_metrics, nn_intervals

FS = 1000.0  # 1 sample = 1 ms, so intervals are exact


def make_beats(intervals_ms, **over):
    samp = np.concatenate([[1000], 1000 + np.cumsum(intervals_ms)]).astype(int)
    n = len(samp)
    df = pd.DataFrame({"beat": np.arange(n), "sample": samp, "good": True, "svm_class": "N", "flag": False})
    for k, v in over.items():
        df[k] = v
    return df


def ref_metrics(nn):
    nn = np.asarray(nn, float)
    d = np.diff(nn)
    return 60000 / nn.mean(), nn.std(ddof=1), np.sqrt(np.mean(d ** 2)), 100 * np.mean(np.abs(d) > 50)


def test_alternating_800_850_exact():
    iv = [800, 850] * 5
    m = hrv_metrics(nn_intervals(make_beats(iv), FS), min_nn=5)
    assert m["ok"] and m["n_nn"] == 10 and m["n_successive"] == 9
    assert m["mean_hr_bpm"] == pytest.approx(60000 / 825)
    assert m["sdnn_ms"] == pytest.approx(np.sqrt(10 * 25 ** 2 / 9))
    assert m["rmssd_ms"] == pytest.approx(50.0)
    assert m["pnn50_pct"] == 0.0  # |d| = 50 is not > 50


def test_alternating_800_860_pnn50_100():
    m = hrv_metrics(nn_intervals(make_beats([800, 860] * 5), FS), min_nn=5)
    assert m["rmssd_ms"] == pytest.approx(60.0) and m["pnn50_pct"] == 100.0


def test_matches_plain_numpy_reference_on_random_intervals():
    rng = np.random.default_rng(0)
    iv = np.round(rng.normal(850, 60, 200)).astype(int)
    m = hrv_metrics(nn_intervals(make_beats(iv), FS))
    hr, sd, rm, pn = ref_metrics(iv)
    assert (m["mean_hr_bpm"], m["sdnn_ms"], m["rmssd_ms"], m["pnn50_pct"]) == pytest.approx((hr, sd, rm, pn))


def test_flagged_beat_breaks_adjacency():
    iv = [800, 850] * 6  # 12 intervals, 13 beats
    df = make_beats(iv)
    df.loc[6, "flag"] = True  # intervals 5 and 6 touch beat 6
    nn = nn_intervals(df, FS)
    assert len(nn["nn_ms"]) == 10
    m = hrv_metrics(nn, min_nn=5)
    assert m["n_successive"] == 8  # no difference across the dropped intervals
    keep = [i for i in range(12) if i not in (5, 6)]
    d = np.array([iv[b] - iv[a] for a, b in zip(keep[:-1], keep[1:]) if b == a + 1])
    assert m["rmssd_ms"] == pytest.approx(np.sqrt(np.mean(d ** 2)))


@pytest.mark.parametrize("col,val", [("svm_class", "S"), ("svm_class", "V"), ("svm_class", "not judged"),
                                     ("svm_class", "artifact"), ("good", False)])
def test_excluded_beats(col, val):
    df = make_beats([800] * 10)
    df.loc[4, col] = val
    assert len(nn_intervals(df, FS)["nn_ms"]) == 8


def test_implausible_interval_and_missing_beat_index_excluded():
    df = make_beats([800, 800, 4000, 800, 800])  # 4000 ms > rr_max
    assert len(nn_intervals(df, FS)["nn_ms"]) == 4
    df2 = make_beats([800] * 6).drop(index=3).reset_index(drop=True)  # beat index jumps 2 -> 4
    df2["beat"] = [0, 1, 2, 4, 5, 6]
    assert len(nn_intervals(df2, FS)["nn_ms"]) == 4  # intervals 0-1,1-2,4-5,5-6 survive; 2-4 does not


def test_too_few_nn_gives_not_ok():
    m = hrv_metrics(nn_intervals(make_beats([800] * 10), FS), min_nn=30)
    assert not m["ok"] and m["mean_hr_bpm"] is None and "NN" in m["reason"]


def test_min_max_hr_not_dominated_by_one_outlier_interval():
    iv = [1000] * 29 + [2000] + [1000] * 29 + [500] * 60 + [1000] * 30  # one 2 s interval inside the first window
    m = hrv_metrics(nn_intervals(make_beats(iv), FS), min_nn=10)
    assert m["hr_min_bpm"] > 55.0  # a single-interval minimum would be 30 bpm
    assert 115.0 < m["hr_max_bpm"] <= 120.0  # window averages, block of 500 ms intervals straddles a window edge
    assert m["n_hr_windows"] >= 3


def test_empty_and_single_beat_tables():
    assert len(nn_intervals(make_beats([800]).iloc[:1], FS)["nn_ms"]) == 0
    assert not hrv_metrics(nn_intervals(make_beats([800]).iloc[:1], FS))["ok"]
