import numpy as np
import pandas as pd
from types import SimpleNamespace

from ecg.edge import apply_edge_guard, distance_to_unusable_s

FS = 100.0


def make(y_nan=True):
    y = np.zeros(3000)
    if y_nan:
        y[1000:1100] = np.nan
    samples = [700, 850, 1050, 1250, 1500]
    b = pd.DataFrame({"beat": range(5), "sample": samples, "good": True,
                      "flag_svm": [False, True, False, False, False], "flag_base": True,
                      "flag": True, "flag_reason": ["baseline", "svm+baseline", "baseline", "baseline", "baseline"]})
    info = {"n_flag_svm": 1, "n_flag_base": 5, "n_flag_any": 5, "n_flag_both": 1}
    return {"beats": b, "info": info, "table": SimpleNamespace(fe=SimpleNamespace(y=y))}


def test_distance():
    y = np.zeros(300)
    y[100:110] = np.nan
    d = distance_to_unusable_s(y, [50, 99, 105, 120, 250], 100.0)
    assert np.allclose(d, [0.5, 0.01, 0.0, 0.11, 1.41])
    assert np.isinf(distance_to_unusable_s(np.zeros(10), [3], 100.0)).all()


def test_guard_suppresses_only_baseline_flags_near_unusable():
    a = apply_edge_guard(make(), FS, 2.0)
    b = a["beats"]
    assert list(b["near_unusable"]) == [False, True, True, True, False]
    assert list(b["flag_base"]) == [True, False, False, False, True]
    assert list(b["flag_svm"]) == [False, True, False, False, False]  # SVM flags untouched
    assert list(b["flag"]) == [True, True, False, False, True]
    assert list(b["flag_reason"]) == ["baseline", "svm", "", "", "baseline"]
    assert a["info"]["n_flag_base"] == 2 and a["info"]["n_flag_svm"] == 1
    assert a["info"]["n_flag_any"] == 3 and a["info"]["n_flag_both"] == 0
    assert a["info"]["edge_guard"] == {"guard_s": 2.0, "n_near_unusable": 3, "n_baseline_flags_suppressed": 3}


def test_no_unusable_samples_or_no_signal_or_zero_guard_changes_nothing():
    for a, g in ((make(y_nan=False), 2.0), (make(), 0.0)):
        before = a["beats"].copy()
        apply_edge_guard(a, FS, g)
        pd.testing.assert_frame_equal(a["beats"].drop(columns="near_unusable"), before)
        assert not a["beats"]["near_unusable"].any()
    a = make()
    a["table"] = None
    before = a["beats"].copy()
    apply_edge_guard(a, FS, 2.0)
    pd.testing.assert_frame_equal(a["beats"].drop(columns="near_unusable"), before)
