import json
from pathlib import Path

import pytest

from ecg.modelcard import build_model_card, load_results

ROOT = Path(__file__).resolve().parents[1]


def fake_results():
    cls = lambda se, ppv, f1, n: {"se": se, "ppv": ppv, "f1": f1, "support": n}
    return {"m4_train": {
        "ds1_beats": 100, "ds2_beats": 90, "t_svm": 0.43,
        "hyperparameters": {"n_components": 2, "rbf_C": 4.0, "rbf_gamma_mult": 2.0},
        "train_subsample": {"n": 30, "N": 10, "S": 10, "V": 10},
        "ds1_out_of_fold": {"macro_f1": 0.5},
        "ds2_test": {"macro_f1": 0.6, "N": cls(0.91, 0.92, 0.93, 60), "S": cls(0.11, 0.12, 0.13, 10), "V": cls(0.71, 0.72, 0.73, 20)},
        "abnormal_flag_ds2_test": {"se": 0.7, "ppv": 0.71, "specificity": 0.96, "tp": 7, "fp": 3, "fn": 2},
    }}


def test_card_numbers_come_from_results():
    c = build_model_card(fake_results())
    assert c["table"]["rows"][1] == ["S (supraventricular)", "0.110", "0.120", "0.130", "10"]
    text = " ".join(c["lines"] + c["notes"])
    assert "sensitivity 0.700" in text and "0.600 on DS2" in text and "0.500 on DS1" in text and "P(S) + P(V) > 0.43" in text
    assert "diagnosis" not in text.lower() and "detects disease" not in text.lower()


@pytest.mark.parametrize("bad", [None, {}, {"m4_train": {}}])
def test_missing_keys_give_none(bad):
    assert build_model_card(bad) is None


def test_real_results_json_if_present():
    res = load_results(ROOT / "results" / "results.json")
    if res is None:
        pytest.skip("results/results.json not present")
    c = build_model_card(res)
    assert c is not None
    s = res["m4_train"]
    assert c["table"]["rows"][0][1] == f"{s['ds2_test']['N']['se']:.3f}"
    assert f"{s['abnormal_flag_ds2_test']['se']:.3f}" in c["lines"][2]
