import numpy as np
import pandas as pd
import pytest

from ecg.triage import RR_CV_REFERENCE, rank_segments

FS = 1000.0


def make(seg_specs):
    """seg_specs: list of dicts(start, rr_ms list, p {beat: p_abnormal}, base {beat: bool}, gf, readable)."""
    rows, segs, b0 = [], [], 0
    for si, sp in enumerate(seg_specs):
        t = sp["start"] * 1000
        for k, rr in enumerate([0] + list(sp["rr"])):
            t += rr
            p = sp.get("p", {}).get(k, 0.0)
            fb = bool(sp.get("base", {}).get(k, False))
            rows.append({"beat": b0, "sample": int(t), "good": sp.get("good", True), "segment": si,
                         "p_S": p * 0.4, "p_V": p * 0.6, "flag_svm": p > 0.43, "flag_base": fb,
                         "flag": (p > 0.43) or fb})
            b0 += 1
        segs.append({"segment": si, "start_s": sp["start"], "good_fraction": sp.get("gf", 1.0), "coverage": 1.0,
                     "readable": sp.get("readable", True)})
    return pd.DataFrame(rows), pd.DataFrame(segs)


def test_flagged_segment_ranks_first_and_unreadable_is_excluded():
    b, s = make([
        {"start": 0, "rr": [800] * 10},
        {"start": 10, "rr": [800] * 10, "p": {3: 0.9, 4: 0.8}},
        {"start": 20, "rr": [800] * 10, "p": {1: 1.0, 2: 1.0, 3: 1.0}, "readable": False},
        {"start": 30, "rr": [800] * 10, "base": {5: True}},
    ])
    r = rank_segments(b, s, FS, 5.0, top_k=5)
    assert list(r["segment"]) == [1, 3, 0]  # segment 2 unreadable -> absent
    assert list(r["rank"]) == [1, 2, 3]
    assert r.loc[0, "n_flag_svm"] == 2 and r.loc[1, "n_flag_base"] == 1
    assert r.loc[0, "suspicion"] == pytest.approx(1.7) and r.loc[1, "suspicion"] == pytest.approx(1.0)
    assert r.loc[2, "reason"] == "no flagged beats" and r.loc[2, "suspicion"] == 0.0


def test_top_k_and_quality_factor_and_irregularity():
    segs = [{"start": 10 * i, "rr": [800] * 10, "p": {2: 0.5}} for i in range(8)]
    segs[3]["gf"] = 0.8  # quality 0.8 -> 0.4
    segs[5]["rr"] = [600, 1000] * 5  # irregular
    b, s = make(segs)
    r = rank_segments(b, s, FS, 5.0, top_k=5)
    assert len(r) == 5
    assert 3 not in list(r["segment"])  # lowest-quality segment ranked last
    full = rank_segments(b, s, FS, 5.0, top_k=None)
    assert len(full) == 8 and full.iloc[-1]["segment"] == 3
    row5 = full[full["segment"] == 5].iloc[0]
    cv = np.std([600, 1000] * 5, ddof=1) / 800
    assert row5["rr_cv"] == pytest.approx(cv)
    assert row5["suspicion"] == pytest.approx(0.5 + 5.0 * cv)  # 0.5 from the one p=0.5 beat every segment has
    assert "RR irregularity" in row5["reason"]


def test_weight_rule_and_missing_weight():
    assert 1.0 / RR_CV_REFERENCE == pytest.approx(5.0)
    b, s = make([{"start": 0, "rr": [800] * 10}])
    with pytest.raises(ValueError):
        rank_segments(b, s, FS, None)


def test_no_readable_segments_gives_empty_frame():
    b, s = make([{"start": 0, "rr": [800] * 10, "readable": False}])
    assert len(rank_segments(b, s, FS, 5.0)) == 0


def test_config_weight_matches_rule():
    from ecg.config import load_config
    t = load_config()["triage"]
    assert t["rr_irregularity_weight"] == pytest.approx(1.0 / RR_CV_REFERENCE)
