import html
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ecg import DISCLAIMER
from ecg import report as R
from ecg.hrv import hrv_metrics, nn_intervals
from ecg.triage import rank_segments

FS = 360.0
CFG = {"quality": {"segment_seconds": 10, "rr_min_s": 0.25, "rr_max_s": 3.0},
       "triage": {"top_k": 5, "strip_seconds": 10, "rr_irregularity_weight": 5.0}}


def synth(n_seg=6, unreadable=(3,), baseline=True):
    rng = np.random.default_rng(1)
    n = int(n_seg * 10 * FS)
    y = 0.03 * rng.standard_normal(n)
    samples = (np.arange(0.5, n_seg * 10 - 0.5, 0.8) * FS).astype(int)
    for s in samples:
        y[s - 2:s + 3] += 1.0
    seg_of = lambda s: int(s // (10 * FS))
    rows = []
    for i, s in enumerate(samples):
        sg = seg_of(s)
        bad = sg in unreadable
        p = 0.9 if i in (12, 30) else 0.02
        fb = i == 20
        rows.append({"beat": i, "sample": int(s), "time_s": s / FS, "rr_prev_s": 0.8, "rr_next_s": 0.8,
                     "quality_score": 0.1, "good": not bad, "artifact_reason": "x" if bad else "", "in_calibration": False,
                     "judged": not bad, "svm_class": "artifact" if bad else ("V" if p > 0.5 else "N"),
                     "p_N": 1 - p, "p_S": 0.0, "p_V": p, "p_abnormal": p, "base_dev": 1.0,
                     "flag_svm": (p > 0.43) and not bad, "flag_base": fb and not bad,
                     "flag": ((p > 0.43) or fb) and not bad, "flag_reason": "svm" if (p > 0.43 and not bad) else ("baseline" if fb and not bad else ""),
                     "segment": sg, "segment_readable": sg not in unreadable})
    beats = pd.DataFrame(rows)
    segs = pd.DataFrame([{"segment": k, "start_s": 10.0 * k, "n_beats": int((beats.segment == k).sum()),
                          "n_good": int(((beats.segment == k) & beats.good).sum()),
                          "good_fraction": 0.0 if k in unreadable else 1.0, "coverage": 0.3 if k in unreadable else 1.0,
                          "readable_beats": 0, "readable": k not in unreadable} for k in range(n_seg)])
    info = {"duration_s": n_seg * 10.0, "usable_fraction": 0.93, "quality_gate_note": "population gate N k=30",
            "baseline": {"available": True, "t_base": 3.1, "n_fit": 70} if baseline else
                        {"available": False, "reason": "only 12 good beats in the first 60 s"}}
    table = SimpleNamespace(fe=SimpleNamespace(y=np.where(np.arange(n) // int(10 * FS) == 3, np.nan, y)))
    a = {"beats": beats, "segments": segs, "info": info, "table": table}
    return a


def rec_of(simulated=True):
    return SimpleNamespace(fs=FS, duration_s=60.0, meta={"simulated": simulated, "source": "MIT-BIH record 100, MLII"},
                           timing={"effective_fs_hz": 359.9, "n_gaps": 1, "gap_seconds_total": 0.4,
                                   "leads_off_fraction": 0.025, "saturated_fraction": 0.0})


def run(tmp_path, simulated=True, **kw):
    a = synth(**kw)
    hrv = hrv_metrics(nn_intervals(a["beats"], FS), min_nn=10)
    top = rank_segments(a["beats"], a["segments"], FS, 5.0, top_k=5)
    card = {"lines": ["Trained on DS1."], "table": {"header": ["class", "Se"], "rows": [["N", "0.97"]]}, "notes": ["note"]}
    paths = R.write_report(tmp_path / "rep", rec_of(simulated), a, hrv, top, CFG, "mitdb100_sim", card)
    return a, hrv, top, paths


def test_report_files_and_content(tmp_path):
    a, hrv, top, p = run(tmp_path)
    page = p["html"].read_text(encoding="utf-8")
    assert html.escape(DISCLAIMER) in page and "SIMULATED" in page
    for label in ["Mean heart rate", "SDNN", "RMSSD", "pNN50", "Beats detected / good / rejected", "Beats flagged by SVM",
                  "Personal baseline", "Unreadable segments", "Model card", "Known limitations", "Trained on DS1."]:
        assert label in page, label
    assert page.count("data:image/png;base64,") == 1 + len(top)
    low = page.lower()
    assert "diagnosis" not in low and "detects disease" not in low
    assert "30-40 s" in page  # the unreadable run (segment 3)
    pdf = p["pdf"].read_bytes()
    assert pdf[:4] == b"%PDF" and len(re.findall(rb"/Type\s*/Page\b", pdf)) == 2


def test_csv_has_disclaimer_and_all_beats(tmp_path):
    a, *_, p = run(tmp_path)
    text = p["csv"].read_text(encoding="utf-8")
    assert text.startswith("# " + DISCLAIMER) and "SIMULATED" in text.splitlines()[1]
    df = pd.read_csv(p["csv"], comment="#")
    assert len(df) == len(a["beats"]) and list(df.columns) == list(a["beats"].columns)


def test_not_simulated_has_no_banner(tmp_path):
    *_, p = run(tmp_path, simulated=False)
    assert "SIMULATED" not in p["html"].read_text(encoding="utf-8")


def test_baseline_unavailable_is_reported(tmp_path):
    *_, p = run(tmp_path, baseline=False)
    page = p["html"].read_text(encoding="utf-8")
    assert "not available (only 12 good beats in the first 60 s)" in page


def test_hrv_not_ok_is_reported_not_hidden(tmp_path):
    a = synth()
    hrv = hrv_metrics(nn_intervals(a["beats"], FS), min_nn=10_000)
    top = rank_segments(a["beats"], a["segments"], FS, 5.0)
    p = R.write_report(tmp_path / "r", rec_of(), a, hrv, top, CFG, "s")
    page = p["html"].read_text(encoding="utf-8")
    assert "only" in page and "NN intervals" in page


def test_all_unreadable_still_writes(tmp_path):
    a = synth(unreadable=tuple(range(6)))
    hrv = hrv_metrics(nn_intervals(a["beats"], FS))
    top = rank_segments(a["beats"], a["segments"], FS, 5.0)
    assert len(top) == 0
    p = R.write_report(tmp_path / "r", rec_of(), a, hrv, top, CFG, "s")
    assert "No readable segment to rank" in p["html"].read_text(encoding="utf-8")


def test_unreadable_recording_report(tmp_path):
    p = R.write_unreadable_report(tmp_path / "u", rec_of(), "s", "no R peak found")
    page = p["html"].read_text(encoding="utf-8")
    assert "UNREADABLE RECORDING" in page and html.escape(DISCLAIMER) in page and "Mean heart rate" not in page
    assert p["pdf"].read_bytes()[:4] == b"%PDF" and "csv" not in p


def test_unreadable_runs_merge():
    seg = pd.DataFrame({"start_s": [0.0, 10.0, 20.0, 40.0], "readable": [False, False, True, False],
                        "n_beats": [5, 5, 12, 0], "n_good": [1, 1, 12, 0], "coverage": [0.5, 0.5, 1.0, 0.0]})
    runs = R.unreadable_runs(seg, 10.0)
    assert [(r["start_s"], r["end_s"], r["n"]) for r in runs] == [(0.0, 20.0, 2), (40.0, 50.0, 1)]
    assert runs[0]["beats"] == 10 and runs[0]["good_pct"] == pytest.approx(20.0)
