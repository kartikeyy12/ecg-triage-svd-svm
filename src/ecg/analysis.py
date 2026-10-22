"""Per-recording analysis (M6): front end -> beat quality -> SVM classification -> personal baseline -> flags.

Two stages so that experiments can change the beats in between (ectopy injection in the simulated validation):
  extract_beats  filter, detect R peaks, cut beats, RR features, quality gate and rule checks  -> BeatTable
  judge_beats    record median beat from GOOD beats, prior-corrected SVM probabilities, personal baseline, flags
analyse_recording runs both on a loaded Recording (ecg.recording.load_session).

Flag logic: a GOOD beat is flagged by the SVM when corrected p_S + p_V > t_svm, and by the personal baseline when its
deviation exceeds t_base. The two reasons are kept in separate columns. Artifact beats are never classified and never
flagged. Beats whose RR features are undefined (first/last beat, or an RR spanning unusable samples) are good but not judged by the SVM.
A 10 s segment is unreadable when it has < 3 beats, < 70% good beats, or < 70% usable samples (the last rule is an addition to the
beat-based rule of ecg.quality.segment_quality: otherwise a long leads-off stretch inside a segment would not count).
Beats inside the calibration window get their baseline deviation from the cross-fitted calibration scores (never from a
model that saw them). RR features are computed from all detected R peaks, spurious ones included.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from .baseline import BaselineParams, PersonalBaseline, window_mask
from .beats import BEAT_LEN, rr_features, segment_beats
from .features import RR_COLS
from .frontend import FrontEnd, analyse_signal
from .noise_eval import classify_beats
from .quality import QualityParams, assess_beats, segment_quality
from .tuning import record_median_beat, subtract_median_beat


class NoUsableSignal(ValueError):
    """Raised when no R peak can be found at all (empty, flat, or fully unusable recording)."""


@dataclass
class BeatTable:
    fs: float
    n_samples: int
    r: np.ndarray            # sample index of every detected R peak, shape (n,)
    beats: np.ndarray        # (n, 234) filtered, amplitude-normalised beats; NaN rows where no complete usable window exists
    rr: np.ndarray           # (n, 5) RR features (columns = ecg.features.RR_COLS), NaN where undefined
    score: np.ndarray        # quality-gate score (NaN where no window)
    reason: np.ndarray       # artifact reasons joined by '+', '' for good beats
    good: np.ndarray         # bool, no artifact flag at all
    params: QualityParams
    fe: FrontEnd | None = None


def extract_beats(x: np.ndarray, fs: float, gate, cfg: dict[str, Any], usable: np.ndarray | None = None,
                  leads_off: np.ndarray | None = None, raw: np.ndarray | None = None) -> BeatTable:
    try:
        fe = analyse_signal(x, fs, usable, cfg)
    except ValueError as e:                       # normalise_by_median_r: no R peaks
        raise NoUsableSignal(str(e)) from e
    r = fe.r_peaks
    qp = QualityParams.from_cfg(cfg)
    q = assess_beats(fe.y, r, fs, gate, usable=fe.ok, leads_off=leads_off, raw=raw, params=qp)
    b, kept = segment_beats(fe.y, r, usable=fe.ok)
    beats = np.full((len(r), BEAT_LEN), np.nan)
    beats[kept] = b
    rrf = rr_features(r, fs, usable=fe.ok, local_n=cfg["rr_features"]["local_mean_beats"])
    rr = np.column_stack([rrf[c] for c in RR_COLS])
    return BeatTable(fs=float(fs), n_samples=len(x), r=r, beats=beats, rr=rr, score=q["score"],
                     reason=np.asarray(q["reason"], dtype=object), good=q["good"].copy(), params=qp, fe=fe)


def copy_table(tab: BeatTable) -> BeatTable:
    """Independent copy of the arrays that experiments modify."""
    return replace(tab, beats=tab.beats.copy(), rr=tab.rr.copy(), score=tab.score.copy(), reason=tab.reason.copy(),
                   good=tab.good.copy())


def judge_beats(tab: BeatTable, bundle: dict[str, Any], cfg: dict[str, Any], baseline_params: BaselineParams | None = None,
                t_base: float | None = None, use_svm: bool = True) -> dict[str, Any]:
    """Classify, run the personal baseline and combine the flags. Returns beats / segments tables and summary info."""
    n = len(tab.r)
    good = tab.good.copy()
    t_s = tab.r / tab.fs
    seg = segment_quality(tab.r, good, tab.fs, tab.n_samples, tab.params)
    seg_len = int(round(tab.params.segment_seconds * tab.fs))
    n_seg = len(seg["readable"])
    seg_idx = np.minimum(tab.r // seg_len, n_seg - 1)
    # beyond the beat-based rule: a segment whose samples are mostly unusable (gap, leads off) is unreadable even if the few
    # beats found in it are good, because missing beats are not counted by segment_quality
    ok = tab.fe.ok if tab.fe is not None else np.ones(tab.n_samples, dtype=bool)
    coverage = np.array([ok[i * seg_len:(i + 1) * seg_len].mean() for i in range(n_seg)])
    readable = seg["readable"] & (coverage >= tab.params.min_good_fraction)
    judged = good & np.all(np.isfinite(tab.rr), axis=1)

    classes = list(bundle["classes"])
    if classes != ["N", "S", "V"]:
        raise ValueError(f"unexpected class order {classes}")
    proba = np.full((n, 3), np.nan)
    svm_class = np.where(good, "not judged", "artifact").astype(object)
    flag_svm = np.zeros(n, dtype=bool)
    t_svm = float(bundle["t_svm"])
    median_beat = None
    if use_svm and judged.any():
        median_beat = record_median_beat(tab.beats, good)
        out = classify_beats(bundle["pipeline"], bundle["prior_weights"], t_svm,
                             subtract_median_beat(tab.beats[judged], median_beat), tab.rr[judged])
        proba[judged] = out["proba"]
        svm_class[judged] = out["label"]
        flag_svm[judged] = out["flag"]

    bp = baseline_params or BaselineParams.from_cfg(cfg)
    cal_s = float(cfg["baseline"]["calibration_seconds"])
    cal = window_mask(t_s, good, 0.0, cal_s)
    base_dev = np.full(n, np.nan)
    flag_base = np.zeros(n, dtype=bool)
    if cal.sum() >= bp.min_beats:
        fixed = t_base if t_base is not None else cfg["baseline"].get("t_base")
        bl = PersonalBaseline(bp, fixed).fit(tab.beats[cal])
        base_dev[cal] = bl.calibration_dev_
        rest = good & ~cal
        if rest.any():
            base_dev[rest] = bl.scores(tab.beats[rest])["dev"]
        flag_base = good & (base_dev > bl.t_base)
        base_info: dict[str, Any] = {"available": True, "calibration_seconds": cal_s, **bl.summary()}
    else:
        base_info = {"available": False, "calibration_seconds": cal_s, "n_calibration_beats": int(cal.sum()),
                     "reason": f"only {int(cal.sum())} good beats in the first {cal_s:.0f} s (need {bp.min_beats})"}
    flag = flag_svm | flag_base
    reason = np.where(flag_svm & flag_base, "svm+baseline", np.where(flag_svm, "svm", np.where(flag_base, "baseline", "")))

    beats_df = pd.DataFrame({
        "beat": np.arange(n), "sample": tab.r, "time_s": t_s,
        "rr_prev_s": tab.rr[:, 0], "rr_next_s": tab.rr[:, 1],
        "quality_score": tab.score, "good": good, "artifact_reason": tab.reason,
        "in_calibration": cal, "judged": judged, "svm_class": svm_class,
        "p_N": proba[:, 0], "p_S": proba[:, 1], "p_V": proba[:, 2], "p_abnormal": proba[:, 1] + proba[:, 2],
        "base_dev": base_dev, "flag_svm": flag_svm, "flag_base": flag_base, "flag": flag, "flag_reason": reason,
        "segment": seg_idx, "segment_readable": readable[seg_idx]})
    seg_df = pd.DataFrame({"segment": np.arange(n_seg), "start_s": seg["start_s"], "n_beats": seg["n_beats"], "n_good": seg["n_good"],
                           "good_fraction": seg["good_fraction"], "coverage": coverage, "readable_beats": seg["readable"], "readable": readable})
    info = {"n_detected": int(n), "n_good": int(good.sum()), "n_artifact": int((~good).sum()),
            "fraction_good": float(good.mean()) if n else float("nan"),
            "n_judged": int(judged.sum()), "n_flag_svm": int(flag_svm.sum()), "n_flag_base": int(flag_base.sum()),
            "n_flag_any": int(flag.sum()), "n_flag_both": int((flag_svm & flag_base).sum()),
            "svm_flag_by_class": {c: int((flag_svm & (svm_class == c)).sum()) for c in classes},
            "n_segments": int(n_seg), "n_unreadable_segments": int((~readable).sum()),
            "t_svm": t_svm, "baseline": base_info, "duration_s": tab.n_samples / tab.fs,
            "quality_gate_note": bundle.get("quality_gate_note", "")}
    return {"beats": beats_df, "segments": seg_df, "info": info, "baseline": base_info, "median_beat": median_beat, "table": tab}


def extract_from_recording(rec, bundle: dict[str, Any], cfg: dict[str, Any]) -> BeatTable:
    """rec: ecg.recording.Recording (fields fs, x, valid, leads_off). Samples in raw gaps or with leads off are unusable."""
    usable = np.asarray(rec.valid, dtype=bool) & ~np.asarray(rec.leads_off, dtype=bool)
    return extract_beats(rec.x, rec.fs, bundle["quality_gate"], cfg, usable=usable, leads_off=rec.leads_off, raw=rec.x)


def analyse_recording(rec, bundle: dict[str, Any], cfg: dict[str, Any], baseline_params: BaselineParams | None = None,
                      t_base: float | None = None) -> dict[str, Any]:
    tab = extract_from_recording(rec, bundle, cfg)
    res = judge_beats(tab, bundle, cfg, baseline_params, t_base)
    res["info"]["usable_fraction"] = float((np.asarray(rec.valid, dtype=bool) & ~np.asarray(rec.leads_off, dtype=bool)).mean())
    return res
