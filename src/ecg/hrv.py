"""HRV on normal-to-normal (NN) intervals, definitions per Task Force of the ESC and NASPE (1996).

An NN interval is the time between two CONSECUTIVE detected beats (beat index difference 1) when both beats are
good (passed the quality gate), both classified "N" by the SVM, and neither is flagged (SVM or personal baseline),
and the interval is plausible (rr_min_s .. rr_max_s). Anything else breaks the chain: an interval touching an
excluded beat is dropped and successive differences are never computed across a dropped interval.

Beats the SVM did not judge (first/last beat, RR spanning unusable samples) have svm_class "not judged" and are
therefore not used for NN intervals (conservative).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PNN_THRESHOLD_MS = 50.0
_EPS = 1e-6  # float tolerance so a difference of exactly 50 ms does not count as ">50"


def nn_intervals(beats: pd.DataFrame, fs: float, rr_min_s: float = 0.25, rr_max_s: float = 3.0) -> dict:
    """Select NN intervals from the beat table (analysis['beats']). Returns arrays nn_ms, t_s (start time), start_beat,
    adjacent (bool, len n-1: interval k+1 starts at the beat where interval k ends)."""
    b = beats.sort_values("beat")
    idx = b["beat"].to_numpy(dtype=np.int64)
    samp = b["sample"].to_numpy(dtype=np.float64)
    ok = (b["good"].eq(True) & b["svm_class"].eq("N") & ~b["flag"].eq(True)).to_numpy()
    if len(b) < 2:
        z = np.zeros(0)
        return {"nn_ms": z, "t_s": z, "start_beat": np.zeros(0, dtype=np.int64), "adjacent": np.zeros(0, dtype=bool)}
    dt = (samp[1:] - samp[:-1]) / float(fs)
    pair = (idx[1:] - idx[:-1] == 1) & ok[:-1] & ok[1:] & (dt >= rr_min_s) & (dt <= rr_max_s)
    start_beat = idx[:-1][pair]
    return {
        "nn_ms": dt[pair] * 1000.0,
        "t_s": samp[:-1][pair] / float(fs),
        "start_beat": start_beat,
        "adjacent": start_beat[1:] == start_beat[:-1] + 1,
    }


def hrv_metrics(nn: dict, min_nn: int = 30, hr_window_s: float = 30.0, hr_min_nn: int = 10) -> dict:
    """Mean HR, SDNN, RMSSD, pNN50 and min/max HR from the output of nn_intervals().

    mean HR = 60 / mean(NN). SDNN = sample SD (ddof=1) of NN, ms. RMSSD = sqrt(mean of squared successive NN
    differences), ms. pNN50 = % of successive differences with |d| > 50 ms. Successive differences use only
    adjacent NN pairs.
    Min/max HR are NOT single-interval extremes (one missed or extra beat would dominate): NN intervals are grouped
    into hr_window_s windows by start time, a window counts if it holds >= hr_min_nn NN intervals, its HR is
    60 / mean(NN in window); min/max are taken over those windows.
    If fewer than min_nn NN intervals exist nothing is computed (ok False)."""
    nn_ms = np.asarray(nn["nn_ms"], dtype=float)
    n = int(len(nn_ms))
    adj = np.asarray(nn["adjacent"], dtype=bool)
    out = {
        "ok": False, "reason": None, "n_nn": n, "n_successive": int(adj.sum()),
        "nn_total_s": float(nn_ms.sum() / 1000.0), "mean_nn_ms": None, "mean_hr_bpm": None,
        "sdnn_ms": None, "rmssd_ms": None, "pnn50_pct": None,
        "hr_min_bpm": None, "hr_max_bpm": None, "n_hr_windows": 0,
        "hr_window_s": float(hr_window_s), "min_nn": int(min_nn),
    }
    if n < min_nn:
        out["reason"] = f"only {n} NN intervals (need >= {min_nn})"
        return out
    out["ok"] = True
    out["mean_nn_ms"] = float(nn_ms.mean())
    out["mean_hr_bpm"] = float(60000.0 / nn_ms.mean())
    out["sdnn_ms"] = float(nn_ms.std(ddof=1))
    d = np.diff(nn_ms)[adj]
    if len(d) > 0:
        out["rmssd_ms"] = float(np.sqrt(np.mean(d ** 2)))
        out["pnn50_pct"] = float(100.0 * np.mean(np.abs(d) > PNN_THRESHOLD_MS + _EPS))
    else:
        out["reason"] = "no successive NN pairs: RMSSD/pNN50 undefined"
    t = np.asarray(nn["t_s"], dtype=float)
    win = np.floor(t / float(hr_window_s)).astype(np.int64)
    hrs = []
    for w in np.unique(win):
        m = win == w
        if m.sum() >= hr_min_nn:
            hrs.append(60000.0 / nn_ms[m].mean())
    out["n_hr_windows"] = len(hrs)
    if hrs:
        out["hr_min_bpm"] = float(min(hrs))
        out["hr_max_bpm"] = float(max(hrs))
    return out


def hrv_from_beats(beats: pd.DataFrame, fs: float, cfg: dict) -> dict:
    """Convenience wrapper: plausibility limits from cfg['quality']."""
    q = cfg["quality"]
    nn = nn_intervals(beats, fs, q["rr_min_s"], q["rr_max_s"])
    return hrv_metrics(nn)
