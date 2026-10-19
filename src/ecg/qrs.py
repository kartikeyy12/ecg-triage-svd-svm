"""Pan-Tompkins QRS detector written from scratch with SciPy, plus detection scoring.

Stages: 5-15 Hz band-pass -> 5-point derivative -> squaring -> 150 ms moving-window integration
-> adaptive signal/noise thresholds with refractory period, T-wave slope check and search-back
(Pan and Tompkins 1985). The filters are zero-phase and the integration window is centred, so
no delay compensation is needed. Each accepted integrator peak is refined to the largest |x| in
a short window of the (already 0.5-40 Hz filtered) input, which makes detection polarity-independent.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from scipy import signal as sps

STATE_NOISE, STATE_QRS, STATE_TWAVE, STATE_REFRACTORY, STATE_SEARCHBACK = 0, 1, 2, 3, 4


@dataclass
class PTParams:
    bp_low_hz: float = 5.0
    bp_high_hz: float = 15.0
    bp_order: int = 2
    mwi_ms: float = 150.0
    refractory_ms: float = 200.0
    twave_ms: float = 360.0
    learn_s: float = 2.0
    searchback_factor: float = 1.66
    rr_avg_n: int = 8
    refine_ms: float = 75.0
    slope_ratio: float = 0.5

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any] | None) -> "PTParams":
        c = (cfg or {}).get("pan_tompkins", {})
        return cls(**{f.name: c[f.name] for f in fields(cls) if f.name in c})


@dataclass
class PTResult:
    r_peaks: np.ndarray        # sample indices of detected R peaks
    bandpassed: np.ndarray
    derivative: np.ndarray
    mwi: np.ndarray            # moving-window-integrated signal
    cand_pos: np.ndarray       # every integrator peak considered
    cand_val: np.ndarray
    cand_thr: np.ndarray       # threshold in force when the candidate was judged
    cand_state: np.ndarray     # STATE_* codes


def _empty(n: int) -> PTResult:
    z = np.zeros(n)
    e = np.array([], dtype=int)
    return PTResult(e, z, z, z, e, np.array([]), np.array([]), e)


def pan_tompkins(x: np.ndarray, fs: float = 360.0, params: PTParams | None = None) -> PTResult:
    """Detect R peaks in an already preprocessed (0.5-40 Hz) single-lead ECG `x`."""
    p = params or PTParams()
    x = np.asarray(x, dtype=np.float64)
    if len(x) < int(5 * fs):
        return _empty(len(x))

    sos = sps.butter(p.bp_order, [p.bp_low_hz, p.bp_high_hz], btype="bandpass", fs=fs, output="sos")
    bp = sps.sosfiltfilt(sos, x)
    d = np.convolve(bp, np.array([1.0, 2.0, 0.0, -2.0, -1.0]), mode="same") * (fs / 8.0)
    w = max(int(round(p.mwi_ms * 1e-3 * fs)), 1)
    mwi = np.convolve(d * d, np.ones(w) / w, mode="same")

    cands = sps.find_peaks(mwi)[0]
    learn = max(int(p.learn_s * fs), 1)
    spki = 0.25 * float(mwi[:learn].max())
    npki = 0.5 * float(mwi[:learn].mean())
    refr = int(round(p.refractory_ms * 1e-3 * fs))
    twave = int(round(p.twave_ms * 1e-3 * fs))
    half = int(round(0.075 * fs))

    def slope(pos: int) -> float:
        return float(np.max(np.abs(d[max(pos - half, 0): pos + half + 1])))

    qrs: list[int] = []
    qslope: list[float] = []
    rr: list[int] = []
    rejected: list[tuple[int, float]] = []
    log: list[tuple[int, float, float, int]] = []

    def accept(pos: int) -> None:
        if qrs:
            rr.append(pos - qrs[-1])
        qrs.append(pos)
        qslope.append(slope(pos))

    for pos in cands:
        pos = int(pos)
        val = float(mwi[pos])
        thr1 = npki + 0.25 * (spki - npki)
        thr2 = 0.5 * thr1
        # search-back: too long since the last beat -> reconsider the best rejected peak
        if qrs and rr:
            rr_avg = float(np.mean(rr[-p.rr_avg_n:]))
            if pos - qrs[-1] > p.searchback_factor * rr_avg:
                pool = [(q, v) for q, v in rejected if q > qrs[-1] + refr and v > thr2 and q < pos]
                if pool:
                    q, v = max(pool, key=lambda t: t[1])
                    accept(q)
                    spki = 0.25 * v + 0.75 * spki
                    rejected = [(a, b) for a, b in rejected if a > q]
                    log.append((q, v, thr2, STATE_SEARCHBACK))
                    thr1 = npki + 0.25 * (spki - npki)
        if qrs and pos - qrs[-1] < refr:
            log.append((pos, val, thr1, STATE_REFRACTORY))
            continue
        if val > thr1:
            if qrs and pos - qrs[-1] < twave and slope(pos) < p.slope_ratio * qslope[-1]:
                npki = 0.125 * val + 0.875 * npki
                log.append((pos, val, thr1, STATE_TWAVE))
            else:
                accept(pos)
                spki = 0.125 * val + 0.875 * spki
                log.append((pos, val, thr1, STATE_QRS))
        else:
            npki = 0.125 * val + 0.875 * npki
            rejected.append((pos, val))
            log.append((pos, val, thr1, STATE_NOISE))

    # refine each integrator peak to the largest |x| nearby, then drop refractory duplicates
    h = int(round(p.refine_ms * 1e-3 * fs))
    refined: list[int] = []
    for q in qrs:
        lo, hi = max(q - h, 0), min(q + h + 1, len(x))
        r = lo + int(np.argmax(np.abs(x[lo:hi])))
        if refined and r - refined[-1] < refr:
            if abs(x[r]) > abs(x[refined[-1]]):
                refined[-1] = r
        else:
            refined.append(r)
    log.sort(key=lambda t: t[0])
    arr = np.array(log) if log else np.zeros((0, 4))
    return PTResult(np.array(refined, dtype=int), bp, d, mwi, arr[:, 0].astype(int), arr[:, 1], arr[:, 2],
                    arr[:, 3].astype(int))


def match_peaks(ref: np.ndarray, det: np.ndarray, tol: int) -> dict[str, Any]:
    """One-to-one matching of detections to reference peaks within +-tol samples."""
    ref = np.sort(np.asarray(ref, dtype=np.int64))
    det = np.sort(np.asarray(det, dtype=np.int64))
    used = np.zeros(len(det), dtype=bool)
    errs: list[int] = []
    for r in ref:
        i = int(np.searchsorted(det, r))
        best, best_d = -1, tol + 1
        for j in (i - 1, i):
            if 0 <= j < len(det) and not used[j] and abs(int(det[j]) - int(r)) < best_d:
                best, best_d = j, abs(int(det[j]) - int(r))
        if best >= 0 and best_d <= tol:
            used[best] = True
            errs.append(int(det[best]) - int(r))
    tp = len(errs)
    return {"tp": tp, "fp": len(det) - tp, "fn": len(ref) - tp, "errors_samples": np.array(errs, dtype=int)}


def score_detections(ref: np.ndarray, det: np.ndarray, fs: float = 360.0, tol_ms: float = 150.0) -> dict[str, Any]:
    """Sensitivity, positive predictivity and location error (ms) for a detector."""
    m = match_peaks(ref, det, int(round(tol_ms * 1e-3 * fs)))
    tp, fp, fn = m["tp"], m["fp"], m["fn"]
    e = m["errors_samples"] * 1000.0 / fs
    return {"n_ref": tp + fn, "n_det": tp + fp, "tp": tp, "fp": fp, "fn": fn,
            "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
            "ppv": tp / (tp + fp) if tp + fp else float("nan"),
            "mean_abs_err_ms": float(np.mean(np.abs(e))) if len(e) else float("nan"),
            "mean_bias_ms": float(np.mean(e)) if len(e) else float("nan")}
