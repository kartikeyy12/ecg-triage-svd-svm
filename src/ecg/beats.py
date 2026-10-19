"""Beat segmentation and RR-interval features (de Chazal style).

Beat window: 90 samples before and 144 after the R peak (0.25 s and 0.40 s at 360 Hz) = 234 samples.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRE_SAMPLES = 90
POST_SAMPLES = 144
BEAT_LEN = PRE_SAMPLES + POST_SAMPLES


def segment_beats(x: np.ndarray, r_peaks: np.ndarray, pre: int = PRE_SAMPLES, post: int = POST_SAMPLES,
                  usable: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Cut a window around each R peak.

    Returns (beats[n_kept, pre+post], kept) where kept holds the indices into r_peaks that were
    kept. Beats whose window leaves the signal, contains NaN, or touches an unusable sample are dropped.
    """
    x = np.asarray(x, dtype=np.float64)
    r = np.asarray(r_peaks, dtype=np.int64)
    bad = None if usable is None else np.cumsum(~np.asarray(usable, dtype=bool))
    rows, kept = [], []
    for i, p in enumerate(r):
        a, b = int(p) - pre, int(p) + post
        if a < 0 or b > len(x):
            continue
        if bad is not None and bad[b - 1] - (bad[a - 1] if a > 0 else 0) > 0:
            continue
        seg = x[a:b]
        if not np.all(np.isfinite(seg)):
            continue
        rows.append(seg)
        kept.append(i)
    beats = np.vstack(rows) if rows else np.zeros((0, pre + post))
    return beats, np.array(kept, dtype=int)


def rr_features(r_peaks: np.ndarray, fs: float = 360.0, usable: np.ndarray | None = None,
                local_n: int = 10) -> dict[str, np.ndarray]:
    """Per-beat RR features in seconds. NaN where undefined (first/last beat, or an RR interval
    that spans unusable samples).

    rr_prev / rr_next: interval before / after the beat. local_mean: mean of up to `local_n`
    RR intervals ending at rr_prev. ratio_prev / ratio_next: those intervals divided by local_mean.
    """
    r = np.asarray(r_peaks, dtype=np.int64)
    n = len(r)
    out = {k: np.full(n, np.nan) for k in ("rr_prev", "rr_next", "local_mean", "ratio_prev", "ratio_next")}
    if n < 2:
        return out
    rr = np.diff(r) / fs
    if usable is not None:
        bad = np.cumsum(~np.asarray(usable, dtype=bool))
        spans_bad = bad[r[1:]] - bad[r[:-1]] > 0
        rr = np.where(spans_bad, np.nan, rr)
    loc = pd.Series(rr).rolling(local_n, min_periods=1).mean().to_numpy()
    out["rr_prev"][1:] = rr
    out["rr_next"][:-1] = rr
    out["local_mean"][1:] = loc
    out["ratio_prev"] = out["rr_prev"] / out["local_mean"]
    out["ratio_next"] = out["rr_next"] / out["local_mean"]
    return out
