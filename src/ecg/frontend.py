"""Front end used by every later stage: filter, detect R peaks, normalise.

For own recordings pass `usable` (valid samples and leads attached). The signal is then processed run
by run, so filter transients and detections never bridge a gap or a leads-off stretch.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .preprocess import mask_runs, normalise_by_median_r, preprocess_from_cfg
from .qrs import PTParams, pan_tompkins


@dataclass
class FrontEnd:
    y: np.ndarray          # filtered and amplitude-normalised signal (NaN where unusable)
    r_peaks: np.ndarray    # sample indices of detected R peaks
    scale: float           # median |R amplitude| before normalisation (input units)
    ok: np.ndarray         # bool, True where the signal was processed
    n_runs: int


def analyse_signal(x: np.ndarray, fs: float = 360.0, usable: np.ndarray | None = None,
                   cfg: dict[str, Any] | None = None, min_run_s: float = 5.0) -> FrontEnd:
    x = np.asarray(x, dtype=np.float64)
    use = np.ones(len(x), dtype=bool) if usable is None else np.asarray(usable, dtype=bool)
    runs = mask_runs(use, int(min_run_s * fs))
    y = np.full(len(x), np.nan)
    peaks = []
    params = PTParams.from_cfg(cfg)
    for a, b in runs:
        seg = preprocess_from_cfg(x[a:b], fs, cfg)
        y[a:b] = seg
        peaks.append(pan_tompkins(seg, fs, params).r_peaks + a)
    r = np.concatenate(peaks) if peaks else np.array([], dtype=int)
    yn, scale = normalise_by_median_r(y, r)
    return FrontEnd(yn, r, scale, ~np.isnan(y), len(runs))
