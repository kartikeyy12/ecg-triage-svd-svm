"""Preprocessing chain, identical for MIT-BIH and own recordings (so the domains match).

0.5 Hz high-pass (baseline wander), 40 Hz low-pass, 50 Hz notch (India mains), all as one
second-order-sections cascade applied zero-phase with sosfiltfilt. Amplitude is normalised per
recording by the median R-peak amplitude (robust to AD8232 gain and ADC differences).

For screening and education only. Not a medical device.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal as sps


def design_sos(fs: float, hp_hz: float = 0.5, lp_hz: float = 40.0, notch_hz: float | None = 50.0,
               order: int = 4, notch_q: float = 30.0) -> np.ndarray:
    """High-pass + low-pass Butterworth sections plus an optional notch, as one SOS array."""
    parts = [sps.butter(order, hp_hz, btype="highpass", fs=fs, output="sos"),
             sps.butter(order, lp_hz, btype="lowpass", fs=fs, output="sos")]
    if notch_hz and notch_hz < fs / 2:
        b, a = sps.iirnotch(notch_hz, notch_q, fs=fs)
        parts.append(sps.tf2sos(b, a))
    return np.vstack(parts)


def preprocess(x: np.ndarray, fs: float = 360.0, hp_hz: float = 0.5, lp_hz: float = 40.0,
               notch_hz: float | None = 50.0, order: int = 4) -> np.ndarray:
    """Zero-phase band-pass + notch. The median is removed first (raw ADC counts carry a big offset)."""
    x = np.asarray(x, dtype=np.float64)
    x = x - np.median(x)
    return sps.sosfiltfilt(design_sos(fs, hp_hz, lp_hz, notch_hz, order), x)


def preprocess_from_cfg(x: np.ndarray, fs: float, cfg: dict[str, Any] | None) -> np.ndarray:
    c = (cfg or {}).get("preprocess", {})
    return preprocess(x, fs, c.get("highpass_hz", 0.5), c.get("lowpass_hz", 40.0),
                      c.get("notch_hz", 50.0), c.get("filter_order", 4))


def mask_runs(mask: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """Maximal runs [a, b) where `mask` is True and the run is at least `min_len` samples long."""
    m = np.asarray(mask, dtype=bool)
    edges = np.flatnonzero(np.diff(np.r_[0, m.astype(np.int8), 0]))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_len]


def normalise_by_median_r(y: np.ndarray, r_peaks: np.ndarray) -> tuple[np.ndarray, float]:
    """Divide by the median |amplitude| at the R peaks. Returns (normalised signal, scale)."""
    if len(r_peaks) == 0:
        raise ValueError("no R peaks: cannot normalise")
    scale = float(np.median(np.abs(y[r_peaks])))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("median R-peak amplitude is zero or not finite")
    return y / scale, scale
