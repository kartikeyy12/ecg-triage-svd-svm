"""Load raw logger CSVs and resample them onto a uniform 360 Hz grid.

raw.csv columns: t_us,adc,lo_plus,lo_minus (lines starting with '#' are comments).
The ESP32 timestamps have jitter, so processing never assumes uniform spacing: the signal is
interpolated onto a uniform grid with np.interp using the timestamps. Stretches where the raw
stream has a gap (dropped samples, serial stalls) are flagged invalid, never silently bridged.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

FS_DEFAULT = 360.0
COLUMNS = "t_us,adc,lo_plus,lo_minus"


@dataclass
class RawRecording:
    t_us: np.ndarray        # int64, strictly increasing
    adc: np.ndarray         # float64 ADC counts (0..4095)
    lo_plus: np.ndarray     # uint8, 1 = lead off
    lo_minus: np.ndarray    # uint8
    meta: dict[str, Any] = field(default_factory=dict)
    n_bad_lines: int = 0
    n_comment_lines: int = 0
    n_dropped_timestamps: int = 0


@dataclass
class Recording:
    fs: float
    t0_us: int
    x: np.ndarray           # float64, ADC counts on the uniform grid
    valid: np.ndarray       # bool, False inside raw-stream gaps
    leads_off: np.ndarray   # bool, LO+ or LO- high (zero-order hold)
    meta: dict[str, Any]
    timing: dict[str, Any]

    @property
    def duration_s(self) -> float:
        return len(self.x) / self.fs

    @property
    def t(self) -> np.ndarray:
        """Time axis in seconds from the start of the recording."""
        return np.arange(len(self.x)) / self.fs


def _clean_timestamps(t: np.ndarray) -> np.ndarray:
    """Boolean keep-mask: drop duplicates, backwards steps and single forward spikes."""
    keep = np.zeros(len(t), dtype=bool)
    last = -1
    n = len(t)
    for i in range(n):
        ti = t[i]
        if ti <= last:
            continue
        if i + 1 < n and last < t[i + 1] < ti:   # spike: next stamp falls back below this one
            continue
        keep[i] = True
        last = ti
    return keep


def load_raw_csv(path: str | Path) -> RawRecording:
    """Parse raw.csv tolerantly (comments, header, malformed lines) and sanitise timestamps."""
    path = Path(path)
    t, a, lp, lm = [], [], [], []
    n_bad = n_comment = 0
    with open(path, "r", encoding="ascii", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                n_comment += 1
                continue
            if line == COLUMNS:
                continue                 # the column-name line is not a bad line
            parts = line.split(",")
            if len(parts) != 4:
                n_bad += 1
                continue
            try:
                ti, ai, p, m = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            except ValueError:
                n_bad += 1
                continue
            if ti < 0 or not 0 <= ai <= 4095 or p not in (0, 1) or m not in (0, 1):
                n_bad += 1
                continue
            t.append(ti); a.append(ai); lp.append(p); lm.append(m)
    if len(t) < 2:
        raise ValueError(f"{path}: fewer than 2 valid samples")
    t_arr = np.asarray(t, dtype=np.int64)
    keep = _clean_timestamps(t_arr)
    meta: dict[str, Any] = {}
    meta_path = path.parent / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return RawRecording(t_arr[keep], np.asarray(a, dtype=np.float64)[keep],
                        np.asarray(lp, dtype=np.uint8)[keep], np.asarray(lm, dtype=np.uint8)[keep],
                        meta, n_bad, n_comment, int((~keep).sum()))


def resample_uniform(raw: RawRecording, fs: float = FS_DEFAULT, max_gap_s: float = 0.05) -> Recording:
    """Interpolate onto a uniform grid of `fs` Hz starting at the first raw timestamp.

    Grid points that fall inside a raw gap longer than `max_gap_s` are flagged invalid.
    Leads-off is held from the most recent raw sample.
    """
    t_s = (raw.t_us - raw.t_us[0]) / 1e6
    n_grid = int(np.floor(t_s[-1] * fs)) + 1
    grid = np.arange(n_grid) / fs
    x = np.interp(grid, t_s, raw.adc)
    idx = np.clip(np.searchsorted(t_s, grid, side="right") - 1, 0, len(t_s) - 2)
    interval = t_s[idx + 1] - t_s[idx]
    valid = interval <= max_gap_s
    lo = (raw.lo_plus | raw.lo_minus).astype(bool)[idx]
    return Recording(fs=fs, t0_us=int(raw.t_us[0]), x=x, valid=valid, leads_off=lo,
                     meta=raw.meta, timing=timing_stats(raw, fs, max_gap_s))


def timing_stats(raw: RawRecording, fs_nominal: float = FS_DEFAULT, max_gap_s: float = 0.05) -> dict[str, Any]:
    """Numbers describing how well the device kept time (all computed from the data)."""
    dt_us = np.diff(raw.t_us).astype(np.float64)
    dur = (raw.t_us[-1] - raw.t_us[0]) / 1e6
    gaps = dt_us > max_gap_s * 1e6
    nominal_us = 1e6 / fs_nominal
    adc = raw.adc
    return {
        "n_raw_samples": int(len(raw.t_us)),
        "duration_s": float(dur),
        "effective_fs_hz": float((len(raw.t_us) - 1) / dur) if dur > 0 else float("nan"),
        "dt_mean_us": float(dt_us.mean()),
        "dt_std_us": float(dt_us[~gaps].std()) if (~gaps).any() else float("nan"),
        "dt_p99_us": float(np.percentile(dt_us, 99)),
        "dt_max_us": float(dt_us.max()),
        "n_gaps": int(gaps.sum()),
        "gap_seconds_total": float(dt_us[gaps].sum() / 1e6),
        "n_missing_samples_est": int(np.round(dt_us / nominal_us - 1).clip(min=0).sum()),
        "n_bad_lines": int(raw.n_bad_lines),
        "n_dropped_timestamps": int(raw.n_dropped_timestamps),
        "leads_off_fraction": float(((raw.lo_plus | raw.lo_minus) > 0).mean()),
        "adc_min": float(adc.min()), "adc_max": float(adc.max()),
        "saturated_fraction": float(((adc <= 0) | (adc >= 4095)).mean()),
    }


def load_session(session_dir: str | Path, fs: float = FS_DEFAULT) -> Recording:
    """Load <session_dir>/raw.csv (+ meta.json) and return the uniform-grid Recording."""
    return resample_uniform(load_raw_csv(Path(session_dir) / "raw.csv"), fs=fs)
