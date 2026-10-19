"""Add MIT-BIH Noise Stress Test (nstdb) noise to clean ECG at a stated SNR.

SNR definition used in this project (NOT guaranteed identical to the `nst` program's definition):
    SNR_dB = 10 log10( mean(clean_mV^2) / mean(noise_mV^2) ),  both with their mean removed,
computed over the whole record before any filtering. Baseline-wander noise therefore ends up
less harmful than its SNR suggests once the 0.5 Hz high-pass is applied; that is intended.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import wfdb


def load_nstdb_noise(db_dir: str | Path, name: str, channel: int = 0) -> tuple[np.ndarray, float]:
    """Return (noise in mV with its mean removed, fs) for nstdb record `name` in {'bw', 'em', 'ma'}."""
    rec = wfdb.rdrecord(str(Path(db_dir) / name), channels=[channel])
    sig = rec.p_signal[:, 0].astype(np.float64)
    return sig - sig.mean(), float(rec.fs)


def snr_db(clean: np.ndarray, noise: np.ndarray) -> float:
    c = np.asarray(clean, dtype=np.float64)
    n = np.asarray(noise, dtype=np.float64)
    return float(10 * np.log10(np.mean((c - c.mean()) ** 2) / np.mean((n - n.mean()) ** 2)))


def add_noise_at_snr(clean: np.ndarray, noise: np.ndarray, snr: float, shift: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Return (noisy, scaled_noise). `noise` is circularly shifted by `shift` and tiled/cropped to len(clean)."""
    clean = np.asarray(clean, dtype=np.float64)
    n = np.roll(np.asarray(noise, dtype=np.float64), shift)
    if len(n) < len(clean):
        n = np.tile(n, int(np.ceil(len(clean) / len(n))))
    n = n[: len(clean)]
    n = n - n.mean()
    g = np.sqrt(np.mean((clean - clean.mean()) ** 2) / (np.mean(n**2) * 10 ** (snr / 10)))
    scaled = g * n
    return clean + scaled, scaled
