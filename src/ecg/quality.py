"""SVD-based signal-quality gate, rule checks and per-segment readability.

The gate learns a low-rank subspace from clean normal beats (top-k right singular vectors of the
centred beat matrix). A beat's artifact score is its distance to that subspace (reconstruction
error). Beats above the tuned threshold are labelled ARTIFACT: excluded from classification and
HRV, never counted as abnormal. Rule checks (leads off, saturation, flatline, implausible RR) are
added on top. A 10 s segment with fewer than 70% good beats is UNREADABLE.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

from .beats import POST_SAMPLES, PRE_SAMPLES, rr_features, segment_beats
from .svdpca import SVDPCA


class QualityGate:
    """Subspace template + threshold. score_type 'abs' = L2 error, 'rel' = error / ||beat - mean||."""

    def __init__(self, k: int = 10, score_type: str = "abs", threshold: float | None = None) -> None:
        if score_type not in ("abs", "rel"):
            raise ValueError("score_type must be 'abs' or 'rel'")
        self.k, self.score_type, self.threshold = int(k), score_type, threshold

    def fit(self, beats: np.ndarray) -> "QualityGate":
        p = SVDPCA(self.k).fit(np.asarray(beats, dtype=np.float64))
        self.mean_, self.components_ = p.mean_, p.components_
        self.singular_values_ = p.singular_values_
        self.explained_variance_ratio_ = p.explained_variance_ratio_
        return self

    def score(self, beats: np.ndarray) -> np.ndarray:
        """Per-beat artifact score (larger = less like the clean-normal template)."""
        if not hasattr(self, "components_"):
            raise RuntimeError("gate is not fitted")
        c = np.asarray(beats, dtype=np.float64) - self.mean_
        resid = c - (c @ self.components_.T) @ self.components_
        err = np.linalg.norm(resid, axis=1)
        if self.score_type == "rel":
            err = err / np.maximum(np.linalg.norm(c, axis=1), np.finfo(np.float64).tiny)
        return err

    def reconstruct(self, beats: np.ndarray) -> np.ndarray:
        c = np.asarray(beats, dtype=np.float64) - self.mean_
        return (c @ self.components_.T) @ self.components_ + self.mean_

    def is_artifact(self, beats: np.ndarray) -> np.ndarray:
        if self.threshold is None:
            raise RuntimeError("threshold not set; run scripts/tune_quality_gate.py")
        return self.score(beats) > self.threshold

    def save(self, path: str | Path, **extra: Any) -> None:
        np.savez(path, mean=self.mean_, components=self.components_, singular_values=self.singular_values_,
                 k=self.k, score_type=self.score_type,
                 threshold=np.nan if self.threshold is None else self.threshold,
                 **{k: np.asarray(v) for k, v in extra.items()})

    @classmethod
    def load(cls, path: str | Path) -> "QualityGate":
        z = np.load(path, allow_pickle=False)
        g = cls(int(z["k"]), str(z["score_type"]), None if np.isnan(z["threshold"]) else float(z["threshold"]))
        g.mean_, g.components_, g.singular_values_ = z["mean"], z["components"], z["singular_values"]
        return g


@dataclass
class QualityParams:
    rr_min_s: float = 0.25          # 240 bpm
    rr_max_s: float = 3.0           # 20 bpm
    flat_std_norm: float = 0.02     # std of a normalised beat window below this = flatline
    sat_low: float = 0.0
    sat_high: float = 4095.0
    sat_min_samples: int = 3
    segment_seconds: float = 10.0
    min_good_fraction: float = 0.70
    min_beats_per_segment: int = 3

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any] | None) -> "QualityParams":
        c = (cfg or {}).get("quality", {})
        return cls(**{f.name: c[f.name] for f in fields(cls) if f.name in c})


def _window_counts(flag: np.ndarray, r: np.ndarray, pre: int, post: int) -> np.ndarray:
    """Number of True samples of `flag` inside each beat window (clipped to the signal)."""
    cs = np.r_[0, np.cumsum(np.asarray(flag, dtype=np.int64))]
    a = np.clip(r - pre, 0, len(flag))
    b = np.clip(r + post, 0, len(flag))
    return cs[b] - cs[a]


def assess_beats(y: np.ndarray, r_peaks: np.ndarray, fs: float, gate: QualityGate,
                 usable: np.ndarray | None = None, leads_off: np.ndarray | None = None,
                 raw: np.ndarray | None = None, params: QualityParams | None = None) -> dict[str, np.ndarray]:
    """Per-beat quality: SVD score and flags plus rule flags. `good` = no flag at all.

    y: filtered, amplitude-normalised signal. raw: optional raw ADC counts (for the saturation rule).
    """
    p = params or QualityParams()
    r = np.asarray(r_peaks, dtype=np.int64)
    n = len(r)
    beats, kept = segment_beats(y, r, usable=usable)
    score = np.full(n, np.nan)
    flag_svd = np.zeros(n, dtype=bool)
    flag_flat = np.zeros(n, dtype=bool)
    flag_window = np.ones(n, dtype=bool)
    if len(kept):
        score[kept] = gate.score(beats)
        flag_svd[kept] = score[kept] > gate.threshold
        flag_flat[kept] = beats.std(axis=1) < p.flat_std_norm
        flag_window[kept] = False
    flag_leads = (np.zeros(n, dtype=bool) if leads_off is None
                  else _window_counts(leads_off, r, PRE_SAMPLES, POST_SAMPLES) > 0)
    if raw is None:
        flag_sat = np.zeros(n, dtype=bool)
    else:
        rail = (np.asarray(raw) <= p.sat_low) | (np.asarray(raw) >= p.sat_high)
        flag_sat = _window_counts(rail, r, PRE_SAMPLES, POST_SAMPLES) >= p.sat_min_samples
    rrf = rr_features(r, fs, usable=usable)
    with np.errstate(invalid="ignore"):
        flag_rr = np.zeros(n, dtype=bool)
        for k in ("rr_prev", "rr_next"):
            v = rrf[k]
            flag_rr |= (v < p.rr_min_s) | (v > p.rr_max_s)           # NaN compares False
    flags = {"svd": flag_svd, "window": flag_window, "leads_off": flag_leads, "saturated": flag_sat,
             "flatline": flag_flat, "rr": flag_rr}
    artifact = np.zeros(n, dtype=bool)
    for f in flags.values():
        artifact |= f
    reason = np.array(["+".join(k for k, f in flags.items() if f[i]) for i in range(n)], dtype=object)
    return {"score": score, "artifact": artifact, "good": ~artifact, "reason": reason,
            **{f"flag_{k}": v for k, v in flags.items()}}


def segment_quality(r_peaks: np.ndarray, good: np.ndarray, fs: float, n_samples: int,
                    params: QualityParams | None = None) -> dict[str, np.ndarray]:
    """Per-segment beat counts, good fraction and readability (default 10 s, >= 70% good beats)."""
    p = params or QualityParams()
    seg_len = int(round(p.segment_seconds * fs))
    n_seg = max(int(np.ceil(n_samples / seg_len)), 1)
    seg = np.minimum(np.asarray(r_peaks, dtype=np.int64) // seg_len, n_seg - 1)
    n_beats = np.bincount(seg, minlength=n_seg)
    n_good = np.bincount(seg, weights=np.asarray(good, dtype=float), minlength=n_seg).astype(int)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(n_beats > 0, n_good / n_beats, 0.0)
    readable = (n_beats >= p.min_beats_per_segment) & (frac >= p.min_good_fraction)
    return {"start_s": np.arange(n_seg) * p.segment_seconds, "n_beats": n_beats, "n_good": n_good,
            "good_fraction": frac, "readable": readable}
