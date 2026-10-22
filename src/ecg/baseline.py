"""Personal baseline (M6): how far is each beat from THIS person's own normal beat shape?

From a calibration window of good beats (the first 60 s of a recording) the baseline fits its own SVD subspace
(`SVDPCA`). Per-beat deviation = reconstruction error in that subspace and Mahalanobis distance in its PCA space,
each turned into a robust z score (median / MAD of the calibration scores) and combined as the larger of the two.

Calibration scores are CROSS-FITTED (contiguous blocks, each scored by a subspace fitted on the other blocks), so
the threshold does not come from scoring beats the subspace was fitted on. t_base = max(t_floor, margin x percentile
of the calibration deviations), unless a fixed value is given.

NOT the artifact gate: a person-specific template would make this person's ectopic beats look like artifacts.
Artifacts are rejected earlier by the population gate in ecg.quality.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from .svdpca import SVDPCA


@dataclass
class BaselineParams:
    k: int = 3                      # subspace dimension for the reconstruction error
    n_mahal: int = 3                # PCA components used for the Mahalanobis distance
    n_folds: int = 4                # contiguous blocks for the cross-fitted calibration scores
    percentile: float = 99.0        # of the calibration deviations
    margin: float = 1.5             # multiplier on that percentile
    t_floor: float = 3.0            # smallest allowed threshold (robust-z units)
    min_beats: int = 30             # fewer good calibration beats -> baseline unavailable
    scale_floor_frac: float = 0.25  # robust scale is at least this fraction of the median score

    @classmethod
    def from_cfg(cls, cfg: dict[str, Any] | None) -> "BaselineParams":
        c = (cfg or {}).get("baseline", {}) or {}
        return cls(**{f.name: c[f.name] for f in fields(cls) if f.name in c and c[f.name] is not None})


def _fit_subspace(X: np.ndarray, p: BaselineParams):
    kmax = int(min(max(p.k, p.n_mahal), X.shape[0] - 2, X.shape[1]))
    pca = SVDPCA(kmax).fit(X)
    mean, comps = np.asarray(pca.mean_), np.asarray(pca.components_)
    z = (X - mean) @ comps.T
    var = z.var(axis=0, ddof=1)
    var = np.maximum(var, np.finfo(np.float64).eps * (1.0 + float(var.max())))
    return mean, comps, var


def _raw_scores(X: np.ndarray, mean: np.ndarray, comps: np.ndarray, var: np.ndarray, p: BaselineParams):
    c = np.asarray(X, dtype=np.float64) - mean
    z = c @ comps.T
    kk, mm = min(p.k, len(comps)), min(p.n_mahal, len(comps))
    recon = np.linalg.norm(c - z[:, :kk] @ comps[:kk], axis=1)
    mahal = np.sqrt(np.sum(z[:, :mm] ** 2 / var[:mm], axis=1))
    return recon, mahal


def _robust_stats(s: np.ndarray, floor_frac: float) -> tuple[float, float]:
    med = float(np.median(s))
    scale = max(1.4826 * float(np.median(np.abs(s - med))), floor_frac * abs(med), 1e-12)
    return med, scale


class PersonalBaseline:
    """Fit on calibration beats; score and flag later beats. Beats must be in the same units as at fit time."""

    def __init__(self, params: BaselineParams | None = None, t_base: float | None = None) -> None:
        self.p = params or BaselineParams()
        self.t_fixed = t_base
        self.t_base: float | None = None

    def fit(self, beats: np.ndarray) -> "PersonalBaseline":
        X = np.asarray(beats, dtype=np.float64)
        p = self.p
        if X.ndim != 2 or len(X) < p.min_beats:
            raise ValueError(f"need at least {p.min_beats} good calibration beats, got {0 if X.ndim != 2 else len(X)}")
        n = len(X)
        rec, mah = np.empty(n), np.empty(n)
        for block in np.array_split(np.arange(n), p.n_folds):
            train = np.setdiff1d(np.arange(n), block)
            sub = _fit_subspace(X[train], p)
            rec[block], mah[block] = _raw_scores(X[block], *sub, p)
        self.stats_ = {"recon": _robust_stats(rec, p.scale_floor_frac), "mahal": _robust_stats(mah, p.scale_floor_frac)}
        self.mean_, self.components_, self.var_ = _fit_subspace(X, p)
        self.calibration_dev_ = self._deviation(rec, mah)
        self.n_fit_ = n
        self.t_base = (float(self.t_fixed) if self.t_fixed is not None
                       else max(p.t_floor, p.margin * float(np.percentile(self.calibration_dev_, p.percentile))))
        return self

    def _z(self, name: str, s: np.ndarray) -> np.ndarray:
        med, scale = self.stats_[name]
        return (s - med) / scale

    def _deviation(self, recon: np.ndarray, mahal: np.ndarray) -> np.ndarray:
        return np.maximum(self._z("recon", recon), self._z("mahal", mahal))

    def scores(self, beats: np.ndarray) -> dict[str, np.ndarray]:
        """recon, mahal (raw), z_recon, z_mahal and dev = max(z_recon, z_mahal) for each beat."""
        if self.t_base is None:
            raise RuntimeError("baseline is not fitted")
        rec, mah = _raw_scores(np.asarray(beats, dtype=np.float64), self.mean_, self.components_, self.var_, self.p)
        zr, zm = self._z("recon", rec), self._z("mahal", mah)
        return {"recon": rec, "mahal": mah, "z_recon": zr, "z_mahal": zm, "dev": np.maximum(zr, zm)}

    def flag(self, beats: np.ndarray) -> np.ndarray:
        return self.scores(beats)["dev"] > self.t_base

    def summary(self) -> dict[str, Any]:
        return {"n_fit": int(self.n_fit_), "t_base": float(self.t_base), "k": self.p.k, "n_mahal": self.p.n_mahal,
                "percentile": self.p.percentile, "margin": self.p.margin, "t_floor": self.p.t_floor,
                "fixed_threshold": self.t_fixed is not None}


def window_mask(t_s: np.ndarray, good: np.ndarray, start_s: float, seconds: float) -> np.ndarray:
    """Good beats whose R time lies in [start_s, start_s + seconds)."""
    t = np.asarray(t_s, dtype=np.float64)
    return np.asarray(good, dtype=bool) & (t >= start_s) & (t < start_s + seconds)


def self_validation(beats: np.ndarray, t_s: np.ndarray, good: np.ndarray, params: BaselineParams | None = None,
                    fit_s: float = 40.0, holdout_s: float = 20.0, start_s: float = 0.0,
                    t_base: float | None = None, holdout_good: np.ndarray | None = None) -> dict[str, Any]:
    """Fit on the good beats of [start, start+fit_s), count flags among good beats of the next holdout_s seconds.

    Flags here are false alarms only if every holdout beat is normal for this person; the caller decides which
    beats to pass (e.g. annotated normal beats of a SIMULATED recording).
    """
    beats = np.asarray(beats, dtype=np.float64)
    fit_m = window_mask(t_s, good, start_s, fit_s)
    hold_ok = np.asarray(good, dtype=bool) if holdout_good is None else (np.asarray(good, dtype=bool) & np.asarray(holdout_good, dtype=bool))
    hold_m = window_mask(t_s, hold_ok, start_s + fit_s, holdout_s)
    out: dict[str, Any] = {"ok": False, "n_fit": int(fit_m.sum()), "n_holdout": int(hold_m.sum()),
                           "fit_s": fit_s, "holdout_s": holdout_s}
    if fit_m.sum() < (params or BaselineParams()).min_beats or hold_m.sum() == 0:
        out["reason"] = "too few good beats in the fit or holdout window"
        return out
    bl = PersonalBaseline(params, t_base).fit(beats[fit_m])
    flagged = bl.flag(beats[hold_m])
    n_flag = int(flagged.sum())
    out.update({"ok": True, "t_base": bl.t_base, "n_flagged": n_flag, "fp_rate": n_flag / int(hold_m.sum()),
                "fp_per_hour": n_flag / holdout_s * 3600.0})
    return out
