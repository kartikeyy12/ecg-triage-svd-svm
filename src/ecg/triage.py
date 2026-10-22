"""Rank 10 s segments by suspicion so a reviewer looks at the most suspicious strips first.

suspicion(segment) = ( sum over GOOD beats of max(p_S + p_V, baseline_flag)  +  w * CV(RR) ) * quality

- p_S + p_V: prior-corrected SVM probability of an abnormal beat (0 if the beat was not judged).
- baseline_flag: 1 if the personal-baseline deviation exceeded t_base, else 0.
- CV(RR): std/mean (ddof=1) of the intervals between consecutive GOOD beats in the segment (plausible range only;
  needs >= 2 intervals, else 0). Ectopic beats are deliberately NOT removed here: irregularity is the point.
- w = rr_irregularity_weight: rule (not tuned on any data): RR CV 0.2 counts like one fully flagged beat, w = 1/0.2 = 5.
- quality = good_fraction * coverage of the segment (both in [0, 1]).
Unreadable segments are never ranked. Segments are fixed, non-overlapping 10 s bins, so the top-k never overlap.
Segments are NOT filtered on suspicion > 0: the top k readable segments are always returned, and the reason column
says when nothing was flagged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RR_CV_REFERENCE = 0.2  # CV that counts like one flagged beat -> weight = 1 / RR_CV_REFERENCE


def _segment_rr_cv(g: pd.DataFrame, fs: float, rr_min_s: float, rr_max_s: float) -> float:
    g = g.sort_values("beat")
    good = g["good"].eq(True).to_numpy()
    idx = g["beat"].to_numpy(dtype=np.int64)
    samp = g["sample"].to_numpy(dtype=float)
    if len(g) < 2:
        return 0.0
    dt = (samp[1:] - samp[:-1]) / float(fs)
    m = (idx[1:] - idx[:-1] == 1) & good[:-1] & good[1:] & (dt >= rr_min_s) & (dt <= rr_max_s)
    v = dt[m]
    if len(v) < 2 or v.mean() <= 0:
        return 0.0
    return float(v.std(ddof=1) / v.mean())


def rank_segments(beats: pd.DataFrame, segments: pd.DataFrame, fs: float, rr_weight: float,
                  top_k: int | None = 5, strip_seconds: float = 10.0,
                  rr_min_s: float = 0.25, rr_max_s: float = 3.0) -> pd.DataFrame:
    """Return readable segments sorted by suspicion (rank 1 = most suspicious); top_k rows if top_k is not None."""
    if rr_weight is None:
        raise ValueError("triage.rr_irregularity_weight is not set in the config")
    cols = ["rank", "segment", "start_s", "end_s", "n_good", "n_flag_svm", "n_flag_base", "n_flag", "rr_cv",
            "beat_score", "quality", "suspicion", "reason"]
    seg = segments[segments["readable"].eq(True)]
    rows = []
    for _, s in seg.iterrows():
        g = beats[beats["segment"] == s["segment"]]
        gg = g[g["good"].eq(True)]
        p = (gg["p_S"].fillna(0.0) + gg["p_V"].fillna(0.0)).clip(0, 1).to_numpy()
        fb = gg["flag_base"].eq(True).to_numpy().astype(float)
        beat_score = float(np.maximum(p, fb).sum())
        cv = _segment_rr_cv(g, fs, rr_min_s, rr_max_s)
        cov = float(s["coverage"]) if "coverage" in segments.columns and pd.notna(s["coverage"]) else 1.0
        quality = float(np.clip(float(s["good_fraction"]) * cov, 0.0, 1.0))
        n_svm = int(gg["flag_svm"].eq(True).sum())
        n_base = int(gg["flag_base"].eq(True).sum())
        n_flag = int(gg["flag"].eq(True).sum())
        parts = []
        if n_svm:
            parts.append(f"{n_svm} SVM")
        if n_base:
            parts.append(f"{n_base} baseline")
        reason = ("flagged beats: " + ", ".join(parts)) if parts else "no flagged beats"
        if cv * rr_weight >= 0.5:
            reason += f"; RR irregularity (CV {cv:.2f})"
        rows.append({
            "rank": 0, "segment": int(s["segment"]), "start_s": float(s["start_s"]),
            "end_s": float(s["start_s"]) + float(strip_seconds), "n_good": int(len(gg)),
            "n_flag_svm": n_svm, "n_flag_base": n_base, "n_flag": n_flag, "rr_cv": cv,
            "beat_score": beat_score, "quality": quality,
            "suspicion": (beat_score + float(rr_weight) * cv) * quality, "reason": reason,
        })
    out = pd.DataFrame(rows, columns=cols)
    if len(out) == 0:
        return out
    out = out.sort_values(["suspicion", "start_s"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out if top_k is None else out.head(int(top_k)).reset_index(drop=True)


def top_segments(analysis: dict, fs: float, cfg: dict) -> pd.DataFrame:
    """Top-k suspicious readable segments of an analyse_recording() result, parameters from the config."""
    t = cfg["triage"]
    q = cfg["quality"]
    return rank_segments(analysis["beats"], analysis["segments"], fs, t["rr_irregularity_weight"],
                         top_k=t["top_k"], strip_seconds=t["strip_seconds"],
                         rr_min_s=q["rr_min_s"], rr_max_s=q["rr_max_s"])
