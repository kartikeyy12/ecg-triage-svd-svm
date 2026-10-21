"""Helpers for the noise-robustness test (M5b): record normalisation over a chosen beat subset, probability-based
flagging with the stored prior correction and threshold, and per-condition metrics for gate off vs on.

Gate off: every beat is classified; the record's median beat comes from all of the record's beats (as in training).
Gate on: beats the gate rejects are excluded, and the record's median beat comes from the accepted beats only.
Rejected beats are never counted as abnormal (they are simply not judged).

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import numpy as np

from .tuning import prior_correct


def normalise_per_record(beats: np.ndarray, rec: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Subtract each record's median beat, taken over the beats where `use` is True (all of the record's beats get the subtraction)."""
    out = np.array(beats, dtype=np.float64, copy=True)
    use = np.asarray(use, dtype=bool)
    for r in np.unique(rec):
        m = rec == r
        u = m & use
        if not u.any():
            continue                                # no usable beats: the record's beats are never classified
        out[m] -= np.median(out[u], axis=0)
    return out


def classify_beats(pipeline, prior_weights, t_svm: float, beats_norm: np.ndarray, rr: np.ndarray) -> dict[str, np.ndarray]:
    """Prior-corrected class probabilities, argmax labels and the abnormal flag p_S + p_V > t_svm."""
    X = np.hstack([np.asarray(beats_norm, dtype=np.float64), np.asarray(rr, dtype=np.float64)])
    q = prior_correct(pipeline.predict_proba(X), np.asarray(prior_weights, dtype=np.float64))
    classes = np.array(list(pipeline.classes_))
    return {"proba": q, "label": classes[q.argmax(axis=1)], "flag": (q[:, 1] + q[:, 2]) > t_svm}


def flag_metrics(y: np.ndarray, flag: np.ndarray, accepted: np.ndarray) -> dict[str, float]:
    """Abnormal-flag metrics on the accepted beats, plus the overall sensitivity that counts rejected abnormal beats as missed."""
    y, flag, acc = np.asarray(y), np.asarray(flag, bool), np.asarray(accepted, bool)
    abn = np.isin(y, ("S", "V"))
    tp, fp = int((abn & flag & acc).sum()), int((~abn & flag & acc).sum())
    fn = int((abn & ~flag & acc).sum())
    n_acc_normal = int(((y == "N") & acc).sum())
    se = tp / (tp + fn) if tp + fn else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * se * ppv / (se + ppv) if se == se and ppv == ppv and se + ppv > 0 else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "se_remaining": se, "ppv_remaining": ppv, "f1_remaining": f1,
            "se_overall": tp / int(abn.sum()) if abn.sum() else float("nan"),
            "false_flag_rate_N": int(((y == "N") & flag & acc).sum()) / n_acc_normal if n_acc_normal else float("nan"),
            "n_abnormal": int(abn.sum()), "n_accepted": int(acc.sum())}


def reject_rates(y: np.ndarray, accepted: np.ndarray) -> dict[str, float]:
    y, acc = np.asarray(y), np.asarray(accepted, bool)
    out = {"reject_rate": float(1.0 - acc.mean())}
    for c in ("N", "S", "V"):
        m = y == c
        out[f"reject_rate_{c}"] = float(1.0 - acc[m].mean()) if m.any() else float("nan")
    return out
