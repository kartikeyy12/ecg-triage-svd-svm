"""Helpers for the DS1-only re-tune of the beat classifier.

Record-balanced repeated folds, label-free record normalisation, prior correction of probabilities and an
RR-only diagnostic pipeline. Nothing in here loads or touches DS2.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from .beats import BEAT_LEN
from .features import RR_COLS


def balanced_group_folds(y: np.ndarray, rec: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Record-grouped folds with the abnormal (non-N) beats spread over the folds; the assignment varies with seed.

    Returns [(train_idx, test_idx), ...]. A record is never split across train and test.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(rec)
    if len(uniq) < n_splits:
        raise ValueError("fewer records than folds")
    weight = np.array([float(np.sum((rec == r) & (y != "N"))) + 1.0 for r in uniq])
    order = np.argsort(-(weight * rng.uniform(0.6, 1.4, len(uniq))))
    load = np.zeros(n_splits)
    fold_of = np.empty(len(uniq), dtype=int)
    for i in order:
        f = int(np.argmin(load + 1e-6 * rng.random(n_splits)))
        fold_of[i] = f
        load[f] += weight[i]
    per_beat = fold_of[np.searchsorted(uniq, rec)]
    return [(np.flatnonzero(per_beat != f), np.flatnonzero(per_beat == f)) for f in range(n_splits)]


def record_median_removed(beats: np.ndarray, rec: np.ndarray) -> np.ndarray:
    """Subtract each record's own median beat (label-free, per-record). Needs the whole recording, so offline only."""
    out = np.array(beats, dtype=np.float64, copy=True)
    for r in np.unique(rec):
        m = rec == r
        out[m] -= np.median(out[m], axis=0)
    return out


def prior_weights(y_true_pool: np.ndarray, y_train: np.ndarray, classes: tuple[str, ...] = ("N", "S", "V")) -> np.ndarray:
    """Class-wise ratio (true prior) / (training prior). Both priors come from the TRAINING side only."""
    pt = np.array([np.mean(y_true_pool == c) for c in classes])
    pr = np.array([np.mean(y_train == c) for c in classes])
    if np.any(pr == 0) or np.any(pt == 0):
        raise ValueError("a class is missing from the training data")
    return pt / pr


def prior_correct(proba: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Rescale class probabilities by w and renormalise rows to sum to 1."""
    q = np.asarray(proba, dtype=np.float64) * np.asarray(w, dtype=np.float64)
    return q / q.sum(axis=1, keepdims=True)


def _rr_columns(X: np.ndarray) -> np.ndarray:
    return np.asarray(X)[:, BEAT_LEN:]


def make_rr_only_pipeline(C: float, gamma_mult: float, seed: int = 42, probability: bool = False) -> Pipeline:
    """Diagnostic arm: RR features only (no beat shape). gamma = gamma_mult / n_features."""
    svc = SVC(kernel="rbf", C=C, gamma=gamma_mult / len(RR_COLS), class_weight="balanced", probability=probability,
              random_state=seed, cache_size=200)
    return Pipeline([("rr", FunctionTransformer(_rr_columns)), ("scaler", StandardScaler()), ("svm", svc)])
