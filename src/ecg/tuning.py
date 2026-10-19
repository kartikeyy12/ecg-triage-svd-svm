"""Helpers for the DS1-only re-tune of the beat classifier.

Record-balanced repeated folds, label-free record normalisation, prior correction of probabilities and an
RR-only diagnostic pipeline. Nothing in here loads or touches DS2.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

from .beats import BEAT_LEN
from .features import RR_COLS


FOLD_SEED_STEP = 7919          # fold assignment of repeat r uses seed + FOLD_SEED_STEP * r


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


def record_median_beat(beats: np.ndarray, good: np.ndarray | None = None) -> np.ndarray:
    """Median beat of one recording (over its good beats when a mask is given)."""
    b = np.asarray(beats, dtype=np.float64)
    if good is not None:
        b = b[np.asarray(good, dtype=bool)]
    if len(b) == 0:
        raise ValueError("no beats to take a median from")
    return np.median(b, axis=0)


def subtract_median_beat(beats: np.ndarray, median: np.ndarray) -> np.ndarray:
    return np.asarray(beats, dtype=np.float64) - np.asarray(median, dtype=np.float64)


def _fit_predict(factory, X, y, tr_all, te, mask, proba):
    tr = tr_all[mask[tr_all]]
    pipe = factory()
    pipe.fit(X[tr], y[tr])
    if list(pipe.classes_) != ["N", "S", "V"]:
        raise ValueError(f"unexpected class order {list(pipe.classes_)}")
    out = {"te": te, "pred": pipe.predict(X[te]), "dec": pipe.decision_function(X[te])}
    if proba:
        p = pipe.predict_proba(X[te])
        out["proba"] = p
        out["proba_corr"] = prior_correct(p, prior_weights(y[tr_all], y[tr]))
    return out


def oof_scores(factory, X: np.ndarray, y: np.ndarray, mask: np.ndarray, folds_per_repeat: list, proba: bool = False,
               n_jobs: int = 1) -> list[dict]:
    """Pooled out-of-fold output for each repeat: {'pred', 'dec'[, 'proba', 'proba_corr']}, each with one row per beat.

    Each fold trains on the subsample `mask` of the other records. proba_corr rescales the Platt probabilities by
    (true prior / training prior), both taken from the fold's TRAINING records only.
    """
    tasks = [(r, tr, te) for r, folds in enumerate(folds_per_repeat) for tr, te in folds]
    res = Parallel(n_jobs=n_jobs)(delayed(_fit_predict)(factory, X, y, tr, te, mask, proba) for _, tr, te in tasks)
    outs = []
    for _ in folds_per_repeat:
        o = {"pred": np.empty(len(y), dtype=y.dtype), "dec": np.zeros((len(y), 3))}
        if proba:
            o["proba"], o["proba_corr"] = np.zeros((len(y), 3)), np.zeros((len(y), 3))
        outs.append(o)
    for (r, _, _), o in zip(tasks, res):
        for k in outs[r]:
            outs[r][k][o["te"]] = o[k]
    return outs
