"""Shared training helpers: datasets, pipelines, record-grouped cross-validation.

Cross-validation is always by RECORD (GroupKFold) inside DS1; DS2 is never used for any choice.
Training uses all S and V beats plus at most `train_n_per_record` N beats per record (documented
subsample, keeps SVC training tractable); evaluation always uses ALL beats of the held-out records.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any, Callable

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import FeatureExtractor, n_features_out


def load_beats(path: str | Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def design_matrix(d: dict[str, np.ndarray]) -> np.ndarray:
    return np.hstack([d["X"].astype(np.float64), d["rr"].astype(np.float64)])


def make_pipeline(kind: str, n_components: int | None, use_rr: bool, kernel: str, C: float, gamma_mult: float = 1.0,
                  probability: bool = False, seed: int = 42) -> Pipeline:
    """FeatureExtractor -> StandardScaler -> SVC(class_weight='balanced').

    gamma = gamma_mult / n_features, which equals scikit-learn's 'scale' for unit-variance features.
    """
    nf = n_features_out(kind, n_components, use_rr)
    # scikit-learn 1.9 deprecates SVC(probability=True) (Platt scaling, Platt 1999); it still works until 1.11
    warnings.filterwarnings("ignore", message=".*`probability` parameter was deprecated.*", category=FutureWarning)
    svc = SVC(kernel=kernel, C=C, gamma=(gamma_mult / nf) if kernel == "rbf" else "scale", class_weight="balanced",
              probability=probability, random_state=seed, cache_size=200)
    return Pipeline([("features", FeatureExtractor(kind, n_components, use_rr)), ("scaler", StandardScaler()), ("svm", svc)])


def subsample_mask(y: np.ndarray, rec: np.ndarray, cap_n_per_record: int, rng: np.random.Generator) -> np.ndarray:
    """All non-N beats, plus at most `cap_n_per_record` randomly chosen N beats per record."""
    mask = y != "N"
    for r in np.unique(rec):
        idx = np.flatnonzero((rec == r) & (y == "N"))
        if len(idx) > cap_n_per_record:
            idx = rng.choice(idx, cap_n_per_record, replace=False)
        mask[idx] = True
    return mask


def group_folds(rec: np.ndarray, n_splits: int) -> list[tuple[np.ndarray, np.ndarray]]:
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(rec)), groups=rec))


def _fold(factory: Callable[[], Pipeline], X, y, tr, te, proba: bool):
    pipe = factory()
    pipe.fit(X[tr], y[tr])
    return te, pipe.predict(X[te]), (pipe.predict_proba(X[te]) if proba else None)


def oof_predict(factory: Callable[[], Pipeline], X: np.ndarray, y: np.ndarray, rec: np.ndarray, train_mask: np.ndarray,
                n_splits: int, proba: bool = False, n_jobs: int = 1):
    """Out-of-fold predictions for every beat; each fold trains on the subsample of the other records."""
    folds = [(tr[train_mask[tr]], te) for tr, te in group_folds(rec, n_splits)]
    res = Parallel(n_jobs=n_jobs)(delayed(_fold)(factory, X, y, tr, te, proba) for tr, te in folds)
    pred = np.empty(len(y), dtype=y.dtype)
    pr = np.full((len(y), 3), np.nan) if proba else None
    for te, p, pp in res:
        pred[te] = p
        if proba:
            pr[te] = pp
    return pred, pr


def timed_fit(pipe: Pipeline, X: np.ndarray, y: np.ndarray) -> float:
    t0 = time.perf_counter()
    pipe.fit(X, y)
    return time.perf_counter() - t0
