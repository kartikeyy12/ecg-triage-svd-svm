"""Helpers for the SIMULATED own-recording validation (M6): labelling detected beats from the source annotations and
injecting real MIT-BIH V beats at random good positions (beat-table level).

Everything built with these helpers comes from simulated recordings (MIT-BIH based) and must be labelled SIMULATED.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import numpy as np

from .analysis import BeatTable, copy_table


def label_beats(r: np.ndarray, ann_samples: np.ndarray, ann_classes: np.ndarray, tol: int) -> np.ndarray:
    """AAMI class of the nearest annotation within `tol` samples, else 'unmatched'."""
    r = np.asarray(r, dtype=np.int64)
    order = np.argsort(ann_samples)
    ann = np.asarray(ann_samples, dtype=np.int64)[order]
    cls = np.asarray(ann_classes)[order]
    if len(ann) == 0 or len(r) == 0:
        return np.full(len(r), "unmatched", dtype="<U9")
    i = np.searchsorted(ann, r)
    left, right = np.clip(i - 1, 0, len(ann) - 1), np.clip(i, 0, len(ann) - 1)
    dl, dr = np.abs(r - ann[left]), np.abs(r - ann[right])
    j = np.where(dl <= dr, left, right)
    return np.where(np.minimum(dl, dr) <= tol, cls[j], "unmatched").astype("<U9")


def choose_hosts(eligible: np.ndarray, n: int, rng: np.random.Generator, min_gap: int = 5) -> np.ndarray:
    """Randomly pick up to n indices among eligible[True], no two within `min_gap` beats of each other."""
    elig = np.asarray(eligible, dtype=bool)
    taken = np.zeros(len(elig), dtype=bool)
    chosen: list[int] = []
    for i in rng.permutation(np.flatnonzero(elig)):
        if len(chosen) >= n:
            break
        if taken[max(i - min_gap, 0): i + min_gap + 1].any():
            continue
        taken[i] = True
        chosen.append(int(i))
    return np.sort(np.array(chosen, dtype=int))


def inject_ectopy(tab: BeatTable, idx: np.ndarray, pool_beats: np.ndarray, pool_rr: np.ndarray, gate,
                  rng: np.random.Generator, use_pool_rr: bool) -> tuple[BeatTable, np.ndarray, np.ndarray]:
    """Replace the waveforms at host beats `idx` by randomly drawn real V beats (same normalisation as the host).

    use_pool_rr=True also takes the V beat's own RR feature row (a real premature pattern), False keeps the host's RR
    (waveform-only test). The population quality gate is re-applied: an injected beat the gate rejects is no longer good.
    Returns (new table, gate-rejected mask over idx, pool indices used). The input table is not modified.
    """
    new = copy_table(tab)
    idx = np.asarray(idx, dtype=int)
    pick = rng.integers(0, len(pool_beats), len(idx))
    new.beats[idx] = np.asarray(pool_beats, dtype=np.float64)[pick]
    if use_pool_rr:
        new.rr[idx] = np.asarray(pool_rr, dtype=np.float64)[pick]
    s = gate.score(new.beats[idx])
    rejected = s > gate.threshold
    new.score[idx] = s
    new.good[idx] = ~rejected
    new.reason[idx] = np.where(rejected, "svd", "")
    return new, rejected, pick
