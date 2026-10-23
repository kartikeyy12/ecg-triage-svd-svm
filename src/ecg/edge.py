"""Edge guard: ignore the personal-baseline flag for beats close to unusable signal.

Beats next to a leads-off / saturated / gap stretch sit at the edge of a separately filtered run and are distorted by
the zero-phase filter. Seen on a SIMULATED recording: two normal-looking beats 0.4 s and 1.3 s before a leads-off
stretch had baseline deviations of 40 and 12 (SVM probability of abnormal 0.001) and made the top-ranked strip.
Rule: guard = 2.0 s, about 6 time constants of the 0.5 Hz high-pass (1 / (2 pi 0.5) = 0.32 s); physical reasoning, not
tuned on DS2. Only flag_base is suppressed (SVM flags and beat quality are untouched); the beat stays in the table with
near_unusable = True. The baseline tuning on DS1 simulations was done without this guard; it can only remove flags.
Not handled: the first and last seconds of a recording.
"""
from __future__ import annotations

import numpy as np


def distance_to_unusable_s(y, samples, fs: float) -> np.ndarray:
    """Distance in seconds from each sample index to the nearest non-finite sample of y (inf if y is fully finite)."""
    bad = np.flatnonzero(~np.isfinite(np.asarray(y, dtype=float)))
    samples = np.asarray(samples, dtype=np.int64)
    if len(bad) == 0:
        return np.full(len(samples), np.inf)
    pos = np.searchsorted(bad, samples)
    left = bad[np.clip(pos - 1, 0, len(bad) - 1)]
    right = bad[np.clip(pos, 0, len(bad) - 1)]
    return np.minimum(np.abs(samples - left), np.abs(right - samples)) / float(fs)


def apply_edge_guard(analysis: dict, fs: float, guard_s: float) -> dict:
    """Modify analysis['beats'] (and info counters) in place; returns analysis."""
    b, info = analysis["beats"], analysis["info"]
    b["near_unusable"] = False
    y = getattr(getattr(analysis.get("table"), "fe", None), "y", None)
    n_near = n_sup = 0
    if y is not None and guard_s and guard_s > 0 and len(b):
        near = distance_to_unusable_s(y, b["sample"].to_numpy(), fs) <= guard_s
        b["near_unusable"] = near
        sup = near & b["flag_base"].eq(True).to_numpy()
        n_near, n_sup = int(near.sum()), int(sup.sum())
        if n_sup:
            fsvm = b["flag_svm"].eq(True).to_numpy()
            fbase = b["flag_base"].eq(True).to_numpy() & ~sup
            b["flag_base"] = fbase
            b["flag"] = fsvm | fbase
            b["flag_reason"] = np.where(fsvm & fbase, "svm+baseline", np.where(fsvm, "svm", np.where(fbase, "baseline", "")))
            g = b["good"].eq(True).to_numpy()
            for key, val in (("n_flag_svm", (fsvm & g).sum()), ("n_flag_base", (fbase & g).sum()),
                             ("n_flag_any", ((fsvm | fbase) & g).sum()), ("n_flag_both", (fsvm & fbase & g).sum())):
                if key in info:
                    info[key] = int(val)
    info["edge_guard"] = {"guard_s": float(guard_s or 0.0), "n_near_unusable": n_near, "n_baseline_flags_suppressed": n_sup}
    return analysis
