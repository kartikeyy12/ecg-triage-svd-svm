"""Quality-gate tuning against distortion labels (M5a).

An artifact is defined by what the filter chain leaves in the beat: a noisy beat counts as distorted when the
processed, amplitude-normalised noisy beat differs from the SAME beat processed clean by more than tau
(relative L2 distance). This replaces the pre-filter SNR label, which wrongly called baseline wander an
artifact even though the 0.5 Hz high-pass removes most of it.

Scores are out-of-fold by RECORD: the template that scores a record never saw that record, so the false-reject
rate on clean normal beats (which sets the threshold) is an inter-patient figure, not a fitted-on-itself one.
All k values are evaluated at once from one SVD per fold (the residual of a rank-k projection follows from the
cumulative sum of squared coefficients).

For screening and education only. Not a medical device.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .quality import QualityGate
from .svdpca import SVDPCA

TINY = float(np.finfo(np.float64).tiny)
SCORE_TYPES = ("abs", "rel")
SCALAR_FEATURES = ("edge_offset", "hf_energy", "peak_abs")


@dataclass
class GateData:
    clean: np.ndarray          # every clean annotated beat (processed, normalised), shape (n, 234)
    classes: np.ndarray        # AAMI class letter per clean beat
    rec_clean: np.ndarray      # record id per clean beat
    eval_clean: np.ndarray     # sampled clean normal beats used for the noise tests
    rec_eval: np.ndarray       # record id per eval beat
    noisy: dict                # (noise_type, snr_db) -> noisy copy of eval_clean (same row order)


def rel_distortion(noisy: np.ndarray, clean: np.ndarray) -> np.ndarray:
    """Relative L2 distance between a processed noisy beat and the same beat processed clean."""
    n, c = np.asarray(noisy, dtype=np.float64), np.asarray(clean, dtype=np.float64)
    return np.linalg.norm(n - c, axis=1) / np.maximum(np.linalg.norm(c, axis=1), TINY)


def scalar_features(beats: np.ndarray, edge: int = 15) -> dict[str, np.ndarray]:
    """Simple per-beat statistics that could back an extra rule: window-edge offset, high-frequency energy, peak."""
    b = np.asarray(beats, dtype=np.float64)
    return {"edge_offset": np.maximum(np.abs(np.median(b[:, :edge], axis=1)), np.abs(np.median(b[:, -edge:], axis=1))),
            "hf_energy": np.mean(np.diff(b, axis=1) ** 2, axis=1),
            "peak_abs": np.max(np.abs(b), axis=1)}


def record_folds(records: np.ndarray, n_splits: int, seed: int) -> list[np.ndarray]:
    """Disjoint groups of record ids (random, near-equal sizes)."""
    uniq = np.unique(records)
    if len(uniq) < n_splits:
        raise ValueError("fewer records than folds")
    return [np.asarray(g) for g in np.array_split(np.random.default_rng(seed).permutation(uniq), n_splits)]


def multik_scores(beats: np.ndarray, mean: np.ndarray, components: np.ndarray, ks: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """'abs' and 'rel' artifact scores of every beat for every k in ks, shape (n_beats, len(ks)).

    Equals QualityGate(k, score_type).score for a gate fitted on the same template (components are nested).
    """
    c = np.asarray(beats, dtype=np.float64) - mean
    coef = c @ components.T
    total = np.sum(c * c, axis=1)
    cum = np.cumsum(coef * coef, axis=1)
    resid2 = np.maximum(total[:, None] - cum[:, np.asarray(ks) - 1], 0.0)
    abs_ = np.sqrt(resid2)
    return abs_, abs_ / np.maximum(np.sqrt(total), TINY)[:, None]


@dataclass
class OOFScores:
    ks: list
    eval: dict      # score type -> (n_eval, n_k)
    abn: dict       # score type -> (n_abn, n_k): clean S and V beats
    noisy: dict     # (noise, snr) -> score type -> (n_eval, n_k)


def gate_oof_scores(d: GateData, template_classes: tuple, ks: list, folds: list, rng: np.random.Generator,
                    template_cap: int = 30000) -> OOFScores:
    ks = [int(k) for k in ks]
    abn_idx = np.flatnonzero(np.isin(d.classes, ("S", "V")))
    new = lambda n: {st: np.full((n, len(ks)), np.nan) for st in SCORE_TYPES}  # noqa: E731
    ev, ab, nz = new(len(d.eval_clean)), new(len(abn_idx)), {key: new(len(d.eval_clean)) for key in d.noisy}

    def fill(dst, idx, beats, pca):
        a, r = multik_scores(beats, pca.mean_, pca.components_, ks)
        dst["abs"][idx], dst["rel"][idx] = a, r

    for test_recs in folds:
        use = np.isin(d.classes, template_classes) & ~np.isin(d.rec_clean, test_recs)
        tmpl = d.clean[use]
        if len(tmpl) > template_cap:
            tmpl = tmpl[rng.choice(len(tmpl), template_cap, replace=False)]
        pca = SVDPCA(max(ks)).fit(np.asarray(tmpl, dtype=np.float64))
        e_idx = np.flatnonzero(np.isin(d.rec_eval, test_recs))
        a_idx = np.flatnonzero(np.isin(d.rec_clean[abn_idx], test_recs))
        if len(e_idx):
            fill(ev, e_idx, d.eval_clean[e_idx], pca)
            for key, v in d.noisy.items():
                fill(nz[key], e_idx, v[e_idx], pca)
        if len(a_idx):
            fill(ab, a_idx, d.clean[abn_idx[a_idx]], pca)
    return OOFScores(ks, ev, ab, nz)


def _auc(neg: np.ndarray, pos: np.ndarray) -> float:
    if len(neg) < 2 or len(pos) < 20:
        return float("nan")
    return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))


def distortion_table(d: GateData, taus: list) -> pd.DataFrame:
    rows = []
    for (t, s), v in sorted(d.noisy.items()):
        dist = rel_distortion(v, d.eval_clean)
        row = {"noise": t, "snr_db": s, "n": len(dist), "distortion_median": float(np.median(dist)),
               "distortion_p90": float(np.quantile(dist, 0.9))}
        for tau in taus:
            row[f"frac_distorted_tau{tau:g}"] = float(np.mean(dist > tau))
        rows.append(row)
    return pd.DataFrame(rows)


def search_gate(oof: OOFScores, d: GateData, arm: str, taus: list, max_false_reject: float) -> pd.DataFrame:
    """One row per (k, score type, tau): detection of distorted beats, false reject of real S/V, J = detection - false reject."""
    dist = {key: rel_distortion(v, d.eval_clean) for key, v in d.noisy.items()}
    types = sorted({t for t, _ in d.noisy})
    rows = []
    for j, k in enumerate(oof.ks):
        for st in SCORE_TYPES:
            s_eval = oof.eval[st][:, j]
            thr = float(np.quantile(s_eval, 1.0 - max_false_reject))
            sv_fr = float(np.mean(oof.abn[st][:, j] > thr)) if oof.abn[st].shape[0] else 0.0
            for tau in taus:
                row = {"arm": arm, "k": k, "score": st, "tau": tau, "threshold": thr, "clean_false_reject": float(np.mean(s_eval > thr)),
                       "sv_false_reject": sv_fr}
                pooled = []
                for t in types:
                    sp = np.concatenate([oof.noisy[key][st][:, j][dist[key] > tau] for key in oof.noisy if key[0] == t])
                    row[f"n_pos_{t}"] = len(sp)
                    row[f"det_{t}"] = float(np.mean(sp > thr)) if len(sp) else float("nan")
                    row[f"auc_{t}"] = _auc(s_eval, sp)
                    pooled.append(sp)
                sp = np.concatenate(pooled)
                row["n_pos_pooled"], row["det_pooled"] = len(sp), float(np.mean(sp > thr)) if len(sp) else float("nan")
                row["auc_pooled"] = _auc(s_eval, sp)
                row["J"] = row["det_pooled"] - sv_fr
                rows.append(row)
    return pd.DataFrame(rows)


def choose(search: pd.DataFrame, tau: float) -> pd.Series:
    sub = search[np.isclose(search.tau, tau)].sort_values(["J", "auc_pooled", "k"], ascending=[False, False, True], kind="stable")
    return sub.iloc[0]


def reject_by_condition(oof: OOFScores, d: GateData, arm: str, k: int, st: str, thr: float, tau: float) -> pd.DataFrame:
    """Per (noise, SNR): share of beats rejected, share distorted, detection among distorted, rejection among the rest."""
    j = oof.ks.index(int(k))
    rows = []
    for key, v in sorted(d.noisy.items()):
        rej = oof.noisy[key][st][:, j] > thr
        dis = rel_distortion(v, d.eval_clean) > tau
        rows.append({"arm": arm, "noise": key[0], "snr_db": key[1], "n": len(rej), "reject_rate": float(np.mean(rej)),
                     "frac_distorted": float(np.mean(dis)),
                     "detect_among_distorted": float(np.mean(rej[dis])) if dis.any() else float("nan"),
                     "reject_among_undistorted": float(np.mean(rej[~dis])) if (~dis).any() else float("nan")})
    return pd.DataFrame(rows)


def scalar_feature_auc(d: GateData, tau: float) -> pd.DataFrame:
    """AUC of simple per-beat statistics for 'distorted vs clean', per noise type (information for extra rules)."""
    neg = scalar_features(d.eval_clean)
    rows = []
    for t in sorted({t for t, _ in d.noisy}):
        keys = [key for key in d.noisy if key[0] == t]
        pos_beats = np.vstack([v[rel_distortion(v, d.eval_clean) > tau] for v in (d.noisy[key] for key in keys)])
        pos = scalar_features(pos_beats) if len(pos_beats) else {n: np.array([]) for n in SCALAR_FEATURES}
        for n in SCALAR_FEATURES:
            rows.append({"noise": t, "feature": n, "n_pos": len(pos[n]), "auc": _auc(neg[n], pos[n])})
    return pd.DataFrame(rows)


def fit_final_gate(d: GateData, template_classes: tuple, k: int, st: str, threshold: float, rng: np.random.Generator,
                   template_cap: int = 30000) -> QualityGate:
    tmpl = d.clean[np.isin(d.classes, template_classes)]
    if len(tmpl) > template_cap:
        tmpl = tmpl[rng.choice(len(tmpl), template_cap, replace=False)]
    g = QualityGate(int(k), st).fit(tmpl)
    g.threshold = float(threshold)
    return g


def tune_arm(d: GateData, arm: str, template_classes: tuple, ks: list, taus: list, tune_tau: float, folds: list,
             max_false_reject: float, rng: np.random.Generator, template_cap: int = 30000):
    """OOF scores -> search table -> winner at tune_tau -> final gate fitted on all training records."""
    oof = gate_oof_scores(d, template_classes, ks, folds, rng, template_cap)
    search = search_gate(oof, d, arm, taus, max_false_reject)
    best = choose(search, tune_tau)
    gate = fit_final_gate(d, template_classes, int(best.k), str(best.score), float(best.threshold), rng, template_cap)
    reject = reject_by_condition(oof, d, arm, int(best.k), str(best.score), float(best.threshold), tune_tau)
    return oof, search, best, gate, reject
