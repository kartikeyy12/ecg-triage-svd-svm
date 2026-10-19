#!/usr/bin/env python
"""DS1-only diagnostics and re-tune of the beat classifier (M4, second pass).

DS2 is NOT loaded anywhere in this script (tests/test_tuning.py enforces it). Everything is record-grouped,
repeated cross-validation inside DS1; the folds are re-drawn for each repeat with the abnormal beats spread over folds.

Stages (all by default; a later stage can resume from the files an earlier run wrote):
  diag   diagnostic arms at the first-run C/gamma: RR only, beat only, beat + RR, more components, record-normalised beats
  grid   wider grid: n_components x C x gamma_mult x {plain, record-normalised beats}, N cap 250 per record
  caps   the best few grid configs re-run with larger N caps per record (smaller gap to the true class priors)
  prior  at the winner: raw vs prior-corrected Platt probabilities (log-loss, Brier, argmax macro-F1, abnormal flag)

Selection criterion (config tune.criterion): ap_SV = mean of the average precision of S-vs-rest and V-vs-rest computed
from the SVC decision scores (threshold free); macro-F1 is always reported beside it. Configs within tune.tol of the
best are tied and the simplest wins (plain beats, fewest components, smaller cap, smaller C, smaller gamma).

    nohup make tune > tune.log 2>&1 &        # then: tail -f tune.log ; --quick is a short smoke run

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.metrics import average_precision_score, log_loss  # noqa: E402

from ecg import DISCLAIMER  # noqa: E402
from ecg.beats import BEAT_LEN  # noqa: E402
from ecg.config import ROOT, load_config, set_seeds  # noqa: E402
from ecg.metrics import CLASSES, aami_report, binary_report  # noqa: E402
from ecg.modeling import design_matrix, load_beats, make_pipeline, subsample_mask  # noqa: E402
from ecg.results import update_results  # noqa: E402
from ecg.tuning import (balanced_group_folds, make_rr_only_pipeline, prior_correct, prior_weights,  # noqa: E402
                        record_median_removed)

log = logging.getLogger("tune_ds1")

KEYS = ["arm", "kind", "n", "use_rr", "C", "gm", "recnorm", "cap"]
METRICS = ["macro_f1", "ap_SV", "ap_S", "ap_V", "ap_abn", "se_S", "ppv_S", "se_V", "ppv_V", "seconds"]
FOLD_SEED_STEP = 7919


def build(cfg: dict, seed: int, probability: bool = False):
    if cfg["kind"] == "rr_only":
        return make_rr_only_pipeline(float(cfg["C"]), float(cfg["gm"]), seed, probability)
    return make_pipeline("pca", int(cfg["n"]), bool(cfg["use_rr"]), "rbf", float(cfg["C"]), float(cfg["gm"]),
                         probability=probability, seed=seed)


def train_mask(cfg: dict, y: np.ndarray, rec: np.ndarray, repeat: int, seed: int) -> np.ndarray:
    return subsample_mask(y, rec, int(cfg["cap"]), np.random.default_rng(seed + int(cfg["cap"]) + 1000 * repeat))


def cv_task(cfg: dict, repeat: int, X: np.ndarray, Xr: np.ndarray, y: np.ndarray, rec: np.ndarray, n_splits: int, seed: int) -> dict:
    """One config, one repeat: pooled out-of-fold predictions and decision scores over record-grouped folds."""
    t0 = time.time()
    Xm = Xr if cfg["recnorm"] else X
    mask = train_mask(cfg, y, rec, repeat, seed)
    pred = np.empty(len(y), dtype=y.dtype)
    dec = np.zeros((len(y), 3))
    for tr, te in balanced_group_folds(y, rec, n_splits, seed + FOLD_SEED_STEP * repeat):
        tr = tr[mask[tr]]
        pipe = build(cfg, seed)
        pipe.fit(Xm[tr], y[tr])
        assert list(pipe.classes_) == list(CLASSES)
        pred[te] = pipe.predict(Xm[te])
        dec[te] = pipe.decision_function(Xm[te])
    rep = aami_report(y, pred)
    ap_s = float(average_precision_score(y == "S", dec[:, 1]))
    ap_v = float(average_precision_score(y == "V", dec[:, 2]))
    ap_abn = float(average_precision_score(np.isin(y, ("S", "V")), dec[:, 1:].max(axis=1)))
    return {**{k: cfg[k] for k in KEYS}, "repeat": repeat, "macro_f1": rep["macro_f1"], "ap_SV": 0.5 * (ap_s + ap_v),
            "ap_S": ap_s, "ap_V": ap_v, "ap_abn": ap_abn, "se_S": rep["S"]["se"], "ppv_S": rep["S"]["ppv"],
            "se_V": rep["V"]["se"], "ppv_V": rep["V"]["ppv"], "seconds": time.time() - t0}


def prior_fold_task(cfg: dict, repeat: int, fold: int, X, Xr, y, rec, n_splits: int, seed: int):
    """One fold with Platt probabilities; priors for the correction come from the training records only."""
    Xm = Xr if cfg["recnorm"] else X
    mask = train_mask(cfg, y, rec, repeat, seed)
    tr_all, te = balanced_group_folds(y, rec, n_splits, seed + FOLD_SEED_STEP * repeat)[fold]
    tr = tr_all[mask[tr_all]]
    pipe = build(cfg, seed, probability=True)
    pipe.fit(Xm[tr], y[tr])
    w = prior_weights(y[tr_all], y[tr])
    p = pipe.predict_proba(Xm[te])
    return repeat, te, p, prior_correct(p, w), pipe.predict(Xm[te]), w


def prob_metrics(y: np.ndarray, proba: np.ndarray, ts: np.ndarray) -> dict:
    truth_abn = np.isin(y, ("S", "V"))
    p_abn = proba[:, 1] + proba[:, 2]
    rep = aami_report(y, np.array(CLASSES)[proba.argmax(axis=1)])
    f1s = [binary_report(truth_abn, p_abn > t)["f1"] for t in ts]
    j = int(np.argmax(f1s))
    return {"logloss": float(log_loss(y, proba, labels=list(CLASSES))), "brier_abn": float(np.mean((p_abn - truth_abn) ** 2)),
            "ap_abn": float(average_precision_score(truth_abn, p_abn)), "argmax_macro_f1": rep["macro_f1"],
            "argmax_se_S": rep["S"]["se"], "argmax_ppv_S": rep["S"]["ppv"], "argmax_se_V": rep["V"]["se"],
            "argmax_ppv_V": rep["V"]["ppv"], "best_flag_f1": float(f1s[j]), "best_t": float(ts[j])}


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(KEYS, dropna=False)[METRICS]
    return pd.concat([g.mean().add_suffix("_mean"), g.std(ddof=0).add_suffix("_sd")], axis=1).reset_index()


def pick_winner(summ: pd.DataFrame, criterion: str, tol: float) -> pd.Series:
    col = f"{criterion}_mean"
    ok = summ[summ[col] >= summ[col].max() - tol]
    return ok.sort_values(["recnorm", "n", "cap", "C", "gm"], kind="stable").iloc[0]


def diag_configs(C: float, gm: float) -> list[dict]:
    base = dict(kind="pca", use_rr=True, C=C, gm=gm, recnorm=False, cap=250)
    return [dict(base, arm="rr_only", kind="rr_only", n=0),
            dict(base, arm="beat_only_pca5", n=5, use_rr=False),
            dict(base, arm="pca5_rr", n=5),
            dict(base, arm="pca20_rr", n=20),
            dict(base, arm="pca40_rr", n=40),
            dict(base, arm="pca5_rr_recnorm", n=5, recnorm=True),
            dict(base, arm="pca20_rr_recnorm", n=20, recnorm=True),
            dict(base, arm="pca40_rr_recnorm", n=40, recnorm=True)]


def records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))


def make_figure(grid: pd.DataFrame, diag: pd.DataFrame | None, path: Path) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for k, (metric, title) in enumerate((("ap_SV", "mean AP of S and V (DS1 grouped CV)"), ("macro_f1", "macro-F1 (DS1 grouped CV)"))):
        for rn, fmt in ((False, "o-"), (True, "s--")):
            g = grid[grid.recnorm == rn]
            if g.empty:
                continue
            best = g.sort_values(f"{metric}_mean", ascending=False).groupby("n").head(1).sort_values("n")
            ax[k].errorbar(best.n, best[f"{metric}_mean"], yerr=best[f"{metric}_sd"], fmt=fmt, capsize=3,
                           label="record-normalised beats" if rn else "plain beats")
        ax[k].set(title=title, xlabel="n_components (best C, gamma at each n)", ylabel=metric)
        ax[k].legend(fontsize=8)
    if diag is not None and len(diag):
        x = np.arange(len(diag))
        ax[2].bar(x - 0.2, diag.ap_SV_mean, 0.4, label="mean AP (S, V)")
        ax[2].bar(x + 0.2, diag.macro_f1_mean, 0.4, label="macro-F1")
        ax[2].set_xticks(x, diag.arm, rotation=45, ha="right", fontsize=7)
        ax[2].set(title="diagnostic arms (first-run C, gamma)")
        ax[2].legend(fontsize=8)
    fig.text(0.5, 0.005, DISCLAIMER, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=["diag", "grid", "caps", "prior"], choices=["diag", "grid", "caps", "prior"])
    ap.add_argument("--quick", action="store_true", help="tiny grid, outputs go to results/_quick (delete afterwards)")
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--feature-dir", type=Path, default=None)
    ap.add_argument("--tag", default="", help="suffix for every output name (keeps an earlier pass intact)")
    ap.add_argument("--recnorm-only", action="store_true", help="grid only over record-normalised beats")
    ap.add_argument("--n-grid", type=int, nargs="+", default=None)
    ap.add_argument("--C-grid", type=float, nargs="+", default=None)
    ap.add_argument("--gm-grid", type=float, nargs="+", default=None)
    ap.add_argument("--caps", type=int, nargs="+", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log.info(DISCLAIMER)
    cfg = load_config()
    seed = cfg["seed"]
    set_seeds(seed)
    t, c = cfg["tune"], cfg["classifier"]
    n_jobs = args.n_jobs if args.n_jobs is not None else c["n_jobs"]
    n_splits, repeats, crit, tol = c["cv_folds"], t["repeats"], t["criterion"], t["tol"]
    ns, Cs, gms, caps, top_k = t["n_components_grid"], t["grid_C"], t["grid_gamma_mult"], t["caps"], t["top_k_for_caps"]
    ns = args.n_grid or ns
    Cs = args.C_grid or Cs
    gms = args.gm_grid or gms
    caps = args.caps or caps
    out = ROOT / "results" / "_quick" if args.quick else ROOT / "results"
    tables, figs, jpath = out / "tables" if args.quick else ROOT / cfg["paths"]["tables_dir"], out / "figures" if args.quick else ROOT / cfg["paths"]["figures_dir"], out / f"tune_ds1{args.tag}.json"
    for d in (tables, figs):
        d.mkdir(parents=True, exist_ok=True)
    if args.quick:
        repeats, ns, Cs, gms, caps, top_k = 1, ns[:2], Cs[:1], gms[:1], [250, 500], 1

    fdir = args.feature_dir or ROOT / "data" / "features"
    d1 = load_beats(fdir / "beats_DS1.npz")
    X, y, rec = design_matrix(d1), d1["y"], d1["rec"]
    Xr = X.copy()
    Xr[:, :BEAT_LEN] = record_median_removed(X[:, :BEAT_LEN], rec)
    log.info("DS1 only: %d beats, %d records, %s; criterion %s, tol %.3f, %d repeats x %d folds, %s workers", len(y),
             len(np.unique(rec)), {k: int((y == k).sum()) for k in CLASSES}, crit, tol, repeats, n_splits, n_jobs)

    def run(cfgs: list[dict], name: str) -> pd.DataFrame:
        t0 = time.time()
        log.info("stage %s: %d configs x %d repeats", name, len(cfgs), repeats)
        rows = Parallel(n_jobs=n_jobs, verbose=5)(delayed(cv_task)(c_, r, X, Xr, y, rec, n_splits, seed)
                                                  for c_ in cfgs for r in range(repeats))
        raw = pd.DataFrame(rows)
        log.info("stage %s done in %.0f s (slowest task %.0f s)", name, time.time() - t0, raw.seconds.max())
        raw.to_csv(tables / f"tune_ds1_{name}{args.tag}_raw.csv", index=False)
        summ = summarise(raw)
        summ.to_csv(tables / f"tune_ds1_{name}{args.tag}.csv", index=False)
        return summ

    show = ["arm", "n", "use_rr", "recnorm", "C", "gm", "cap", "ap_SV_mean", "ap_SV_sd", "macro_f1_mean", "macro_f1_sd", "ap_S_mean", "ap_V_mean"]
    diag = grid = summ = winner = None
    if "diag" in args.stages:
        cfgs = diag_configs(t["diag_C"], t["diag_gamma_mult"])
        diag = run([cfgs[i] for i in (0, 2, 5)] if args.quick else cfgs, "diag")
        log.info("diagnostic arms:\n%s", diag[show].round(4).to_string(index=False))
    elif (tables / f"tune_ds1_diag{args.tag}.csv").exists():
        diag = pd.read_csv(tables / f"tune_ds1_diag{args.tag}.csv")

    if "grid" in args.stages:
        grid_cfgs = [dict(arm="grid", kind="pca", n=n, use_rr=True, C=C_, gm=g_, recnorm=rn, cap=250)
                     for rn in ((True,) if args.recnorm_only else (False, True)) for n in ns for C_ in Cs for g_ in gms]
        grid = run(grid_cfgs, "grid")
        log.info("grid top 10 by %s:\n%s", crit, grid.sort_values(f"{crit}_mean", ascending=False)[show].head(10).round(4).to_string(index=False))
        make_figure(grid, diag, figs / f"tune_ds1{args.tag}.png")
    elif "caps" in args.stages or "prior" in args.stages:
        if (tables / f"tune_ds1_grid{args.tag}.csv").exists():
            grid = pd.read_csv(tables / f"tune_ds1_grid{args.tag}.csv")

    if "caps" in args.stages:
        if grid is None:
            raise SystemExit("stage caps needs the grid results (run stage grid first)")
        top = grid.sort_values(f"{crit}_mean", ascending=False).head(top_k)
        extra = [dict(arm="caps", kind="pca", n=int(r.n), use_rr=True, C=float(r.C), gm=float(r.gm), recnorm=bool(r.recnorm), cap=cp)
                 for r in top.itertuples() for cp in caps if cp != 250]
        summ = pd.concat([top.assign(arm="caps"), run(extra, "caps")], ignore_index=True) if extra else top.assign(arm="caps")
        summ.to_csv(tables / f"tune_ds1_caps_all{args.tag}.csv", index=False)
        log.info("caps stage (top %d grid configs x caps):\n%s", top_k, summ.sort_values(["recnorm", "n", "C", "gm", "cap"])[show].round(4).to_string(index=False))
        w = pick_winner(summ, crit, tol)
        winner = {"kind": "pca", "use_rr": True, "n_components": int(w.n), "rbf_C": float(w.C), "rbf_gamma_mult": float(w.gm),
                  "recnorm": bool(w.recnorm), "train_n_per_record": int(w.cap), "criterion": crit,
                  "criterion_mean": float(w[f"{crit}_mean"]), "criterion_sd": float(w[f"{crit}_sd"]),
                  "macro_f1_mean": float(w.macro_f1_mean), "ap_SV_mean": float(w.ap_SV_mean), "repeats": repeats,
                  "cv_folds": n_splits, "tol": tol, "selected_on": "DS1 grouped CV only"}
        jpath.write_text(json.dumps(winner, indent=2))
        log.info("WINNER (DS1 only): %s", winner)
    elif "prior" in args.stages:
        if not jpath.exists():
            raise SystemExit("stage prior needs results/tune_ds1.json (run stage caps first)")
        winner = json.loads(jpath.read_text())

    prior_tab = None
    if "prior" in args.stages:
        wcfg = dict(arm="winner", kind="pca", n=winner["n_components"], use_rr=True, C=winner["rbf_C"], gm=winner["rbf_gamma_mult"],
                    recnorm=winner["recnorm"], cap=winner["train_n_per_record"])
        t0 = time.time()
        log.info("stage prior: %d fold fits with Platt probabilities (slow)", repeats * n_splits)
        res = Parallel(n_jobs=n_jobs, verbose=5)(delayed(prior_fold_task)(wcfg, r, f, X, Xr, y, rec, n_splits, seed)
                                                 for r in range(repeats) for f in range(n_splits))
        log.info("stage prior done in %.0f s", time.time() - t0)
        ts = np.round(np.arange(0.01, 0.995, 0.01), 2)
        rows = []
        for r in range(repeats):
            raw_p, cor_p, pred = np.zeros((len(y), 3)), np.zeros((len(y), 3)), np.empty(len(y), dtype=y.dtype)
            for rr_, te, p, q, pr_, _ in res:
                if rr_ == r:
                    raw_p[te], cor_p[te], pred[te] = p, q, pr_
            rows.append({"variant": "raw_platt", "repeat": r, **prob_metrics(y, raw_p, ts)})
            rows.append({"variant": "prior_corrected", "repeat": r, **prob_metrics(y, cor_p, ts)})
            rows.append({"variant": "svc_predict_ovo", "repeat": r, "argmax_macro_f1": aami_report(y, pred)["macro_f1"]})
        pdf = pd.DataFrame(rows)
        num = [m for m in pdf.columns if m not in ("variant", "repeat")]
        prior_tab = pd.concat([pdf.groupby("variant")[num].mean().add_suffix("_mean"), pdf.groupby("variant")[num].std(ddof=0).add_suffix("_sd")], axis=1).reset_index()
        prior_tab.to_csv(tables / f"tune_ds1_prior{args.tag}.csv", index=False)
        log.info("prior correction at the winner (DS1 out-of-fold):\n%s", prior_tab.round(4).T.to_string(header=False))

    if not args.quick:
        update_results(ROOT / cfg["paths"]["results_json"], f"m4_tune_ds1{args.tag}", {
            "note": "DS1-only re-tune (second pass). DS2 was evaluated once before this pass and is not loaded by scripts/tune_ds1.py.",
            "criterion": crit, "tol": tol, "repeats": repeats, "folds": n_splits,
            "diag": records(diag) if diag is not None else None,
            "grid_top10": records(grid.sort_values(f"{crit}_mean", ascending=False).head(10)) if grid is not None else None,
            "caps": records(summ) if summ is not None else None, "winner": winner,
            "prior": records(prior_tab) if prior_tab is not None else None})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
