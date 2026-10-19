#!/usr/bin/env python
"""Train the beat classifier: grouped-CV hyperparameter search inside DS1, final fit, one DS2 evaluation.

1. Record-grouped k-fold CV on DS1 over n_components x C x gamma (PCA/SVD coefficients + RR features, RBF SVC,
   class_weight='balanced'); pooled out-of-fold macro-F1 (N, S, V) picks the winner. A linear-kernel C is picked
   at the winning n_components (used by the ablation).
2. Final model on DS1 with Platt probabilities. t_svm (flag threshold on p_S + p_V) is chosen on DS1 out-of-fold
   probabilities by maximising F1 of the abnormal (S or V) view. DS2 is touched once, afterwards.
3. Saves models/ecg_pipeline.joblib, results/svm_hyperparams.json, tables, figures and a results.json section.

    python scripts/train.py            # all cores but one; --quick for a fast smoke run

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

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from ecg import DISCLAIMER  # noqa: E402
from ecg.config import ROOT, config_hash, load_config, set_seeds  # noqa: E402
from ecg.metrics import CLASSES, aami_report, binary_report  # noqa: E402
from ecg.modeling import design_matrix, load_beats, make_pipeline, oof_predict, subsample_mask, timed_fit  # noqa: E402
from ecg.quality import QualityGate  # noqa: E402
from ecg.results import update_results  # noqa: E402

log = logging.getLogger("train")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="tiny grid, for smoke tests")
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--feature-dir", type=Path, default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log.info(DISCLAIMER)
    cfg = load_config()
    set_seeds(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    c = cfg["classifier"]
    n_jobs = args.n_jobs if args.n_jobs is not None else c["n_jobs"]
    folds, rr = c["cv_folds"], c["reference_use_rr"]
    ns, Cs, gms, lCs = cfg["features"]["n_components_grid"], c["grid_C"], c["grid_gamma_mult"], c["grid_linear_C"]
    if args.quick:
        ns, Cs, gms, lCs = ns[:2], Cs[:2], gms[:1], lCs[:2]
    fdir = args.feature_dir or ROOT / "data" / "features"
    d1 = load_beats(fdir / f"beats_DS1{args.tag}.npz")
    X1, y1, rec1 = design_matrix(d1), d1["y"], d1["rec"]
    mask = subsample_mask(y1, rec1, c["train_n_per_record"], rng)
    log.info("DS1: %d beats, training subsample %d (%s)", len(y1), int(mask.sum()),
             {k: int((y1[mask] == k).sum()) for k in CLASSES})

    def cv_one(kernel: str, n: int | None, C: float, gm: float) -> dict:
        t0 = time.time()
        pred, _ = oof_predict(lambda: make_pipeline("pca", n, rr, kernel, C, gm, seed=cfg["seed"]), X1, y1, rec1, mask, folds)
        rep = aami_report(y1, pred)
        return {"kernel": kernel, "n_components": n, "C": C, "gamma_mult": gm, "cv_macro_f1": rep["macro_f1"],
                "cv_se_S": rep["S"]["se"], "cv_ppv_S": rep["S"]["ppv"], "cv_se_V": rep["V"]["se"], "cv_ppv_V": rep["V"]["ppv"],
                "seconds": time.time() - t0}

    grid = [("rbf", n, C, gm) for n in ns for C in Cs for gm in gms]
    log.info("tuning %d RBF configs x %d folds on %s workers", len(grid), folds, n_jobs)
    rows = Parallel(n_jobs=n_jobs)(delayed(cv_one)(*g) for g in grid)
    tune = pd.DataFrame(rows).sort_values(["cv_macro_f1", "n_components", "C"], ascending=[False, True, True])
    best = tune.iloc[0]
    n_best, C_best, gm_best = int(best.n_components), float(best.C), float(best.gamma_mult)
    lin = pd.DataFrame(Parallel(n_jobs=n_jobs)(delayed(cv_one)("linear", n_best, C, 1.0) for C in lCs))
    lin_best = lin.sort_values(["cv_macro_f1", "C"], ascending=[False, True]).iloc[0]
    tune = pd.concat([tune, lin])
    tables = ROOT / cfg["paths"]["tables_dir"]
    tables.mkdir(parents=True, exist_ok=True)
    tune.to_csv(tables / f"svm_hyperparam_search{args.tag}.csv", index=False)
    hp = {"kind": "pca", "use_rr": rr, "n_components": n_best, "rbf_C": C_best, "rbf_gamma_mult": gm_best,
          "linear_C": float(lin_best.C), "cv_macro_f1_rbf": float(best.cv_macro_f1), "cv_macro_f1_linear": float(lin_best.cv_macro_f1),
          "cv_folds": folds, "train_n_per_record": c["train_n_per_record"]}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"svm_hyperparams{args.tag}.json").write_text(json.dumps(hp, indent=2))
    log.info("chosen (DS1 grouped CV): %s", hp)

    # ---- final model with probabilities, flag threshold from DS1 out-of-fold probabilities ----
    factory = lambda: make_pipeline("pca", n_best, rr, "rbf", C_best, gm_best, probability=True, seed=cfg["seed"])  # noqa: E731
    pred_oof, proba_oof = oof_predict(factory, X1, y1, rec1, mask, folds, proba=True, n_jobs=n_jobs)
    rep_oof = aami_report(y1, pred_oof)
    p_abn_oof = proba_oof[:, 1] + proba_oof[:, 2]                  # classes_ = N, S, V
    truth_abn = np.isin(y1, ("S", "V"))
    ts = np.round(np.arange(0.05, 0.951, 0.01), 2)
    sweep = pd.DataFrame([{"t": t, **binary_report(truth_abn, p_abn_oof > t)} for t in ts])
    t_svm = float(sweep.loc[sweep.f1.idxmax(), "t"])
    flag_oof = binary_report(truth_abn, p_abn_oof > t_svm)
    pipe = factory()
    fit_s = timed_fit(pipe, X1[mask], y1[mask])
    assert list(pipe.classes_) == list(CLASSES)

    d2 = load_beats(fdir / f"beats_DS2{args.tag}.npz")
    X2, y2 = design_matrix(d2), d2["y"]
    t0 = time.perf_counter()
    pred2 = pipe.predict(X2)
    proba2 = pipe.predict_proba(X2)
    ds2_s = time.perf_counter() - t0
    rep2 = aami_report(y2, pred2)
    flag2 = binary_report(np.isin(y2, ("S", "V")), (proba2[:, 1] + proba2[:, 2]) > t_svm)

    gate_path = ROOT / cfg["paths"]["models_dir"] / "quality_gate.npz"
    gate = QualityGate.load(gate_path) if gate_path.exists() else None
    bundle = {"pipeline": pipe, "classes": list(pipe.classes_), "t_svm": t_svm, "quality_gate": gate,
              "hyperparameters": hp, "beat_window": {"pre": 90, "post": 144}, "preprocess": cfg["preprocess"],
              "pan_tompkins": cfg["pan_tompkins"], "rr_features": cfg["rr_features"], "config_hash": config_hash(cfg),
              "seed": cfg["seed"], "trained_on": "MIT-BIH DS1 (de Chazal inter-patient split), AAMI N/S/V; F and Q dropped",
              "disclaimer": DISCLAIMER}
    models = ROOT / cfg["paths"]["models_dir"]
    models.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, models / f"ecg_pipeline{args.tag}.joblib")

    for name, rep in (("ds1_oof", rep_oof), ("ds2", rep2)):
        pd.DataFrame(rep["confusion"], index=[f"true_{k}" for k in CLASSES], columns=[f"pred_{k}" for k in CLASSES]).to_csv(
            tables / f"confusion_{name}{args.tag}.csv")
    per = pd.DataFrame([{"split": s, "class": k, **{m: rep[k][m] for m in ("support", "tp", "fp", "fn", "se", "ppv", "f1")}}
                        for s, rep in (("DS1_out_of_fold", rep_oof), ("DS2_test", rep2)) for k in CLASSES])
    per.to_csv(tables / f"final_per_class{args.tag}.csv", index=False)
    sweep.to_csv(tables / f"flag_threshold_sweep_ds1_oof{args.tag}.csv", index=False)
    print(per.round(4).to_string(index=False))
    log.info("DS1 OOF macro-F1 %.4f | DS2 macro-F1 %.4f | t_svm %.2f | DS2 abnormal flag Se %.4f +P %.4f",
             rep_oof["macro_f1"], rep2["macro_f1"], t_svm, flag2["se"], flag2["ppv"])

    figs = ROOT / cfg["paths"]["figures_dir"]
    figs.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    rbf = tune[tune.kernel == "rbf"]
    for (C, gm), g in rbf.groupby(["C", "gamma_mult"]):
        g = g.sort_values("n_components")
        ax[0].plot(g.n_components, g.cv_macro_f1, "o-", ms=3, lw=0.8, label=f"C={C:g}, g={gm:g}")
    ax[0].set(title="DS1 grouped-CV macro-F1 vs components", xlabel="n_components (SVD-PCA)", ylabel="macro-F1")
    ax[0].legend(fontsize=5, ncol=2)
    heat = rbf[rbf.n_components == n_best].pivot(index="C", columns="gamma_mult", values="cv_macro_f1")
    im = ax[1].imshow(heat.values, aspect="auto", origin="lower")
    ax[1].set_xticks(range(len(heat.columns)), [f"{v:g}" for v in heat.columns])
    ax[1].set_yticks(range(len(heat.index)), [f"{v:g}" for v in heat.index])
    ax[1].set(title=f"macro-F1 at n={n_best}", xlabel="gamma multiplier", ylabel="C")
    fig.colorbar(im, ax=ax[1])
    ax[2].plot(sweep.t, sweep.se, label="abnormal sensitivity")
    ax[2].plot(sweep.t, sweep.ppv, label="abnormal +P")
    ax[2].plot(sweep.t, sweep.f1, label="F1")
    ax[2].axvline(t_svm, color="k", ls="--", label=f"chosen t_svm = {t_svm:.2f}")
    ax[2].set(title="flag threshold on p_S + p_V (DS1 out-of-fold)", xlabel="t_svm")
    ax[2].legend(fontsize=7)
    fig.text(0.5, 0.005, DISCLAIMER, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(figs / f"train_tuning{args.tag}.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3))
    for a, (name, rep) in zip(ax, (("DS1 out-of-fold", rep_oof), ("DS2 test", rep2))):
        cm = rep["confusion"].astype(float)
        cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        a.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
        for i in range(3):
            for j in range(3):
                a.text(j, i, f"{int(cm[i, j])}\n{cmn[i, j]:.1%}", ha="center", va="center", fontsize=8,
                       color="white" if cmn[i, j] > 0.5 else "black")
        a.set_xticks(range(3), CLASSES)
        a.set_yticks(range(3), CLASSES)
        a.set(title=f"{name}: macro-F1 {rep['macro_f1']:.3f}", xlabel="predicted", ylabel="true")
    fig.text(0.5, 0.005, DISCLAIMER, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(figs / f"confusion_matrices{args.tag}.png", dpi=200)
    plt.close(fig)

    update_results(ROOT / cfg["paths"]["results_json"], f"m4_train{args.tag}", {
        "hyperparameters": hp, "train_subsample": {"n": int(mask.sum()), **{k: int((y1[mask] == k).sum()) for k in CLASSES}},
        "ds1_beats": int(len(y1)), "ds2_beats": int(len(y2)), "t_svm": t_svm, "ds1_out_of_fold": rep_oof, "ds2_test": rep2,
        "abnormal_flag_ds1_out_of_fold": flag_oof, "abnormal_flag_ds2_test": flag2, "final_fit_seconds": fit_s,
        "ds2_predict_seconds_total": ds2_s, "ds2_predict_us_per_beat_batch": 1e6 * ds2_s / len(y2),
        "pipeline_file": f"models/ecg_pipeline{args.tag}.joblib", "quality_gate_included": gate is not None})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
