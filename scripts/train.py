#!/usr/bin/env python
"""Train the final beat classifier (M4, second pass): frozen hyperparameters, prior-corrected probabilities, one DS2 look.

The hyperparameters come from configs/default.yaml -> final_model, frozen after the DS1-only re-tune
(scripts/tune_ds1.py, results/tune_ds1_edge.json). Nothing is searched here except the linear-kernel C used by the ablation.
 1. Beats are record-normalised (each record's median beat is subtracted), identically for DS1 and DS2.
 2. Linear C: DS1 repeated record-balanced CV, mean AP of S and V (ties within tune.tol go to the smaller C).
 3. Platt probabilities out-of-fold on DS1, corrected for the gap between the training subsample's class priors and
    the true priors (training-side priors only). t_svm = threshold on corrected p_S + p_V that maximises the
    abnormal-flag F1, averaged over the repeats.
 4. Final fit on DS1; DS2 is evaluated ONCE here. This is a second look: the first full run already evaluated DS2.
 5. Saves models/ecg_pipeline.joblib, results/svm_hyperparams.json, tables, figures and the results.json section
    m4_train (the first run's section is kept as m4_train_first_run).

    python scripts/train.py            # all cores but one
    python scripts/train.py --quick    # DS1 only, tiny, outputs in results/_quick, DS2 is never loaded

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from ecg import DISCLAIMER  # noqa: E402
from ecg.beats import BEAT_LEN  # noqa: E402
from ecg.config import ROOT, config_hash, load_config, set_seeds  # noqa: E402
from ecg.metrics import CLASSES, aami_report, binary_report, per_record_table  # noqa: E402
from ecg.modeling import design_matrix, load_beats, make_pipeline, subsample_mask, timed_fit  # noqa: E402
from ecg.quality import QualityGate  # noqa: E402
from ecg.results import update_results  # noqa: E402
from ecg.tuning import (FOLD_SEED_STEP, balanced_group_folds, oof_scores, prior_correct, prior_weights,  # noqa: E402
                        record_median_removed)

log = logging.getLogger("train")


def prepare(d: dict, normalise: bool):
    X = design_matrix(d)
    if normalise:
        X[:, :BEAT_LEN] = record_median_removed(X[:, :BEAT_LEN], d["rec"])
    return X, d["y"], d["rec"]


def ap_sv(y: np.ndarray, dec: np.ndarray) -> float:
    return 0.5 * (average_precision_score(y == "S", dec[:, 1]) + average_precision_score(y == "V", dec[:, 2]))


def argmax_labels(proba: np.ndarray) -> np.ndarray:
    return np.array(CLASSES)[proba.argmax(axis=1)]


def per_class_rows(split: str, predictor: str, rep: dict) -> list[dict]:
    return [{"split": split, "predictor": predictor, "class": k,
             **{m: rep[k][m] for m in ("support", "tp", "fp", "fn", "se", "ppv", "f1")}} for k in CLASSES]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="DS1 only, tiny; outputs in results/_quick; never loads DS2")
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--feature-dir", type=Path, default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log.info(DISCLAIMER)
    cfg = load_config()
    seed = cfg["seed"]
    set_seeds(seed)
    rng = np.random.default_rng(seed)
    c, tcfg, fm = cfg["classifier"], cfg["tune"], cfg["final_model"]
    if fm["kind"] != "pca":
        raise SystemExit("final_model.kind must be 'pca' (course requirement: PCA/SVD features)")
    if fm["record_normalisation"] not in ("median_beat", "none"):
        raise SystemExit("final_model.record_normalisation must be 'median_beat' or 'none'")
    normalise = fm["record_normalisation"] == "median_beat"
    n, C, gm, cap = int(fm["n_components"]), float(fm["C"]), float(fm["gamma_mult"]), int(fm["train_n_per_record"])
    n_jobs = args.n_jobs if args.n_jobs is not None else c["n_jobs"]
    repeats = 1 if args.quick else tcfg["repeats"]
    lin_grid = c["grid_linear_C"][:2] if args.quick else c["grid_linear_C"]
    if args.quick:
        base = ROOT / "results" / "_quick"
        tables, figs, models, hp_path = base / "tables", base / "figures", base, base / "svm_hyperparams.json"
    else:
        tables, figs = ROOT / cfg["paths"]["tables_dir"], ROOT / cfg["paths"]["figures_dir"]
        models, hp_path = ROOT / cfg["paths"]["models_dir"], ROOT / "results" / f"svm_hyperparams{args.tag}.json"
    for d in (tables, figs, models, hp_path.parent):
        d.mkdir(parents=True, exist_ok=True)

    fdir = args.feature_dir or ROOT / "data" / "features"
    X1, y1, rec1 = prepare(load_beats(fdir / f"beats_DS1{args.tag}.npz"), normalise)
    mask = subsample_mask(y1, rec1, cap, rng)
    log.info("DS1: %d beats, training subsample %d (%s); final model: PCA n=%d + RR, RBF C=%g gamma_mult=%g, record-normalised=%s",
             len(y1), int(mask.sum()), {k: int((y1[mask] == k).sum()) for k in CLASSES}, n, C, gm, normalise)
    folds_rep = [balanced_group_folds(y1, rec1, c["cv_folds"], seed + FOLD_SEED_STEP * r) for r in range(repeats)]

    # ---- 2. linear C (only used by the ablation) ----
    lin_rows = []
    for Cl in lin_grid:
        outs = oof_scores(partial(make_pipeline, "pca", n, True, "linear", Cl, gamma_mult=1.0, seed=seed), X1, y1, mask, folds_rep, n_jobs=n_jobs)
        aps = [ap_sv(y1, o["dec"]) for o in outs]
        f1s = [aami_report(y1, o["pred"])["macro_f1"] for o in outs]
        lin_rows.append({"C": Cl, "ap_SV_mean": float(np.mean(aps)), "ap_SV_sd": float(np.std(aps)),
                         "macro_f1_mean": float(np.mean(f1s)), "macro_f1_sd": float(np.std(f1s))})
    lin = pd.DataFrame(lin_rows)
    ok = lin[lin.ap_SV_mean >= lin.ap_SV_mean.max() - tcfg["tol"]].sort_values("C")
    linear_C = float(ok.iloc[0].C)
    lin.to_csv(tables / f"linear_c_search{args.tag}.csv", index=False)
    log.info("linear C search (DS1 repeated grouped CV):\n%s\nchosen linear C = %g", lin.round(4).to_string(index=False), linear_C)

    # ---- 3. out-of-fold probabilities, prior correction, t_svm ----
    rbf = partial(make_pipeline, "pca", n, True, "rbf", C, gamma_mult=gm, probability=True, seed=seed)
    outs = oof_scores(rbf, X1, y1, mask, folds_rep, proba=True, n_jobs=n_jobs)
    ts = np.round(np.arange(0.01, 0.995, 0.01), 2)
    truth_abn1 = np.isin(y1, ("S", "V"))
    sweeps = [pd.DataFrame([{"t": t, **binary_report(truth_abn1, (o["proba_corr"][:, 1] + o["proba_corr"][:, 2]) > t)} for t in ts]) for o in outs]
    sweep = pd.DataFrame({"t": ts, "se": np.nanmean([s.se.values for s in sweeps], axis=0),
                          "ppv": np.nanmean([s.ppv.values for s in sweeps], axis=0), "f1": np.mean([s.f1.values for s in sweeps], axis=0)})
    t_svm = float(sweep.loc[sweep.f1.idxmax(), "t"])
    reps_oof = [aami_report(y1, argmax_labels(o["proba_corr"])) for o in outs]
    reps_oof_ovo = [aami_report(y1, o["pred"]) for o in outs]
    flags_oof = [binary_report(truth_abn1, (o["proba_corr"][:, 1] + o["proba_corr"][:, 2]) > t_svm) for o in outs]
    rep_oof, rep_oof_ovo = reps_oof[0], reps_oof_ovo[0]
    flag_oof = flags_oof[0]
    oof_stats = {"repeats": repeats, "macro_f1_argmax_corrected_mean": float(np.mean([r["macro_f1"] for r in reps_oof])),
                 "macro_f1_argmax_corrected_sd": float(np.std([r["macro_f1"] for r in reps_oof])),
                 "macro_f1_svc_predict_mean": float(np.mean([r["macro_f1"] for r in reps_oof_ovo])),
                 "ap_SV_mean": float(np.mean([ap_sv(y1, o["dec"]) for o in outs])),
                 "flag_f1_at_t_svm_mean": float(np.mean([f["f1"] for f in flags_oof])),
                 "flag_f1_at_t_svm_sd": float(np.std([f["f1"] for f in flags_oof]))}
    log.info("t_svm = %.2f (corrected p_S + p_V; mean abnormal-flag F1 over %d repeats); DS1 OOF repeat 0: macro-F1 %.4f, flag Se %.4f +P %.4f",
             t_svm, repeats, rep_oof["macro_f1"], flag_oof["se"], flag_oof["ppv"])

    # ---- 4. final fit ----
    pipe = rbf()
    fit_s = timed_fit(pipe, X1[mask], y1[mask])
    assert list(pipe.classes_) == list(CLASSES)
    w_final = prior_weights(y1, y1[mask])
    priors = {"true_ds1": {k: float(np.mean(y1 == k)) for k in CLASSES}, "train_subsample": {k: float(np.mean(y1[mask] == k)) for k in CLASSES},
              "weights_true_over_train": {k: float(v) for k, v in zip(CLASSES, w_final)}}
    hp = {"kind": "pca", "use_rr": True, "n_components": n, "rbf_C": C, "rbf_gamma_mult": gm, "linear_C": linear_C, "recnorm": normalise,
          "train_n_per_record": cap, "selection": "DS1 grouped CV only (scripts/tune_ds1.py, results/tune_ds1_edge.json)",
          "cv_folds": c["cv_folds"], "cv_repeats": repeats}
    if args.quick:
        log.info("QUICK run: DS2 not loaded, nothing saved except results/_quick. hyperparameters %s", hp)
        print(pd.DataFrame(per_class_rows("DS1_out_of_fold", "prior_corrected_argmax", rep_oof)).round(4).to_string(index=False))
        return 0

    d2 = load_beats(fdir / f"beats_DS2{args.tag}.npz")
    X2, y2, rec2 = prepare(d2, normalise)
    t0 = time.perf_counter()
    proba2 = pipe.predict_proba(X2)
    pred2_ovo = pipe.predict(X2)
    ds2_s = time.perf_counter() - t0
    q2 = prior_correct(proba2, w_final)
    pred2 = argmax_labels(q2)
    flag_vec2 = (q2[:, 1] + q2[:, 2]) > t_svm
    rep2, rep2_ovo = aami_report(y2, pred2), aami_report(y2, pred2_ovo)
    flag2 = binary_report(np.isin(y2, ("S", "V")), flag_vec2)

    gate_path = models / "quality_gate.npz"
    gate = QualityGate.load(gate_path) if gate_path.exists() else None
    bundle = {"pipeline": pipe, "classes": list(pipe.classes_), "t_svm": t_svm, "prior_weights": [float(v) for v in w_final],
              "record_normalisation": {"method": fm["record_normalisation"],
                                       "note": "subtract the recording's median beat (its good beats only, for own recordings) from every "
                                               "beat before the pipeline; the 5 RR features are left unchanged"},
              "probability_semantics": "Platt probabilities multiplied by prior_weights and renormalised; flag when p_S + p_V > t_svm",
              "quality_gate": gate, "hyperparameters": hp, "beat_window": {"pre": 90, "post": 144}, "preprocess": cfg["preprocess"],
              "pan_tompkins": cfg["pan_tompkins"], "rr_features": cfg["rr_features"], "config_hash": config_hash(cfg), "seed": seed,
              "trained_on": "MIT-BIH DS1 (de Chazal inter-patient split), AAMI N/S/V; F and Q dropped", "disclaimer": DISCLAIMER}
    joblib.dump(bundle, models / f"ecg_pipeline{args.tag}.joblib")
    hp_path.write_text(json.dumps(hp, indent=2))

    # ---- tables ----
    for name, rep in (("ds1_oof", rep_oof), ("ds2", rep2)):
        pd.DataFrame(rep["confusion"], index=[f"true_{k}" for k in CLASSES], columns=[f"pred_{k}" for k in CLASSES]).to_csv(
            tables / f"confusion_{name}{args.tag}.csv")
    per = pd.DataFrame(per_class_rows("DS1_out_of_fold", "prior_corrected_argmax", rep_oof) + per_class_rows("DS2_test", "prior_corrected_argmax", rep2)
                       + per_class_rows("DS1_out_of_fold", "svc_predict_ovo", rep_oof_ovo) + per_class_rows("DS2_test", "svc_predict_ovo", rep2_ovo))
    per.to_csv(tables / f"final_per_class{args.tag}.csv", index=False)
    sweep.to_csv(tables / f"flag_threshold_sweep_ds1_oof{args.tag}.csv", index=False)
    rec_oof = pd.DataFrame(per_record_table(y1, argmax_labels(outs[0]["proba_corr"]), rec1, (outs[0]["proba_corr"][:, 1] + outs[0]["proba_corr"][:, 2]) > t_svm, "DS1_out_of_fold"))
    rec_ds2 = pd.DataFrame(per_record_table(y2, pred2, rec2, flag_vec2, "DS2_test"))
    rec_oof.to_csv(tables / f"per_record_ds1_oof{args.tag}.csv", index=False)
    rec_ds2.to_csv(tables / f"per_record_ds2{args.tag}.csv", index=False)
    # same per-record view for the plain SVC predict() predictor (no prior correction), for comparison
    pd.DataFrame(per_record_table(y1, outs[0]["pred"], rec1, None, "DS1_out_of_fold_svc_predict")).to_csv(
        tables / f"per_record_ds1_oof_svc_predict{args.tag}.csv", index=False)
    pd.DataFrame(per_record_table(y2, pred2_ovo, rec2, None, "DS2_test_svc_predict")).to_csv(
        tables / f"per_record_ds2_svc_predict{args.tag}.csv", index=False)
    print(per[per.predictor == "prior_corrected_argmax"].round(4).to_string(index=False))
    log.info("DS1 OOF macro-F1 %.4f | DS2 macro-F1 %.4f (second look) | t_svm %.2f | DS2 abnormal flag Se %.4f +P %.4f",
             rep_oof["macro_f1"], rep2["macro_f1"], t_svm, flag2["se"], flag2["ppv"])

    # ---- figures ----
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.3))
    for a, (name, rep) in zip(ax, (("DS1 out-of-fold", rep_oof), ("DS2 test (second look)", rep2))):
        cm = rep["confusion"].astype(float)
        cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        a.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
        for i in range(3):
            for j in range(3):
                a.text(j, i, f"{int(cm[i, j])}\n{cmn[i, j]:.1%}", ha="center", va="center", fontsize=8, color="white" if cmn[i, j] > 0.5 else "black")
        a.set_xticks(range(3), CLASSES)
        a.set_yticks(range(3), CLASSES)
        a.set(title=f"{name}: macro-F1 {rep['macro_f1']:.3f}", xlabel="predicted (prior-corrected argmax)", ylabel="true")
    fig.text(0.5, 0.005, DISCLAIMER, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(figs / f"confusion_matrices{args.tag}.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(sweep.t, sweep.se, label="abnormal sensitivity")
    ax.plot(sweep.t, sweep.ppv, label="abnormal +P")
    ax.plot(sweep.t, sweep.f1, label="F1")
    ax.axvline(t_svm, color="k", ls="--", label=f"t_svm = {t_svm:.2f}")
    ax.set(title="flag threshold on corrected p_S + p_V (DS1 out-of-fold)", xlabel="threshold")
    ax.legend(fontsize=8)
    fig.text(0.5, 0.005, DISCLAIMER, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(figs / f"flag_threshold{args.tag}.png", dpi=200)
    plt.close(fig)

    # ---- results.json (the first run's section is kept; update_results stays the only writer) ----
    rj = ROOT / cfg["paths"]["results_json"]
    prev = json.loads(rj.read_text()) if rj.exists() else {}
    if "m4_train" in prev and "m4_train_first_run" not in prev:
        update_results(rj, "m4_train_first_run", prev["m4_train"])
    update_results(rj, f"m4_train{args.tag}", {
        "second_pass": True, "ds2_second_look": "DS2 was evaluated once by the first full run (m4_train_first_run); nothing here was chosen because it helped DS2",
        "hyperparameters": hp, "record_normalisation": fm["record_normalisation"], "priors": priors,
        "train_subsample": {"n": int(mask.sum()), **{k: int((y1[mask] == k).sum()) for k in CLASSES}},
        "ds1_beats": int(len(y1)), "ds2_beats": int(len(y2)), "t_svm": t_svm, "linear_c_search": records_json(lin),
        "ds1_out_of_fold": rep_oof, "ds1_out_of_fold_svc_predict": rep_oof_ovo, "ds1_out_of_fold_repeat_stats": oof_stats,
        "ds2_test": rep2, "ds2_test_svc_predict": rep2_ovo, "abnormal_flag_ds1_out_of_fold": flag_oof, "abnormal_flag_ds2_test": flag2,
        "final_fit_seconds": fit_s, "ds2_predict_seconds_total": ds2_s, "ds2_predict_us_per_beat_batch": 1e6 * ds2_s / len(y2),
        "pipeline_file": f"models/ecg_pipeline{args.tag}.joblib", "quality_gate_included": gate is not None,
        "per_record_tables": [f"results/tables/per_record_{n}{args.tag}.csv" for n in
                              ("ds1_oof", "ds2", "ds1_oof_svc_predict", "ds2_svc_predict")]})
    return 0


def records_json(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))


if __name__ == "__main__":
    raise SystemExit(main())
