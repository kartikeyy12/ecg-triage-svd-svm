#!/usr/bin/env python
"""Ablation table: {raw, PCA, TruncatedSVD, PCA+wavelet} x n_components x {linear, rbf} x {with, without RR}.

For every row: DS1 record-grouped CV (pooled out-of-fold) and DS2 test, per-class Se and +P, macro-F1, train time,
inference latency per beat and model size. All rows share the hyperparameters tuned by scripts/train.py
(RBF C and gamma multiplier, linear C), so differences come from the features, not from tuning.
DS2 numbers are descriptive only: nothing is selected on them.

    python scripts/ablation.py          # run scripts/train.py first; --quick for a tiny grid

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import argparse
import io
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
from ecg.beats import BEAT_LEN  # noqa: E402
from ecg.config import ROOT, load_config, set_seeds  # noqa: E402
from ecg.features import KINDS, n_features_out  # noqa: E402
from ecg.metrics import aami_report, flat_row  # noqa: E402
from ecg.modeling import design_matrix, load_beats, make_pipeline, oof_predict, subsample_mask, timed_fit  # noqa: E402
from ecg.results import update_results  # noqa: E402
from ecg.tuning import record_median_removed  # noqa: E402

log = logging.getLogger("ablation")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=None, help="use 1 for clean train-time measurements")
    ap.add_argument("--feature-dir", type=Path, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--plain-beats", action="store_true", help="ignore the record normalisation recorded in the hyperparameters; outputs get a _plain suffix")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log.info(DISCLAIMER)
    cfg = load_config()
    set_seeds(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    c = cfg["classifier"]
    n_jobs = args.n_jobs if args.n_jobs is not None else c["n_jobs"]
    hp_path = ROOT / "results" / f"svm_hyperparams{args.tag}.json"
    if not hp_path.exists():
        log.error("%s missing: run scripts/train.py first", hp_path)
        return 1
    hp = json.loads(hp_path.read_text())
    fdir = args.feature_dir or ROOT / "data" / "features"
    d1, d2 = load_beats(fdir / f"beats_DS1{args.tag}.npz"), load_beats(fdir / f"beats_DS2{args.tag}.npz")
    X1, y1, rec1, X2, y2 = design_matrix(d1), d1["y"], d1["rec"], design_matrix(d2), d2["y"]
    use_rn = bool(hp.get("recnorm", False)) and not args.plain_beats     # same data representation as the final model
    if use_rn:
        X1[:, :BEAT_LEN] = record_median_removed(X1[:, :BEAT_LEN], rec1)
        X2[:, :BEAT_LEN] = record_median_removed(X2[:, :BEAT_LEN], d2["rec"])
    otag = args.tag + ("_plain" if args.plain_beats else "")
    mask = subsample_mask(y1, rec1, int(hp.get("train_n_per_record", c["train_n_per_record"])), rng)
    ns = cfg["features"]["n_components_grid"][:1] if args.quick else cfg["features"]["n_components_grid"]
    configs = [(k, None if k == "raw" else n, kernel, rr) for k in KINDS for n in ([None] if k == "raw" else ns)
               for kernel in c["kernels"] for rr in (True, False)]
    log.info("%d configurations, %s workers, record-normalised beats: %s, hyperparameters %s", len(configs), n_jobs, use_rn, hp)

    def run(kind, n, kernel, rr):
        C = hp["rbf_C"] if kernel == "rbf" else hp["linear_C"]
        gm = hp["rbf_gamma_mult"] if kernel == "rbf" else 1.0
        factory = lambda: make_pipeline(kind, n, rr, kernel, C, gm, seed=cfg["seed"])  # noqa: E731
        pred, _ = oof_predict(factory, X1, y1, rec1, mask, c["cv_folds"])
        pipe = factory()
        fit_s = timed_fit(pipe, X1[mask], y1[mask])
        rep1, rep2 = aami_report(y1, pred), aami_report(y2, pipe.predict(X2))
        row = {"features": kind, "n_components": n, "kernel": kernel, "use_rr": rr, "C": C,
               "gamma_mult": gm if kernel == "rbf" else np.nan, "n_features": n_features_out(kind, n, rr),
               "train_seconds": fit_s, **flat_row(rep1, "cv_ds1_"), **flat_row(rep2, "ds2_")}
        return row, pipe

    out = Parallel(n_jobs=n_jobs)(delayed(run)(*cfg_) for cfg_ in configs)
    sample = X2[rng.choice(len(X2), min(2000, len(X2)), replace=False)]
    rows = []
    for row, pipe in out:                      # timings are taken here, one model at a time
        t0 = time.perf_counter()
        pipe.predict(sample)
        row["latency_us_per_beat_batch"] = 1e6 * (time.perf_counter() - t0) / len(sample)
        t0 = time.perf_counter()
        for i in range(100):
            pipe.predict(sample[i:i + 1])
        row["latency_ms_per_beat_single"] = 1e3 * (time.perf_counter() - t0) / 100
        buf = io.BytesIO()
        joblib.dump(pipe, buf)
        row["model_size_kb"] = len(buf.getvalue()) / 1024
        rows.append(row)
    df = pd.DataFrame(rows)
    tables = ROOT / cfg["paths"]["tables_dir"]
    tables.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables / f"ablation{otag}.csv", index=False)
    show = df[["features", "n_components", "kernel", "use_rr", "cv_ds1_macro_f1", "cv_ds1_se_S", "cv_ds1_se_V",
               "ds2_macro_f1", "ds2_se_S", "ds2_ppv_S", "ds2_se_V", "ds2_ppv_V", "train_seconds",
               "latency_us_per_beat_batch", "model_size_kb"]]
    print(show.round(3).to_string(index=False))

    figs = ROOT / cfg["paths"]["figures_dir"]
    figs.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for a, col, title in ((ax[0], "cv_ds1_macro_f1", "DS1 record-grouped CV"), (ax[1], "ds2_macro_f1", "DS2 test (descriptive)")):
        for kind in KINDS:
            for rr, ls in ((True, "-"), (False, "--")):
                sub = df[(df.features == kind) & (df.kernel == "rbf") & (df.use_rr == rr)].sort_values("n_components")
                if kind == "raw":
                    a.axhline(sub[col].iloc[0], ls=ls, color="gray", lw=1, label=f"raw{' + RR' if rr else ''}")
                else:
                    a.plot(sub.n_components, sub[col], "o" + ls, ms=3, label=f"{kind}{' + RR' if rr else ''}")
        a.set(title=f"RBF kernel, macro-F1: {title}", xlabel="n_components")
    ax[0].legend(fontsize=6, ncol=2)
    fig.text(0.5, 0.005, DISCLAIMER, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(figs / f"ablation_macro_f1{otag}.png", dpi=200)
    plt.close(fig)
    update_results(ROOT / cfg["paths"]["results_json"], f"m4_ablation{otag}", {
        "hyperparameters_shared": hp, "record_normalised_beats": use_rn, "n_configurations": len(df), "rows": json.loads(df.to_json(orient="records")),
        "note": "DS2 columns are descriptive; model selection used DS1 grouped CV only. Rows use the shared hyperparameters of the final model (so non-PCA families and other n are not separately tuned). DS1 CV here uses sklearn GroupKFold with the first-run N cap logic, not the repeated balanced folds of the re-tune."})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
