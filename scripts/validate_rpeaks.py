#!/usr/bin/env python
"""Validate the from-scratch Pan-Tompkins detector on MIT-BIH and cross-check wfdb's XQRS.

Sensitivity and positive predictivity use a 150 ms tolerance against the beat annotations.
Default records: DS1 + DS2 (the 44 non-paced records). Writes results/tables/rpeak_validation.csv,
the 'm2_rpeak_validation' section of results/results.json and two figures.

    python scripts/validate_rpeaks.py                # all 44 records, with XQRS (slow, minutes)
    python scripts/validate_rpeaks.py --skip-xqrs    # faster
    python scripts/validate_rpeaks.py --records 100 101 --db-dir path/to/mitdb

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import argparse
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

from ecg import DISCLAIMER  # noqa: E402
from ecg.config import ROOT, load_config, set_seeds  # noqa: E402
from ecg.datasets import DS1, DS2, split_of  # noqa: E402
from ecg.mitdb import load_record  # noqa: E402
from ecg.preprocess import preprocess_from_cfg  # noqa: E402
from ecg.qrs import PTParams, pan_tompkins, score_detections  # noqa: E402
from ecg.results import update_results  # noqa: E402

log = logging.getLogger("validate_rpeaks")


def micro(df: pd.DataFrame, prefix: str) -> dict:
    tp, fp, fn = (int(df[f"{prefix}tp"].sum()), int(df[f"{prefix}fp"].sum()), int(df[f"{prefix}fn"].sum()))
    return {"tp": tp, "fp": fp, "fn": fn, "sensitivity": tp / (tp + fn), "ppv": tp / (tp + fp),
            "mean_record_sensitivity": float(df[f"{prefix}se"].mean()), "mean_record_ppv": float(df[f"{prefix}ppv"].mean())}


def stage_figure(rec, y, res, start_s: float, len_s: float, out: Path) -> None:
    fs = rec.fs
    a, b = int(start_s * fs), int((start_s + len_s) * fs)
    t = np.arange(a, b) / fs
    fig, ax = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    ax[0].plot(t, rec.signal_mv[a:b], lw=0.7)
    ax[0].set_title(f"record {rec.name}: raw MLII (mV)")
    ax[1].plot(t, y[a:b], lw=0.7)
    ref = rec.ann_samples[(rec.ann_samples >= a) & (rec.ann_samples < b)]
    det = res.r_peaks[(res.r_peaks >= a) & (res.r_peaks < b)]
    ax[1].plot(ref / fs, y[ref], "go", ms=9, mfc="none", label="annotation")
    ax[1].plot(det / fs, y[det], "rx", ms=7, label="Pan-Tompkins")
    ax[1].legend(loc="upper right")
    ax[1].set_title("0.5-40 Hz + notch, zero-phase")
    ax[2].plot(t, res.bandpassed[a:b], lw=0.7)
    ax[2].set_title("5-15 Hz band-pass")
    ax[3].plot(t, res.mwi[a:b], lw=0.7)
    m = (res.cand_pos >= a) & (res.cand_pos < b)
    ax[3].plot(res.cand_pos[m] / fs, res.cand_val[m], "k.", ms=5, label="integrator peaks")
    ax[3].step(res.cand_pos[m] / fs, res.cand_thr[m], "r-", lw=0.8, where="post", label="threshold")
    ax[3].legend(loc="upper right")
    ax[3].set_title("moving-window integration, candidates and threshold")
    ax[3].set_xlabel("s")
    fig.text(0.5, 0.005, DISCLAIMER, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", nargs="+", default=list(DS1) + list(DS2))
    ap.add_argument("--db-dir", type=Path, default=None)
    ap.add_argument("--tol-ms", type=float, default=150.0)
    ap.add_argument("--skip-xqrs", action="store_true")
    ap.add_argument("--figure-record", default="100")
    ap.add_argument("--figure-start", type=float, default=30.0)
    ap.add_argument("--tag", default="", help="suffix for output names (e.g. a quick test run)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log.info(DISCLAIMER)
    cfg = load_config()
    set_seeds(cfg["seed"])
    db = args.db_dir or (ROOT / cfg["paths"]["physionet_dir"] / "mitdb")
    params = PTParams.from_cfg(cfg)
    rows = []
    fig_done = False
    for name in args.records:
        t0 = time.time()
        rec = load_record(db, name)
        y = preprocess_from_cfg(rec.signal_mv, rec.fs, cfg)
        res = pan_tompkins(y, rec.fs, params)
        s = score_detections(rec.ann_samples, res.r_peaks, rec.fs, args.tol_ms)
        row = {"record": name, "split": split_of(name), "mlii_channel": rec.channel, "n_ref": s["n_ref"],
               "pt_tp": s["tp"], "pt_fp": s["fp"], "pt_fn": s["fn"], "pt_se": s["sensitivity"], "pt_ppv": s["ppv"],
               "pt_mean_abs_err_ms": s["mean_abs_err_ms"]}
        if not args.skip_xqrs:
            from wfdb import processing
            xq = processing.xqrs_detect(rec.signal_mv, rec.fs, verbose=False)
            sx = score_detections(rec.ann_samples, np.asarray(xq), rec.fs, args.tol_ms)
            row.update({"xq_tp": sx["tp"], "xq_fp": sx["fp"], "xq_fn": sx["fn"], "xq_se": sx["sensitivity"],
                        "xq_ppv": sx["ppv"]})
        rows.append(row)
        log.info("%s  n=%d  PT Se=%.4f +P=%.4f  err=%.1f ms%s  (%.1fs)", name, s["n_ref"], s["sensitivity"], s["ppv"],
                 s["mean_abs_err_ms"],
                 "" if args.skip_xqrs else f"   XQRS Se={sx['sensitivity']:.4f} +P={sx['ppv']:.4f}", time.time() - t0)
        if name == args.figure_record and not fig_done:
            out = ROOT / cfg["paths"]["figures_dir"] / f"pan_tompkins_stages_{name}{args.tag}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            stage_figure(rec, y, res, args.figure_start, 10.0, out)
            fig_done = True
    df = pd.DataFrame(rows)
    tables = ROOT / cfg["paths"]["tables_dir"]
    tables.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables / f"rpeak_validation{args.tag}.csv", index=False)

    summary = {"tolerance_ms": args.tol_ms, "n_records": len(df), "records": list(df["record"]),
               "n_reference_beats": int(df["n_ref"].sum()), "pan_tompkins": micro(df, "pt_"),
               "pt_mean_abs_err_ms": float(df["pt_mean_abs_err_ms"].mean()),
               "pt_worst_5_by_sensitivity": df.nsmallest(5, "pt_se")[["record", "pt_se", "pt_ppv"]].to_dict("records")}
    if not args.skip_xqrs:
        summary["xqrs"] = micro(df, "xq_")
    if not df.empty:
        fig, ax = plt.subplots(figsize=(12, 4))
        x = np.arange(len(df))
        ax.bar(x - 0.2, df["pt_se"], 0.4, label="Pan-Tompkins Se")
        ax.bar(x + 0.2, df["pt_ppv"], 0.4, label="Pan-Tompkins +P")
        ax.set_xticks(x, df["record"], rotation=90)
        ax.set_ylim(max(0.0, float(min(df["pt_se"].min(), df["pt_ppv"].min())) - 0.01), 1.001)
        ax.set(title=f"R-peak detection per MIT-BIH record (tolerance {args.tol_ms:.0f} ms)", ylabel="fraction")
        ax.legend(loc="lower left")
        fig.text(0.5, 0.005, DISCLAIMER, ha="center", fontsize=7)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(ROOT / cfg["paths"]["figures_dir"] / f"rpeak_validation{args.tag}.png", dpi=200)
        plt.close(fig)
    update_results(ROOT / cfg["paths"]["results_json"], f"m2_rpeak_validation{args.tag}", summary)
    log.info("TOTAL Pan-Tompkins: Se=%.4f +P=%.4f (%d beats)", summary["pan_tompkins"]["sensitivity"],
             summary["pan_tompkins"]["ppv"], summary["n_reference_beats"])
    if "xqrs" in summary:
        log.info("TOTAL XQRS:         Se=%.4f +P=%.4f", summary["xqrs"]["sensitivity"], summary["xqrs"]["ppv"])
    log.info("worst 5 by sensitivity: %s", summary["pt_worst_5_by_sensitivity"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
