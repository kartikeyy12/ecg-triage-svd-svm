#!/usr/bin/env python
"""Build the beat datasets: annotation-centred 234-sample beats + RR features, DS1 and DS2.

Per record: MLII (by name) -> 0.5-40 Hz + notch zero-phase -> divide by median |R amplitude| -> cut beats
-> RR features from ALL annotated beats. Then drop F and Q beats (counted and reported), beats whose window
leaves the record and beats without a defined RR feature (first/last beat of a record).
Writes data/features/beats_DS1.npz, beats_DS2.npz, results/tables/dataset_counts.csv and results.json.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ecg import DISCLAIMER  # noqa: E402
from ecg.beats import rr_features, segment_beats  # noqa: E402
from ecg.config import ROOT, load_config, set_seeds  # noqa: E402
from ecg.datasets import DS1, DS2  # noqa: E402
from ecg.features import RR_COLS  # noqa: E402
from ecg.mitdb import load_record  # noqa: E402
from ecg.preprocess import normalise_by_median_r, preprocess_from_cfg  # noqa: E402
from ecg.results import update_results  # noqa: E402

log = logging.getLogger("build_features")


def build_split(name: str, records, db: Path, cfg) -> tuple[dict, list[dict]]:
    X, RR, Y, REC, SAMP, rows = [], [], [], [], [], []
    for r in records:
        rec = load_record(db, r)
        yn, scale = normalise_by_median_r(preprocess_from_cfg(rec.signal_mv, rec.fs, cfg), rec.ann_samples)
        beats, kept = segment_beats(yn, rec.ann_samples)
        rrf = rr_features(rec.ann_samples, rec.fs, local_n=cfg["rr_features"]["local_mean_beats"])
        cls = rec.ann_classes[kept]
        rr = np.column_stack([rrf[c][kept] for c in RR_COLS])
        keep = np.isin(cls, ("N", "S", "V")) & np.all(np.isfinite(rr), axis=1)
        X.append(beats[keep].astype(np.float32))
        RR.append(rr[keep])
        Y.append(cls[keep])
        REC.append(np.full(keep.sum(), r))
        SAMP.append(rec.ann_samples[kept][keep])
        row = {"split": name, "record": r, "scale_mv": scale}
        for c in "NSVFQ":
            row[f"annotated_{c}"] = int((rec.ann_classes == c).sum())
            row[f"final_{c}"] = int((cls[keep] == c).sum())
        row["dropped_window_edge"] = int(len(rec.ann_samples) - len(kept))
        row["dropped_missing_rr"] = int((np.isin(cls, ("N", "S", "V")) & ~np.all(np.isfinite(rr), axis=1)).sum())
        rows.append(row)
        log.info("%s %s: %s", name, r, {c: row[f"final_{c}"] for c in "NSV"})
    d = {"X": np.vstack(X), "rr": np.vstack(RR), "y": np.concatenate(Y), "rec": np.concatenate(REC),
         "samp": np.concatenate(SAMP)}
    return d, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ds1", nargs="+", default=list(DS1))
    ap.add_argument("--ds2", nargs="+", default=list(DS2))
    ap.add_argument("--db-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log.info(DISCLAIMER)
    cfg = load_config()
    set_seeds(cfg["seed"])
    db = args.db_dir or ROOT / cfg["paths"]["physionet_dir"] / "mitdb"
    out = args.out_dir or ROOT / "data" / "features"
    out.mkdir(parents=True, exist_ok=True)
    all_rows, summary = [], {}
    for name, recs in (("DS1", args.ds1), ("DS2", args.ds2)):
        d, rows = build_split(name, recs, db, cfg)
        np.savez_compressed(out / f"beats_{name}{args.tag}.npz", **d)
        all_rows += rows
        df = pd.DataFrame(rows)
        summary[name] = {"n_records": len(recs), "n_beats": int(len(d["y"])),
                         "final": {c: int((d["y"] == c).sum()) for c in "NSV"},
                         "annotated": {c: int(df[f"annotated_{c}"].sum()) for c in "NSVFQ"},
                         "dropped_F": int(df["annotated_F"].sum()), "dropped_Q": int(df["annotated_Q"].sum()),
                         "dropped_window_edge": int(df["dropped_window_edge"].sum()),
                         "dropped_missing_rr": int(df["dropped_missing_rr"].sum())}
        log.info("%s: %s", name, summary[name])
    tables = ROOT / cfg["paths"]["tables_dir"]
    tables.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(tables / f"dataset_counts{args.tag}.csv", index=False)
    update_results(ROOT / cfg["paths"]["results_json"], f"m4_dataset{args.tag}", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
