#!/usr/bin/env python
"""M6: choose the personal-baseline parameters on SIMULATED recordings made from DS1 records (DS1 only, DS2 never touched).

Needs (make sim-style folders, see docs): data/sim/mitdb<rec>_sim for each DS1 record used, the DS1 beat file (V-beat pool for the
ectopy injection; the host records are excluded from the pool) and models/ecg_pipeline.joblib with the M5 gate (scripts/swap_gate.py).
For every parameter set (grid in ecg.baseline_tuning.param_grid) the baseline alone is scored on
  self false flags: good beats annotated N after the 60 s calibration window;
  injected-ectopy sensitivity: real DS1 V beats put at random good N positions after the calibration window (gate-rejected = missed).
One documented selection rule (ecg.baseline_tuning.choose_params) picks the parameters; they are then written to
results/tune_baseline.json and to results.json (m6_baseline_tune). Apply them to configs/default.yaml -> baseline by hand (patch given
in the session), exactly like final_model. Everything here is SIMULATED data, not own-hardware data.

    python scripts/tune_baseline.py            # ~1-2 minutes
    python scripts/tune_baseline.py --quick    # fewer repetitions, outputs in results/_quick, results.json untouched

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ecg import DISCLAIMER  # noqa: E402
from ecg.analysis import extract_from_recording  # noqa: E402
from ecg.baseline import BaselineParams  # noqa: E402
from ecg.baseline_tuning import SimRecord, choose_params, evaluate_params, param_grid, precompute_injections  # noqa: E402
from ecg.config import ROOT, load_config, set_seeds  # noqa: E402
from ecg.datasets import split_of  # noqa: E402
from ecg.mitdb import load_record  # noqa: E402
from ecg.modeling import load_beats  # noqa: E402
from ecg.recording import load_session  # noqa: E402
from ecg.results import update_results  # noqa: E402
from ecg.validation import label_beats  # noqa: E402

log = logging.getLogger("tune_baseline")
TOL_SAMPLES = 54            # 150 ms at 360 Hz, as in the R-peak validation


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", nargs="+", default=["101", "112", "115", "122"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--fraction", type=float, default=0.05, help="injected beats as a fraction of eligible normal beats")
    ap.add_argument("--fp-budget", type=float, default=0.01, help="largest self false-flag rate allowed")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sim-root", type=Path, default=None)
    ap.add_argument("--db-dir", type=Path, default=None)
    ap.add_argument("--bundle", type=Path, default=None)
    ap.add_argument("--features", type=Path, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log.info(DISCLAIMER)
    bad = [r for r in args.records if split_of(r) != "DS1"]
    if bad:
        raise SystemExit(f"only DS1 records may be used for tuning; not DS1: {bad}")
    cfg = load_config()
    seed = cfg["seed"]
    set_seeds(seed)
    cal_s = float(cfg["baseline"]["calibration_seconds"])
    reps = 2 if args.quick else args.reps
    phys = ROOT / cfg["paths"]["physionet_dir"]
    db = args.db_dir or phys / "mitdb"
    sim_root = args.sim_root or ROOT / "data" / "sim"
    bundle = joblib.load(args.bundle or ROOT / cfg["paths"]["models_dir"] / "ecg_pipeline.joblib")
    if "M5" not in str(bundle.get("quality_gate_note", "")):
        raise SystemExit("the bundle does not carry the M5 gate; run scripts/swap_gate.py first")
    gate = bundle["quality_gate"]

    d1 = load_beats(args.features or ROOT / "data" / "features" / "beats_DS1.npz")
    pool_mask = (d1["y"] == "V") & ~np.isin(d1["rec"], args.records)
    pool_beats, pool_rr = d1["X"][pool_mask].astype(np.float64), d1["rr"][pool_mask]
    log.info("V-beat pool (DS1, host records excluded): %d beats from %d records", len(pool_beats), len(np.unique(d1["rec"][pool_mask])))

    sims = []
    for name in args.records:
        folder = sim_root / f"mitdb{name}_sim"
        rec = load_session(folder)
        if not rec.meta.get("simulated") or f"record {name}," not in str(rec.meta.get("source", "")):
            raise SystemExit(f"{folder} is not a SIMULATED recording of MIT-BIH record {name} (check meta.json)")
        tab = extract_from_recording(rec, bundle, cfg)
        ann = load_record(db, name, sampto=len(rec.x))
        labels = label_beats(tab.r, ann.ann_samples, ann.ann_classes, TOL_SAMPLES)
        counts = {c: int((labels == c).sum()) for c in ("N", "S", "V", "F", "Q", "unmatched")}
        log.info("%s SIMULATED: %d detected beats (%d annotated), good %d, labels %s", name, len(tab.r), len(ann.ann_samples), int(tab.good.sum()), counts)
        sims.append(SimRecord(name, tab, labels))

    inj = precompute_injections(sims, pool_beats, pool_rr, gate, reps, args.fraction, cal_s, seed)
    grid = param_grid(BaselineParams.from_cfg(cfg))
    if args.quick:
        grid = grid[::4]
    rows = []
    for p in grid:
        r = evaluate_params(sims, inj, bundle, cfg, p, cal_s)
        rows.append(r)
        log.info("k=%d n_mahal=%d margin=%.2f: self false flags %d/%d (%.2f%%, %.1f/h) | injected sensitivity %.3f overall, %.3f of judged (%d injected, %d gate-rejected)",
                 r["k"], r["n_mahal"], r["margin"], r["n_false_flags"], r["n_normal_beats"], 100 * r["fp_rate"], r["false_flags_per_hour"],
                 r["sens_overall"], r["sens_remaining"], r["n_injected"], r["n_gate_rejected"])
    best, why = choose_params(rows, args.fp_budget)
    table = pd.DataFrame([{k: v for k, v in r.items() if k != "per_record"} for r in rows])
    out_dir = ROOT / "results" / "_quick" if args.quick else ROOT / "results"
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "tables" / "m6_baseline_tune_grid.csv", index=False)
    chosen = {k: best[k] for k in ("k", "n_mahal", "percentile", "margin", "t_floor")}
    payload = {"data": "SIMULATED recordings from DS1 records " + ", ".join(args.records) + " (not own hardware)", "records": args.records,
               "calibration_seconds": cal_s, "reps": reps, "inject_fraction": args.fraction, "fp_budget": args.fp_budget,
               "pool_beats": int(len(pool_beats)), "chosen": chosen, "rule": why, "chosen_metrics": {k: v for k, v in best.items() if k not in chosen},
               "grid": json.loads(table.to_json(orient="records")),
               "note": "tuned on 4 short simulated recordings; small sample, treat as a coarse choice"}
    (out_dir / "tune_baseline.json").write_text(json.dumps(payload, indent=2, default=float))
    if not args.quick:
        update_results(ROOT / cfg["paths"]["results_json"], "m6_baseline_tune", payload)
    print(table.round(4).to_string(index=False))
    print(f"\nCHOSEN ({why}):\n  {chosen}\n  false-flag rate {best['fp_rate']:.4f}, overall injected sensitivity {best['sens_overall']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
