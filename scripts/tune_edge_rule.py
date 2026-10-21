#!/usr/bin/env python
"""M5a-2: add an edge-offset rule to the SVD quality gate, tuned on DS1 only (DS2 is not loaded here).

M5a showed the SVD score alone barely sees electrode-motion (em) distortion: at 2% false reject it detects about 19% of
distorted em beats. A beat's window-edge offset (median of its first/last 15 samples, in units of the median R amplitude)
separates distorted from clean beats much better for em and bw. This script combines the two: a beat is an artifact when
its SVD score OR its edge offset exceeds a threshold. The total clean-normal false-reject budget (quality.max_false_reject)
is split between the two rules (noise_robustness.edge_budget_splits); each threshold is the matching quantile of clean
normal beats. The split is chosen on DS1 by J = detection of distorted beats - false-reject rate on real S and V beats.

k and the score type are taken from the M5a result for the chosen template arm (results.json, m5a_gate_distortion) unless
given on the command line.

    python scripts/tune_edge_rule.py                 # arm N (the original spec)
    python scripts/tune_edge_rule.py --quick --k 30 --score abs

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ecg import DISCLAIMER  # noqa: E402
from ecg.config import ROOT, load_config, set_seeds  # noqa: E402
from ecg.datasets import DS1  # noqa: E402
from ecg.gate_tuning import (CombinedGate, edge_rule_reject_by_condition, fit_final_gate, gate_oof_scores,  # noqa: E402
                             record_folds, search_edge_rule)
from ecg.noise import load_nstdb_noise  # noqa: E402
from ecg.results import update_results  # noqa: E402
from tune_gate_distortion import ARMS, prepare_gate_data  # noqa: E402

log = logging.getLogger("tune_edge_rule")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=list(ARMS), default="N")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--score", choices=["abs", "rel"], default=None)
    ap.add_argument("--quick", action="store_true", help="a few records, outputs in results/_quick")
    ap.add_argument("--db-dir", type=Path, default=None)
    ap.add_argument("--noise-dir", type=Path, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log.info(DISCLAIMER)
    cfg = load_config()
    seed = cfg["seed"]
    set_seeds(seed)
    rng = np.random.default_rng(seed)
    q, nr = cfg["quality"], cfg["noise_robustness"]
    rj = ROOT / cfg["paths"]["results_json"]
    k, st = args.k, args.score
    if k is None or st is None:
        prev = json.loads(rj.read_text()).get("m5a_gate_distortion", {}).get("arms", {}).get(args.arm)
        if prev is None:
            raise SystemExit("no m5a_gate_distortion result for this arm: run scripts/tune_gate_distortion.py first or pass --k and --score")
        k, st = k or int(prev["k"]), st or str(prev["score"])
    fr, tau, edge = q["max_false_reject"], nr["tune_tau"], nr["edge_samples"]
    budgets = [(float(a), float(b)) for a, b in nr["edge_budget_splits"]]
    if any(abs(a + b - fr) > 1e-9 for a, b in budgets):
        raise SystemExit("every edge_budget_splits pair must sum to quality.max_false_reject")
    records, n_eval, n_folds = list(DS1), q["n_eval_beats_per_record"], nr["gate_cv_folds"]
    phys = ROOT / cfg["paths"]["physionet_dir"]
    db, noise_dir = args.db_dir or phys / "mitdb", args.noise_dir or phys / "nstdb"
    if args.quick:
        records, n_eval, n_folds = records[:6], 60, 3
        base = ROOT / "results" / "_quick"
        tables, models = base / "tables", base
    else:
        tables, models = ROOT / cfg["paths"]["tables_dir"], ROOT / cfg["paths"]["models_dir"]
    for p in (tables, models):
        p.mkdir(parents=True, exist_ok=True)
    noises = {t: load_nstdb_noise(noise_dir, t)[0] for t in cfg["noise"]["nstdb_types"]}
    d = prepare_gate_data(records, db, noises, cfg["noise"]["snr_db"], cfg, rng, n_eval)
    folds = record_folds(d.rec_clean, n_folds, seed)
    log.info("arm %s, k=%d, score %s, tau %g, edge window %d samples, budgets %s", args.arm, k, st, tau, edge, budgets)
    oof = gate_oof_scores(d, ARMS[args.arm], [k], folds, rng, q.get("template_cap", 30000))
    tab = search_edge_rule(oof, d, k, st, budgets, tau, edge)
    tab.to_csv(tables / "m5_edge_rule_search.csv", index=False)
    types = sorted({t for t, _ in d.noisy})
    show = ["budget_svd", "budget_edge", "svd_threshold", "edge_threshold", "clean_false_reject", "sv_false_reject",
            *[f"det_{t}" for t in types], "det_pooled", "J"]
    log.info("SVD + edge-offset rule at a fixed total false-reject budget:\n%s", tab[show].round(4).to_string(index=False))
    win = tab.sort_values(["J", "budget_svd"], ascending=[False, False], kind="stable").iloc[0]
    base_row = tab[(tab.budget_edge == 0)].iloc[0]
    log.info("WINNER split svd %.3f / edge %.3f: J %.3f (SVD only %.3f); detection pooled %.3f vs %.3f; edge threshold %.4g",
             win.budget_svd, win.budget_edge, win.J, base_row.J, win.det_pooled, base_row.det_pooled, win.edge_threshold)
    by_win = edge_rule_reject_by_condition(oof, d, k, st, float(win.svd_threshold), float(win.edge_threshold), tau, edge).assign(rule="svd+edge")
    by_svd = edge_rule_reject_by_condition(oof, d, k, st, float(base_row.svd_threshold), float(base_row.edge_threshold), tau, edge).assign(rule="svd_only")
    by = pd.concat([by_svd, by_win])
    by.to_csv(tables / "m5_edge_rule_reject_by_noise_snr.csv", index=False)
    log.info("rejection per noise condition:\n%s", by.pivot_table(index=["noise", "snr_db"], columns="rule",
             values=["reject_rate", "detect_among_distorted"]).round(3).to_string())
    gate = fit_final_gate(d, ARMS[args.arm], k, st, float(win.svd_threshold), rng, q.get("template_cap", 30000))
    cg = CombinedGate(gate, float(win.edge_threshold), edge)
    cg.save(models / f"quality_gate_m5_{args.arm}_edge.npz")
    log.info("saved %s", models / f"quality_gate_m5_{args.arm}_edge.npz")
    if not args.quick:
        update_results(rj, "m5a_edge_rule", {
            "note": "DS1 only; DS2 not loaded. Reject when SVD score OR window-edge offset exceeds its threshold; false-reject budget split chosen by J.",
            "arm": args.arm, "k": k, "score": st, "tau": tau, "edge_samples": edge, "budget_splits": budgets,
            "winner": {k_: (None if isinstance(v, float) and not np.isfinite(v) else v) for k_, v in win.to_dict().items()},
            "svd_only": {k_: (None if isinstance(v, float) and not np.isfinite(v) else v) for k_, v in base_row.to_dict().items()},
            "search": json.loads(tab.replace([np.inf, -np.inf], np.nan).to_json(orient="records")),
            "model": f"models/quality_gate_m5_{args.arm}_edge.npz"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
