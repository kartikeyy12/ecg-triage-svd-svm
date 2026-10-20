#!/usr/bin/env python
"""M5a: re-tune the SVD quality gate against DISTORTION labels, on DS1 only (DS2 is not loaded here).

An artifact is what the filter chain leaves in a beat: a noisy beat counts as distorted when its processed,
normalised shape differs from the same beat processed clean by more than tau (relative L2). The old M3 label
(pre-filter SNR <= 12 dB) called baseline wander an artifact although the 0.5 Hz high-pass removes most of it.

  * clean beats and nstdb-noise copies (bw, em, ma at the configured SNRs) come from DS1, as in M3;
  * scores are out-of-fold by record (the template that scores a record never saw it), so the threshold, set at
    quality.max_false_reject of clean normal beats, is an inter-patient figure;
  * k (extended grid) and score type (abs/rel) are chosen by J = detection of distorted beats - false-reject rate on
    real S and V beats, at tune_tau; other taus are reported;
  * two template arms (N only = the original spec; N+S+V) are tuned and saved: models/quality_gate_m5_N.npz and
    models/quality_gate_m5_NSV.npz. models/quality_gate.npz is not touched;
  * simple per-beat statistics (window-edge offset, high-frequency energy, peak) are scored as candidates for an
    extra rule, for information only.

    python scripts/tune_gate_distortion.py            # needs data/physionet/{mitdb,nstdb}
    python scripts/tune_gate_distortion.py --quick    # a few records, outputs in results/_quick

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
from ecg.beats import segment_beats  # noqa: E402
from ecg.config import ROOT, config_hash, load_config, set_seeds  # noqa: E402
from ecg.datasets import DS1  # noqa: E402
from ecg.gate_tuning import GateData, distortion_table, record_folds, scalar_feature_auc, tune_arm  # noqa: E402
from ecg.mitdb import load_record  # noqa: E402
from ecg.noise import add_noise_at_snr, load_nstdb_noise  # noqa: E402
from ecg.preprocess import normalise_by_median_r, preprocess_from_cfg  # noqa: E402
from ecg.results import update_results  # noqa: E402

log = logging.getLogger("tune_gate_distortion")
ARMS = {"N": ("N",), "NSV": ("N", "S", "V")}


def prepare_gate_data(records, db: Path, noises: dict, snrs, cfg, rng, n_eval: int) -> GateData:
    """Clean annotated beats of every record, plus noisy copies of a sample of normal beats (same preprocessing chain)."""
    clean, classes, rec_clean, eval_clean, rec_eval = [], [], [], [], []
    noisy: dict = {(t, s): [] for t in noises for s in snrs}
    for name in records:
        t0 = time.time()
        rec = load_record(db, name)
        x, fs, peaks = rec.signal_mv, rec.fs, rec.ann_samples
        yn, _ = normalise_by_median_r(preprocess_from_cfg(x, fs, cfg), peaks)
        beats, kept = segment_beats(yn, peaks)
        cls = rec.ann_classes[kept]
        clean.append(beats.astype(np.float32))
        classes.append(cls)
        rec_clean.append(np.full(len(beats), name))
        n_idx = np.flatnonzero(cls == "N")
        sel = np.sort(rng.choice(n_idx, size=min(n_eval, len(n_idx)), replace=False)) if len(n_idx) else n_idx
        eval_clean.append(beats[sel].astype(np.float32))
        rec_eval.append(np.full(len(sel), name))
        sel_peaks = peaks[kept][sel]
        for t, nz in noises.items():
            shift = int(rng.integers(0, len(nz)))
            for s in snrs:
                xn, _ = add_noise_at_snr(x, nz, s, shift)
                yy, _ = normalise_by_median_r(preprocess_from_cfg(xn, fs, cfg), peaks)
                b, k2 = segment_beats(yy, sel_peaks)
                assert len(k2) == len(sel_peaks)
                noisy[(t, s)].append(b.astype(np.float32))
        log.info("prepared %s: %d beats, %d eval (%.1fs)", name, len(beats), len(sel), time.time() - t0)
    return GateData(np.vstack(clean), np.concatenate(classes), np.concatenate(rec_clean), np.vstack(eval_clean),
                    np.concatenate(rec_eval), {k: np.vstack(v) for k, v in noisy.items()})


def make_figure(dist_tab: pd.DataFrame, rejects: pd.DataFrame, tau: float, fr: float, path: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for t, g in dist_tab.groupby("noise"):
        g = g.sort_values("snr_db")
        ax[0].plot(g.snr_db, g[f"frac_distorted_tau{tau:g}"], "o-", label=t)
    ax[0].invert_xaxis()
    ax[0].set(title=f"beats distorted after the filter chain (tau = {tau:g}), DS1", xlabel="SNR before filtering (dB)",
              ylabel="fraction distorted", ylim=(0, 1.02))
    ax[0].legend()
    for (arm, t), g in rejects.groupby(["arm", "noise"]):
        g = g.sort_values("snr_db")
        ax[1].plot(g.snr_db, g.reject_rate, "o-" if arm == "N" else "s--", ms=4, label=f"{t} ({arm} template)")
    ax[1].axhline(fr, color="gray", ls=":", label="false-reject target (clean normal)")
    ax[1].invert_xaxis()
    ax[1].set(title="beats rejected by the re-tuned gate (out-of-fold, DS1)", xlabel="SNR before filtering (dB)",
              ylabel="fraction rejected", ylim=(0, 1.02))
    ax[1].legend(fontsize=6, ncol=2)
    fig.text(0.5, 0.005, DISCLAIMER, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="a few records, outputs in results/_quick")
    ap.add_argument("--records", nargs="+", default=None, help="default: DS1")
    ap.add_argument("--db-dir", type=Path, default=None)
    ap.add_argument("--noise-dir", type=Path, default=None)
    ap.add_argument("--n-eval", type=int, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log.info(DISCLAIMER)
    cfg = load_config()
    seed = cfg["seed"]
    set_seeds(seed)
    rng = np.random.default_rng(seed)
    q, nr = cfg["quality"], cfg["noise_robustness"]
    phys = ROOT / cfg["paths"]["physionet_dir"]
    db, noise_dir = args.db_dir or phys / "mitdb", args.noise_dir or phys / "nstdb"
    records = args.records or list(DS1)
    n_eval = args.n_eval or q["n_eval_beats_per_record"]
    n_folds, ks = nr["gate_cv_folds"], nr["k_grid"]
    if args.quick:
        records, n_eval, n_folds, ks = records[:6], 60, 3, ks[:4]
        base = ROOT / "results" / "_quick"
        tables, figs, models = base / "tables", base / "figures", base
    else:
        tables, figs, models = ROOT / cfg["paths"]["tables_dir"], ROOT / cfg["paths"]["figures_dir"], ROOT / cfg["paths"]["models_dir"]
    for p in (tables, figs, models):
        p.mkdir(parents=True, exist_ok=True)
    taus, tune_tau, fr = nr["distortion_taus"], nr["tune_tau"], q["max_false_reject"]
    if tune_tau not in taus:
        raise SystemExit("noise_robustness.tune_tau must be one of distortion_taus")
    snrs = cfg["noise"]["snr_db"]
    noises = {t: load_nstdb_noise(noise_dir, t)[0] for t in cfg["noise"]["nstdb_types"]}

    d = prepare_gate_data(records, db, noises, snrs, cfg, rng, n_eval)
    log.info("DS1 gate data: %d clean beats (%s), %d eval normal beats, %d records, %d noise conditions", len(d.clean),
             {c: int((d.classes == c).sum()) for c in "NSVFQ"}, len(d.eval_clean), len(np.unique(d.rec_clean)), len(d.noisy))
    folds = record_folds(d.rec_clean, n_folds, seed)
    dist_tab = distortion_table(d, taus)
    dist_tab.to_csv(tables / "m5_distortion_by_noise_snr.csv", index=False)
    log.info("distortion after the filter chain (share of beats above tau):\n%s", dist_tab.round(3).to_string(index=False))

    searches, chosen, rejects, summary = [], [], [], {}
    for arm, classes in ARMS.items():
        oof, search, best, gate, reject = tune_arm(d, arm, classes, ks, taus, tune_tau, folds, fr, rng, q.get("template_cap", 30000))
        gate.save(models / f"quality_gate_m5_{arm}.npz", template_classes="+".join(classes), config_hash=config_hash(cfg), seed=seed,
                  label=f"distortion tau {tune_tau}, out-of-fold threshold at {fr} false reject")
        searches.append(search)
        rejects.append(reject)
        at_best = search[(search.k == best.k) & (search.score == best.score)]
        chosen.append(at_best)
        summary[arm] = {"k": int(best.k), "score": str(best.score), "threshold": float(best.threshold), "J": float(best.J),
                        "det_pooled": float(best.det_pooled), "sv_false_reject": float(best.sv_false_reject),
                        "clean_false_reject_oof": float(best.clean_false_reject),
                        **{f"det_{t}": float(best[f"det_{t}"]) for t in noises}, **{f"auc_{t}": float(best[f"auc_{t}"]) for t in noises}}
        log.info("arm %-3s: k=%d %s threshold %.4g | detection of distorted beats %.3f (%s) | false reject real S/V %.3f | pooled AUC %.3f",
                 arm, best.k, best.score, best.threshold, best.det_pooled,
                 ", ".join(f"{t} {best[f'det_{t}']:.2f}" for t in noises), best.sv_false_reject, best.auc_pooled)
    search_df, chosen_df, reject_df = pd.concat(searches), pd.concat(chosen), pd.concat(rejects)
    search_df.to_csv(tables / "m5_gate_search.csv", index=False)
    chosen_df.to_csv(tables / "m5_gate_chosen.csv", index=False)
    reject_df.to_csv(tables / "m5_gate_reject_by_noise_snr.csv", index=False)
    feat = scalar_feature_auc(d, tune_tau)
    feat.to_csv(tables / "m5_scalar_feature_auc.csv", index=False)
    log.info("chosen gates at every tau (arm, k, score, tau, J, detection per noise type):\n%s",
             chosen_df[["arm", "k", "score", "tau", "J", "det_pooled", *[f"det_{t}" for t in noises], "sv_false_reject"]].round(3).to_string(index=False))
    log.info("candidate extra-rule statistics, AUC distorted-vs-clean at tau=%g:\n%s", tune_tau, feat.round(3).to_string(index=False))
    make_figure(dist_tab, reject_df, tune_tau, fr, figs / "m5_distortion_and_gate.png")
    if not args.quick:
        update_results(ROOT / cfg["paths"]["results_json"], "m5a_gate_distortion", {
            "note": "DS1 only; DS2 not loaded. Distortion label = relative L2 distance between the processed noisy beat and the same beat processed clean.",
            "tune_tau": tune_tau, "taus": taus, "k_grid": ks, "max_false_reject": fr, "cv_folds": n_folds, "n_records": len(records),
            "arms": summary, "distortion_by_noise_snr": dist_tab.to_dict("records"), "scalar_feature_auc": feat.to_dict("records"),
            "models": {a: f"models/quality_gate_m5_{a}.npz" for a in ARMS}})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
