#!/usr/bin/env python
"""M5b: noise robustness on DS2, gate off vs on, with the frozen classifier and the DS1-tuned quality gate.

Everything here was fixed on DS1 beforehand (classifier and prior correction: scripts/train.py; gate: scripts/tune_gate_distortion.py).
DS2 is evaluated once; nothing is chosen from these numbers.

For every DS2 record the nstdb noise (bw, em, ma) is added to the raw signal at each configured SNR (SNR as defined in
src/ecg/noise.py), the same filter chain and amplitude normalisation are applied, and beats are cut at the annotated R positions
(R-peak detection under noise is NOT tested; RR features come from the annotations). Then, per condition:
  gate off: every beat is classified; the record median beat is taken over all of the record's beats (as in training);
  gate on:  beats the gate rejects are not judged and not counted as abnormal; the record median beat uses accepted beats only.
Reported per condition: rejected share (overall and by class), abnormal-flag sensitivity and +P on the accepted beats, the overall
sensitivity that counts rejected abnormal beats as missed, false-flag rate on normal beats and false flags per hour, and the
share of 10 s segments that would be unreadable (<70% good beats).
The clean, no-noise condition is included; with the gate off it must reproduce the stored DS2 numbers of the final model.

    nohup make noise > noise.log 2>&1 &        # python scripts/noise_robustness.py --quick is a smoke run on DS1 records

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

from ecg import DISCLAIMER  # noqa: E402
from ecg.beats import rr_features, segment_beats  # noqa: E402
from ecg.config import ROOT, load_config, set_seeds  # noqa: E402
from ecg.datasets import DS1, DS2  # noqa: E402
from ecg.features import RR_COLS  # noqa: E402
from ecg.metrics import aami_report  # noqa: E402
from ecg.mitdb import load_record  # noqa: E402
from ecg.noise import add_noise_at_snr, load_nstdb_noise  # noqa: E402
from ecg.noise_eval import classify_beats, flag_metrics, normalise_per_record, reject_rates  # noqa: E402
from ecg.preprocess import normalise_by_median_r, preprocess_from_cfg  # noqa: E402
from ecg.quality import QualityGate, segment_quality  # noqa: E402
from ecg.results import update_results  # noqa: E402

log = logging.getLogger("noise_robustness")


def load_cache(records, db: Path, cfg) -> dict:
    """Clean beats and labels per record, built exactly like scripts/build_features.py (N/S/V with a defined RR)."""
    cache = {}
    for name in records:
        rec = load_record(db, name)
        x, fs, peaks = rec.signal_mv, rec.fs, rec.ann_samples
        yn, _ = normalise_by_median_r(preprocess_from_cfg(x, fs, cfg), peaks)
        beats, kept = segment_beats(yn, peaks)
        cls = rec.ann_classes[kept]
        rrf = rr_features(peaks, fs, local_n=cfg["rr_features"]["local_mean_beats"])
        rr = np.column_stack([rrf[c][kept] for c in RR_COLS])
        keep = np.isin(cls, ("N", "S", "V")) & np.all(np.isfinite(rr), axis=1)
        cache[name] = {"x": x, "fs": fs, "peaks": peaks, "kept": kept, "keep": keep, "y": cls[keep], "rr": rr[keep],
                       "samp": peaks[kept][keep], "n": len(x), "clean": beats[keep].astype(np.float32)}
        log.info("loaded %s: %d beats evaluated", name, int(keep.sum()))
    return cache


def condition_beats(cache: dict, noise: np.ndarray | None, noise_name: str, snr: float, shifts: dict, cfg) -> list[np.ndarray]:
    out = []
    for name, c in cache.items():
        if noise is None:
            out.append(c["clean"])
            continue
        xn, _ = add_noise_at_snr(c["x"], noise, snr, shifts[(name, noise_name)])
        yy, _ = normalise_by_median_r(preprocess_from_cfg(xn, c["fs"], cfg), c["peaks"])
        b, k2 = segment_beats(yy, c["peaks"])
        assert np.array_equal(k2, c["kept"])
        out.append(b[c["keep"]].astype(np.float32))
    return out


def evaluate_condition(cache: dict, beats_list: list, gate: QualityGate, pipe, w, t_svm: float, noise_name: str, snr: float, hours: float) -> list[dict]:
    B = np.vstack(beats_list).astype(np.float64)
    y = np.concatenate([c["y"] for c in cache.values()])
    rec = np.concatenate([np.full(len(c["y"]), name) for name, c in cache.items()])
    rr = np.vstack([c["rr"] for c in cache.values()])
    accepted_gate = gate.score(B) <= gate.threshold
    rows = []
    for gate_on in (False, True):
        acc = accepted_gate if gate_on else np.ones(len(y), bool)
        Bn = normalise_per_record(B, rec, acc)
        flag, label = np.zeros(len(y), bool), np.full(len(y), "", dtype="<U1")
        if acc.any():
            out = classify_beats(pipe, w, t_svm, Bn[acc], rr[acc])
            flag[acc], label[acc] = out["flag"], out["label"]
        fm, rj = flag_metrics(y, flag, acc), reject_rates(y, acc)
        n_seg = n_unread = 0
        start = 0
        for name, c in cache.items():
            m = len(c["y"])
            sq = segment_quality(c["samp"], acc[start:start + m], c["fs"], c["n"])
            n_seg += len(sq["readable"])
            n_unread += int((~sq["readable"]).sum())
            start += m
        rep = aami_report(y[acc], label[acc]) if acc.sum() > 10 else None
        rows.append({"noise": noise_name, "snr_db": snr, "gate": "on" if gate_on else "off", "n_beats": len(y), **rj, **fm,
                     "false_flags_per_hour": int(((y == "N") & flag).sum()) / hours,
                     "macro_f1_accepted": rep["macro_f1"] if rep else float("nan"),
                     "se_S_accepted": rep["S"]["se"] if rep else float("nan"), "se_V_accepted": rep["V"]["se"] if rep else float("nan"),
                     "n_segments": n_seg, "unreadable_segment_fraction": n_unread / n_seg})
    return rows


def make_figure(df: pd.DataFrame, path: Path) -> None:
    types = [t for t in ("bw", "em", "ma") if t in set(df.noise)]
    clean = df[df.noise == "none"].set_index("gate")
    fig, ax = plt.subplots(2, len(types), figsize=(4.6 * len(types), 7), squeeze=False)
    for j, t in enumerate(types):
        sub = df[df.noise == t]
        for gate, style in (("off", "o--"), ("on", "s-")):
            g = sub[sub.gate == gate].sort_values("snr_db")
            ax[0, j].plot(g.snr_db, g.false_flags_per_hour, style, label=f"gate {gate}")
            ax[1, j].plot(g.snr_db, g.se_remaining, style, label=f"gate {gate}: accepted beats")
        g = sub[sub.gate == "on"].sort_values("snr_db")
        ax[1, j].plot(g.snr_db, g.se_overall, "^:", label="gate on: all abnormal beats (rejected = missed)")
        ax[0, j].axhline(clean.loc["off", "false_flags_per_hour"], color="gray", ls=":", label="clean")
        ax[1, j].axhline(clean.loc["off", "se_remaining"], color="gray", ls=":", label="clean")
        for r in (0, 1):
            ax[r, j].invert_xaxis()
        ax[0, j].set(title=f"{t}: false flags per hour (normal beats)", xlabel="SNR (dB)")
        ax[1, j].set(title=f"{t}: abnormal-flag sensitivity", xlabel="SNR (dB)", ylim=(0, 1))
    ax[0, 0].legend(fontsize=7)
    ax[1, 0].legend(fontsize=6)
    fig.text(0.5, 0.005, DISCLAIMER, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="4 DS1 records, 2 SNRs, outputs in results/_quick, results.json untouched; DS2 is not touched")
    ap.add_argument("--pipeline", type=Path, default=None)
    ap.add_argument("--gate", type=Path, default=None)
    ap.add_argument("--db-dir", type=Path, default=None)
    ap.add_argument("--noise-dir", type=Path, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log.info(DISCLAIMER)
    cfg = load_config()
    seed = cfg["seed"]
    set_seeds(seed)
    rng = np.random.default_rng(seed)
    nr = cfg["noise_robustness"]
    phys = ROOT / cfg["paths"]["physionet_dir"]
    db, noise_dir = args.db_dir or phys / "mitdb", args.noise_dir or phys / "nstdb"
    bundle = joblib.load(args.pipeline or ROOT / cfg["paths"]["models_dir"] / "ecg_pipeline.joblib")
    gate_path = args.gate or ROOT / nr["gate_model"]
    gate = QualityGate.load(gate_path)
    pipe, w, t_svm = bundle["pipeline"], np.asarray(bundle["prior_weights"]), float(bundle["t_svm"])
    records, snrs = list(DS2), cfg["noise"]["snr_db"]
    if args.quick:
        records, snrs = list(DS1)[:4], snrs[:2]            # a wiring check on DS1: DS2 stays untouched until the real run
        tables, figs = ROOT / "results" / "_quick" / "tables", ROOT / "results" / "_quick" / "figures"
    else:
        tables, figs = ROOT / cfg["paths"]["tables_dir"], ROOT / cfg["paths"]["figures_dir"]
    for p in (tables, figs):
        p.mkdir(parents=True, exist_ok=True)
    log.info("gate %s (k=%d, %s, threshold %.4g); classifier t_svm %.2f; %d records, SNRs %s", gate_path.name, gate.k, gate.score_type,
             gate.threshold, t_svm, len(records), snrs)
    noises = {t: load_nstdb_noise(noise_dir, t)[0] for t in cfg["noise"]["nstdb_types"]}
    cache = load_cache(records, db, cfg)
    shifts = {(name, t): int(rng.integers(0, len(nz))) for name in cache for t, nz in noises.items()}
    hours = sum(c["n"] / c["fs"] for c in cache.values()) / 3600.0
    rows = []
    conditions = [("none", None, float("nan"))] + [(t, noises[t], s) for t in noises for s in snrs]
    for name, nz, snr in conditions:
        t0 = time.time()
        rows += evaluate_condition(cache, condition_beats(cache, nz, name, snr, shifts, cfg), gate, pipe, w, t_svm, name, snr, hours)
        r_on, r_off = rows[-1], rows[-2]
        log.info("%-4s snr %5s: rejected %.3f | false flags/h off %.1f on %.1f | flag Se accepted off %.3f on %.3f | %.0fs", name, snr,
                 r_on["reject_rate"], r_off["false_flags_per_hour"], r_on["false_flags_per_hour"], r_off["se_remaining"], r_on["se_remaining"],
                 time.time() - t0)
    df = pd.DataFrame(rows)
    df.to_csv(tables / "m5b_noise_robustness.csv", index=False)
    clean_off = df[(df.noise == "none") & (df.gate == "off")].iloc[0]
    stored = json.loads((ROOT / cfg["paths"]["results_json"]).read_text()).get("m4_train", {}).get("abnormal_flag_ds2_test") if not args.quick else None
    reproduces = None if stored is None else bool((int(clean_off.tp), int(clean_off.fp), int(clean_off.fn)) == (stored["tp"], stored["fp"], stored["fn"]))
    log.info("clean, gate off: flag tp %d fp %d fn %d; reproduces the stored DS2 final-model numbers: %s", clean_off.tp, clean_off.fp, clean_off.fn, reproduces)
    show = ["noise", "snr_db", "gate", "reject_rate", "reject_rate_S", "reject_rate_V", "se_remaining", "ppv_remaining", "se_overall",
            "false_flags_per_hour", "unreadable_segment_fraction"]
    log.info("results:\n%s", df[show].round(3).to_string(index=False))
    make_figure(df, figs / "m5b_noise_robustness.png")
    if not args.quick:
        update_results(ROOT / cfg["paths"]["results_json"], "m5b_noise_robustness", {
            "note": "DS2 evaluated once for noise robustness; classifier and gate frozen on DS1. R-peak detection under noise is not tested (beats cut at annotated positions).",
            "gate_model": str(gate_path.relative_to(ROOT)) if gate_path.is_relative_to(ROOT) else str(gate_path),
            "gate": {"k": gate.k, "score": gate.score_type, "threshold": float(gate.threshold)}, "t_svm": t_svm,
            "records": len(records), "hours": hours, "snr_db": snrs, "reproduces_stored_clean_ds2_flag": reproduces,
            "rows": json.loads(df.to_json(orient="records"))})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
