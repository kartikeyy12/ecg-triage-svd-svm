#!/usr/bin/env python
"""Fit and tune the SVD quality gate on MIT-BIH, with nstdb noise as the artifact class.

Fit/tune on DS1, report held-out on DS2:
  * template = top-k right singular vectors of clean normal beats of DS1 (annotation-centred, 234 samples);
  * artifact positives = the SAME normal beats corrupted with nstdb noise (bw, em, ma) at SNR <= positive_snr_db_max,
    run through the same preprocessing + normalisation chain; negatives = the clean beats;
  * k and score type (abs/rel) chosen on DS1 by J = artifact detection rate - false-reject rate on real S/V beats; threshold = the value that rejects at most `max_false_reject`
    of clean normal beats on DS1 (max TPR at that false-reject rate);
  * held-out report on DS2: rejection per noise type and SNR, AUC, and the false-reject rate on clean S and V beats
    (the gate must not call real ectopic beats "artifact").
A second arm with a template of N+S+V beats is reported as an ablation. The saved model uses --template-classes.

    python scripts/tune_quality_gate.py               # needs the nstdb bw/em/ma .dat files and all mitdb files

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
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from ecg import DISCLAIMER  # noqa: E402
from ecg.beats import segment_beats  # noqa: E402
from ecg.config import ROOT, config_hash, load_config, set_seeds  # noqa: E402
from ecg.mitdb import load_record  # noqa: E402
from ecg.noise import add_noise_at_snr, load_nstdb_noise  # noqa: E402
from ecg.preprocess import normalise_by_median_r, preprocess_from_cfg  # noqa: E402
from ecg.quality import QualityGate  # noqa: E402
from ecg.results import update_results  # noqa: E402
from ecg.svdpca import SVDPCA  # noqa: E402

log = logging.getLogger("tune_quality_gate")
ARMS = {"N": ("N",), "NSV": ("N", "S", "V")}


class Prepared:
    """Beats of one split: every clean annotated beat, plus noisy copies of a sample of normal beats."""

    def __init__(self) -> None:
        self.clean: np.ndarray
        self.classes: np.ndarray
        self.eval_clean: np.ndarray
        self.noisy: dict[tuple[str, int], np.ndarray] = {}


def prepare(records, db: Path, noises: dict[str, np.ndarray], snrs, cfg, rng, n_eval: int) -> Prepared:
    clean, classes, eval_clean = [], [], []
    noisy: dict[tuple[str, int], list] = {(t, s): [] for t in noises for s in snrs}
    for name in records:
        t0 = time.time()
        rec = load_record(db, name)
        x, fs, peaks = rec.signal_mv, rec.fs, rec.ann_samples
        yn, _ = normalise_by_median_r(preprocess_from_cfg(x, fs, cfg), peaks)
        beats, kept = segment_beats(yn, peaks)
        cls = rec.ann_classes[kept]
        clean.append(beats.astype(np.float32))
        classes.append(cls)
        n_idx = np.flatnonzero(cls == "N")
        sel = np.sort(rng.choice(n_idx, size=min(n_eval, len(n_idx)), replace=False)) if len(n_idx) else n_idx
        eval_clean.append(beats[sel].astype(np.float32))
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
    P = Prepared()
    P.clean, P.classes = np.vstack(clean), np.concatenate(classes)
    P.eval_clean = np.vstack(eval_clean)
    P.noisy = {k: np.vstack(v) for k, v in noisy.items()}
    return P


def pooled_positives(P: Prepared, snr_max: float) -> np.ndarray:
    return np.vstack([v for (t, s), v in P.noisy.items() if s <= snr_max])


def auc(gate: QualityGate, neg: np.ndarray, pos: np.ndarray) -> float:
    sn, sp = gate.score(neg), gate.score(pos)
    return float(roc_auc_score(np.r_[np.zeros(len(sn)), np.ones(len(sp))], np.r_[sn, sp]))


def fit_and_tune(train: Prepared, classes: tuple[str, ...], cfg, rng) -> tuple[QualityGate, pd.DataFrame]:
    """Choose k and score type, then set the threshold.

    Selection criterion J = artifact detection rate (pooled corrupted beats, SNR <= positive_snr_db_max)
    minus false-reject rate on real S and V beats, both at the operating threshold (the value that rejects
    max_false_reject of clean normal beats). A gate that only maximises noise detection would also throw
    away genuine ectopic beats, which a triage tool must not do. The plain AUC is reported too.
    """
    q = cfg["quality"]
    sel = np.isin(train.classes, classes)
    tmpl = train.clean[sel]
    if len(tmpl) > 30000:
        tmpl = tmpl[rng.choice(len(tmpl), 30000, replace=False)]
    pos = pooled_positives(train, q["positive_snr_db_max"])
    abn = train.clean[np.isin(train.classes, ("S", "V"))]
    score_types = ["abs", "rel"] if q["score"] == "auto" else [q["score"]]
    rows, best = [], None
    for k in q["k_grid"]:
        for st in score_types:
            g = QualityGate(k, st).fit(tmpl)
            s_neg = g.score(train.eval_clean)
            thr = float(np.quantile(s_neg, 1.0 - q["max_false_reject"]))
            tpr = float(np.mean(g.score(pos) > thr))
            abn_fr = float(np.mean(g.score(abn) > thr)) if len(abn) else 0.0
            a = auc(g, train.eval_clean, pos)
            j = tpr - abn_fr
            rows.append({"template": "+".join(classes), "k": k, "score": st, "auc_ds1": a, "artifact_detect_ds1": tpr,
                         "sv_false_reject_ds1": abn_fr, "J": j})
            if best is None or (j, a) > (best[0], best[1]):
                best = (j, a, k, st)
    _, _, k, st = best
    g = QualityGate(k, st).fit(tmpl)
    g.threshold = float(np.quantile(g.score(train.eval_clean), 1.0 - q["max_false_reject"]))
    return g, pd.DataFrame(rows)


def evaluate(g: QualityGate, P: Prepared, snr_max: float, split: str, arm: str):
    s_neg = g.score(P.eval_clean)
    rows = []
    for (t, s), v in sorted(P.noisy.items()):
        sp = g.score(v)
        rows.append({"arm": arm, "split": split, "noise": t, "snr_db": s, "reject_rate": float(np.mean(sp > g.threshold)),
                     "auc": float(roc_auc_score(np.r_[np.zeros(len(s_neg)), np.ones(len(sp))], np.r_[s_neg, sp])),
                     "n": len(sp)})
    abn = []
    for c in ("N", "S", "V", "F", "Q"):
        m = P.classes == c
        if m.any():
            abn.append({"arm": arm, "split": split, "class": c, "n_beats": int(m.sum()),
                        "false_reject_rate": float(np.mean(g.score(P.clean[m]) > g.threshold))})
    pos = pooled_positives(P, snr_max)
    return pd.DataFrame(rows), pd.DataFrame(abn), auc(g, P.eval_clean, pos)


def make_figures(g: QualityGate, train: Prepared, test: Prepared, ev: pd.DataFrame, snr_max: float, classes, fig_dir: Path,
                 tag: str, rng) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    tmpl = train.clean[np.isin(train.classes, classes)]
    if len(tmpl) > 20000:
        tmpl = tmpl[rng.choice(len(tmpl), 20000, replace=False)]
    full = SVDPCA(None).fit(tmpl)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].semilogy(np.arange(1, 41), full.singular_values_[:40], "o-", ms=3)
    ax[0].axvline(g.k, color="r", ls="--", label=f"k = {g.k}")
    ax[0].set(title="singular values of the clean-beat matrix", xlabel="component", ylabel="singular value")
    ax[0].legend()
    ax[1].plot(np.arange(1, 41), np.cumsum(full.all_explained_variance_ratio_)[:40], "o-", ms=3)
    ax[1].axvline(g.k, color="r", ls="--")
    ax[1].set(title="cumulative explained variance", xlabel="components", ylim=(0, 1.01))
    ax[2].plot(g.mean_, "k", lw=2, label="mean beat")
    for i in range(min(4, g.k)):
        ax[2].plot(g.components_[i], lw=1, label=f"component {i + 1}")
    ax[2].set(title="template: mean beat and first components", xlabel="sample (R peak at 90)")
    ax[2].legend(fontsize=7)
    fig.text(0.5, 0.005, DISCLAIMER, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(fig_dir / f"quality_svd_spectrum{tag}.png", dpi=200)
    plt.close(fig)

    ntype = sorted({t for t, _ in test.noisy})[min(1, len({t for t, _ in test.noisy}) - 1)]
    snr_show = 6 if (ntype, 6) in test.noisy else sorted(s for t, s in test.noisy if t == ntype)[0]
    examples = [("clean normal beat", test.eval_clean[0]), (f"same beat + {ntype} noise, SNR {snr_show} dB", test.noisy[(ntype, snr_show)][0])]
    v = np.flatnonzero(test.classes == "V")
    if len(v):
        examples.append(("clean V (ectopic) beat", test.clean[v[0]]))
    fig, ax = plt.subplots(1, len(examples), figsize=(5 * len(examples), 3.8), sharey=True)
    for a, (title, b) in zip(np.atleast_1d(ax), examples):
        sc = float(g.score(b[None])[0])
        a.plot(b, label="beat")
        a.plot(g.reconstruct(b[None])[0], "r--", label=f"rank-{g.k} reconstruction")
        a.set_title(f"{title}\nscore {sc:.3g} vs threshold {g.threshold:.3g}: {'ARTIFACT' if sc > g.threshold else 'good'}", fontsize=9)
        a.legend(fontsize=7)
    fig.text(0.5, 0.005, DISCLAIMER, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(fig_dir / f"quality_reconstruction_examples{tag}.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    s_neg = g.score(test.eval_clean)
    frr = float(np.mean(s_neg > g.threshold))
    for t in sorted({t for t, _ in test.noisy}):
        pos = np.vstack([v for (tt, s), v in test.noisy.items() if tt == t and s <= snr_max])
        sp = g.score(pos)
        fpr, tpr, _ = roc_curve(np.r_[np.zeros(len(s_neg)), np.ones(len(sp))], np.r_[s_neg, sp])
        ax[0].plot(fpr, tpr, label=f"{t} (SNR <= {snr_max} dB)")
        ax[0].plot([frr], [float(np.mean(sp > g.threshold))], "ko")
        sub = ev[ev.noise == t].sort_values("snr_db")
        ax[1].plot(sub.snr_db, sub.reject_rate, "o-", label=t)
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    ax[0].set(title="held-out ROC (dots = operating point)", xlabel="false-reject rate, clean normal beats", ylabel="artifact detection rate")
    ax[0].legend()
    ax[1].axhline(frr, color="gray", ls="--", label="clean normal beats rejected")
    ax[1].invert_xaxis()
    ax[1].set(title="beats rejected as artifact vs SNR (held-out)", xlabel="SNR (dB)", ylabel="fraction rejected", ylim=(0, 1.02))
    ax[1].legend()
    fig.text(0.5, 0.005, DISCLAIMER, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(fig_dir / f"quality_roc_and_rejection{tag}.png", dpi=200)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-records", nargs="+", default=None, help="default: DS1")
    ap.add_argument("--test-records", nargs="+", default=None, help="default: DS2")
    ap.add_argument("--db-dir", type=Path, default=None)
    ap.add_argument("--noise-dir", type=Path, default=None)
    ap.add_argument("--template-classes", choices=list(ARMS), default="N", help="template arm saved to models/")
    ap.add_argument("--n-eval", type=int, default=None, help="normal beats per record used for corruption tests")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log.info(DISCLAIMER)
    from ecg.datasets import DS1, DS2
    cfg = load_config()
    set_seeds(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    phys = ROOT / cfg["paths"]["physionet_dir"]
    db = args.db_dir or phys / "mitdb"
    noise_dir = args.noise_dir or phys / "nstdb"
    q = cfg["quality"]
    n_eval = args.n_eval or q["n_eval_beats_per_record"]
    snrs = cfg["noise"]["snr_db"]
    noises = {t: load_nstdb_noise(noise_dir, t)[0] for t in cfg["noise"]["nstdb_types"]}
    train = prepare(args.train_records or list(DS1), db, noises, snrs, cfg, rng, n_eval)
    test = prepare(args.test_records or list(DS2), db, noises, snrs, cfg, rng, n_eval)

    search, ev_all, abn_all, summary = [], [], [], {}
    gates = {}
    for arm, classes in ARMS.items():
        g, s = fit_and_tune(train, classes, cfg, rng)
        gates[arm] = g
        search.append(s)
        for split, P in (("DS1", train), ("DS2", test)):
            ev, abn, a = evaluate(g, P, q["positive_snr_db_max"], split, arm)
            ev_all.append(ev)
            abn_all.append(abn)
            summary.setdefault(arm, {})[f"auc_pooled_{split}"] = a
        summary[arm].update({"k": g.k, "score": g.score_type, "threshold": g.threshold})
        log.info("arm %-4s k=%d score=%s threshold=%.4g  AUC DS1=%.4f DS2=%.4f", arm, g.k, g.score_type, g.threshold,
                 summary[arm]["auc_pooled_DS1"], summary[arm]["auc_pooled_DS2"])
    tables = ROOT / cfg["paths"]["tables_dir"]
    tables.mkdir(parents=True, exist_ok=True)
    search_df, ev_df, abn_df = pd.concat(search), pd.concat(ev_all), pd.concat(abn_all)
    search_df.to_csv(tables / f"quality_param_search{args.tag}.csv", index=False)
    ev_df.to_csv(tables / f"quality_rejection_by_noise_snr{args.tag}.csv", index=False)
    abn_df.to_csv(tables / f"quality_false_reject_by_class{args.tag}.csv", index=False)
    print(abn_df.to_string(index=False))

    chosen = gates[args.template_classes]
    models = ROOT / cfg["paths"]["models_dir"]
    models.mkdir(parents=True, exist_ok=True)
    chosen.save(models / f"quality_gate{args.tag}.npz", template_classes="+".join(ARMS[args.template_classes]),
                config_hash=config_hash(cfg), seed=cfg["seed"])
    make_figures(chosen, train, test, ev_df[(ev_df.arm == args.template_classes) & (ev_df.split == "DS2")],
                 q["positive_snr_db_max"], ARMS[args.template_classes], ROOT / cfg["paths"]["figures_dir"], args.tag, rng)
    update_results(ROOT / cfg["paths"]["results_json"], f"m3_quality_gate{args.tag}", {
        "saved_arm": args.template_classes, "snr_definition": "10log10(mean(clean_mV^2)/mean(noise_mV^2)), whole record, means removed",
        "n_train_clean_beats": int(len(train.clean)), "n_test_clean_beats": int(len(test.clean)),
        "n_eval_normal_train": int(len(train.eval_clean)), "n_eval_normal_test": int(len(test.eval_clean)),
        "max_false_reject_target": q["max_false_reject"], "positive_snr_db_max": q["positive_snr_db_max"],
        "arms": summary, "false_reject_by_class": abn_df.to_dict("records"),
        "rejection_by_noise_snr": ev_df.to_dict("records")})
    log.info("saved models/quality_gate%s.npz, tables, figures, results.json", args.tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
