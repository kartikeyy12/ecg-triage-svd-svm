"""Model card for the report, built ONLY from numbers stored in results/results.json (section m4_train).

Returns None when the expected keys are missing, so the report says "not loaded" instead of showing invented numbers.
DS2 figures are descriptive: DS2 was looked at twice for the classifier and once for noise robustness; nothing was
chosen because it helped DS2.
"""
from __future__ import annotations

import json
from pathlib import Path

CLASS_NAMES = {"N": "N (normal)", "S": "S (supraventricular)", "V": "V (ventricular)"}


def load_results(path) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def build_model_card(results: dict | None) -> dict | None:
    if not results:
        return None
    try:
        s = results["m4_train"]
        hp = s["hyperparameters"]
        ts = s["train_subsample"]
        ds2, flag = s["ds2_test"], s["abnormal_flag_ds2_test"]
        lines = [
            f"Training data: MIT-BIH Arrhythmia Database, inter-patient split (de Chazal DS1/DS2). Trained on DS1 "
            f"({s['ds1_beats']:,} beats; training subsample {ts['n']:,}: N {ts['N']:,}, S {ts['S']:,}, V {ts['V']:,}); "
            f"evaluated on DS2 ({s['ds2_beats']:,} beats from different patients).",
            f"Model: SVD/PCA computed from scratch with NumPy ({hp['n_components']} components) plus 5 RR-interval features, "
            f"then an RBF support vector machine (C = {hp['rbf_C']}, gamma = {hp['rbf_gamma_mult']} / number of features). "
            f"Probabilities are corrected for class priors; a beat is flagged when P(S) + P(V) > {s['t_svm']}.",
            f"Abnormal-beat flag on DS2: sensitivity {flag['se']:.3f}, positive predictivity {flag['ppv']:.3f}, "
            f"specificity {flag['specificity']:.3f} (true flags {flag['tp']:,}, false flags {flag['fp']:,}, missed {flag['fn']:,}). "
            f"Macro-F1 over N/S/V (corrected argmax): {ds2['macro_f1']:.3f} on DS2, {s['ds1_out_of_fold']['macro_f1']:.3f} on DS1 (out-of-fold).",
        ]
        rows = [[CLASS_NAMES[c], f"{ds2[c]['se']:.3f}", f"{ds2[c]['ppv']:.3f}", f"{ds2[c]['f1']:.3f}", f"{ds2[c]['support']:,}"]
                for c in ("N", "S", "V")]
        notes = [
            "DS2 numbers are descriptive: DS2 was looked at twice for the classifier (first run and final model) and once for "
            "noise robustness; no setting was chosen because it helped DS2. Fusion (F) and unclassifiable (Q) beats were dropped.",
            "One DS2 record (232) holds most of the S beats, so the S-class figures are fragile. The flag is mostly driven by V beats.",
            "Noise robustness, the quality gate and the personal baseline are documented in results/results.json "
            "(sections m5a, m5b, m6). Source of the numbers above: results/results.json, section m4_train.",
        ]
        return {"lines": lines, "table": {"header": ["Class (DS2)", "Sensitivity", "Pos. predictivity", "F1", "Beats"], "rows": rows},
                "notes": notes}
    except (KeyError, TypeError, ValueError):
        return None
