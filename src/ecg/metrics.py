"""AAMI-style reporting: per-class sensitivity, positive predictivity, F1, confusion matrix.

Accuracy alone is misleading here (S and V are rare), so it is reported but never on its own.
Abnormal = S or V (the collapsed binary view used for flagging).

For screening and education only. Not a medical device.
"""
from __future__ import annotations

from typing import Any

import numpy as np

CLASSES = ("N", "S", "V")


def _safe(a: float, b: float) -> float:
    return float(a / b) if b > 0 else float("nan")


def aami_report(y_true: np.ndarray, y_pred: np.ndarray, classes: tuple[str, ...] = CLASSES) -> dict[str, Any]:
    idx = {c: i for i, c in enumerate(classes)}
    t = np.array([idx[c] for c in y_true])
    p = np.array([idx[c] for c in y_pred])
    cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(cm, (t, p), 1)
    out: dict[str, Any] = {"confusion": cm, "classes": list(classes), "n": int(len(t)),
                           "accuracy": float(np.trace(cm) / max(cm.sum(), 1))}
    f1s = []
    for c, i in idx.items():
        tp = int(cm[i, i])
        fn = int(cm[i].sum() - tp)
        fp = int(cm[:, i].sum() - tp)
        se, ppv = _safe(tp, tp + fn), _safe(tp, tp + fp)
        f1 = 2 * se * ppv / (se + ppv) if se + ppv > 0 and np.isfinite(se) and np.isfinite(ppv) else 0.0
        out[c] = {"tp": tp, "fp": fp, "fn": fn, "support": tp + fn, "se": se, "ppv": ppv, "f1": float(f1)}
        f1s.append(f1)
    out["macro_f1"] = float(np.mean(f1s))
    out["abnormal"] = binary_report(np.isin(y_true, ("S", "V")), np.isin(y_pred, ("S", "V")))
    return out


def binary_report(truth: np.ndarray, flagged: np.ndarray) -> dict[str, float]:
    truth, flagged = np.asarray(truth, bool), np.asarray(flagged, bool)
    tp, fp = int((truth & flagged).sum()), int((~truth & flagged).sum())
    fn, tn = int((truth & ~flagged).sum()), int((~truth & ~flagged).sum())
    se, ppv, sp = _safe(tp, tp + fn), _safe(tp, tp + fp), _safe(tn, tn + fp)
    f1 = 2 * se * ppv / (se + ppv) if se + ppv > 0 and np.isfinite(se) and np.isfinite(ppv) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "se": se, "ppv": ppv, "specificity": sp, "f1": float(f1)}


def flat_row(rep: dict[str, Any], prefix: str) -> dict[str, float]:
    """One table row: per-class Se / +P / F1, macro-F1, accuracy and the abnormal (S or V) view."""
    row = {f"{prefix}macro_f1": rep["macro_f1"], f"{prefix}accuracy": rep["accuracy"]}
    for c in rep["classes"]:
        row[f"{prefix}se_{c}"], row[f"{prefix}ppv_{c}"], row[f"{prefix}f1_{c}"] = rep[c]["se"], rep[c]["ppv"], rep[c]["f1"]
    row[f"{prefix}abn_se"], row[f"{prefix}abn_ppv"] = rep["abnormal"]["se"], rep["abnormal"]["ppv"]
    return row


def per_record_table(y: np.ndarray, pred: np.ndarray, rec: np.ndarray, flag: np.ndarray | None = None, split: str = "") -> list[dict]:
    """Per-record counts for S and V (support, tp, fn, fp) and, when `flag` is given, for the abnormal (S or V) flag."""
    rows = []
    abn = np.isin(y, ("S", "V"))
    for r in np.unique(rec):
        m = rec == r
        row: dict[str, Any] = {"split": split, "record": int(r), "n": int(m.sum())}
        for c in CLASSES:
            row[f"n_{c}"] = int(((y == c) & m).sum())
        for c in ("S", "V"):
            tp = int(((y == c) & (pred == c) & m).sum())
            row[f"{c}_tp"], row[f"{c}_fn"] = tp, row[f"n_{c}"] - tp
            row[f"{c}_fp"] = int(((y != c) & (pred == c) & m).sum())
        if flag is not None:
            flag = np.asarray(flag, bool)
            row["abn_tp"], row["abn_fn"] = int((abn & flag & m).sum()), int((abn & ~flag & m).sum())
            row["abn_fp"] = int((~abn & flag & m).sum())
        rows.append(row)
    return rows
