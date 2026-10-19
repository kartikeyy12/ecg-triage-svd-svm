"""Load MIT-BIH records: MLII channel chosen by NAME (record 114 has its channels swapped) and beat annotations.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wfdb

from .datasets import AAMI_MAP


@dataclass
class MitdbRecord:
    name: str
    fs: float
    signal_mv: np.ndarray        # MLII, physical units (mV)
    ann_samples: np.ndarray      # beat annotation sample indices
    ann_symbols: np.ndarray      # their MIT-BIH symbols
    ann_classes: np.ndarray      # AAMI class letters (N, S, V, F, Q)
    channel: int                 # index of MLII in the record


def load_record(db_dir: str | Path, name: str, sampto: int | None = None) -> MitdbRecord:
    path = str(Path(db_dir) / name)
    hdr = wfdb.rdheader(path)
    names = [s.upper() for s in hdr.sig_name]
    if "MLII" not in names:
        raise ValueError(f"record {name} has no MLII channel: {hdr.sig_name}")
    ch = names.index("MLII")
    rec = wfdb.rdrecord(path, sampto=sampto, channels=[ch])
    ann = wfdb.rdann(path, "atr", sampto=sampto)
    keep = np.array([s in AAMI_MAP for s in ann.symbol], dtype=bool)
    syms = np.array(ann.symbol)[keep]
    return MitdbRecord(name, float(rec.fs), rec.p_signal[:, 0].astype(np.float64), np.asarray(ann.sample)[keep],
                       syms, np.array([AAMI_MAP[s] for s in syms]), ch)
