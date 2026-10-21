#!/usr/bin/env python
"""Replace the quality gate embedded in models/ecg_pipeline.joblib by the M5 gate (models/quality_gate_m5_N.npz).

The SVM is not retrained; the script checks that its probabilities are unchanged. Safe to run twice.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecg.bundle import swap_gate  # noqa: E402
from ecg.config import ROOT  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", type=Path, default=ROOT / "models" / "ecg_pipeline.joblib")
    ap.add_argument("--gate", type=Path, default=ROOT / "models" / "quality_gate_m5_N.npz")
    args = ap.parse_args()
    info = swap_gate(args.bundle, args.gate)
    print("already swapped, nothing changed" if info["already_swapped"] else "gate swapped")
    for k in ("backup", "k", "score_type", "threshold", "t_svm", "note"):
        print(f"  {k}: {info[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
