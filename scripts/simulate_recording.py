#!/usr/bin/env python
"""Make a SIMULATED raw recording from an MIT-BIH record, in the exact format the ESP32 logger writes.

Used to rehearse the pipeline before (and alongside) real hardware. Everything it writes is
labelled simulated: folder data/sim/<name>/, meta.json has "simulated": true.
Assumptions: ADC counts = 2048 + mV * ADC_PER_MV + noise (nominal AD8232 gain 100 into a 3.3 V,
12-bit ADC is about 124 counts per mV; an assumption, not a measurement), timestamps with Gaussian
jitter, random dropped samples, one gap and one leads-off stretch.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import wfdb  # noqa: E402

from ecg.config import ROOT, load_config  # noqa: E402

ADC_PER_MV = 124.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", default="100")
    ap.add_argument("--db-dir", type=Path, default=None, help="folder holding the mitdb files")
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--jitter-us", type=float, default=40.0)
    ap.add_argument("--drop-prob", type=float, default=0.001)
    ap.add_argument("--gap-at", type=float, default=120.0, help="seconds; gap start (<0 = none)")
    ap.add_argument("--gap-ms", type=float, default=400.0)
    ap.add_argument("--leadsoff-at", type=float, default=200.0, help="seconds (<0 = none)")
    ap.add_argument("--leadsoff-ms", type=float, default=1500.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-root", type=Path, default=ROOT / "data" / "sim")
    args = ap.parse_args()

    cfg = load_config()
    rng = np.random.default_rng(cfg["seed"] if args.seed is None else args.seed)
    db = args.db_dir or (ROOT / cfg["paths"]["physionet_dir"] / "mitdb")
    fs = 360
    n = int(args.seconds * fs)
    rec = wfdb.rdrecord(str(db / args.record), sampto=n)
    names = [s.upper() for s in rec.sig_name]
    if "MLII" not in names:
        print(f"record {args.record} has no MLII channel: {rec.sig_name}", file=sys.stderr)
        return 1
    mv = rec.p_signal[:, names.index("MLII")]
    n = len(mv)

    t_nom = np.arange(n) * (1e6 / fs)
    t_jit = t_nom + np.clip(rng.normal(0, args.jitter_us, n), -1000, 1000)
    t_jit = np.maximum.accumulate(t_jit)
    sig = np.interp(t_jit / (1e6 / fs), np.arange(n), mv)   # signal at the jittered instants
    adc = np.clip(np.round(2048 + sig * ADC_PER_MV + rng.normal(0, 3.0, n)), 0, 4095).astype(int)
    lop = np.zeros(n, dtype=int)
    lom = np.zeros(n, dtype=int)
    keep = rng.random(n) >= args.drop_prob
    if args.gap_at >= 0:
        keep &= ~((t_nom >= args.gap_at * 1e6) & (t_nom < (args.gap_at * 1e3 + args.gap_ms) * 1e3))
    if args.leadsoff_at >= 0:
        off = (t_nom >= args.leadsoff_at * 1e6) & (t_nom < (args.leadsoff_at * 1e3 + args.leadsoff_ms) * 1e3)
        lop[off] = 1
        adc[off] = 4095
    boot_offset = 5_000_000
    t_out = np.round(t_jit).astype(np.int64) + boot_offset

    out = args.out_root / f"mitdb{args.record}_sim"
    if (out / "raw.csv").exists():
        print(f"{out / 'raw.csv'} exists; delete the folder to regenerate", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "raw.csv", "w", encoding="ascii", newline="\n") as fh:
        fh.write("t_us,adc,lo_plus,lo_minus\n")
        for i in np.flatnonzero(keep):
            fh.write(f"{t_out[i]},{adc[i]},{lop[i]},{lom[i]}\n")
    meta = {"session": out.name, "simulated": True, "source": f"MIT-BIH record {args.record}, MLII",
            "adc_per_mV_assumed": ADC_PER_MV, "jitter_us": args.jitter_us, "drop_prob": args.drop_prob,
            "gap_at_s": args.gap_at, "gap_ms": args.gap_ms, "leadsoff_at_s": args.leadsoff_at,
            "leadsoff_ms": args.leadsoff_ms, "seed": cfg["seed"] if args.seed is None else args.seed,
            "columns": "t_us,adc,lo_plus,lo_minus", "notes": "SIMULATED from MIT-BIH; not a real AD8232 recording"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"SIMULATED recording written to {out} ({int(keep.sum())} of {n} samples kept)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
