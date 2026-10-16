#!/usr/bin/env python
"""Plot a raw recording (real or simulated) and write its timing stats to results/results.json.

    python scripts/plot_raw.py data/own/<session>
    python scripts/plot_raw.py data/sim/mitdb100_sim

For screening and education only. Not a medical device.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ecg import DISCLAIMER  # noqa: E402
from ecg.config import ROOT, load_config  # noqa: E402
from ecg.recording import load_raw_csv, resample_uniform  # noqa: E402
from ecg.results import update_results  # noqa: E402


def shade(ax, t, mask, color, label):
    """Shade the True stretches of `mask` along the time axis."""
    if not mask.any():
        return
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    for k, (a, b) in enumerate(zip(edges[::2], edges[1::2])):
        ax.axvspan(t[a], t[min(b, len(t) - 1)], color=color, alpha=0.3, label=label if k == 0 else None)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_dir", type=Path)
    ap.add_argument("--zoom-start", type=float, default=10.0, help="seconds")
    ap.add_argument("--zoom-len", type=float, default=10.0, help="seconds")
    args = ap.parse_args()
    cfg = load_config()
    raw = load_raw_csv(args.session_dir / "raw.csv")
    rec = resample_uniform(raw, fs=cfg["fs_hz"])
    sim = bool(rec.meta.get("simulated", False))
    name = args.session_dir.name
    tag = "SIMULATED" if sim else "own recording"

    t = rec.t
    x = np.where(rec.valid, rec.x, np.nan)
    z0 = int(args.zoom_start * rec.fs)
    z1 = min(int((args.zoom_start + args.zoom_len) * rec.fs), len(x))
    dt = np.diff(raw.t_us).astype(float)

    fig, ax = plt.subplots(4, 1, figsize=(11, 11))
    step = max(len(t) // 20000, 1)
    ax[0].plot(t[::step], x[::step], lw=0.5)
    shade(ax[0], t, rec.leads_off, "tab:red", "leads off")
    shade(ax[0], t, ~rec.valid, "tab:orange", "gap")
    ax[0].set(title=f"{name} [{tag}]: full recording (decimated)", xlabel="s", ylabel="ADC counts")
    ax[0].legend(loc="upper right")
    ax[1].plot(t[z0:z1], x[z0:z1], lw=0.8)
    ax[1].set(title=f"zoom {args.zoom_start:.0f}-{args.zoom_start + args.zoom_len:.0f} s", xlabel="s", ylabel="ADC counts")
    ax[2].hist(dt[dt < 6000], bins=100)
    ax[2].axvline(1e6 / rec.fs, color="k", ls="--", label=f"nominal {1e6 / rec.fs:.1f} us")
    ax[2].set(title="sample spacing (dt < 6 ms)", xlabel="us", ylabel="count")
    ax[2].legend()
    ax[3].hist(raw.adc, bins=128)
    ax[3].set(title="ADC value histogram (spikes at 0 / 4095 mean clipping)", xlabel="ADC counts", ylabel="count")
    fig.text(0.5, 0.005, DISCLAIMER + (" SIMULATED data." if sim else ""), ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    out = ROOT / cfg["paths"]["figures_dir"] / f"{name}_raw.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)

    stats = dict(rec.timing)
    stats.update({"simulated": sim, "figure": str(out.relative_to(ROOT)),
                  "invalid_fraction": float((~rec.valid).mean())})
    update_results(ROOT / cfg["paths"]["results_json"], f"m1_raw_{name}", stats)
    print(f"[{tag}] {name}")
    for k in ("n_raw_samples", "duration_s", "effective_fs_hz", "dt_std_us", "dt_p99_us", "dt_max_us", "n_gaps",
              "n_missing_samples_est", "n_bad_lines", "leads_off_fraction", "saturated_fraction", "invalid_fraction"):
        print(f"  {k:24s} {stats[k]}")
    print(f"figure: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
