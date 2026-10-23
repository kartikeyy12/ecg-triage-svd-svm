"""Write the screening report for one session: python scripts/make_report.py <session_dir> [--out DIR] [--sample]

Outputs report.html, report.pdf, beats.csv (reports/<session>/ by default; reports/ is private and gitignored).
--sample also copies them to docs/sample_report/ and is allowed for SIMULATED sessions only.
"""
import argparse
import shutil
import sys
from pathlib import Path

import joblib

from ecg import DISCLAIMER
from ecg.analysis import NoUsableSignal, analyse_recording
from ecg.config import ROOT, load_config
from ecg.edge import apply_edge_guard
from ecg.hrv import hrv_from_beats
from ecg.modelcard import build_model_card, load_results
from ecg.recording import load_session
from ecg.report import write_report, write_unreadable_report
from ecg.triage import top_segments


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("session", help="session directory containing raw.csv and meta.json")
    ap.add_argument("--out", default=None, help="output directory (default reports/<session name>)")
    ap.add_argument("--sample", action="store_true", help="also copy into docs/sample_report (SIMULATED sessions only)")
    args = ap.parse_args(argv)

    cfg = load_config()
    sdir = Path(args.session).resolve()
    if not sdir.is_dir():
        print(f"session directory not found: {sdir}")
        return 2
    name = sdir.name
    out = Path(args.out).resolve() if args.out else ROOT / cfg["paths"]["reports_dir"] / name

    rec = load_session(str(sdir), fs=cfg["fs_hz"])
    meta = getattr(rec, "meta", None) or {}
    simulated = bool(meta.get("simulated"))
    if args.sample and not simulated:
        print("--sample is only allowed for SIMULATED sessions (meta.simulated is not true); refusing.")
        return 2

    card = build_model_card(load_results(ROOT / cfg["paths"]["results_json"]))
    if card is None:
        print("WARNING: model-card numbers not available (results/results.json missing or unexpected layout); the report says so.")
    bundle = joblib.load(ROOT / "models" / "ecg_pipeline.joblib")

    try:
        a = analyse_recording(rec, bundle, cfg)
    except NoUsableSignal as e:
        paths = write_unreadable_report(out, rec, name, str(e) or "no R peak found", card)
        print(f"UNREADABLE recording ({e}): wrote an 'unreadable' report, no HR/HRV/flags.")
    else:
        apply_edge_guard(a, rec.fs, cfg["baseline"]["edge_guard_s"])
        hrv = hrv_from_beats(a["beats"], rec.fs, cfg)
        top = top_segments(a, rec.fs, cfg)
        paths = write_report(out, rec, a, hrv, top, cfg, name, card)
        b = a["beats"]
        print(f"{name}: {len(b)} beats, {int(b['good'].sum())} good, {int(b['flag'].sum())} flagged, "
              f"{int((~a['segments']['readable'].eq(True)).sum())} unreadable segments; HRV ok={hrv['ok']}")

    if args.sample:
        dst = ROOT / "docs" / "sample_report"
        dst.mkdir(parents=True, exist_ok=True)
        for p in paths.values():
            shutil.copy2(p, dst / Path(p).name)
        (dst / "README.md").write_text(
            f"# Sample report (SIMULATED)\n\nBuilt from `{name}`, a SIMULATED recording ({meta.get('source', 'MIT-BIH data')}), "
            f"with `make report SESSION=data/sim/{name} REPORT_ARGS=--sample`. It is NOT own-hardware data.\n\n"
            f"- `report.html`: open in a browser. `report.pdf`: same content, two pages.\n"
            f"- `beats.csv`: per-beat table; read with `pandas.read_csv(path, comment='#')`.\n\n{DISCLAIMER}\n", encoding="utf-8")
        print("copied to", dst)
    for k, v in paths.items():
        print(k, v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
