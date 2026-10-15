#!/usr/bin/env python
"""M0 inventory: record lists, AAMI class counts per split, dropped F/Q beats.

Reads the local copies only (no network). Writes results/tables/*.csv,
the 'm0_data_inventory' section of results/results.json and docs/data_notes.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import wfdb  # noqa: E402

from ecg import DISCLAIMER  # noqa: E402
from ecg.config import ROOT, load_config  # noqa: E402
from ecg.datasets import AAMI_MAP, ALL_AAMI, DS1, DS2, DROPPED_CLASSES, KEPT_CLASSES, PACED, split_of  # noqa: E402
from ecg.results import update_results  # noqa: E402

log = logging.getLogger("inventory")


def local_records(db_dir: Path) -> list[str]:
    """Record names from the .hea files present on disk."""
    return sorted(p.stem for p in db_dir.glob("*.hea"))


def inventory_mitdb(db_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, sym_rows = [], []
    for rec in local_records(db_dir):
        hdr = wfdb.rdheader(str(db_dir / rec))
        ann = wfdb.rdann(str(db_dir / rec), "atr")
        syms = Counter(ann.symbol)
        mlii = [i for i, n in enumerate(hdr.sig_name) if n.upper() == "MLII"]
        aami = Counter()
        for s, c in syms.items():
            if s in AAMI_MAP:
                aami[AAMI_MAP[s]] += c
        other = sum(c for s, c in syms.items() if s not in AAMI_MAP)
        rows.append({
            "record": rec, "split": split_of(rec), "fs": hdr.fs, "n_samples": hdr.sig_len,
            "duration_s": round(hdr.sig_len / hdr.fs, 1), "signals": "|".join(hdr.sig_name),
            "mlii_channel": mlii[0] if mlii else None,
            **{c: aami[c] for c in ALL_AAMI}, "other_symbols": other,
        })
        sym_rows.append({"record": rec, **dict(syms)})
    return pd.DataFrame(rows), pd.DataFrame(sym_rows).fillna(0)


def header_table(db_dir: Path) -> pd.DataFrame:
    rows = []
    for rec in local_records(db_dir):
        h = wfdb.rdheader(str(db_dir / rec))
        rows.append({"record": rec, "fs": h.fs, "n_sig": h.n_sig, "n_samples": h.sig_len,
                     "duration_s": round(h.sig_len / h.fs, 1), "signals": "|".join(h.sig_name)})
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--out-root", type=Path, default=ROOT, help="where results/ and docs/ are written")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    data = args.data_dir or (ROOT / cfg["paths"]["physionet_dir"])
    out = args.out_root
    tables = out / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (out / "docs").mkdir(parents=True, exist_ok=True)

    mit = data / "mitdb"
    if not list(mit.glob("*.hea")):
        log.error("no mitdb records in %s -- run `make data` first", mit)
        return 1
    per_rec, symbols = inventory_mitdb(mit)
    per_rec.to_csv(tables / "mitdb_records.csv", index=False)
    symbols.to_csv(tables / "mitdb_symbol_counts_by_record.csv", index=False)

    local = set(per_rec["record"])
    expected = set(DS1) | set(DS2) | set(PACED)
    checks: dict[str, Any] = {
        "n_records_found": len(local),
        "records_not_in_spec_lists": sorted(local - expected),
        "spec_records_missing_locally": sorted(expected - local),
        "all_fs_360": bool((per_rec["fs"] == 360).all()),
        "ds_records_without_mlii": per_rec[(per_rec["split"].isin(["DS1", "DS2"])) & per_rec["mlii_channel"].isna()]["record"].tolist(),
        "ds_records_with_mlii_not_channel0": per_rec[(per_rec["split"].isin(["DS1", "DS2"])) & (per_rec["mlii_channel"] > 0)]["record"].tolist(),
    }
    cols = list(ALL_AAMI) + ["other_symbols"]
    by_split = per_rec.groupby("split")[cols].sum()
    by_split.insert(0, "n_records", per_rec.groupby("split").size())
    by_split["dropped_F_Q"] = by_split[list(DROPPED_CLASSES)].sum(axis=1)
    by_split["kept_N_S_V"] = by_split[list(KEPT_CLASSES)].sum(axis=1)
    by_split = by_split.reset_index()
    by_split.to_csv(tables / "mitdb_aami_counts_by_split.csv", index=False)
    log.info("\n%s", by_split.to_string(index=False))
    for k, v in checks.items():
        log.info("check %-36s %s", k, v)

    section: dict[str, Any] = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "wfdb_version": wfdb.__version__,
        "ds1": list(DS1), "ds2": list(DS2), "paced_excluded": list(PACED),
        "checks": checks,
        "aami_counts_by_split": by_split.set_index("split").to_dict(orient="index"),
    }
    notes = [
        "# Data notes (generated by scripts/data_inventory.py)", "", f"> {DISCLAIMER}", "",
        f"Generated {section['generated_utc']} UTC with wfdb {wfdb.__version__}. All numbers below were computed from the local files.",
        "", "## Splits", f"- DS1 (train, {len(DS1)}): {', '.join(DS1)}", f"- DS2 (test, {len(DS2)}): {', '.join(DS2)}",
        f"- Paced, excluded ({len(PACED)}): {', '.join(PACED)}", "",
        "## AAMI beat counts per split",
        "N = {N,L,R,e,j}, S = {A,a,J,S}, V = {V,E}, F = {F}, Q = {/,f,Q}. F and Q are dropped from training and evaluation. "
        "`other_symbols` = annotations not in the mapping (rhythm/non-beat markers); see mitdb_symbol_counts_by_record.csv.", "",
        md_table(by_split), "", "## Consistency checks",
    ]
    notes += [f"- {k}: {v}" for k, v in checks.items()]
    notes += ["", "## Per-record table", md_table(per_rec), ""]

    for db in ("nstdb", "nsrdb"):
        d = data / db
        if list(d.glob("*.hea")):
            t = header_table(d)
            t.to_csv(tables / f"{db}_records.csv", index=False)
            section[db] = {"n_records_local": len(t), "records": t["record"].tolist(), "all_fs": sorted(set(t["fs"].tolist()))}
            if db == "nstdb":
                section[db]["noise_records_present"] = {n: n in set(t["record"]) for n in ("bw", "em", "ma")}
            notes += [f"## {db} (local records)", md_table(t), ""]
        else:
            log.info("%s not downloaded, skipped", db)
            notes += [f"## {db}", "Not downloaded.", ""]
    notes += [
        "## Open items (manual)",
        "- DS1/DS2 lists were compared against secondary sources that cite de Chazal et al. 2004, not against the paper itself.",
        "- Licence texts are saved in docs/licences/ when PhysioNet provides LICENSE.txt; read them before redistributing anything.",
    ]
    update_results(out / "results" / "results.json", "m0_data_inventory", section)
    (out / "docs" / "data_notes.md").write_text("\n".join(notes), encoding="utf-8")
    log.info("wrote tables, results.json and docs/data_notes.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
