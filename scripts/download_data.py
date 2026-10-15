#!/usr/bin/env python
"""Download PhysioNet databases with wfdb, save their licence files, verify checksums.

Usage:
    python scripts/download_data.py --dbs mitdb nstdb [--nsrdb-n 3]
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import wfdb  # noqa: E402

from ecg import DISCLAIMER  # noqa: E402
from ecg.config import ROOT, load_config  # noqa: E402

log = logging.getLogger("download")
EXTRA_FILES = ["LICENSE.txt", "SHA256SUMS.txt", "RECORDS"]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(dl_dir: Path) -> tuple[int, int, int]:
    """Check files present locally against SHA256SUMS.txt. Returns (ok, mismatch, not_downloaded)."""
    sums = dl_dir / "SHA256SUMS.txt"
    if not sums.exists():
        log.warning("%s: no SHA256SUMS.txt, integrity not verified", dl_dir.name)
        return (0, 0, 0)
    ok = bad = missing = 0
    for line in sums.read_text().splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue
        digest, rel = parts[0], parts[1].strip().lstrip("*")
        f = dl_dir / rel
        if not f.exists():
            missing += 1
        elif sha256_of(f) == digest:
            ok += 1
        else:
            bad += 1
            log.error("CHECKSUM MISMATCH: %s", f)
    return ok, bad, missing


def fetch_db(db: str, root: Path, n_records: int | None, overwrite: bool) -> int:
    dl_dir = root / db
    records = wfdb.get_record_list(db)
    if n_records:
        records = records[:n_records]
    log.info("%s: %d records requested -> %s", db, len(records), dl_dir)
    wfdb.dl_database(db, dl_dir=str(dl_dir), records=records, annotators="all", overwrite=overwrite)
    for name in EXTRA_FILES:
        try:
            wfdb.dl_files(db, str(dl_dir), [name], overwrite=overwrite)
        except Exception as exc:  # noqa: BLE001 - extra files are best-effort
            log.warning("%s: could not fetch %s (%s)", db, name, exc)
    lic = dl_dir / "LICENSE.txt"
    if lic.exists():
        dst = ROOT / "docs" / "licences" / f"{db}_LICENSE.txt"
        shutil.copy(lic, dst)
        log.info("%s licence saved to %s -- READ IT. First lines:", db, dst)
        for line in lic.read_text(errors="replace").splitlines()[:6]:
            log.info("    %s", line)
    else:
        log.warning("%s: LICENSE.txt not found; read the licence on the PhysioNet page", db)
    ok, bad, missing = verify_checksums(dl_dir)
    log.info("%s checksums: %d ok, %d mismatched, %d listed-but-not-downloaded", db, ok, bad, missing)
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dbs", nargs="+", default=["mitdb", "nstdb"])
    ap.add_argument("--nsrdb-n", type=int, default=0, help="also download the first N nsrdb records (0 = skip)")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    log.info(DISCLAIMER)
    cfg = load_config()
    root = args.data_dir or (ROOT / cfg["paths"]["physionet_dir"])
    root.mkdir(parents=True, exist_ok=True)
    bad_total = 0
    for db in args.dbs:
        bad_total += fetch_db(db, root, None, args.overwrite)
    if args.nsrdb_n > 0:
        bad_total += fetch_db("nsrdb", root, args.nsrdb_n, args.overwrite)
    return 1 if bad_total else 0


if __name__ == "__main__":
    raise SystemExit(main())
