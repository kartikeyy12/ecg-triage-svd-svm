#!/usr/bin/env python
"""Record the ESP32 ECG serial stream to <out-root>/<session>/raw.csv + meta.json.

Needs only Python 3 and pyserial (`pip install pyserial`), so it runs in plain Windows
Python (fallback when WSL cannot see the USB device) and in WSL alike:

    python tools/win_serial_logger.py --list
    python tools/win_serial_logger.py --port COM5 --session 20261020_1000_calib --posture seated --activity calib --duration 60
    python tools/win_serial_logger.py --port /dev/ttyUSB0 --session ... (WSL after usbipd attach)

raw.csv is never overwritten. Data about your own body stays local (data/own/ is git-ignored).
For screening and education only. Not a medical device.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

COLUMNS = "t_us,adc,lo_plus,lo_minus"


def parse_line(raw: bytes):
    """Classify one serial line.

    Returns ("data", (t_us, adc, lo_plus, lo_minus)), ("comment", text) or ("bad", None).
    """
    text = raw.decode("ascii", errors="replace").strip()
    if not text:
        return ("bad", None)
    if text.startswith("#"):
        return ("comment", text)
    parts = text.split(",")
    if len(parts) != 4:
        return ("bad", None)
    try:
        t_us, adc, lop, lom = (int(p) for p in parts)
    except ValueError:
        return ("bad", None)
    if t_us < 0 or not 0 <= adc <= 4095 or lop not in (0, 1) or lom not in (0, 1):
        return ("bad", None)
    return ("data", (t_us, adc, lop, lom))


def run_logger(ser, out_dir: Path, meta: dict, duration_s: float = 0.0, status_every_s: float = 5.0,
               clock=time.monotonic, out=sys.stdout) -> dict:
    """Read lines from `ser` (needs .readline()), write raw.csv and meta.json. Stops after
    `duration_s` seconds (0 = until Ctrl+C / end of input). Returns the final stats dict."""
    out_dir = Path(out_dir)
    raw_path = out_dir / "raw.csv"
    if raw_path.exists():
        raise FileExistsError(f"{raw_path} already exists; raw recordings are never overwritten")
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = dict(meta)
    meta.update({"columns": COLUMNS, "start_local": dt.datetime.now().isoformat(timespec="seconds"),
                 "firmware_header": None, "firmware_comments": [], "simulated": False})
    n_data = n_bad = n_leads_off = 0
    t_start = last_status = clock()
    last_n = 0
    try:
        with open(raw_path, "x", encoding="ascii", newline="\n") as fh:
            fh.write(COLUMNS + "\n")
            while True:
                if duration_s and clock() - t_start >= duration_s:
                    break
                line = ser.readline()
                if line:
                    kind, val = parse_line(line)
                    if kind == "data":
                        fh.write("%d,%d,%d,%d\n" % val)
                        n_data += 1
                        n_leads_off += 1 if (val[2] or val[3]) else 0
                    elif kind == "comment":
                        if "ecg_logger" in val and meta["firmware_header"] is None:
                            meta["firmware_header"] = val
                        elif len(meta["firmware_comments"]) < 200:
                            meta["firmware_comments"].append(val)
                    else:
                        n_bad += 1
                now = clock()
                if now - last_status >= status_every_s:
                    rate = (n_data - last_n) / (now - last_status)
                    print(f"[{now - t_start:7.1f}s] samples={n_data} rate={rate:6.1f}/s bad_lines={n_bad} "
                          f"leads_off={100.0 * n_leads_off / max(n_data, 1):.1f}%", file=out, flush=True)
                    last_status, last_n = now, n_data
                    fh.flush()
    except KeyboardInterrupt:
        print("stopped by user", file=out, flush=True)
    meta.update({"end_local": dt.datetime.now().isoformat(timespec="seconds"), "n_samples": n_data,
                 "n_bad_lines": n_bad, "leads_off_fraction": n_leads_off / max(n_data, 1),
                 "logger_wall_seconds": round(clock() - t_start, 2)})
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {raw_path} ({n_data} samples, {n_bad} bad lines)", file=out, flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list serial ports and exit")
    ap.add_argument("--port", help="COM5 on Windows, /dev/ttyUSB0 or /dev/ttyACM0 in WSL")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--session", help="session folder name, e.g. 20261020_1000_calib")
    ap.add_argument("--out-root", default="data/own", help="parent folder of the session folder")
    ap.add_argument("--posture", default="", help="seated / standing / lying ...")
    ap.add_argument("--activity", default="", help="calib / rest / after_activity / talking ...")
    ap.add_argument("--notes", default="")
    ap.add_argument("--duration", type=float, default=0.0, help="seconds; 0 = until Ctrl+C")
    args = ap.parse_args()

    try:
        import serial
        from serial.tools import list_ports
    except ImportError:
        print("pyserial is missing: pip install pyserial", file=sys.stderr)
        return 2
    if args.list:
        for p in list_ports.comports():
            print(f"{p.device}\t{p.description}")
        return 0
    if not args.port or not args.session:
        ap.error("--port and --session are required")
    out_dir = Path(args.out_root) / args.session
    if (out_dir / "raw.csv").exists():
        print(f"refusing to overwrite {out_dir / 'raw.csv'}; choose a new --session name", file=sys.stderr)
        return 2
    try:
        ser = serial.Serial(args.port, args.baud, timeout=1.0)
    except serial.SerialException as exc:
        print(f"cannot open {args.port}: {exc}", file=sys.stderr)
        print("WSL: is the device attached (usbipd) and are you in the 'dialout' group? "
              "Windows: close other programs using the port.", file=sys.stderr)
        return 2
    with ser:
        time.sleep(0.2)
        ser.reset_input_buffer()
        ser.write(b"h")  # ask the firmware to re-send its header line
        meta = {"session": args.session, "port": args.port, "baud": args.baud, "posture": args.posture,
                "activity": args.activity, "notes": args.notes, "duration_target_s": args.duration}
        run_logger(ser, out_dir, meta, duration_s=args.duration)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
