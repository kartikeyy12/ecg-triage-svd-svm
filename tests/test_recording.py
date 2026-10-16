import importlib.util
import io
from pathlib import Path

import numpy as np
import pytest

from ecg.recording import load_raw_csv, resample_uniform, load_session

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("win_serial_logger", ROOT / "tools" / "win_serial_logger.py")
logger = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(logger)

T = 1e6 / 360


def _write_raw(path, t_us, adc, lop=None, lom=None, extra_lines=()):
    lop = np.zeros(len(t_us), int) if lop is None else lop
    lom = np.zeros(len(t_us), int) if lom is None else lom
    lines = ["# ecg_logger fw=test fs=360", "t_us,adc,lo_plus,lo_minus"]
    lines += [f"{t},{a},{p},{m}" for t, a, p, m in zip(t_us, adc, lop, lom)]
    lines += list(extra_lines)
    path.write_text("\n".join(lines) + "\n")


def _jittered(n=3600, jitter=80.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.round(np.arange(n) * T + rng.normal(0, jitter, n)).astype(np.int64) + 7_000_000
    return np.maximum.accumulate(t)


def test_resampling_jittered_sine_is_accurate(tmp_path):
    t = _jittered()
    ts = (t - t[0]) / 1e6
    f = 5.0
    adc = np.round(2000 + 500 * np.sin(2 * np.pi * f * ts)).astype(int)
    _write_raw(tmp_path / "raw.csv", t, adc)
    rec = resample_uniform(load_raw_csv(tmp_path / "raw.csv"))
    truth = 2000 + 500 * np.sin(2 * np.pi * f * rec.t)
    assert np.max(np.abs(rec.x - truth)) < 3.0            # quantisation + linear interpolation
    assert np.allclose(np.diff(rec.t), 1 / 360)           # perfectly uniform grid
    assert rec.valid.all() and not rec.leads_off.any()
    assert abs(rec.timing["effective_fs_hz"] - 360) < 0.5


def test_gap_is_flagged_invalid_not_bridged(tmp_path):
    t = _jittered()
    keep = ~((t - t[0] > 3_000_000) & (t - t[0] < 3_400_000))   # 0.4 s gap
    _write_raw(tmp_path / "raw.csv", t[keep], np.full(keep.sum(), 2000))
    rec = resample_uniform(load_raw_csv(tmp_path / "raw.csv"))
    assert rec.timing["n_gaps"] == 1
    inside = (rec.t > 3.05) & (rec.t < 3.35)
    assert (~rec.valid[inside]).all()
    assert rec.valid[rec.t < 2.9].all() and rec.valid[rec.t > 3.5].all()
    assert 0.35 < rec.timing["gap_seconds_total"] < 0.45


def test_leads_off_is_propagated(tmp_path):
    t = _jittered(1800)
    lop = np.zeros(len(t), int)
    lop[720:900] = 1                                         # 2.0 s .. 2.5 s
    _write_raw(tmp_path / "raw.csv", t, np.full(len(t), 2000), lop=lop)
    rec = resample_uniform(load_raw_csv(tmp_path / "raw.csv"))
    assert rec.leads_off[(rec.t > 2.05) & (rec.t < 2.45)].all()
    assert not rec.leads_off[rec.t < 1.9].any() and not rec.leads_off[rec.t > 2.6].any()
    assert rec.timing["leads_off_fraction"] == pytest.approx(180 / 1800)


def test_loader_survives_garbage_duplicates_and_timestamp_spike(tmp_path):
    t = _jittered(100)
    t2 = t.copy()
    t2[50] = t2[50] + 900_000_000                             # one corrupted, huge timestamp
    lines = ["garbage,,,", "1,2,3", "5,9999,0,0", "12,100,2,0", "# stats dropped=0 late=0"]
    _write_raw(tmp_path / "raw.csv", np.r_[t2, t2[10]], np.r_[np.full(100, 2000), 2000], extra_lines=lines)
    raw = load_raw_csv(tmp_path / "raw.csv")
    assert raw.n_bad_lines >= 4 and raw.n_comment_lines == 2
    assert np.all(np.diff(raw.t_us) > 0)
    assert len(raw.t_us) == 99                                # spike and duplicate removed, nothing else
    assert raw.t_us.max() < t.max() + 1000


def test_load_session_reads_meta(tmp_path):
    t = _jittered(720)
    _write_raw(tmp_path / "raw.csv", t, np.full(len(t), 2000))
    (tmp_path / "meta.json").write_text('{"posture": "seated", "simulated": false}')
    rec = load_session(tmp_path)
    assert rec.meta["posture"] == "seated" and rec.fs == 360


# ---- serial logger -----------------------------------------------------------------------

def test_parse_line():
    assert logger.parse_line(b"123456,2048,0,1\r\n") == ("data", (123456, 2048, 0, 1))
    assert logger.parse_line(b"# ecg_logger fw=1.0.0 fs=360")[0] == "comment"
    for bad in (b"", b"abc", b"1,2,3", b"1,5000,0,0", b"1,100,2,0", b"x,1,0,0", b"\xff\xfe,1,0,0"):
        assert logger.parse_line(bad)[0] == "bad"


class FakeSerial:
    def __init__(self, lines):
        self.lines = list(lines)

    def readline(self):
        if not self.lines:
            raise KeyboardInterrupt
        return self.lines.pop(0)


def test_logger_writes_raw_and_meta_and_never_overwrites(tmp_path):
    t = _jittered(500)
    lines = [b"# ecg_logger fw=1.0.0 fs=360 baud=921600\n", b"\xde\xad garbage\n"]
    lines += [f"{a},{2000 + i % 7},{int(i > 400)},0\n".encode() for i, a in enumerate(t)]
    lines.append(b"# stats dropped=0 late=0\n")
    out = tmp_path / "sess"
    meta = logger.run_logger(FakeSerial(lines), out, {"session": "sess", "posture": "seated"}, out=io.StringIO())
    assert meta["n_samples"] == 500 and meta["n_bad_lines"] == 1
    assert meta["firmware_header"].startswith("# ecg_logger") and meta["posture"] == "seated"
    assert (out / "raw.csv").read_text().splitlines()[0] == "t_us,adc,lo_plus,lo_minus"
    rec = load_session(out)                                   # logger output loads cleanly
    assert rec.timing["n_raw_samples"] == 500 and rec.timing["leads_off_fraction"] == pytest.approx(99 / 500)
    with pytest.raises(FileExistsError):
        logger.run_logger(FakeSerial([]), out, {}, out=io.StringIO())
