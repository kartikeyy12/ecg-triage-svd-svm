"""Per-recording screening report: report.html (self-contained, base64 PNGs), report.pdf, beats.csv.

Screening and education tool: it saves a reviewer time and refuses to judge unreadable segments; it makes no medical
judgement. Every output carries ecg.DISCLAIMER. Recordings derived from MIT-BIH (meta.simulated) carry a SIMULATED banner.
Model-card numbers are passed in as a dict (see ecg.modelcard); this module never invents numbers.
"""
from __future__ import annotations

import base64
import datetime as dt
import html
import io
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from . import DISCLAIMER  # noqa: E402

DPI = 200
C_OK, C_BAD, C_SVM, C_BASE, C_GRAY = "#2a7f62", "#c0392b", "#1f5fbf", "#d98200", "#8a8a8a"

LIMITATIONS = [
    "Screening and education tool; not a medical device. A reviewer must look at the flagged strips.",
    "No validation on real own-hardware recordings yet: development used MIT-BIH data and simulated recordings.",
    "Supraventricular (S) beats are found poorly; flags are mostly driven by ventricular (V) beats.",
    "Electrode-motion noise at moderate levels is not always caught beat by beat.",
    "Record-level normalisation assumes a stable electrode placement for the whole recording.",
    "The personal baseline needs enough good beats in the first 60 s (minimum 30); otherwise it is reported unavailable.",
    "HR and HRV use only good, non-flagged normal-to-normal intervals; read them together with the NN count.",
]


def _f(x, nd=1, unit=""):
    if x is None:
        return "not available"
    try:
        if not np.isfinite(float(x)):
            return "not available"
    except (TypeError, ValueError):
        return str(x)
    return f"{float(x):.{nd}f}{unit}"


def _pct(a, b):
    return "n/a" if not b else f"{100.0 * a / b:.1f}%"


# ----------------------------------------------------------------------------------------------- context

def meta_rows(rec, session: str) -> list:
    meta = getattr(rec, "meta", None) or {}
    tim = getattr(rec, "timing", None) or {}
    rows = [("Session", session)]
    if meta.get("source"):
        rows.append(("Source", str(meta["source"])))
    rows.append(("Recording length", f"{_f(getattr(rec, 'duration_s', None), 1)} s"))
    rows.append(("Sampling rate (analysis grid)", f"{_f(getattr(rec, 'fs', None), 0)} Hz"))
    if tim.get("effective_fs_hz") is not None:
        rows.append(("Effective raw rate", f"{_f(tim['effective_fs_hz'], 1)} Hz"))
    if tim.get("n_gaps") is not None:
        rows.append(("Raw-data gaps", f"{tim['n_gaps']} ({_f(tim.get('gap_seconds_total'), 2)} s total)"))
    if tim.get("leads_off_fraction") is not None:
        rows.append(("Leads-off time", _f(100 * tim["leads_off_fraction"], 1, " %")))
    if tim.get("saturated_fraction") is not None:
        rows.append(("Saturated samples", _f(100 * tim["saturated_fraction"], 2, " %")))
    return rows


def summary_rows(rec, analysis: dict, hrv: dict, cfg: dict) -> list:
    info, b, seg = analysis["info"], analysis["beats"], analysis["segments"]
    n_det = len(b)
    good = b[b["good"].eq(True)]
    n_good = len(good)
    dur = info.get("duration_s") or getattr(rec, "duration_s", None)
    seg_len = float(cfg["quality"]["segment_seconds"])
    n_unread = int((~seg["readable"].eq(True)).sum()) if len(seg) else 0
    unread_pct = (min(1.0, n_unread * seg_len / dur) * 100.0) if dur else None
    svm = good[good["flag_svm"].eq(True)]
    n_s, n_v = int((svm["svm_class"] == "S").sum()), int((svm["svm_class"] == "V").sum())
    base_n = int(good["flag_base"].eq(True).sum())
    both = int((good["flag_svm"].eq(True) & good["flag_base"].eq(True)).sum())
    any_n = int(good["flag"].eq(True).sum())
    usable = info.get("usable_fraction")
    ok = bool(hrv.get("ok"))
    rows = [
        ("Mean heart rate", f"{_f(hrv.get('mean_hr_bpm'), 1, ' bpm')}" if ok else f"not available ({hrv.get('reason')})"),
        ("Min / max heart rate", (f"{_f(hrv.get('hr_min_bpm'), 1)} / {_f(hrv.get('hr_max_bpm'), 1)} bpm "
                                  f"({hrv.get('hr_window_s', 30):.0f} s windows)") if ok else "not available"),
        ("SDNN", _f(hrv.get("sdnn_ms"), 1, " ms")),
        ("RMSSD", _f(hrv.get("rmssd_ms"), 1, " ms")),
        ("pNN50", _f(hrv.get("pnn50_pct"), 1, " %")),
        ("NN intervals used", f"{hrv.get('n_nn', 0)} of {max(n_det - 1, 0)} possible"),
        ("Beats detected / good / rejected", f"{n_det} / {n_good} / {n_det - n_good} ({_pct(n_det - n_good, n_det)} rejected)"),
        ("Signal unusable before beat analysis", _f(None if usable is None else 100 * (1 - usable), 1, " %")),
        ("Unreadable 10 s segments", f"{n_unread} of {len(seg)} (about {_f(unread_pct, 1, ' %')} of the recording)"),
        ("Beats flagged by SVM", f"{len(svm)} (S {n_s}, V {n_v}, other {len(svm) - n_s - n_v})"),
        ("Beats flagged by personal baseline", str(base_n)),
        ("Flagged by both / by either", f"{both} / {any_n}"),
    ]
    bl = info.get("baseline") or {}
    if bl.get("available"):
        base = f"available (threshold {_f(bl.get('t_base'), 2)}, fitted on {bl.get('n_fit', 'n/a')} good beats)"
    else:
        base = f"not available ({bl.get('reason', 'no reason given')}); only the SVM flags beats"
    rows.append(("Personal baseline", base))
    eg = info.get("edge_guard")
    if eg:
        rows.append(("Baseline flags ignored near unusable signal",
                     f"{eg.get('n_baseline_flags_suppressed', 0)} (beats within {eg.get('guard_s', 0):.1f} s of unusable samples)"))
    return rows


def unreadable_runs(seg: pd.DataFrame, seg_len: float) -> list:
    """Merge consecutive unreadable segments. Returns dicts(start_s, end_s, n, beats, good_pct, usable_pct)."""
    bad = seg[~seg["readable"].eq(True)].sort_values("start_s")
    runs, cur = [], None
    for _, s in bad.iterrows():
        if cur is not None and abs(s["start_s"] - cur["end_s"]) < 1e-6:
            cur["end_s"] = s["start_s"] + seg_len
            cur["rows"].append(s)
        else:
            if cur is not None:
                runs.append(cur)
            cur = {"start_s": float(s["start_s"]), "end_s": float(s["start_s"]) + seg_len, "rows": [s]}
    if cur is not None:
        runs.append(cur)
    out = []
    for r in runs:
        rows = pd.DataFrame(r["rows"])
        nb, ng = float(rows["n_beats"].sum()), float(rows["n_good"].sum())
        cov = rows["coverage"].mean() if "coverage" in rows.columns else np.nan
        out.append({"start_s": r["start_s"], "end_s": r["end_s"], "n": len(rows), "beats": int(nb),
                    "good_pct": (100 * ng / nb) if nb else None,
                    "usable_pct": None if pd.isna(cov) else 100 * float(cov)})
    return out


def run_text(r: dict) -> str:
    s = f"{r['start_s']:.0f}-{r['end_s']:.0f} s ({r['n']} segment{'s' if r['n'] != 1 else ''}): {r['beats']} beats"
    if r["good_pct"] is not None:
        s += f", {r['good_pct']:.0f}% good"
    if r["usable_pct"] is not None:
        s += f", {r['usable_pct']:.0f}% usable samples"
    return s


def make_context(rec, analysis, hrv, top, cfg, session, card=None) -> dict:
    meta = getattr(rec, "meta", None) or {}
    seg_len = float(cfg["quality"]["segment_seconds"])
    return {
        "status": "ok", "session": session, "simulated": bool(meta.get("simulated")),
        "sim_note": f"SIMULATED recording built from {meta.get('source', 'MIT-BIH data')}: not own-hardware data.",
        "generated": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "meta_rows": meta_rows(rec, session), "summary": summary_rows(rec, analysis, hrv, cfg),
        "runs": unreadable_runs(analysis["segments"], seg_len), "top": top, "card": card, "analysis": analysis,
        "gate_note": (analysis["info"].get("quality_gate_note") or ""), "fs": float(rec.fs),
        "seg_len": seg_len, "duration_s": float(analysis["info"].get("duration_s") or rec.duration_s),
    }


def make_unreadable_context(rec, session, reason, card=None) -> dict:
    meta = getattr(rec, "meta", None) or {}
    return {
        "status": "unreadable", "session": session, "simulated": bool(meta.get("simulated")),
        "sim_note": f"SIMULATED recording built from {meta.get('source', 'MIT-BIH data')}: not own-hardware data.",
        "generated": dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "meta_rows": meta_rows(rec, session),
        "message": f"UNREADABLE RECORDING: no heartbeat could be found ({reason}). No heart rate, HRV or flags are reported.",
        "card": card, "summary": [], "runs": [], "top": pd.DataFrame(), "gate_note": "",
    }


# ----------------------------------------------------------------------------------------------- drawing

def draw_timeline(ax, ctx):
    a = ctx["analysis"]
    seg, b, L = a["segments"], a["beats"], ctx["seg_len"]
    for _, s in seg.iterrows():
        x0 = s["start_s"] / 60.0
        if not bool(s["readable"]):
            ax.axvspan(x0, x0 + L / 60.0, color=C_BAD, alpha=0.25, lw=0)
        ax.bar(x0 + L / 120.0, float(s["good_fraction"]), width=L / 60.0 * 0.9, color=C_OK, alpha=0.8)
    g = b[b["good"].eq(True)]
    sv, ba = g[g["flag_svm"].eq(True)], g[g["flag_base"].eq(True)]
    rej = b[~b["good"].eq(True)]
    ax.plot(sv["time_s"] / 60.0, np.full(len(sv), 1.12), "v", color=C_SVM, ms=3.5, label="SVM flag")
    ax.plot(ba["time_s"] / 60.0, np.full(len(ba), 1.24), "D", color=C_BASE, ms=3, label="baseline flag")
    ax.plot(rej["time_s"] / 60.0, np.full(len(rej), -0.12), "x", color=C_GRAY, ms=3, label="rejected beat")
    for _, r in ctx["top"].iterrows():
        ax.text((r["start_s"] + L / 2) / 60.0, 1.42, str(int(r["rank"])), ha="center", fontsize=6, weight="bold")
    ax.set_xlim(0, ctx["duration_s"] / 60.0)
    ax.set_ylim(-0.25, 1.55)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("good beat fraction", fontsize=6)
    ax.set_xlabel("minutes", fontsize=6)
    ax.tick_params(labelsize=6)
    ax.set_title("Quality timeline (green: share of good beats per 10 s; red band: unreadable; numbers: top strips)",
                 fontsize=6.5, loc="left")
    ax.legend(fontsize=5, ncol=3, loc="lower right", frameon=False)


def draw_strip(ax, row, ctx):
    a = ctx["analysis"]
    fs = ctx["fs"]
    y = getattr(getattr(a.get("table"), "fe", None), "y", None)
    b = a["beats"]
    s0, s1 = int(round(row["start_s"] * fs)), int(round(row["end_s"] * fs))
    if y is not None:
        y = np.asarray(y, dtype=float)
        s1 = min(s1, len(y))
        t = np.arange(s0, s1) / fs
        seg_y = y[s0:s1]
        ax.plot(t, seg_y, lw=0.7, color="#222")
        fin = seg_y[np.isfinite(seg_y)]
        lo, hi = (float(fin.min()), float(fin.max())) if len(fin) else (-1.0, 1.0)
        pad = 0.25 * max(hi - lo, 0.5)
        ax.set_ylim(lo - pad, hi + 2.0 * pad)
    m = (b["sample"] >= s0) & (b["sample"] < s1)
    for _, r in b[m].iterrows():
        x = r["sample"] / fs
        yy = 0.0
        if y is not None and np.isfinite(y[int(r["sample"])]):
            yy = float(y[int(r["sample"])])
        if not bool(r["good"]):
            ax.plot(x, yy, "x", color=C_GRAY, ms=4)
        elif bool(r["flag"]):
            ax.axvspan(x - 0.15, x + 0.15, color=C_BAD, alpha=0.18, lw=0)
            ax.plot(x, yy, "o", color=C_BAD, ms=3.5)
            lab = str(r["flag_reason"])
            if bool(r["flag_svm"]) and pd.notna(r["p_abnormal"]):
                lab += f" p={float(r['p_abnormal']):.2f}"
            ax.annotate(lab, (x, yy), xytext=(0, 6), textcoords="offset points", fontsize=5, ha="center", color=C_BAD)
        else:
            ax.plot(x, yy, "v", color=C_OK, ms=3)
    ax.set_xlim(row["start_s"], row["end_s"])
    ax.tick_params(labelsize=5.5)
    ax.set_title(f"#{int(row['rank'])}  {row['start_s']:.0f}-{row['end_s']:.0f} s   suspicion {row['suspicion']:.2f}   {row['reason']}",
                 fontsize=6.5, loc="left")
    ax.set_ylabel("norm. amp.", fontsize=5.5)


def _png_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# ----------------------------------------------------------------------------------------------- HTML

CSS = """
body{font-family:Arial,Helvetica,sans-serif;max-width:900px;margin:18px auto;padding:0 12px;color:#1c1c1c;font-size:13px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:14px;margin:16px 0 6px;border-bottom:1px solid #ccc;padding-bottom:2px}
.banner{background:#c0392b;color:#fff;padding:6px 10px;font-weight:bold;margin:8px 0}
.warn{background:#fff3cd;border:1px solid #e0c36a;padding:6px 10px;margin:8px 0}
.disc{font-size:11px;color:#444;border:1px solid #bbb;padding:5px 8px;margin:8px 0}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:3px 6px;text-align:left;vertical-align:top}
th{background:#f3f3f3}td.k{width:36%;background:#fafafa}img{max-width:100%}.small{font-size:11px;color:#555}
@media print{body{margin:0;max-width:none}}
"""


def _tbl(rows):
    return "<table>" + "".join(f"<tr><td class='k'>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>" for k, v in rows) + "</table>"


def _card_html(ctx) -> str:
    card = ctx.get("card")
    out = ["<h2>Model card</h2>"]
    if not card:
        out.append("<p class='small'>Model-card numbers were not loaded (results/results.json missing or unreadable).</p>")
    else:
        for line in card.get("lines", []):
            out.append(f"<p>{html.escape(line)}</p>")
        t = card.get("table")
        if t:
            out.append("<table><tr>" + "".join(f"<th>{html.escape(str(h))}</th>" for h in t["header"]) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in t["rows"])
                       + "</table>")
        for line in card.get("notes", []):
            out.append(f"<p class='small'>{html.escape(line)}</p>")
    if ctx.get("gate_note"):
        out.append(f"<p class='small'>Quality gate: {html.escape(str(ctx['gate_note']))}</p>")
    out.append("<p><b>Known limitations</b></p><ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in LIMITATIONS) + "</ul>")
    return "".join(out)


def render_html(ctx) -> str:
    parts = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>ECG screening report - {html.escape(ctx['session'])}</title>"
             f"<style>{CSS}</style></head><body>",
             f"<h1>ECG screening report</h1><div class='small'>Generated {html.escape(ctx['generated'])}</div>"]
    if ctx["simulated"]:
        parts.append(f"<div class='banner'>{html.escape(ctx['sim_note'])}</div>")
    parts.append(f"<div class='disc'>{html.escape(DISCLAIMER)}</div>")
    parts.append("<h2>Recording</h2>" + _tbl(ctx["meta_rows"]))
    if ctx["status"] != "ok":
        parts.append(f"<div class='warn'>{html.escape(ctx['message'])}</div>")
    else:
        parts.append("<h2>Heart rate, HRV, signal quality and flags</h2>" + _tbl(ctx["summary"]))
        parts.append("<p class='small'>HR and HRV use only good, non-flagged normal-to-normal intervals (Task Force 1996 definitions). "
                     "Min/max HR are 30 s window averages, not single-interval extremes.</p>")
        fig, ax = plt.subplots(figsize=(7.5, 1.9))
        draw_timeline(ax, ctx)
        parts.append("<h2>Quality timeline</h2><img alt='quality timeline' src='data:image/png;base64," + _png_b64(fig) + "'>")
        top = ctx["top"]
        parts.append("<h2>Most suspicious 10 s strips (for human review)</h2>")
        if len(top) == 0:
            parts.append("<p>No readable segment to rank.</p>")
        for _, row in top.iterrows():
            fig, ax = plt.subplots(figsize=(7.5, 1.7))
            draw_strip(ax, row, ctx)
            parts.append(f"<img alt='strip {int(row['rank'])}' src='data:image/png;base64,{_png_b64(fig)}'>")
        parts.append("<p class='small'>Green triangles: good beats; red circles and shading: flagged beats with reason; grey x: rejected beats. "
                     "Amplitude is normalised per recording (median R height = 1).</p>")
        parts.append("<h2>Unreadable segments (not judged)</h2>")
        if ctx["runs"]:
            parts.append("<ul>" + "".join(f"<li>{html.escape(run_text(r))}</li>" for r in ctx["runs"]) + "</ul>")
        else:
            parts.append("<p>None.</p>")
    parts.append(_card_html(ctx))
    parts.append(f"<div class='disc'>{html.escape(DISCLAIMER)}</div></body></html>")
    return "".join(parts)


# ----------------------------------------------------------------------------------------------- PDF

def _lines(fig, x, y, lines, size=7, dy=0.0155, **kw):
    for ln in lines:
        fig.text(x, y, ln, fontsize=size, va="top", **kw)
        y -= dy
    return y


def _wrap(s, w):
    return textwrap.wrap(s, w) or [""]


def _header(fig, ctx, title):
    fig.text(0.06, 0.985, title, fontsize=14, weight="bold", va="top")
    fig.text(0.06, 0.962, f"Session: {ctx['session']}    generated {ctx['generated']}", fontsize=7, va="top")
    y = 0.945
    if ctx["simulated"]:
        fig.text(0.06, y, ctx["sim_note"], fontsize=7.5, color="white", weight="bold", va="top",
                 bbox=dict(facecolor=C_BAD, edgecolor="none", pad=3))
        y -= 0.022
    y = _lines(fig, 0.06, y, _wrap(DISCLAIMER, 125), size=6.5, dy=0.012)
    return y


def pdf_pages(ctx) -> list:
    figs = []
    f1 = plt.figure(figsize=(8.27, 11.69))
    y = _header(f1, ctx, "ECG screening report")
    if ctx["status"] != "ok":
        y = _lines(f1, 0.06, y - 0.01, [f"{k}: {v}" for k, v in ctx["meta_rows"]], size=7.5, dy=0.016)
        _lines(f1, 0.06, y - 0.02, _wrap(ctx["message"], 110), size=9, dy=0.018, color=C_BAD)
        figs.append(f1)
    else:
        rows = ctx["meta_rows"][:3] + ctx["summary"]
        half = (len(rows) + 1) // 2
        col = [f"{k}: {v}" for k, v in rows]
        yy = y - 0.008
        left = [w for ln in col[:half] for w in _wrap(ln, 58)]
        right = [w for ln in col[half:] for w in _wrap(ln, 58)]
        e1 = _lines(f1, 0.06, yy, left, size=6.6, dy=0.0125)
        e2 = _lines(f1, 0.53, yy, right, size=6.6, dy=0.0125)
        ytl = min(e1, e2) - 0.005
        ax = f1.add_axes([0.08, ytl - 0.085, 0.88, 0.075])
        draw_timeline(ax, ctx)
        yu = ytl - 0.118
        runs = [run_text(r) for r in ctx["runs"]]
        ul = ["Unreadable segments (not judged): " + ("none" if not runs else "")]
        ul += runs[:5] + ([f"... and {len(runs) - 5} more"] if len(runs) > 5 else [])
        yu = _lines(f1, 0.06, yu, ul, size=6.6, dy=0.0125)
        top = ctx["top"]
        avail_top, avail_bot = yu - 0.005, 0.035
        h = (avail_top - avail_bot) / 5.0
        for i, (_, row) in enumerate(top.iterrows()):
            a = f1.add_axes([0.08, avail_top - (i + 1) * h + 0.018, 0.88, h - 0.03])
            draw_strip(a, row, ctx)
        _lines(f1, 0.06, 0.028, _wrap("Most suspicious strips above are for human review. " + DISCLAIMER, 140)[:2],
               size=5.5, dy=0.009)
        figs.append(f1)
    f2 = plt.figure(figsize=(8.27, 11.69))
    y = _header(f2, ctx, "Model card and limitations")
    card = ctx.get("card")
    y -= 0.01
    if not card:
        y = _lines(f2, 0.06, y, ["Model-card numbers were not loaded (results/results.json missing or unreadable)."], size=7.5)
    else:
        for line in card.get("lines", []):
            y = _lines(f2, 0.06, y, _wrap(line, 120), size=7.5, dy=0.0145) - 0.004
        t = card.get("table")
        if t:
            y = _lines(f2, 0.06, y - 0.004, ["  ".join(f"{str(h):<14}" for h in t["header"])], size=7, dy=0.015, family="monospace", weight="bold")
            y = _lines(f2, 0.06, y, ["  ".join(f"{str(c):<14}" for c in r) for r in t["rows"]], size=7, dy=0.015, family="monospace")
        for line in card.get("notes", []):
            y = _lines(f2, 0.06, y - 0.004, _wrap(line, 130), size=6.5, dy=0.0135)
    if ctx.get("gate_note"):
        y = _lines(f2, 0.06, y - 0.008, _wrap("Quality gate: " + str(ctx["gate_note"]), 130), size=6.5, dy=0.0135)
    y = _lines(f2, 0.06, y - 0.02, ["Known limitations"], size=8, weight="bold")
    for x in LIMITATIONS:
        y = _lines(f2, 0.07, y, _wrap("- " + x, 120), size=7, dy=0.0145)
    figs.append(f2)
    return figs


# ----------------------------------------------------------------------------------------------- writing

def write_beats_csv(path: Path, beats: pd.DataFrame, ctx: dict):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(f"# {DISCLAIMER}\n")
        if ctx["simulated"]:
            fh.write(f"# {ctx['sim_note']}\n")
        fh.write("# read with pandas.read_csv(path, comment='#')\n")
        beats.to_csv(fh, index=False, float_format="%.5g")


def _write_html_pdf(out: Path, ctx: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.html").write_text(render_html(ctx), encoding="utf-8")
    figs = pdf_pages(ctx)
    with PdfPages(out / "report.pdf") as pdf:
        for f in figs:
            pdf.savefig(f)
            plt.close(f)
    return {"html": out / "report.html", "pdf": out / "report.pdf"}


def write_report(out_dir, rec, analysis, hrv, top, cfg, session, card=None) -> dict:
    out = Path(out_dir)
    ctx = make_context(rec, analysis, hrv, top, cfg, session, card)
    paths = _write_html_pdf(out, ctx)
    write_beats_csv(out / "beats.csv", analysis["beats"], ctx)
    paths["csv"] = out / "beats.csv"
    return paths


def write_unreadable_report(out_dir, rec, session, reason, card=None) -> dict:
    return _write_html_pdf(Path(out_dir), make_unreadable_context(rec, session, reason, card))
