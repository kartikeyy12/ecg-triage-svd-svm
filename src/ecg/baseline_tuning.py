"""Choosing the personal-baseline parameters on SIMULATED recordings built from DS1 records only (M6).

For each parameter set the baseline alone is evaluated on
  - self false flags: good beats annotated N after the calibration window that the baseline flags;
  - injected-ectopy sensitivity: real V beats from DS1 records (never the host record) put at random good N positions after
    the calibration window; a beat the quality gate rejects counts as missed (overall) and is also reported separately.
Rule (documented, applied once): among parameter sets with self false-flag rate <= fp_budget pick the highest overall sensitivity
(ties: lower false-flag rate, then larger margin, then smaller k); if none meets the budget pick the lowest false-flag rate.
Nothing here touches DS2, and the SVM is not used.

For screening and education only. Not a medical device.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .analysis import BeatTable, judge_beats
from .baseline import BaselineParams
from .validation import choose_hosts, inject_ectopy


@dataclass
class SimRecord:
    name: str
    tab: BeatTable
    labels: np.ndarray        # AAMI class of each detected beat from the source annotations, or 'unmatched'


def param_grid(base: BaselineParams, k_values=((2, 2), (3, 3), (5, 5)), margins=(1.0, 1.5, 2.0, 3.0)) -> list[BaselineParams]:
    return [replace(base, k=k, n_mahal=m, margin=mg) for (k, m) in k_values for mg in margins]


def precompute_injections(sims: list[SimRecord], pool_beats: np.ndarray, pool_rr: np.ndarray, gate, reps: int, fraction: float,
                          cal_s: float, seed: int, use_pool_rr: bool = True) -> dict[tuple[str, int], dict[str, Any]]:
    """Same injected sets for every parameter set: the random draws depend only on (seed, record, repetition)."""
    out = {}
    for si, sim in enumerate(sims):
        t_s = sim.tab.r / sim.tab.fs
        eligible = sim.tab.good & (sim.labels == "N") & (t_s >= cal_s)
        n_inj = max(5, int(round(fraction * int(eligible.sum()))))
        for rep in range(reps):
            rng = np.random.default_rng([seed, si, rep])
            hosts = choose_hosts(eligible, n_inj, rng)
            tab_inj, rejected, pick = inject_ectopy(sim.tab, hosts, pool_beats, pool_rr, gate, rng, use_pool_rr)
            out[(sim.name, rep)] = {"tab": tab_inj, "hosts": hosts, "rejected": rejected, "pick": pick}
    return out


def evaluate_params(sims: list[SimRecord], injections: dict, bundle: dict[str, Any], cfg: dict[str, Any], params: BaselineParams,
                    cal_s: float) -> dict[str, Any]:
    n_N = n_fp = n_inj = n_rej = n_hit_remaining = 0
    hours = 0.0
    per_record = {}
    for sim in sims:
        res = judge_beats(sim.tab, bundle, cfg, params, use_svm=False)
        b = res["beats"]
        sel = (b.good & (sim.labels == "N") & (b.time_s >= cal_s)).to_numpy()
        fp = int(b.flag_base.to_numpy()[sel].sum())
        n_N += int(sel.sum())
        n_fp += fp
        hours += max(sim.tab.n_samples / sim.tab.fs - cal_s, 0.0) / 3600.0
        per_record[sim.name] = {"n_normal": int(sel.sum()), "n_false_flag": fp, "baseline_available": bool(res["baseline"]["available"])}
    for (name, rep), inj in injections.items():
        sim = next(s for s in sims if s.name == name)
        res = judge_beats(inj["tab"], bundle, cfg, params, use_svm=False)
        hit = res["beats"].flag_base.to_numpy()[inj["hosts"]] & ~inj["rejected"]
        n_inj += len(inj["hosts"])
        n_rej += int(inj["rejected"].sum())
        n_hit_remaining += int(hit.sum())
    remaining = n_inj - n_rej
    return {"k": params.k, "n_mahal": params.n_mahal, "percentile": params.percentile, "margin": params.margin, "t_floor": params.t_floor,
            "n_normal_beats": n_N, "n_false_flags": n_fp, "fp_rate": n_fp / n_N if n_N else float("nan"),
            "false_flags_per_hour": n_fp / hours if hours > 0 else float("nan"),
            "n_injected": n_inj, "n_gate_rejected": n_rej, "sens_overall": n_hit_remaining / n_inj if n_inj else float("nan"),
            "sens_remaining": n_hit_remaining / remaining if remaining else float("nan"), "per_record": per_record}


def choose_params(rows: list[dict[str, Any]], fp_budget: float) -> tuple[dict[str, Any], str]:
    ok = [r for r in rows if r["fp_rate"] <= fp_budget]
    if ok:
        best = sorted(ok, key=lambda r: (-round(r["sens_overall"], 3), r["fp_rate"], -r["margin"], r["k"]))[0]
        return best, f"highest overall sensitivity among {len(ok)} of {len(rows)} parameter sets with self false-flag rate <= {fp_budget:g}"
    best = sorted(rows, key=lambda r: (r["fp_rate"], -r["sens_overall"]))[0]
    return best, f"no parameter set met the false-flag budget {fp_budget:g}; lowest false-flag rate chosen"
