"""Finer DP grid around the comparator chosen in the fresh-seed check (criteria in range/criteria_dpfine.json, written
before any job runs).

The mutation optimum was picked on a 0.05 p grid while the DP grid jumps 10 -> 1000 -> 3000 -> 10000, so the best DP
arm that matches the optimum's recovery may sit between grid points. New eps: PaySim and IEEE-CIS 5000, 7000 (between
3000 and 10000); BAF 30, 100, 300 (between 10 and 1000). Each gets utility on the selection and fresh seeds, plain
TabLeak and James-Stein aware TabLeak on the same 39 targets, then the ptune win rule is re-run with the extended grid.
Steps: utility, tableak, aware, summary.

Added after the thesis review (not part of the pre-written criteria, reported as such):
  ratio   standard and least-squares ratio recovery for the fine eps (same noise keys as step04), written to
          range/dpfine/ratio_dpfine.json; the coarse eps keep their values in range/ratio_followup_<dataset>.json
  strict  the same comparison with a strict comparator rule: a DP arm qualifies only if its plain TabLeak, aware
          TabLeak and worse ratio (max of standard and least squares) are all <= the optimum's; written to
          range/dpfine/strict_summary.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.step01_paysim_core import OUT, SEEDS, write  # noqa: E402
from experiments import step04_range_followup as fu  # noqa: E402
from experiments import step05_aware_recovery as fin  # noqa: E402
from experiments import step06_choose_p as pt  # noqa: E402

RANGE_OUT = OUT / "range"
FINE = {"paysim": (5000, 7000), "baf": (30, 100, 300), "ieee_cis": (5000, 7000)}
CRITERIA = {
    "written_before_runs": True,
    "grid": {d: [f"dp_eps{e}" for e in v] for d, v in FINE.items()},
    "win_rule": "per dataset, the frozen ptune optimum (range/ptune/optimum.json); DP candidates = ptune DP grid + the "
                "fine eps above with aware TabLeak (max of plain and James-Stein) <= the optimum's aware TabLeak; the "
                "comparator is the candidate with the highest mean F1 on the selection seeds 321000-321010; win if the "
                "paired F1 difference on the fresh seeds 321100-321110 is > 0 with two-sided p < 0.05 (one test per "
                "dataset); the selection-seed difference is reported too",
    "meaning": "if the optimum still wins, the coarse DP grid did not drive the RQ2 result; if not, RQ2 is reported "
               "with the narrower margin or as not concluded on that dataset",
}


def arms(d):
    return [(f"dp_eps{e}", "dp", e) for e in FINE[d]]


def utility(workers):
    jobs = []
    for d in fin.DATASETS:
        sel = RANGE_OUT / "utility" if d == "paysim" else OUT / d / "range" / "utility"
        fresh = RANGE_OUT / "fresh" if d == "paysim" else OUT / d / "range" / "fresh"
        jobs += fu.utility_jobs(arms(d), SEEDS, sel, d, fu.C_MED[d])
        jobs += fu.utility_jobs(arms(d), fu.FRESH_SEEDS, fresh, d, fu.C_MED[d])
    fu.pool(jobs, "dpfine utility", workers)


def tableak(workers):
    fu.pool([j for d in fin.DATASETS for j in fu.tableak_jobs(arms(d), d, fu.C_MED[d])], "dpfine tableak", workers)


def aware(workers):
    jobs = []
    for d in fin.DATASETS:
        for name, _, _ in arms(d):
            for i in range(39):
                out = fin.tdir(d) / "aware" / name / f"target_{i:03d}.json"
                if not out.exists():
                    jobs.append((f"{d} aware {name} target {i}", fin.aware_job, (name, i, d), out.with_suffix(".failure.json")))
    fu.pool(jobs, "dpfine aware", workers)


def summary(_workers=None):
    from scipy import stats

    def f1s(folder, seeds):
        return np.array([json.loads((folder / f"{s}.json").read_text())["test"]["f1"] for s in seeds])

    chosen = pt.choice()
    doc = {"criteria": json.loads((RANGE_OUT / "criteria_dpfine.json").read_text()), "datasets": {}}
    for d in fin.DATASETS:
        x = chosen[d]["optimum"]
        tx = pt.mean_or_none(pt._tab(d, x, True))
        grid = pt.DP_GRID[d] + [a[0] for a in arms(d)]
        dp_rows = {y: {"f1_selection": float(f1s(pt.fin_util(d, y), SEEDS).mean()),
                       "tableak": pt.mean_or_none(pt._tab(d, y, False)),
                       "tableak_aware": pt.mean_or_none(pt._tab(d, y, True))} for y in grid}
        cands = [y for y in grid if dp_rows[y]["tableak_aware"] is not None and dp_rows[y]["tableak_aware"] <= tx]
        row = {"optimum": x, "aware_tableak": tx, "dp": dp_rows, "candidates": cands}
        if cands:
            best = max(cands, key=lambda y: dp_rows[y]["f1_selection"])
            sel = f1s(pt.fin_util(d, x), SEEDS) - f1s(pt.fin_util(d, best), SEEDS)
            fresh = f1s(pt.util_folder(d, x, True), fu.FRESH_SEEDS) - f1s(pt.util_folder(d, best, True), fu.FRESH_SEEDS)
            p = float(stats.ttest_1samp(fresh, 0).pvalue)
            row.update({"best_dp": best, "f1_diff_selection": float(sel.mean()), "f1_diff_fresh": float(fresh.mean()),
                        "p_two_sided_fresh": p, "wins": bool(fresh.mean() > 0 and p < 0.05)})
        doc["datasets"][d] = row
        print(d, {k: v for k, v in row.items() if k != "dp"}, flush=True)
    write(RANGE_OUT / "dpfine" / "dpfine_summary.json", doc)


def ratio(_workers=None):
    doc = {d: fu.ratio_rows(d, arms(d)) for d in fin.DATASETS}
    write(RANGE_OUT / "dpfine" / "ratio_dpfine.json", doc)


def ratio_worst(d, name):
    """Worse (higher) mean of the standard and least-squares ratio; None if the arm has no ratio result."""
    rows = json.loads((RANGE_OUT / f"ratio_followup_{d}.json").read_text())
    fine_path = RANGE_OUT / "dpfine" / "ratio_dpfine.json"
    if fine_path.exists():
        rows.update(json.loads(fine_path.read_text())[d])
    if name not in rows:
        return None
    return max(rows[name]["standard"]["mean"], rows[name]["least_squares"]["mean"])


def strict(_workers=None):
    from scipy import stats

    def f1s(folder, seeds):
        return np.array([json.loads((folder / f"{s}.json").read_text())["test"]["f1"] for s in seeds])

    chosen = pt.choice()
    doc = {"rule": "added after the thesis review: a DP arm of the refined grid is a candidate only if its plain TabLeak, "
                   "aware TabLeak and worse ratio (max of standard and least squares) are all <= the mutation optimum's; "
                   "the comparator is the candidate with the highest selection-seed F1; paired two-sided t-test on the "
                   "fresh seeds, one test per dataset", "datasets": {}}
    for d in fin.DATASETS:
        x = chosen[d]["optimum"]
        mine = {"tableak": pt.mean_or_none(pt._tab(d, x, False)), "tableak_aware": pt.mean_or_none(pt._tab(d, x, True)),
                "ratio_worst": ratio_worst(d, x)}
        grid = pt.DP_GRID[d] + [a[0] for a in arms(d)]
        dp_rows = {}
        for y in grid:
            r = {"f1_selection": float(f1s(pt.fin_util(d, y), SEEDS).mean()),
                 "tableak": pt.mean_or_none(pt._tab(d, y, False)), "tableak_aware": pt.mean_or_none(pt._tab(d, y, True)),
                 "ratio_worst": ratio_worst(d, y)}
            r["not_higher"] = {k: (r[k] is not None and r[k] <= mine[k]) for k in mine}
            dp_rows[y] = r
        cands = [y for y in grid if all(dp_rows[y]["not_higher"].values())]
        row = {"optimum": x, "optimum_recovery": mine, "dp": dp_rows, "candidates": cands}
        if cands:
            best = max(cands, key=lambda y: dp_rows[y]["f1_selection"])
            fresh = f1s(pt.util_folder(d, x, True), fu.FRESH_SEEDS) - f1s(pt.util_folder(d, best, True), fu.FRESH_SEEDS)
            p = float(stats.ttest_1samp(fresh, 0).pvalue)
            row.update({"best_dp": best, "f1_diff_fresh": float(fresh.mean()), "p_two_sided_fresh": p,
                        "wins": bool(fresh.mean() > 0 and p < 0.05)})
        doc["datasets"][d] = row
        print(d, {k: v for k, v in row.items() if k != "dp"}, flush=True)
    write(RANGE_OUT / "dpfine" / "strict_summary.json", doc)


STEPS = {"utility": utility, "tableak": tableak, "aware": aware, "summary": summary, "ratio": ratio, "strict": strict}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["utility", "tableak", "aware", "summary"])
    ap.add_argument("--workers", type=int, default=9)
    args = ap.parse_args()
    path = RANGE_OUT / "criteria_dpfine.json"
    if not path.exists():
        write(path, {**CRITERIA, "written_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    for step in args.steps:
        STEPS[step](args.workers)
