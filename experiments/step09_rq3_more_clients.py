"""RQ3 at the protected mutation level (criteria in range/criteria_rq3prot.json, written before any job runs).

The K = 10, 20 runs used p = 0.30 (PaySim, IEEE-CIS) and 0.50 (BAF), made before p was refined; the smallest protected
p is 0.35 on PaySim and 0.55 on BAF (range/ptune/optimum.json). This reruns mutation at that p for K = 10, 20 on the
selection seeds; K = 3 reuses the selection-seed runs of step06_choose_p. IEEE-CIS keeps p = 0.30, already protected.
Steps: utility, summary.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.step01_paysim_core import OUT, SEEDS, write  # noqa: E402
from experiments import step04_range_followup as fu  # noqa: E402
from experiments import step07_robustness as rb  # noqa: E402

RANGE_OUT = OUT / "range"
PROTECTED = {"paysim": 0.35, "baf": 0.55, "ieee_cis": 0.30}
RERUN = ("paysim", "baf")
KS = (3, 10, 20)
CRITERIA = {
    "written_before_runs": True,
    "arms": {d: f"dnamut_r3_p{p:.2f}" for d, p in PROTECTED.items()},
    "rule": "per dataset and K, paired F1 difference (11 selection seeds 321000-321010) of mutation at the protected p "
            "minus the stronger local baseline (higher mean of local training with Adam reset and with Adam kept); "
            "better / worse if two-sided p < 0.05, tie otherwise. Reported as the RQ3 result whatever it shows; the "
            "earlier p = 0.30 / 0.50 numbers are kept for comparison",
}


def arm(d):
    return f"dnamut_r3_p{PROTECTED[d]:.2f}"


def utility(workers):
    jobs = []
    for d in RERUN:
        for k in (10, 20):
            jobs += fu.utility_jobs([(arm(d), "mutr3", PROTECTED[d])], SEEDS, rb.util_dir(d, k), d, fu.C_MED[d], k)
    fu.pool(jobs, "rq3 protected", workers)


def local_reset_dir(d, k):
    return (OUT / ("utility" if d == "paysim" else f"{d}/utility") if k == 3 else rb.util_dir(d, k)) / "local_only"


def summary(_workers=None):
    doc = {"criteria": CRITERIA, "rows": {}}
    for d in PROTECTED:
        for k in KS:
            mut = rb.f1s(rb.util_dir(d, k) / arm(d))
            reset, adam = rb.f1s(local_reset_dir(d, k)), rb.f1s(rb.util_dir(d, k) / "local_adam")
            local, which = (adam, "adam") if adam.mean() > reset.mean() else (reset, "reset")
            diff = mut - local
            pv = float(stats.ttest_1samp(diff, 0).pvalue)
            verdict = ("better" if diff.mean() > 0 else "worse") if pv < 0.05 else "tie"
            doc["rows"][f"{d}_K{k}"] = {"arm": arm(d), "f1": float(mut.mean()), "local": which,
                                        "local_f1": float(local.mean()), "diff": float(diff.mean()), "p": pv,
                                        "verdict": verdict}
            print(f"{d:<9} K={k:<2} {arm(d)} F1 {mut.mean():.3f}  local-{which} {local.mean():.3f}  "
                  f"diff {diff.mean():+.3f}  p {pv:.3g}  {verdict}")
    write(RANGE_OUT / "rq3prot_summary.json", doc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["utility", "summary"])
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    crit = RANGE_OUT / "criteria_rq3prot.json"
    if not crit.exists():
        write(crit, CRITERIA)
    for s in a.steps:
        {"utility": utility, "summary": summary}[s](a.workers)


if __name__ == "__main__":
    main()
