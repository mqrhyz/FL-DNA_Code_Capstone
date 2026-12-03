"""Finer p grid for range +-3 RMS, the optimum p per dataset, and a fresh-seed check (criteria in range/criteria_ptune.json,
written before any job runs).

  A post hoc  BAF dnamut_r5_p0.50 with mechanism-aware TabLeak (James-Stein and posterior-mean decoder); chosen after the
              final summary showed no protected aware arm on BAF, so it is reported as post hoc
  B grid      r3 arms: PaySim p 0.35/0.40/0.45, BAF p 0.45/0.55/0.60, IEEE-CIS p 0.25 (utility, ratio, plain and aware
              TabLeak); aware TabLeak also for the existing neighbours (BAF p 0.40, IEEE-CIS p 0.20) and DP eps 3000 on
              BAF/IEEE-CIS, so every DP arm of the grid has an aware value
  C optimum   per dataset, the smallest p on the r3 grid that is protected under every estimator (ratio standard and
              least-squares <= ratio guess + 5, plain and aware TabLeak <= TabLeak guess + 5)
  D confirm   the optimum arm and the DP grid trained on the fresh seeds 321100-321110; same win rule (best DP with
              aware TabLeak <= the arm's, paired t-test, p < 0.05)
Steps: utility, tableak, aware, bayes, ratio, confirm, summary.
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

RANGE_OUT = OUT / "range"
PTUNE = RANGE_OUT / "ptune"
C_MED, GUESS, DATASETS = fu.C_MED, fu.GUESS, fin.DATASETS


def r3(p):
    return (f"dnamut_r3_p{p:.2f}", "mutr3", p)


NEW = {"paysim": [r3(p) for p in (0.35, 0.40, 0.45)],
       "baf": [r3(p) for p in (0.45, 0.55, 0.60)],
       "ieee_cis": [r3(0.25)]}
GRID = {"paysim": (0.1, 0.3, 0.35, 0.4, 0.45, 0.5),
        "baf": (0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6),
        "ieee_cis": (0.1, 0.2, 0.25, 0.3, 0.4, 0.5)}
POST_HOC = {"baf": ["dnamut_r5_p0.50"]}
EXTRA_AWARE = {"paysim": [], "baf": ["dnamut_r3_p0.40", "dp_eps3000"], "ieee_cis": ["dnamut_r3_p0.20", "dp_eps3000"]}
DP_GRID = {"paysim": [a[0] for a in fu.DP],
           "baf": ["dp_eps10", "dp_eps1000", "dp_eps3000", "dp_eps10000", "dp_eps100000"],
           "ieee_cis": ["dp_eps10", "dp_eps1000", "dp_eps3000", "dp_eps10000", "dp_eps100000"]}

CRITERIA = {
    "written_before_runs": True,
    "post_hoc": "BAF dnamut_r5_p0.50 aware TabLeak; added after the final summary, reported as post hoc, not part of the "
                "pre-registered rq2_aware verdict",
    "optimum": "per dataset, the smallest p on the r3 grid with ratio standard and least-squares <= ratio guess + 5 and "
               "plain and aware TabLeak (max of plain, James-Stein, posterior-mean decoder) <= TabLeak guess + 5; "
               "none if no grid point qualifies; the bracket (largest unprotected p, optimum) is reported with it",
    "confirm": "the optimum arm and the DP grid trained on FRESH_SEEDS 321100-321110; win if the paired F1 difference to "
               "the best DP arm whose aware TabLeak <= the arm's aware TabLeak is > 0 with two-sided p < 0.05 "
               "(one test per dataset, no further correction); the 39 recovery targets are the same as in selection",
}


def aware_names(d):
    return [a[0] for a in NEW[d]] + EXTRA_AWARE[d] + POST_HOC.get(d, [])


def util_folder(d, name, fresh=False):
    if fresh:
        return RANGE_OUT / "fresh" / name if d == "paysim" else OUT / d / "range" / "fresh" / name
    return fin_util(d, name)


def fin_util(d, name):
    if name == "dp_eps10":
        return OUT / ("utility" if d == "paysim" else f"{d}/utility") / "C_cmed_dp_eps10"
    return RANGE_OUT / "utility" / name if d == "paysim" else OUT / d / "range" / "utility" / name


def utility(workers):
    jobs = []
    for d in DATASETS:
        folder = RANGE_OUT / "utility" if d == "paysim" else OUT / d / "range" / "utility"
        jobs += fu.utility_jobs(NEW[d], SEEDS, folder, d, C_MED[d])
    fu.pool(jobs, "ptune utility", workers)


def tableak(workers):
    jobs = []
    for d in DATASETS:
        jobs += fu.tableak_jobs(NEW[d], d, C_MED[d])
    fu.pool(jobs, "ptune tableak", workers)


def aware(workers):
    jobs = []
    for d in DATASETS:
        for name in aware_names(d):
            for i in range(39):
                out = fin.tdir(d) / "aware" / name / f"target_{i:03d}.json"
                if not out.exists():
                    jobs.append((f"{d} aware {name} target {i}", fin.aware_job, (name, i, d), out.with_suffix(".failure.json")))
    fu.pool(jobs, "ptune aware", workers)


def bayes(workers):
    jobs = []
    for d in DATASETS:
        for name in aware_names(d):
            if not name.startswith("dnamut"):
                continue
            for i in range(39):
                out = fin.tdir(d) / "aware_bayes" / name / f"target_{i:03d}.json"
                if not out.exists():
                    jobs.append((f"{d} bayes {name} target {i}", fin.bayes_job, (name, i, d), out.with_suffix(".failure.json")))
    fu.pool(jobs, "ptune bayes", workers)


def ratio(_workers=None):
    """Re-run the follow-up ratio step with every arm added so far (same noise keys, so existing arms reproduce)."""
    sideinfo, dataset_mut = fu.SIDEINFO, fu.DATASET_MUT
    extra = [a for d in ("baf", "ieee_cis") for a in NEW[d]] + [("dnamut_r5_p0.50", "mutr5", 0.5)]
    fu.SIDEINFO = sideinfo + fin.PUBLIC + NEW["paysim"]
    fu.DATASET_MUT = dataset_mut + [fin.P0] + fin.CURVE + [a for a in extra if a not in fin.CURVE]
    try:
        fu.ratio()
    finally:
        fu.SIDEINFO, fu.DATASET_MUT = sideinfo, dataset_mut


def mean_or_none(values):
    return None if values is None else float(np.mean(values))


def _tab(d, name, aware_):
    folder = fin.tdir(d) / "aware" / name if aware_ else fin.tdir(d) / fin.plain_name(d, name)
    files = [folder / f"target_{i:03d}.json" for i in range(39)]
    if not all(f.exists() for f in files):
        return None
    values = np.array([json.loads(f.read_text())["accuracy"] for f in files])
    if aware_ and name.startswith("dnamut"):
        bayes_files = [fin.tdir(d) / "aware_bayes" / name / f"target_{i:03d}.json" for i in range(39)]
        if not all(f.exists() for f in bayes_files):
            return None
        values = np.maximum(values, [json.loads(f.read_text())["accuracy"] for f in bayes_files])
    return values


def grid_rows(d):
    rr = json.loads((RANGE_OUT / f"ratio_followup_{d}.json").read_text())
    g_ratio, g_tab = GUESS[d]
    rows = {}
    for p in GRID[d]:
        name = r3(p)[0]
        f1 = np.array([json.loads((fin_util(d, name) / f"{s}.json").read_text())["test"]["f1"] for s in SEEDS])
        ratio_std, ratio_ls = rr[name]["standard"]["mean"], rr[name]["least_squares"]["mean"]
        plain, aw = mean_or_none(_tab(d, name, False)), mean_or_none(_tab(d, name, True))
        rows[name] = {"p": p, "f1": float(f1.mean()), "ratio": ratio_std, "ratio_ls": ratio_ls, "tableak": plain,
                      "tableak_aware": aw,
                      "protected": max(ratio_std, ratio_ls) <= g_ratio + 5 and plain is not None and plain <= g_tab + 5
                      and aw is not None and aw <= g_tab + 5}
    return rows


def optimum(d, rows):
    for name, row in sorted(rows.items(), key=lambda t: t[1]["p"]):
        if row["protected"]:
            below = [r["p"] for r in rows.values() if r["p"] < row["p"] and not r["protected"]]
            return name, (max(below) if below else None, row["p"])
    return None, None


def choice():
    path = PTUNE / "optimum.json"
    if not path.exists():
        doc = {}
        for d in DATASETS:
            rows = grid_rows(d)
            name, bracket = optimum(d, rows)
            doc[d] = {"optimum": name, "bracket": bracket, "grid": rows}
        write(path, doc)
    return json.loads(path.read_text())


def confirm(workers):
    chosen = choice()
    jobs = []
    for d in DATASETS:
        arms = [("dp_eps10", "dp", 10)] + [(n, "dp", int(n[6:])) for n in DP_GRID[d] if n != "dp_eps10"]
        if chosen[d]["optimum"]:
            arms.append(r3(chosen[d]["grid"][chosen[d]["optimum"]]["p"]))
        folder = RANGE_OUT / "fresh" if d == "paysim" else OUT / d / "range" / "fresh"
        jobs += fu.utility_jobs(arms, fu.FRESH_SEEDS, folder, d, C_MED[d])
    fu.pool(jobs, "ptune confirm", workers)


def summary(_workers=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats

    def f1s(folder, seeds):
        return np.array([json.loads((folder / f"{s}.json").read_text())["test"]["f1"] for s in seeds])

    chosen = choice()
    doc = {"criteria": json.loads((RANGE_OUT / "criteria_ptune.json").read_text()), "datasets": {}}
    for d in DATASETS:
        rows = grid_rows(d)                      # recomputed; the choice itself is frozen in optimum.json
        out = {"grid": rows, "optimum": chosen[d]["optimum"], "bracket": chosen[d]["bracket"]}
        name = chosen[d]["optimum"]
        if name:
            tx = rows[name]["tableak_aware"]
            cands = [y for y in DP_GRID[d] if mean_or_none(_tab(d, y, True)) is not None and mean_or_none(_tab(d, y, True)) <= tx]
            res = {"aware_tableak": tx, "candidates": cands}
            if cands:
                # The comparator is fixed on the selection seeds, then tested on the fresh seeds (confirm_amendment).
                best = max(cands, key=lambda y: f1s(fin_util(d, y), SEEDS).mean())
                diff = f1s(util_folder(d, name, True), fu.FRESH_SEEDS) - f1s(util_folder(d, best, True), fu.FRESH_SEEDS)
                pv = float(stats.ttest_1samp(diff, 0).pvalue)
                res.update(best_dp=best, f1_fresh=float(f1s(util_folder(d, name, True), fu.FRESH_SEEDS).mean()),
                           f1_dp_fresh=float(f1s(util_folder(d, best, True), fu.FRESH_SEEDS).mean()),
                           f1_diff=float(diff.mean()), p_two_sided=pv, wins=bool(diff.mean() > 0 and pv < .05))
            local = f1s(OUT / ("utility" if d == "paysim" else f"{d}/utility") / "local_only", SEEDS).mean()
            res["local_only_f1_selection_seeds"] = float(local)
            out["confirm"] = res
        doc["datasets"][d] = out
    ph = {}
    for name in POST_HOC["baf"]:
        tx = mean_or_none(_tab("baf", name, True))
        rr = json.loads((RANGE_OUT / "ratio_followup_baf.json").read_text())
        ratio_worst = max(rr[name]["standard"]["mean"], rr[name]["least_squares"]["mean"])
        r = {"tableak": mean_or_none(_tab("baf", name, False)), "tableak_aware": tx, "ratio_worst": ratio_worst,
             "protected": tx is not None and ratio_worst <= GUESS["baf"][0] + 5 and tx <= GUESS["baf"][1] + 5}
        cands = [y for y in DP_GRID["baf"] if mean_or_none(_tab("baf", y, True)) is not None
                 and mean_or_none(_tab("baf", y, True)) <= tx] if r["protected"] else []
        if cands:
            best = max(cands, key=lambda y: f1s(fin_util("baf", y), SEEDS).mean())
            diff = f1s(fin_util("baf", name), SEEDS) - f1s(fin_util("baf", best), SEEDS)
            r.update(best_dp=best, f1_diff=float(diff.mean()), p_two_sided=float(stats.ttest_1samp(diff, 0).pvalue))
        ph[name] = r
    doc["post_hoc_baf"] = ph
    write(PTUNE / "ptune_summary.json", doc)

    # Figure: recovery vs p per dataset, with the protection thresholds.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, d in zip(axes, DATASETS):
        rows = sorted(doc["datasets"][d]["grid"].values(), key=lambda r: r["p"])
        ps = [r["p"] for r in rows]
        for key, color, label in (("ratio", "#7a7a7a", "ratio (standard)"), ("ratio_ls", "#b0b0b0", "ratio (least squares)"),
                                  ("tableak", "#1b7f5a", "TabLeak"), ("tableak_aware", "#c0392b", "TabLeak, mechanism-aware")):
            pts = [(p, r[key]) for p, r in zip(ps, rows) if r[key] is not None]
            ax.plot([x for x, _ in pts], [y for _, y in pts], "o-", c=color, ms=4, lw=1.2, label=label)
        ax.axhline(GUESS[d][1] + 5, color="#1b7f5a", ls=":", lw=1, label="TabLeak guess + 5")
        ax.axhline(GUESS[d][0] + 5, color="#7a7a7a", ls=":", lw=1, label="ratio guess + 5")
        if doc["datasets"][d]["optimum"]:
            ax.axvline(doc["datasets"][d]["grid"][doc["datasets"][d]["optimum"]]["p"], color="#333", ls="--", lw=1,
                       label="smallest protected p")
        ax.set_title({"paysim": "PaySim", "baf": "BAF", "ieee_cis": "IEEE-CIS"}[d])
        ax.set_xlabel("mutation probability p (range ±3 RMS)")
        ax.set_ylabel("record recovery (%)")
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(PTUNE / "recovery_vs_p.png", dpi=160)
    print(json.dumps({k: v for k, v in doc.items() if k != "criteria"}, indent=1, default=float)[:20000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["utility", "tableak", "aware", "bayes", "ratio", "confirm", "summary"])
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    PTUNE.mkdir(parents=True, exist_ok=True)
    criteria_path = RANGE_OUT / "criteria_ptune.json"
    if not criteria_path.exists():
        write(criteria_path, {**CRITERIA, "written_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    for step in a.steps:
        globals()[step](a.workers)
