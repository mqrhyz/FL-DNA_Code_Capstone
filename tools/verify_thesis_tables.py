"""Recompute every number in the four thesis tables (tab:rq1, tab:rq2, tab:robust, tab:bases) and the main numbers
quoted in the RQ2 and RQ3 text, then compare them with the values printed in the thesis (main_capstone.tex).

Where possible a value is rebuilt from the raw per-seed / per-record files (F1 of each seed, TabLeak accuracy of each
of the 39 records, ratio score of each record). Values that only exist as aggregates (batches of eight, trained model,
digit bases) are read from the summary JSON written by the experiment scripts. The script also checks that every raw
recomputation agrees with the stored summary.

Run from the Capstone_Code folder:
    python tools/verify_thesis_tables.py
Exit code 0 means every cell matches at the rounding used in the thesis.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import step06_choose_p as pt          # noqa: E402  (helpers that locate the raw files)
from experiments import step04_range_followup as fu  # noqa: E402

A = ROOT / "results" / "thesis_runs"
R = A / "range"
DS = ("paysim", "baf", "ieee_cis")
NAME = {"paysim": "PaySim", "baf": "BAF", "ieee_cis": "IEEE-CIS"}
SELECTED = {"paysim": "dnamut_r3_p0.35", "baf": "dnamut_r3_p0.55", "ieee_cis": "dnamut_r3_p0.30"}
DP_COMP = {"paysim": "dp_eps5000", "baf": "dp_eps300", "ieee_cis": "dp_eps7000"}

results = []


def load(path):
    return json.loads(Path(path).read_text())


def check(table, label, thesis, value, digits):
    """thesis: the number as printed; value: recomputed; digits: decimals printed in the thesis."""
    ok = value is not None and round(float(value) + 1e-12, digits) == round(thesis, digits)
    results.append((table, label, thesis, value, ok))


def f1_seeds(folder, seeds):
    return np.array([load(folder / f"{s}.json")["test"]["f1"] for s in seeds])


def mean(x):
    return None if x is None else float(np.mean(x))


def ratio_raw(d, arm):
    """Mean over the 39 records of the stored per-record ratio scores (standard, least squares)."""
    rr = load(R / f"ratio_followup_{d}.json")[arm]
    out = []
    for est in ("standard", "least_squares"):
        vals = [v for v in rr[est]["values"] if v is not None]
        assert abs(np.mean(vals) - rr[est]["mean"]) < 1e-9, f"ratio summary differs from values: {d} {arm} {est}"
        out.append(float(np.mean(vals)))
    return out


def unprotected_tableak(d):
    files = [ROOT / f"results/recovery_targets/{d}/tableak_batch1/n39/target_{i:03d}/unprotected/result.json"
             for i in range(39)]
    return float(np.mean([load(f)["accuracy"]["accuracy_percent"] for f in files]))


# ---------------------------------------------------------------- Table RQ1
RQ1 = {  # arm: (ratio std, ratio LS, TabLeak, Aware, F1)  as printed; None = "--"
    "paysim": {"unprotected": (100, 100, 100, None, 0.778), "dnamut_r3_p0.00": (90.3, 92.6, 98.0, None, None),
               "dnamut_r3_p0.30": (66.4, 73.8, 68.7, 70.4, 0.759), "dnamut_r3_p0.35": (65.2, 70.9, 63.0, 65.0, 0.749),
               "dnamut_r3_p0.50": (61.5, 67.8, 46.7, 54.4, 0.722)},
    "baf": {"unprotected": (100, 100, 100, None, 0.226), "dnamut_r3_p0.00": (85.7, 94.0, 87.3, None, None),
            "dnamut_r3_p0.30": (42.1, 50.0, 58.6, 58.8, 0.211), "dnamut_r3_p0.50": (36.0, 44.4, 43.9, 45.8, 0.199),
            "dnamut_r3_p0.55": (38.0, 43.5, 38.9, 41.0, 0.207)},
    "ieee_cis": {"unprotected": (100, 100, 100, None, 0.344), "dnamut_r3_p0.00": (76.8, 86.1, 97.9, None, None),
                 "dnamut_r3_p0.25": (54.3, 54.3, 71.2, 73.5, 0.287), "dnamut_r3_p0.30": (52.3, 54.5, 64.4, 68.4, 0.270),
                 "dnamut_r3_p0.50": (46.8, 53.0, 55.2, 58.5, 0.231)},
}
def clip_only_f1(dataset):
    """F1 of the "no protection" row (clip at C_med, no noise) in the step 02 summary."""
    return next(r for r in load(A / dataset / "summary.json")["rows"] if r["arm"] == "C_cmed_clip_only")["f1"]


NONE_F1 = {"paysim": load(R / "verdict.json")["arms"]["clip_only"]["f1"],
           "baf": clip_only_f1("baf"), "ieee_cis": clip_only_f1("ieee_cis")}
ptune = load(R / "ptune/ptune_summary.json")["datasets"]

for d in DS:
    for arm, (rs, rl, tab, aw, f1) in RQ1[d].items():
        lab = f"{NAME[d]} {arm}"
        std, ls = ratio_raw(d, arm)
        check("rq1", lab + " ratio std", rs, std, 1)
        check("rq1", lab + " ratio LS", rl, ls, 1)
        if arm == "unprotected":
            check("rq1", lab + " TabLeak", tab, unprotected_tableak(d), 1)
            check("rq1", lab + " F1 (clip only)", f1, NONE_F1[d], 3)
            continue
        plain = mean(pt._tab(d, arm, False))
        check("rq1", lab + " TabLeak", tab, plain, 1)
        if aw is not None:
            check("rq1", lab + " Aware", aw, mean(pt._tab(d, arm, True)), 1)
        if f1 is not None:
            raw = f1_seeds(pt.fin_util(d, arm), pt.SEEDS).mean()
            check("rq1", lab + " F1", f1, raw, 3)
            assert abs(raw - ptune[d]["grid"][arm]["f1"]) < 1e-12, f"ptune summary F1 differs: {d} {arm}"

# ---------------------------------------------------------------- Table RQ2
RQ2 = {  # (p, aware, F1 mutation, eps, aware DP, F1 DP, dF1, p-value exponent as printed)
    "paysim": (65.0, 0.744, 61.0, 0.618, 0.126, 2e-11),
    "baf": (41.0, 0.207, 40.3, 0.056, 0.151, 4e-10),
    "ieee_cis": (68.4, 0.276, 65.2, 0.168, 0.108, 2e-6),
}
LOCAL = {"paysim": 0.774, "baf": 0.216, "ieee_cis": 0.335}
dpfine = load(R / "dpfine/dpfine_summary.json")["datasets"]
for d in DS:
    aw_m, f1_m, aw_dp, f1_dp, dfa, pv = RQ2[d]
    arm, dp = SELECTED[d], DP_COMP[d]
    assert dpfine[d]["optimum"] == arm and dpfine[d]["best_dp"] == dp, f"comparator changed on {d}"
    m = f1_seeds(pt.util_folder(d, arm, True), fu.FRESH_SEEDS)
    q = f1_seeds(pt.util_folder(d, dp, True), fu.FRESH_SEEDS)
    t = stats.ttest_rel(m, q)
    lab = NAME[d]
    check("rq2", lab + " mutation aware", aw_m, mean(pt._tab(d, arm, True)), 1)
    check("rq2", lab + " mutation F1 (fresh)", f1_m, m.mean(), 3)
    check("rq2", lab + " DP aware", aw_dp, dpfine[d]["dp"][dp]["tableak_aware"], 1)
    check("rq2", lab + " DP F1 (fresh)", f1_dp, q.mean(), 3)
    check("rq2", lab + " dF1", dfa, (m - q).mean(), 3)
    results.append(("rq2", lab + " p-value (1 significant digit)", pv, t.pvalue, f"{t.pvalue:.0e}" == f"{pv:.0e}"))
    assert abs((m - q).mean() - dpfine[d]["f1_diff_fresh"]) < 1e-12 and abs(t.pvalue - dpfine[d]["p_two_sided_fresh"]) < 1e-9
    check("rq2", lab + " local training F1", LOCAL[d], ptune[d]["confirm"]["local_only_f1_selection_seeds"], 3)

# RQ2 text: share of unprotected F1 (fresh seeds) and coarse-grid gaps
SHARE = {"paysim": (96, 79), "baf": (92, 25), "ieee_cis": (80, 49)}
COARSE = {"paysim": 0.135, "baf": 0.169, "ieee_cis": 0.110}
for d in DS:
    unp = f1_seeds(pt.util_folder(d, "unprotected", True), fu.FRESH_SEEDS).mean() \
        if pt.util_folder(d, "unprotected", True).exists() else None
    if unp is not None:
        m = f1_seeds(pt.util_folder(d, SELECTED[d], True), fu.FRESH_SEEDS).mean()
        q = f1_seeds(pt.util_folder(d, DP_COMP[d], True), fu.FRESH_SEEDS).mean()
        check("rq2-text", f"{NAME[d]} mutation share of unprotected F1 (%)", SHARE[d][0], 100 * m / unp, 0)
        check("rq2-text", f"{NAME[d]} DP share of unprotected F1 (%)", SHARE[d][1], 100 * q / unp, 0)
    check("rq2-text", f"{NAME[d]} coarse-grid gap", COARSE[d], ptune[d]["confirm"]["f1_diff"], 3)

# ---------------------------------------------------------------- Table robust
ROB_ARMS = ("unprotected", "dnamut_r3_p0.50", "dnamut_u3_p0.50", "dp_eps1000", "dp_eps10000")
ROB = {
    ("paysim", "untrained_b1"): (100, 46.7, 65.8, 36.2, 67.5),
    ("paysim", "untrained_b8"): (80.4, 42.6, 40.7, 39.0, 46.9),
    ("baf", "untrained_b1"): (100, 43.9, 58.8, 38.0, 50.3),
    ("baf", "untrained_b8"): (69.0, 40.5, 40.8, 40.0, 43.8),
    ("baf", "trained_b1"): (64.2, 48.6, 39.3, 36.1, 33.9),
    ("baf", "trained_b8"): (80.3, 44.8, 41.6, 39.8, 40.0),
    ("ieee_cis", "untrained_b1"): (100, 55.2, 43.3, 36.7, 41.2),
    ("ieee_cis", "untrained_b8"): (81.3, 44.9, 41.7, 33.8, 37.9),
    ("ieee_cis", "trained_b1"): (100, 50.4, 39.6, 39.6, 38.6),
    ("ieee_cis", "trained_b8"): (60.3, 43.0, 40.8, 36.1, 38.2),
}
robust = load(R / "robust/robust_summary.json")
for (d, setting), row in ROB.items():
    for arm, thesis in zip(ROB_ARMS, row):
        cell = robust["trained"][d][setting][arm]
        value = None if cell is None else cell["mean_ci"][0]
        if setting == "untrained_b1" and arm != "unprotected":   # also rebuilt from the 39 raw record files
            raw = mean(pt._tab(d, arm, False))
            assert raw is None or abs(raw - value) < 1e-9, f"robust summary differs from raw: {d} {arm}"
        check("robust", f"{NAME[d]} {setting} {arm}", thesis, value, 1)
# PaySim trained: TabLeak fails on every run. The thesis count (354) covers the six robustness arms
# (unprotected, r3 0.5, u3 0.5, DP 1e3 / 3e3 / 1e4): 6 x 39 records (b1) + 6 x 20 batches (b8). The p = 0.35 arm added
# later in review3 (39 more runs) failed in the same way.
runs = [f for f in (R / "robust/paysim").glob("tableak_trained_b*/*/*.json") if f.parent.name != "dnamut_r3_p0.35"]
failed = sum(load(f)["accuracy"] is None for f in runs)
check("robust", "PaySim trained: runs", 354, len(runs), 0)
check("robust", "PaySim trained: failed runs", 354, failed, 0)
check("robust", "PaySim trained: summary cells empty", 10,
      sum(robust["trained"]["paysim"][s][a] is None for s in ("trained_b1", "trained_b8") for a in ROB_ARMS), 0)
# footnote: public range u3 at p = 0.5
PUB = {"paysim": (0.715, 69.8, 0.103), "ieee_cis": (0.230, 70.9, 0.058), "baf": (0.207, 59.4, None)}
for d, (f1, aw, dfa) in PUB.items():
    pub = robust["public"][d]
    check("robust", f"{NAME[d]} u3 F1", f1, pub["f1"], 3)
    check("robust", f"{NAME[d]} u3 aware", aw, pub["aware"], 1)
    if dfa is None:
        check("robust", f"{NAME[d]} u3 not protected", 0, int(pub["win_rule"]["protected"]), 0)
    else:
        check("robust", f"{NAME[d]} u3 dF1", dfa, pub["win_rule"]["f1_diff"], 3)

# ---------------------------------------------------------------- Table bases
BASES = {  # level: {base: (F1, recovery)}
    ("paysim", "0.50"): ((0.682, 49.3), (0.722, 50.4), (0.715, 49.9), (0.672, 43.9)),
    ("paysim", "0.60"): ((0.656, 47.0), (0.664, 43.3), (0.643, 41.3), (0.608, 45.6)),
    ("baf", "0.50"): ((0.198, 41.0), (0.199, 45.1), (0.204, 44.7), (0.210, 42.7)),
    ("baf", "0.60"): ((0.210, 39.4), (0.208, 40.6), (0.199, 37.2), (0.138, 40.5)),
    ("ieee_cis", "0.50"): ((0.237, 51.1), (0.231, 57.1), (0.235, 61.1), (0.222, 60.0)),
    ("ieee_cis", "0.60"): ((0.196, 50.0), (0.213, 52.5), (0.195, 51.4), (0.165, 49.9)),
}
for (d, lv), cells in BASES.items():
    arms = (f"digitrr_b2_dna{lv}", f"dnamut_r3_p{lv}", f"digitrr_b16_dna{lv}", f"digitrr_b256_dna{lv}")
    for base, arm, (f1, rec) in zip(("2", "4", "16", "256"), arms, cells):
        cell = robust["bases"][d][f"p{lv}"][arm]
        folder = pt.fin_util(d, arm)
        f1v = f1_seeds(folder, pt.SEEDS).mean() if folder.exists() else cell["f1"]
        assert abs(f1v - cell["f1"]) < 1e-12, f"bases summary F1 differs: {d} {arm}"
        check("bases", f"{NAME[d]} p={lv} base {base} F1", f1, f1v, 3)
        check("bases", f"{NAME[d]} p={lv} base {base} recovery", rec, cell["tableak_decoder"][0], 1)

# ---------------------------------------------------------------- RQ3 text (rq3prot_summary.json)
RQ3 = {"paysim_K3": -0.025, "paysim_K10": 0.027, "paysim_K20": 0.004, "baf_K3": -0.011,
       "ieee_cis_K3": -0.064, "ieee_cis_K10": -0.025, "ieee_cis_K20": -0.011}
rq3 = load(R / "rq3prot_summary.json")["rows"]
for k, v in RQ3.items():
    check("rq3-text", f"{k} F1 difference", v, rq3[k]["diff"], 3)
check("rq3-text", "baf_K3 p", 0.19, rq3["baf_K3"]["p"], 2)
check("rq3-text", "paysim_K20 p", 0.64, rq3["paysim_K20"]["p"], 2)
check("rq3-text", "paysim_K10 p < 0.001", 1, int(rq3["paysim_K10"]["p"] < 0.001), 0)
check("rq3-text", "BAF ties at every K (p >= 0.19)", 1,
      int(all(rq3[f"baf_K{k}"]["p"] >= 0.185 for k in (3, 10, 20))), 0)

# ---------------------------------------------------------------- report
bad = [r for r in results if not r[4]]
current = None
for table, label, thesis, value, ok in results:
    if table != current:
        print(f"\n== {table}")
        current = table
    shown = "missing" if value is None else f"{value:.6g}"
    print(f"  {'OK      ' if ok else 'MISMATCH'} {label:52s} thesis {thesis:<10g} recomputed {shown}")
print(f"\n{len(results) - len(bad)} / {len(results)} cells match the thesis.")
sys.exit(1 if bad else 0)
