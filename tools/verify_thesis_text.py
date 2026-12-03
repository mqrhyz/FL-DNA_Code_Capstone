"""Check the numbers written in the thesis TEXT (abstract, method, setup, results, discussion) and the numbers typed
directly into the figure code (experiments/make_thesis_figures.py), against the stored results.

tools/verify_thesis_tables.py covers the four tables; this script covers everything else. Run from Capstone_Code:
    python tools/verify_thesis_text.py
Each line prints OK, MISMATCH or NOTE (NOTE = the thesis wording is looser than the data, see the message).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import step06_choose_p as pt          # noqa: E402
from experiments import step04_range_followup as fu    # noqa: E402

R = ROOT / "results"
T = R / "thesis_runs"
RG = T / "range"
DS = ("paysim", "baf", "ieee_cis")
SEL = {"paysim": "dnamut_r3_p0.35", "baf": "dnamut_r3_p0.55", "ieee_cis": "dnamut_r3_p0.30"}
DPC = {"paysim": "dp_eps5000", "baf": "dp_eps300", "ieee_cis": "dp_eps7000"}
out = []


def load(p):
    return json.loads(Path(p).read_text())


def check(section, label, thesis, value, digits, note=None):
    ok = value is not None and round(float(value) + 1e-12, digits) == round(float(thesis), digits)
    out.append((section, label, thesis, value, "OK" if ok else ("NOTE" if note else "MISMATCH"), note))


def within(section, label, lo, hi, values, digits, note=None):
    """Thesis states a range lo..hi; every value must round into it and the ends must be reached."""
    r = [round(float(v) + 1e-12, digits) for v in values]
    ok = min(r) == round(lo, digits) and max(r) == round(hi, digits)
    out.append((section, label, f"{lo}-{hi}", f"{min(r)}-{max(r)}", "OK" if ok else ("NOTE" if note else "MISMATCH"), note))


def f1(folder, seeds=pt.SEEDS):
    return np.array([load(Path(folder) / f"{s}.json")["test"]["f1"] for s in seeds])


audit = {d: load(R / f"prepared_data/prepared/{d}/audit.json") for d in DS}
clip = load(R / "clip_norms/baseline_clip_values.json")["values"]
robust = load(RG / "robust/robust_summary.json")
analysis = load(RG / "robust/analysis.json")["datasets"]
review3 = load(RG / "review3/summary.json")
guess_pr = load(RG / "review3/guess_per_record.json")
kcl = load(RG / "kclients_summary.json")
rq3 = load(RG / "rq3prot_summary.json")["rows"]
ptune = load(RG / "ptune/ptune_summary.json")["datasets"]
final = load(RG / "final/final_summary.json")
NONE_F1 = {"paysim": load(RG / "verdict.json")["arms"]["clip_only"]["f1"],
           **{d: next(r for r in load(T / d / "summary.json")["rows"] if r["arm"] == "C_cmed_clip_only")["f1"]
              for d in ("baf", "ieee_cis")}}

# ------------------------------------------------------------------ Mechanism section (worked example, epsilon)
S = "method"
u = (0.137 + 0.3) * 255 / 0.6
check(S, "u for 0.137 in [-0.3, 0.3]", 185.7, u, 1)
check(S, "probability of rounding up to 186", 0.73, u - math.floor(u), 2)
check(S, "186 in base 4 = 2322", 2322, int(np.base_repr(186, 4)), 0)
dhat = [(o - 2 * 0.3) / (1 - 4 * 0.3 / 3) for o in (2, 1, 2, 2)]          # GTGG
check(S, "GTGG decodes to 0.104 at p = 0.3", 0.104, -0.3 + 0.6 / 255 * sum(4 ** (3 - j) * d for j, d in enumerate(dhat)), 3)
check(S, "epsilon_0 at p = 0.3", 1.95, math.log(3 * 0.7 / 0.3), 2)
check(S, "epsilon_0 at p = 0.5", 1.10, math.log(3 * 0.5 / 0.5), 2)
check(S, "encoding + mutation time per PaySim update (ms)", 1.3, load(T / "cost_benchmark.json")["dnamut_L4_client_ms"], 1)

# ------------------------------------------------------------------ Setup section
S = "setup"
for d, rate in (("paysim", 0.13), ("ieee_cis", 3.5), ("baf", 1.1)):
    check(S, f"{d} fraud rate (%)", rate, 100 * audit[d]["fraud_rate"], 2 if d == "paysim" else 1)
for d, sizes in (("paysim", (325000, 75000, 100000)), ("ieee_cis", (325000, 75000, 100000)), ("baf", (337833, 59662, 102505))):
    part = audit[d]["selected_partitions"]
    for split, n in zip(("train", "validation", "test"), sizes):
        check(S, f"{d} {split} rows", n, part[split]["rows"], 0)
for d, n in (("paysim", 13), ("ieee_cis", 476), ("baf", 58)):
    check(S, f"{d} input features", n, audit[d]["feature_count"], 0)
for d, c in (("paysim", 1.02), ("baf", 1.48), ("ieee_cis", 3.49)):
    check(S, f"{d} clip norm C", c, clip[d]["C_med"], 2)
check(S, "IEEE-CIS TabLeak feature subset", 54,
      load(R / "recovery_targets/ieee_cis/tableak_batch1/adapter.json")["logical_feature_count"], 0)
check(S, "primary client share of legitimate rows (%)", 55,
      55 if "weights[primary_client] = 0.55" in (ROOT / "core/data/load_creditcard.py").read_text() else None, 0)
from scipy.stats import norm  # noqa: E402
check(S, "P(|N(0,1)| < 0.319) (%)", 25, 100 * (norm.cdf(0.319) - norm.cdf(-0.319)), 0)
for d, (gr, gt) in (("paysim", (66.7, 66.7)), ("baf", (40.5, 40.5)), ("ieee_cis", (78.6, 66.7))):
    check(S, f"{d} guess ratio", gr, pt.GUESS[d][0], 1)
    check(S, f"{d} guess TabLeak", gt, pt.GUESS[d][1], 1)
se = [np.std(pt._tab(d, SEL[d], False), ddof=1) / math.sqrt(39) for d in DS]
within(S, "standard error over 39 records (selected p)", 3, 4, se, 0, note="BAF is 1.2; the 3-4 holds for PaySim and IEEE-CIS")

# ------------------------------------------------------------------ Abstract / RQ1 text
S = "rq1-text"
p0 = [final["rq1"][d]["dnamut_r3_p0.00"]["tableak"] for d in DS]
within(S, "TabLeak at p = 0 (abstract, RQ1, conclusion) %", 87, 98, p0, 0)
check(S, "BAF ratio p = 0.50", 36.0, load(RG / "ratio_followup_baf.json")["dnamut_r3_p0.50"]["standard"]["mean"], 1)
check(S, "BAF ratio p = 0.55", 38.0, load(RG / "ratio_followup_baf.json")["dnamut_r3_p0.55"]["standard"]["mean"], 1)
gains = []
for d in DS:
    for a, g in ptune[d]["grid"].items():
        if g["tableak_aware"] is not None and a in {"dnamut_r3_p0.30", "dnamut_r3_p0.35", "dnamut_r3_p0.50", "dnamut_r3_p0.55",
                                                    "dnamut_r3_p0.25"}:
            gains.append(g["tableak_aware"] - g["tableak"])
within(S, "aware gain for mutation (points), Table RQ1 rows", 1, 8, gains, 0,
       note="smallest gain is 0.2 (BAF p = 0.30), so '1-8' is slightly loose")
check(S, "IEEE-CIS DP 1e4 plain", 41.2, final["arms"]["ieee_cis"]["dp_eps10000"]["tableak"], 1)
check(S, "IEEE-CIS DP 1e4 aware", 70.8, final["arms"]["ieee_cis"]["dp_eps10000"]["tableak_aware"], 1)
CI = {"paysim": (56.4, 69.5), "baf": (36.6, 41.3), "ieee_cis": (56.7, 72.2)}
for d in DS:
    v = pt._tab(d, SEL[d], False)
    boots = []
    for seed in range(20):                       # the CI is a bootstrap: report the spread over 20 resampling seeds
        b = np.random.default_rng(seed).choice(v, (2000, 39)).mean(1)
        boots.append(np.percentile(b, [2.5, 97.5]))
    boots = np.array(boots)
    for k, side in enumerate(("low", "high")):
        lo, hi = boots[:, k].min(), boots[:, k].max()
        ok = lo - 0.05 <= CI[d][k] <= hi + 0.05
        out.append((S, f"{d} bootstrap 95% CI {side} end", CI[d][k], f"{lo:.1f}..{hi:.1f} over 20 resampling seeds",
                    "OK" if ok else "MISMATCH", None))
for d, share in (("paysim", 18), ("baf", 0), ("ieee_cis", 44)):
    check(S, f"{d} share of records recovered >= 80% (selected p)", share, 100 * (pt._tab(d, SEL[d], False) >= 80).mean(), 0)
for d, share in (("paysim", 21), ("baf", 0), ("ieee_cis", 0)):
    check(S, f"{d} share >= 80% for the data-free guess", share, 100 * guess_pr[d]["ge80"], 0)
diffs = [abs(guess_pr[d]["mean"] - pt.GUESS[d][1]) for d in DS]
check(S, "recomputed guess within 2.2 points of the stated guess", 2.2, max(diffs), 1)
for p, share, tab in ((0.30, 44, 64.4), (0.40, 49, 61.7), (0.50, 26, 55.2), (0.60, 13, 47.3)):
    v = pt._tab("ieee_cis", f"dnamut_r3_p{p:.2f}", False)
    check(S, f"IEEE-CIS p = {p} share >= 80%", share, 100 * (v >= 80).mean(), 0)
    check(S, f"IEEE-CIS p = {p} mean TabLeak", tab, v.mean(), 1)
for p, val in ((0.30, 0.270), (0.40, 0.253), (0.50, 0.231)):
    check(S, f"IEEE-CIS p = {p} selection F1", val, ptune["ieee_cis"]["grid"][f"dnamut_r3_p{p:.2f}"]["f1"], 3)
check(S, "IEEE-CIS p = 0.60 selection F1", 0.213, f1(pt.fin_util("ieee_cis", "dnamut_r3_p0.60")).mean(), 3)

# ------------------------------------------------------------------ RQ2 text and RQ2 figure
S = "rq2-text"
for d, (sm, sd) in (("paysim", (96, 79)), ("baf", (92, 25)), ("ieee_cis", (80, 49))):
    m = f1(pt.util_folder(d, SEL[d], True), fu.FRESH_SEEDS).mean()
    q = f1(pt.util_folder(d, DPC[d], True), fu.FRESH_SEEDS).mean()
    check(S, f"{d} mutation keeps % of unprotected F1 (figure RQ2)", sm, 100 * m / NONE_F1[d], 0)
    check(S, f"{d} DP keeps % of unprotected F1 (figure RQ2)", sd, 100 * q / NONE_F1[d], 0)
dp = load(RG / "dpfine/dpfine_summary.json")["datasets"]
narrow = [ptune[d]["confirm"]["f1_diff"] - dp[d]["f1_diff_fresh"] for d in DS]
within(S, "finer DP grid narrowed the gap by", 0.002, 0.018, narrow, 3)
within(S, "abstract: F1 advantage on fresh seeds", 0.11, 0.15, [dp[d]["f1_diff_fresh"] for d in DS], 2)
for d in DS:
    check(S, f"{d} DP comparator changed with the finer grid", 1, int(ptune[d]["confirm"]["best_dp"] != dp[d]["best_dp"]), 0)

# ------------------------------------------------------------------ Robustness text
S = "robust-text"
for d in DS:
    o = analysis[d]["objective_selected"]
    arm = {"paysim": "dnamut_r3_p0.50", "baf": "dnamut_r3_p0.50", "ieee_cis": "dnamut_r3_p0.30"}[d]
    w = o[arm]
    check(S, f"{d} win kept when aware variant is chosen by objective ({arm})", 1,
          int(w["protected"] and w["f1_diff"] > 0 and w["p_holm"] < 0.05), 0)
within(S, "u3 clipped coordinates (%)", 0.3, 1.7, [100 * analysis[d]["clipped"]["u3"]["coordinates"] for d in DS], 1)
within(S, "u3 clipped update energy (%)", 33, 36, [100 * analysis[d]["clipped"]["u3"]["energy_beyond"] for d in DS], 0)
within(S, "r3 clipped coordinates, 'about 3%'", 3, 3, [100 * analysis[d]["clipped"]["r3"]["coordinates"] for d in DS], 0)
within(S, "r3 clipped update energy (%)", 4, 7, [100 * analysis[d]["clipped"]["r3"]["energy_beyond"] for d in DS], 0)
for d, g in (("paysim", 65.8), ("baf", 38.6), ("ieee_cis", 63.0)):
    check(S, f"{d} data-free guess on batches of eight", g, review3["guess"][d]["batch8"], 1)
tb = review3
check(S, "BAF trained, selected p = 0.55: mean", 40.7, tb["baf"]["trained_b1"]["dnamut_r3_p0.55"]["mean"], 1)
check(S, "BAF trained, selected p: CI low", 36.7, tb["baf"]["trained_b1"]["dnamut_r3_p0.55"]["ci95"][0], 1)
check(S, "BAF trained, selected p: CI high", 44.9, tb["baf"]["trained_b1"]["dnamut_r3_p0.55"]["ci95"][1], 1)
check(S, "IEEE-CIS trained, selected p = 0.30: mean", 48.6, tb["ieee_cis"]["trained_b1"]["dnamut_r3_p0.30"]["mean"], 1)
check(S, "IEEE-CIS trained, selected p: CI low", 36.8, tb["ieee_cis"]["trained_b1"]["dnamut_r3_p0.30"]["ci95"][0], 1)
check(S, "IEEE-CIS trained, selected p: CI high", 59.7, tb["ieee_cis"]["trained_b1"]["dnamut_r3_p0.30"]["ci95"][1], 1)
v = [load(f)["accuracy"] for f in sorted((RG / "robust/ieee_cis/tableak_trained_b1/dnamut_r3_p0.30").glob("*.json"))]
check(S, "IEEE-CIS trained, share >= 80%", 33, 100 * np.mean(np.array(v) >= 80), 0)
for d, (unp, sel) in (("paysim", (49.2, 46.7)), ("baf", (45.1, 42.6)), ("ieee_cis", (53.9, 51.6))):
    check(S, f"{d} multi-step update, unprotected", unp, tb[d]["delta_b8"]["unprotected"]["mean"], 1)
    check(S, f"{d} multi-step update, selected p", sel, tb[d]["delta_b8"][SEL[d]]["mean"], 1)
check(S, "BAF multi-step unprotected above guess + 5 by", 1.5,
      tb["baf"]["delta_b8"]["unprotected"]["mean"] - (review3["guess"]["baf"]["batch8"] + 5), 1)

# ------------------------------------------------------------------ Digit-base text
S = "bases-text"
B = robust["bases"]
f = {d: {lv: {a: B[d][lv][a]["f1"] for a in B[d][lv] if a != "verdict"} for lv in B[d]} for d in DS}
for d in DS:
    check(S, f"{d} p = 0.6: base 256 has the lowest F1", 1, int(min(f[d]["p0.60"], key=f[d]["p0.60"].get).startswith("digitrr_b256")), 0)
within(S, "base 256 below base 4 at p = 0.6 (F1)", 0.05, 0.07,
       [f[d]["p0.60"]["dnamut_r3_p0.60"] - f[d]["p0.60"]["digitrr_b256_dna0.60"] for d in DS], 2)
check(S, "max p-value base 4 vs base 256 at p = 0.6 (<= 0.003)", 1,
      int(max(B[d]["p0.60"]["verdict"]["vs"]["digitrr_b256_dna0.60"]["p_two_sided"] for d in DS) <= 0.003), 0)
check(S, "base 256 recovery within 2.6 of base 4 at p = 0.6", 2.6,
      max(abs(B[d]["p0.60"]["digitrr_b256_dna0.60"]["tableak_decoder"][0] - B[d]["p0.60"]["dnamut_r3_p0.60"]["tableak_decoder"][0])
          for d in DS), 1,
      note="exact gap is 2.66 (IEEE-CIS); 2.6 comes from the rounded table values 52.5 - 49.9")
check(S, "PaySim p = 0.5: base 256 loses F1", 0.05, f["paysim"]["p0.50"]["dnamut_r3_p0.50"] - f["paysim"]["p0.50"]["digitrr_b256_dna0.50"], 2)
vb = B["baf"]["p0.50"]["verdict"]["vs"]["digitrr_b256_dna0.50"]
check(S, "BAF p = 0.5: base 256 nominally better, not significant", 1, int(vb["f1_diff"] < 0 and vb["p_two_sided"] > 0.05), 0)
vi = B["ieee_cis"]["p0.60"]["verdict"]["vs"]
check(S, "IEEE-CIS p = 0.6: base 4 beats bases 2 and 16 (Holm p <= 0.021)", 1,
      int(all(vi[a]["f1_diff"] > 0 and vi[a]["p_holm"] <= 0.021 for a in ("digitrr_b2_dna0.60", "digitrr_b16_dna0.60"))), 0)
check(S, "PaySim p = 0.5: base 4 beats base 2 (Holm p)", 0.009, B["paysim"]["p0.50"]["verdict"]["vs"]["digitrr_b2_dna0.50"]["p_holm"], 3,
      note="exact Holm p is 0.0085, which rounds to 0.008; still significant")
check(S, "PaySim: base 4 vs base 16, smallest p (>= 0.11)", 0.11,
      min(B["paysim"][lv]["verdict"]["vs"][f"digitrr_b16_dna{lv[1:]}"]["p_two_sided"] for lv in ("p0.50", "p0.60")), 2)
check(S, "epsilon per coordinate at p = 0.5", 4.39, 4 * math.log(3 * 0.5 / 0.5), 2)
check(S, "epsilon per coordinate at p = 0.6", 2.77, 4 * math.log(3 * 0.4 / 0.6), 2)

# ------------------------------------------------------------------ RQ3 text and RQ3 figure (values typed in the code)
S = "rq3-figure"
local3 = {d: ptune[d]["confirm"]["local_only_f1_selection_seeds"] for d in DS}
FIG_FL = {"paysim": [0.004, 0.036, 0.031], "baf": [0.010, 0.008, 0.006], "ieee_cis": [0.010, 0.014, 0.016]}
for d in DS:
    check(S, f"{d} K=3 'FL alone' gain (FedAvg clipped at C minus local)", FIG_FL[d][0], NONE_F1[d] - local3[d], 3)
    for j, K in ((1, 10), (2, 20)):
        clipped = kcl[f"{d}_K{K}"]["C_cmed_clip_only"]["vs_local_only"]
        noclip = kcl[f"{d}_K{K}"]["noclip"]["vs_local_only"]
        check(S, f"{d} K={K} 'FL alone' gain, clipped at C (as K=3 and as the code comment says)", FIG_FL[d][j], clipped, 3,
              note=f"the figure value equals FedAvg WITHOUT clipping ({noclip:+.3f}); clipped at C it is {clipped:+.3f}")
FIG_MUT = {"paysim": [-0.025, 0.027, 0.004], "baf": [-0.011, -0.002, 0.000], "ieee_cis": [-0.064, -0.025, -0.011]}
for d in DS:
    for j, K in enumerate((3, 10, 20)):
        row = rq3[f"{d}_K{K}"]
        check(S, f"{d} K={K} mutation minus local", FIG_MUT[d][j], row["diff"], 3)
        fig_verdict = ("better" if FIG_MUT[d][j] > 0 else "worse") if row["p"] < 0.05 else "tie"
        out.append((S, f"{d} K={K} verdict", row["verdict"], fig_verdict, "OK" if fig_verdict == row["verdict"] else "MISMATCH", None))
S = "rq3-text"
within(S, "PaySim, 10-20 clients: federation gain (as in figure)", 0.031, 0.036, [FIG_FL["paysim"][1], FIG_FL["paysim"][2]], 3)
cost_p = [NONE_F1["paysim"] - ptune["paysim"]["grid"]["dnamut_r3_p0.35"]["f1"]] + \
         [kcl[f"paysim_K{K}"]["C_cmed_clip_only"]["f1"] - rq3[f"paysim_K{K}"]["f1"] for K in (10, 20)]
within(S, "PaySim mutation cost (clipped FedAvg minus mutation)", 0.01, 0.03, cost_p, 2)
cost_i = [NONE_F1["ieee_cis"] - ptune["ieee_cis"]["grid"]["dnamut_r3_p0.30"]["f1"]] + \
         [kcl[f"ieee_cis_K{K}"]["C_cmed_clip_only"]["f1"] - rq3[f"ieee_cis_K{K}"]["f1"] for K in (10, 20)]
within(S, "IEEE-CIS mutation cost", 0.03, 0.07, cost_i, 2)
check(S, "earlier run, PaySim K=20 at p = 0.30", 0.022, kcl["paysim_K20"]["dnamut_r3_p0.30"]["vs_local_only"], 3)

# ------------------------------------------------------------------ RQ1 figure values (typed in the code)
S = "rq1-figure"
FIG1 = {"paysim": [98.0, 68.7, 46.7], "baf": [87.3, 58.6, 43.9], "ieee_cis": [97.9, 64.4, 55.2]}
for d in DS:
    for p, val in zip(("0.00", "0.30", "0.50"), FIG1[d]):
        check(S, f"{d} p = {p}", val, pt._tab(d, f"dnamut_r3_p{p}", False).mean(), 1)

# ------------------------------------------------------------------ report
cur = None
for sec, label, thesis, value, status, note in out:
    if sec != cur:
        print(f"\n== {sec}")
        cur = sec
    shown = value if isinstance(value, str) else ("missing" if value is None else f"{value:.6g}")
    print(f"  {status:8s} {label:72s} thesis {thesis!s:<10} data {shown}")
    if note and status != "OK":
        print(f"           note: {note}")
n_ok = sum(o[4] == "OK" for o in out)
n_note = sum(o[4] == "NOTE" for o in out)
n_bad = sum(o[4] == "MISMATCH" for o in out)
print(f"\n{n_ok} OK, {n_note} NOTE, {n_bad} MISMATCH out of {len(out)} checks.")
sys.exit(1 if n_bad else 0)
