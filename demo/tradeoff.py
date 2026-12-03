"""Privacy/utility trade-off of the thesis for all three datasets, read from the result files (nothing typed in):
- DNA mutation p grid: results/thesis_runs/range/ptune/ptune_summary.json (F1 on the selection seeds, recovery
  on the 39 fixed records, the selected p = smallest protected grid point);
- Gaussian DP epsilon grid and the confirmatory comparison on the 11 fresh seeds: dpfine/dpfine_summary.json
  (Table RQ2 of the thesis);
- unprotected recovery and the fixed-guess baselines: final/final_summary.json;
- the same comparison re-run and scored on test 2: results/test2/rerun/summary.json (step 3; its thesis-test differences
  equal dpfine's to the last digit).
Protected = ratio (standard and least squares) <= ratio guess + 5 and TabLeak (plain and aware) <= TabLeak guess + 5.
"""
import json
from functools import lru_cache

import demo_core as core

RANGE = core.ROOT / "results/thesis_runs/range"
NAMES = {"paysim": "PaySim", "baf": "BAF", "ieee_cis": "IEEE-CIS"}


def _j(p):
    return json.loads((RANGE / p).read_text())


def _rec(r):
    """Recovery the comparison uses: aware TabLeak (max of plain, James-Stein, posterior decoder) when it was run,
    else plain TabLeak (aware is only run where plain is already near the threshold)."""
    return r["tableak_aware"] if r.get("tableak_aware") is not None else r["tableak"]


@lru_cache(None)
def load():
    pt, dp, final = _j("ptune/ptune_summary.json"), _j("dpfine/dpfine_summary.json"), _j("final/final_summary.json")
    step3 = json.loads((core.ROOT / "results/test2/rerun/summary.json").read_text())
    out = []
    for key in ("paysim", "baf", "ieee_cis"):
        p, d, f = pt["datasets"][key], dp["datasets"][key], final["rq1"][key]
        ratio_guess, tl_guess = f["guess"]
        dna = sorted(({"p": r["p"], "f1": r["f1"], "tableak": r["tableak"], "aware": r.get("tableak_aware"),
                       "ratio": r["ratio"], "ratio_ls": r["ratio_ls"], "recovery": _rec(r), "protected": r["protected"],
                       "arm": arm} for arm, r in p["grid"].items()), key=lambda r: r["p"])
        dps = sorted(({"eps": int(arm[6:]), "f1": r["f1_selection"], "tableak": r["tableak"], "aware": r.get("tableak_aware"),
                       "recovery": _rec(r), "arm": arm} for arm, r in d["dp"].items()), key=lambda r: r["eps"])
        out.append({"key": key, "name": NAMES[key], "ratio_guess": ratio_guess, "tableak_guess": tl_guess,
                    "unprotected_recovery": f["unprotected"]["tableak"], "dna": dna, "dp": dps,
                    "selected": p["optimum"], "comparator": d["best_dp"],
                    "confirm": {"f1_diff": d["f1_diff_fresh"], "p_value": d["p_two_sided_fresh"], "wins": d["wins"],
                                "aware": d["aware_tableak"],
                                "f1_dna": step3[key]["arms"][p["optimum"]]["test_f1"]["mean"],
                                "f1_dp": step3[key]["arms"][d["best_dp"]]["test_f1"]["mean"],
                                "f1_local": step3[key]["arms"]["local_only"]["test_f1"]["mean"],
                                "f1_noclip": step3[key]["arms"]["noclip"]["test_f1"]["mean"],
                                "test2_diff": step3[key]["paired"]["dna_minus_dp_test2_f1"]["mean"],
                                "test2_p": step3[key]["paired"]["dna_minus_dp_test2_f1"]["p"]}})
        c = out[-1]["confirm"]
        assert abs(c["f1_dna"] - c["f1_dp"] - c["f1_diff"]) < 1e-9, key   # step 3 reproduces the thesis comparison
    return {"datasets": out, "sources": ["ptune/ptune_summary.json", "dpfine/dpfine_summary.json", "final/final_summary.json",
                                         "results/test2/rerun/summary.json"]}


if __name__ == "__main__":
    for d in load()["datasets"]:
        print(d["name"], d["selected"], d["comparator"], d["confirm"], "guess", d["ratio_guess"], d["tableak_guess"])
