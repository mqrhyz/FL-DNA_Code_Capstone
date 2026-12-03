"""Follow-up to step03_range_vs_dp.py (outcome A: dnamut_r3_p0.30 beat DP under both estimators on PaySim).

Checks, all at C = C_med of each dataset (criteria written to range/criteria_followup.json before any job runs):
  frontier  fill the DP grid between eps 1000 and 1e6 (3000, 1e4, 3e4, 1e5) on PaySim: utility + TabLeak
  sideinfo  dnamut_q3_p0.30: the per-tensor range rounded up to a power of two (side information = an exponent)
  ratio     standard ratio and least-squares ratio (all first-layer rows) on the same noisy payload, every arm
  fresh     11 fresh seeds for r3_p0.30, every DP arm, local-only and no-clip FedAvg
  kclients  K = 10 and 20 clients on PaySim
  datasets  BAF and IEEE-CIS: r3/r5 mutation arms and the DP grid (utility + TabLeak + ratio)
  verdict   apply the criteria, write range/verdict_followup.json
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.step01_paysim_core import OUT, SEEDS, train_job, tableak_job, protect_joint, write  # noqa: E402

RANGE_OUT = OUT / "range"
C_MED = {d: v["C_med"] for d, v in json.loads(
    (ROOT / "results/clip_norms/baseline_clip_values.json").read_text())["values"].items()}
FRESH_SEEDS = list(range(321100, 321111))
KS = (10, 20)
GUESS = {"paysim": (66.7, 66.7), "baf": (40.5, 40.5), "ieee_cis": (78.6, 66.7)}   # data-free guess (ratio, TabLeak)
PRIMARY = "dnamut_r3_p0.30"

RANGE_MUT = [(f"dnamut_r{k}_p{p:.2f}", f"mutr{k}", p) for k in (2, 3, 5) for p in (0.1, 0.3, 0.5)]
SIDEINFO = [("dnamut_q3_p0.30", "mutq3", 0.3)]
DP_EPS = (10, 1000, 3000, 10000, 30000, 100000, 1000000)
DP = [(f"dp_eps{e}", "dp", e) for e in DP_EPS]
NEW_DP = [a for a in DP if a[2] in (3000, 10000, 30000, 100000)]
CONTROLS = [("noclip", "clip", 0.0), ("local_only", "local", 0.0)]   # noclip = FedAvg through the same pipeline, C = 1e9
DATASET_MUT = [a for a in RANGE_MUT if a[0] in ("dnamut_r3_p0.30", "dnamut_r3_p0.50", "dnamut_r5_p0.30")]
DATASET_DP = [a for a in DP if a[2] in (1000, 10000, 100000, 1000000)]   # eps 10 at C_med already exists
DATASET_TABLEAK = DATASET_MUT + [a for a in DATASET_DP if a[2] != 1000000]
K_ARMS = CONTROLS + [("C_cmed_clip_only", "clip", 0.0), (PRIMARY, "mutr3", 0.3)] + \
         [a for a in DP if a[2] in (1000, 10000, 100000)]

CRITERIA = {
    "written_before_runs": True,
    "primary_arm": PRIMARY,
    "ratio_estimator": "per arm, the worse (higher) mean of the standard ratio and the least-squares ratio on the same payload",
    "protection": "mean ratio and mean TabLeak recovery <= data-free guess + 5 (paysim 66.7/66.7, baf 40.5/40.5, "
                  "ieee_cis 78.6/66.7)",
    "win_rule": "as step03_range_vs_dp: X wins under E if mean F1 > best DP arm with recovery under E <= X's, paired t-test, "
                "Holm over the mutation arms of that dataset, p < 0.05; DP grid eps 10, 1000, 3000, 1e4, 3e4, 1e5, 1e6 "
                "on PaySim, eps 10, 1000, 1e4, 1e5 (+1e6 for ratio) on BAF/IEEE",
    "confirmed_paysim": "PRIMARY wins under both estimators against the filled grid on the original seeds AND, on 11 fresh "
                        "seeds, its F1 exceeds each of those two best DP arms (paired t-test, p < 0.05 each)",
    "sideinfo_ok": "dnamut_q3_p0.30 is protected and wins under both estimators (same rule); F1 vs PRIMARY reported",
    "generalizes": "per dataset: some DATASET_MUT arm wins under both estimators",
    "vs_local_only": "reported for every protected arm (paired t-test against local_only, same seeds); not a pass/fail "
                     "condition, but an arm below local-only is not a reason to federate",
    "kclients": "reported only: F1 of each arm at K = 10, 20 and its paired difference to local-only",
}


def pool(jobs, label, workers):
    print(f"{label}: {len(jobs)} to run", flush=True)
    if not jobs:
        return
    start = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        futures = {ex.submit(fn, *args): (key, failure) for key, fn, args, failure in jobs}
        for n, future in enumerate(as_completed(futures), 1):
            key, failure = futures[future]
            try:
                r = future.result()
                print(f"[{n}/{len(jobs)}] {key}: {r.get('f1', r.get('accuracy', 'skip'))} ({(time.time() - start) / 60:.1f} min)", flush=True)
            except Exception:
                write(failure, {"traceback": traceback.format_exc()})
                print(f"[{n}/{len(jobs)}] FAILED {key}", flush=True)


def utility_jobs(arms, seeds, folder, dataset, c, k=3):
    jobs = []
    for name, mode, p in arms:
        cc = 1e9 if name == "noclip" else c
        for s in seeds:
            path = folder / name / f"{s}.json"
            if not path.exists():
                jobs.append((f"{dataset} K{k} {name} seed {s}", train_job, (mode, p, s, str(path), cc, dataset, k),
                             path.with_suffix(".failure.json")))
    return jobs


def tableak_dir(dataset):
    return (OUT if dataset == "paysim" else OUT / dataset) / "tableak"


def tableak_jobs(arms, dataset, c):
    jobs = []
    for name, _, _ in arms:
        for i in range(39):
            out = tableak_dir(dataset) / name / f"target_{i:03d}.json"
            if not out.exists():
                jobs.append((f"{dataset} {name} target {i}", tableak_job, (name, i, dataset, c), out.with_suffix(".failure.json")))
    return jobs


def frontier(workers):
    c = C_MED["paysim"]
    # Utility and TabLeak run in separate pools: a worker that imported the project's `models` package for training
    # breaks TabLeak's own `from models import MetaMonkey`.
    pool(utility_jobs(NEW_DP, SEEDS, RANGE_OUT / "utility", "paysim", c), "frontier utility", workers)
    pool(tableak_jobs(NEW_DP, "paysim", c), "frontier tableak", workers)


def sideinfo(workers):
    c = C_MED["paysim"]
    pool(utility_jobs(SIDEINFO, SEEDS, RANGE_OUT / "utility", "paysim", c), "sideinfo utility", workers)
    pool(tableak_jobs(SIDEINFO, "paysim", c), "sideinfo tableak", workers)


def fresh(workers):
    arms = CONTROLS + [(PRIMARY, "mutr3", 0.3)] + DP
    pool(utility_jobs(arms, FRESH_SEEDS, RANGE_OUT / "fresh", "paysim", C_MED["paysim"]), "fresh", workers)


def kclients(workers):
    jobs = []
    for k in KS:
        jobs += utility_jobs(K_ARMS, SEEDS, RANGE_OUT / f"k{k}", "paysim", C_MED["paysim"], k)
    pool(jobs, "kclients", workers)


def kdatasets(workers):
    """K = 10, 20 on BAF and IEEE-CIS (utility only; per-update recovery does not depend on K)."""
    jobs = []
    for d in ("baf", "ieee_cis"):
        for k in KS:
            jobs += utility_jobs(K_ARMS, SEEDS, OUT / d / "range" / f"k{k}", d, C_MED[d], k)
    pool(jobs, "kdatasets", workers)


def ksummary(_workers=None):
    from scipy import stats
    doc = {}
    for d in ("paysim", "baf", "ieee_cis"):
        for k in KS:
            folder = RANGE_OUT / f"k{k}" if d == "paysim" else OUT / d / "range" / f"k{k}"
            f1s = {n: np.array([json.loads((folder / n / f"{s}.json").read_text())["test"]["f1"] for s in SEEDS])
                   for n, *_ in K_ARMS}
            rows = {}
            for n, f in f1s.items():
                diff = f - f1s["local_only"]
                rows[n] = {"f1": float(f.mean()), "vs_local_only": float(diff.mean()),
                           "p_two_sided": None if n == "local_only" else float(stats.ttest_1samp(diff, 0).pvalue)}
            doc[f"{d}_K{k}"] = rows
            print(f"== {d} K={k}")
            for n, r in rows.items():
                print(f"  {n:<18} F1 {r['f1']:.3f}  vs local {r['vs_local_only']:+.3f}  p {r['p_two_sided']}")
    write(RANGE_OUT / "kclients_summary.json", doc)


def datasets(workers):
    jobs = []
    for d in ("baf", "ieee_cis"):
        jobs += utility_jobs(DATASET_MUT + DATASET_DP, SEEDS, OUT / d / "range" / "utility", d, C_MED[d])
    pool(jobs, "datasets utility", workers)
    pool([j for d in ("baf", "ieee_cis") for j in tableak_jobs(DATASET_TABLEAK, d, C_MED[d])], "datasets tableak", workers)


def ls_ratio(weight, bias):
    """Least-squares record from every first-layer row: dW_j = db_j * x, so x = sum_j db_j dW_j / sum_j db_j^2."""
    w, b = np.asarray(weight, np.float64), np.asarray(bias, np.float64)
    denom = float(b @ b)
    if not np.isfinite(denom) or denom == 0:
        raise FloatingPointError("zero bias gradient")
    return torch.from_numpy(b @ w / denom).float().unsqueeze(0)


def ratio_rows(dataset, arms):
    """Standard and least-squares ratio recovery of the 39 ratio targets for each (name, mode, p) arm at C_med."""
    from core.recovery_setup import PreparedDataset, PREPARED, ratio_model, gradient, ratio_decode
    from core.recovery_setup import native
    from core.privacy.seed_manager import derive_seed
    c = C_MED[dataset]
    data = PreparedDataset(dataset, "ratio_batch1")
    targets = json.loads((ROOT / f"results/recovery_targets/{dataset}/targets.json").read_text())["source_ids"]["ratio_batch1"]["n39"]
    source = np.load(PREPARED / dataset / "train_source_ids.npy")
    mapping = {int(v): i for i, v in enumerate(source)}
    rows = {}
    for name, mode, p in arms:
        scores = {"standard": [], "least_squares": []}
        for index, ids in enumerate(targets):
            truth = data.Xtrain[[mapping[v] for v in ids]].clone()
            labels = data.ytrain[[mapping[v] for v in ids]].clone()
            raw, _ = gradient(ratio_model(data.num_features), data.de_standardize(truth), labels, ratio=True)
            if mode == "none":
                payload = list(raw.values())
            else:
                # Same noise draw as step03_range_vs_dp.ratio on PaySim (dataset added to the key elsewhere).
                key = (910336, "capstone-range-recovery", name, index) if dataset == "paysim" else \
                      (910336, "capstone-range-recovery", dataset, name, index)
                rng = np.random.default_rng(derive_seed(*key))
                payload = [torch.from_numpy(a) for a in protect_joint([g.numpy() for g in raw.values()], mode, p, rng, c)]
            visible = dict(zip(raw, payload))
            for est in scores:
                try:
                    record = ratio_decode(list(raw), payload)[0] if est == "standard" else \
                        ls_ratio(visible["network.0.weight"].numpy(), visible["network.0.bias"].numpy())
                    scores[est].append(native.measure(data, truth, (record - data.mean) / data.std)["accuracy_percent"])
                except (ValueError, FloatingPointError, ArithmeticError):
                    scores[est].append(None)
        rows[name] = {}
        for est, values in scores.items():
            valid = [s for s in values if s is not None]
            rows[name][est] = {"mean": float(np.mean(valid)) if valid else None,
                               "median": float(np.median(valid)) if valid else None, "n_valid": len(valid), "values": values}
        print(f"{dataset} ratio {name}: standard {rows[name]['standard']['mean']}  least-squares "
              f"{rows[name]['least_squares']['mean']}", flush=True)
    return rows


def ratio(_workers=None):
    plan = {"paysim": [("unprotected", "none", 0)] + RANGE_MUT + [("dnamut_r3_p0.00", "mutr3", 0.0)] + SIDEINFO + DP,
            "baf": [("unprotected", "none", 0)] + DATASET_MUT + DP[:1] + DATASET_DP,
            "ieee_cis": [("unprotected", "none", 0)] + DATASET_MUT + DP[:1] + DATASET_DP}
    for dataset, arms in plan.items():
        write(RANGE_OUT / f"ratio_followup_{dataset}.json", ratio_rows(dataset, arms))


def verdict(_workers=None):
    from scipy import stats

    def f1s(folder, seeds=SEEDS):
        return np.array([json.loads((folder / f"{s}.json").read_text())["test"]["f1"] for s in seeds])

    def tab(dataset, name):
        name = "C_cmed_dp_eps10" if name == "dp_eps10" else name   # eps 10 at C_med came from the C-sweep
        files = [tableak_dir(dataset) / name / f"target_{i:03d}.json" for i in range(39)]
        return float(np.mean([json.loads(f.read_text())["accuracy"] for f in files])) if all(f.exists() for f in files) else None

    def holm(raw):
        out, running = {}, 0.
        for i, (key, pv) in enumerate(sorted(raw.items(), key=lambda t: t[1])):
            running = max(running, min(1., (len(raw) - i) * pv))
            out[key] = running
        return out

    def assess(dataset, mut, dp, folders):
        rr = json.loads((RANGE_OUT / f"ratio_followup_{dataset}.json").read_text())
        g_ratio, g_tab = GUESS[dataset]
        arms = {}
        for name, *_ in mut + dp:
            ratio_worst = max(rr[name]["standard"]["mean"], rr[name]["least_squares"]["mean"])
            arms[name] = {"f1": f1s(folders(name)), "ratio": ratio_worst, "ratio_standard": rr[name]["standard"]["mean"],
                          "ratio_ls": rr[name]["least_squares"]["mean"], "tableak": tab(dataset, name)}
        dp_names = [n for n, *_ in dp]
        res, raw = {}, {"ratio": {}, "tableak": {}}
        for name, *_ in mut:
            x = arms[name]
            protected = x["tableak"] is not None and x["ratio"] <= g_ratio + 5 and x["tableak"] <= g_tab + 5
            r = {"protected": protected}
            for est in ("ratio", "tableak"):
                cands = [d for d in dp_names if arms[d][est] is not None and arms[d][est] <= x[est]] if protected else []
                if not cands:
                    r[est] = {"assessable": False}
                    continue
                best = max(cands, key=lambda d: arms[d]["f1"].mean())
                diff = x["f1"] - arms[best]["f1"]
                r[est] = {"assessable": True, "best_dp": best, "f1_diff": float(diff.mean()),
                          "p_two_sided": float(stats.ttest_1samp(diff, 0).pvalue)}
                raw[est][name] = r[est]["p_two_sided"]
            res[name] = r
        for est in raw:
            for name, ph in holm(raw[est]).items():
                res[name][est]["p_holm"] = ph
        for r in res.values():
            r["wins"] = [e for e in ("ratio", "tableak") if r[e].get("assessable") and r[e]["f1_diff"] > 0 and r[e]["p_holm"] < .05]
        table = {n: {"f1": float(a["f1"].mean()), **{k: a[k] for k in ("ratio", "ratio_standard", "ratio_ls", "tableak")}}
                 for n, a in arms.items()}
        return table, res, arms

    doc = {"criteria": json.loads((RANGE_OUT / "criteria_followup.json").read_text())}
    # PaySim, original seeds, filled grid.
    pf = lambda n: RANGE_OUT / "utility" / n if n != "dp_eps10" else OUT / "utility/C_cmed_dp_eps10"
    table, res, arms = assess("paysim", RANGE_MUT + SIDEINFO, DP, pf)
    local = f1s(OUT / "utility/local_only")
    for name, r in res.items():
        d = arms[name]["f1"] - local
        r["vs_local_only"] = {"f1_diff": float(d.mean()), "p_two_sided": float(stats.ttest_1samp(d, 0).pvalue)}
    primary = res[PRIMARY]
    fresh_tests = {}
    for est in ("ratio", "tableak"):
        if primary[est].get("assessable"):
            best = primary[est]["best_dp"]
            d = f1s(RANGE_OUT / "fresh" / PRIMARY, FRESH_SEEDS) - f1s(RANGE_OUT / "fresh" / best, FRESH_SEEDS)
            fresh_tests[est] = {"best_dp": best, "f1_diff": float(d.mean()), "p_two_sided": float(stats.ttest_1samp(d, 0).pvalue)}
    dl = f1s(RANGE_OUT / "fresh" / PRIMARY, FRESH_SEEDS) - f1s(RANGE_OUT / "fresh/local_only", FRESH_SEEDS)
    fresh_tests["vs_local_only"] = {"f1_diff": float(dl.mean()), "p_two_sided": float(stats.ttest_1samp(dl, 0).pvalue)}
    fresh_f1 = {n: float(f1s(RANGE_OUT / "fresh" / n, FRESH_SEEDS).mean())
                for n in [a[0] for a in CONTROLS + [(PRIMARY,)] + DP]}
    confirmed = set(primary["wins"]) == {"ratio", "tableak"} and all(
        fresh_tests[e]["f1_diff"] > 0 and fresh_tests[e]["p_two_sided"] < .05 for e in ("ratio", "tableak") if e in fresh_tests) \
        and len([e for e in ("ratio", "tableak") if e in fresh_tests]) == 2
    q = res["dnamut_q3_p0.30"]
    dq = arms["dnamut_q3_p0.30"]["f1"] - arms[PRIMARY]["f1"]
    doc["paysim"] = {"arms": table, "tests": res, "local_only_f1": float(local.mean()), "fresh_f1": fresh_f1,
                     "fresh_tests": fresh_tests, "confirmed": bool(confirmed),
                     "sideinfo": {"protected": q["protected"], "wins": q["wins"], "f1_diff_vs_primary": float(dq.mean()),
                                  "p_two_sided": float(stats.ttest_1samp(dq, 0).pvalue),
                                  "ok": q["protected"] and set(q["wins"]) == {"ratio", "tableak"}}}
    # BAF and IEEE-CIS.
    for d in ("baf", "ieee_cis"):
        df = lambda n, d=d: OUT / d / ("utility/C_cmed_dp_eps10" if n == "dp_eps10" else f"range/utility/{n}")
        t, r, a = assess(d, DATASET_MUT, DP[:1] + DATASET_DP, df)
        loc = f1s(OUT / d / "utility/local_only")
        for name in r:
            dd = a[name]["f1"] - loc
            r[name]["vs_local_only"] = {"f1_diff": float(dd.mean()), "p_two_sided": float(stats.ttest_1samp(dd, 0).pvalue)}
        doc[d] = {"arms": t, "tests": r, "local_only_f1": float(loc.mean()),
                  "generalizes": any(set(x["wins"]) == {"ratio", "tableak"} for x in r.values())}
    # K clients.
    doc["kclients"] = {}
    for k in KS:
        loc = f1s(RANGE_OUT / f"k{k}" / "local_only")
        rows = {}
        for name, *_ in K_ARMS:
            f = f1s(RANGE_OUT / f"k{k}" / name)
            d = f - loc
            rows[name] = {"f1": float(f.mean()), "vs_local_only": float(d.mean()),
                          "p_two_sided": float(stats.ttest_1samp(d, 0).pvalue) if name != "local_only" else None}
        doc["kclients"][f"K{k}"] = rows
    write(RANGE_OUT / "verdict_followup.json", doc)
    print(json.dumps({k: v for k, v in doc.items() if k != "criteria"}, indent=1, default=float)[:20000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["frontier", "sideinfo", "ratio", "fresh", "kclients", "datasets", "verdict"])
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    criteria_path = RANGE_OUT / "criteria_followup.json"
    if not criteria_path.exists():
        write(criteria_path, {**CRITERIA, "written_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    for step in a.steps:
        globals()[step](a.workers)
