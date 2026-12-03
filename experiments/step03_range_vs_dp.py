"""Direction 1 (PaySim): DNA mutation with a narrow per-tensor range (+-k RMS) versus the DP frontier at C_med.

The decision rule is written to criteria.json before any job runs (see CRITERIA). Steps: utility, ratio, tableak, verdict.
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
from experiments.step01_paysim_core import OUT, SEEDS, C_MED, train_job, tableak_job, protect_joint, write  # noqa: E402

RANGE_OUT = OUT / "range"
C = C_MED["C_med"]
MUT_ARMS = [(f"dnamut_r{k}_p{p:.2f}", f"mutr{k}", p) for k in (2, 3, 5) for p in (0.1, 0.3, 0.5)]
CONTROL_ARMS = [("dnamut_r3_p0.00", "mutr3", 0.0)]            # range clip + quantization only (utility and ratio only)
DP_ARMS = [("dp_eps1000", "dp", 1000), ("dp_eps1000000", "dp", 1000000)]
# Existing PaySim C_med results reused for the frontier: DP eps = 10 and clip-only (step01_paysim_core C-sweep).
EXISTING = {"dp_eps10": ("C_cmed_dp_eps10", "C_cmed_dp_eps10"), "clip_only": ("C_cmed_clip_only", None)}
GUESS = 66.7
CRITERIA = {
    "written_before_runs": True,
    "dataset": "paysim", "C": C, "seeds": SEEDS, "targets": "priority34c paysim ratio_batch1 / tableak_batch1 n39",
    "protection": f"an arm counts only if mean ratio recovery <= {GUESS + 5} and mean TabLeak recovery <= {GUESS + 5}",
    "comparators": "DP at C_med with eps 10, 1000, 1e6 (same pipeline, same seeds)",
    "win_under_estimator": ("for a protected mutation arm X and estimator E: the DP arms with mean recovery under E <= X's "
                            "are 'at least as private'; X wins under E if its mean F1 is higher than the best such DP arm "
                            "with a paired t-test p < 0.05 after Holm correction over the 9 mutation arms; if no DP arm is "
                            "at least as private, X is not assessable under E"),
    "outcome_A": "some arm wins under both estimators",
    "outcome_D": "no arm wins under both, but some arm wins under exactly one estimator",
    "outcome_C": "every assessable arm has F1 significantly lower (Holm p < 0.05) than its best at-least-as-private DP arm "
                 "under both estimators, or no arm is protected",
    "outcome_B": "otherwise (mutation arms lie on or near the DP frontier)",
    "follow_up": {"A": "fresh-seed confirmation + mechanism-aware recovery + BAF/IEEE + K=10 (ask user before running)",
                  "B": "stop direction 1", "C": "stop direction 1, report as negative result",
                  "D": "analyse estimator disagreement from existing data; layer-1 targeting only if the cause is clear"},
}


def pool(jobs, label, workers):
    print(f"{label}: {len(jobs)} to run", flush=True)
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


def utility(workers):
    jobs = []
    for name, mode, p in MUT_ARMS + CONTROL_ARMS + DP_ARMS:
        for s in SEEDS:
            path = RANGE_OUT / "utility" / name / f"{s}.json"
            if not path.exists():
                jobs.append((f"{name} seed {s}", train_job, (mode, p, s, str(path), C, "paysim"),
                             path.with_suffix(".failure.json")))
    pool(jobs, "utility", workers)


def tableak(workers):
    jobs = []
    for name, _, _ in MUT_ARMS + DP_ARMS:
        for i in range(39):
            if not (OUT / "tableak" / name / f"target_{i:03d}.json").exists():
                jobs.append((f"{name} target {i}", tableak_job, (name, i, "paysim", C),
                             OUT / "tableak" / name / f"target_{i:03d}.failure.json"))
    pool(jobs, "tableak", workers)


def ratio(_workers=None):
    from core.recovery_setup import PreparedDataset, PREPARED, ratio_model, gradient, ratio_decode
    from core.recovery_setup import native
    from core.privacy.seed_manager import derive_seed
    data = PreparedDataset("paysim", "ratio_batch1")
    targets = json.loads((ROOT / "results/recovery_targets/paysim/targets.json").read_text())["source_ids"]["ratio_batch1"]["n39"]
    source = np.load(PREPARED / "paysim" / "train_source_ids.npy")
    mapping = {int(v): i for i, v in enumerate(source)}
    rows = {}
    for name, mode, p in MUT_ARMS + CONTROL_ARMS + DP_ARMS:
        scores = []
        for index, ids in enumerate(targets):
            truth = data.Xtrain[[mapping[v] for v in ids]].clone()
            labels = data.ytrain[[mapping[v] for v in ids]].clone()
            raw, _ = gradient(ratio_model(data.num_features), data.de_standardize(truth), labels, ratio=True)
            rng = np.random.default_rng(derive_seed(910336, "capstone-range-recovery", name, index))
            payload = [torch.from_numpy(a) for a in protect_joint([g.numpy() for g in raw.values()], mode, p, rng, C)]
            try:
                record, _ = ratio_decode(list(raw), payload)
                scores.append(native.measure(data, truth, (record - data.mean) / data.std)["accuracy_percent"])
            except (ValueError, FloatingPointError):
                scores.append(None)
        valid = [s for s in scores if s is not None]
        rows[name] = {"median": float(np.median(valid)), "mean": float(np.mean(valid)), "n_valid": len(valid), "values": scores}
        print(f"ratio {name}: median {rows[name]['median']:.1f} mean {rows[name]['mean']:.1f} valid {len(valid)}/39", flush=True)
    write(RANGE_OUT / "ratio_n39.json", rows)


def verdict(_workers=None):
    from scipy import stats
    def f1s(folder):
        return np.array([json.loads((folder / f"{s}.json").read_text())["test"]["f1"] for s in SEEDS])
    def tab(name):
        return float(np.mean([json.loads((OUT / "tableak" / name / f"target_{i:03d}.json").read_text())["accuracy"] for i in range(39)]))
    ratio_rows = json.loads((RANGE_OUT / "ratio_n39.json").read_text())
    old_ratio = json.loads((OUT / "recovery_paysim_ratio_n39_csweep.json").read_text())
    base = f1s(ROOT / "results/earlier_runs/local_bn_fedavg/jobs/paysim/baseline")
    arms = {}
    for name, _, _ in MUT_ARMS + CONTROL_ARMS + DP_ARMS:
        arms[name] = {"f1": f1s(RANGE_OUT / "utility" / name), "ratio": ratio_rows[name]["mean"],
                      "tableak": tab(name) if name not in dict((a[0], 1) for a in CONTROL_ARMS) else None}
    arms["dp_eps10"] = {"f1": f1s(OUT / "utility/C_cmed_dp_eps10"), "ratio": old_ratio["C_cmed_dp_eps10"]["mean"],
                        "tableak": tab("C_cmed_dp_eps10")}
    arms["clip_only"] = {"f1": f1s(OUT / "utility/C_cmed_clip_only"), "ratio": 100.0, "tableak": None}
    dp_names = ["dp_eps10", "dp_eps1000", "dp_eps1000000"]
    results, raw_p = {}, {}
    for name, _, _ in MUT_ARMS:
        x = arms[name]
        protected = x["ratio"] <= GUESS + 5 and x["tableak"] <= GUESS + 5
        res = {"protected": protected}
        for est in ("ratio", "tableak"):
            pool_dp = [d for d in dp_names if arms[d][est] <= x[est]]
            if not protected or not pool_dp:
                res[est] = {"assessable": False}
                continue
            best = max(pool_dp, key=lambda d: arms[d]["f1"].mean())
            diff = x["f1"] - arms[best]["f1"]
            p_two = float(stats.ttest_1samp(diff, 0).pvalue)
            res[est] = {"assessable": True, "best_dp": best, "f1_diff": float(diff.mean()), "p_two_sided": p_two}
            raw_p[(name, est)] = p_two
        results[name] = res
    # Holm over the 9 mutation arms, separately per estimator.
    for est in ("ratio", "tableak"):
        keys = sorted([k for k in raw_p if k[1] == est], key=lambda k: raw_p[k])
        m, running = len(keys), 0.
        for i, k in enumerate(keys):
            running = max(running, min(1., (m - i) * raw_p[k]))
            results[k[0]][est]["p_holm"] = running
    def win(r, est):
        e = r[est]
        return e.get("assessable") and e["f1_diff"] > 0 and e["p_holm"] < .05
    def lose(r, est):
        e = r[est]
        return e.get("assessable") and e["f1_diff"] < 0 and e["p_holm"] < .05
    both = [n for n, r in results.items() if win(r, "ratio") and win(r, "tableak")]
    one = [n for n, r in results.items() if win(r, "ratio") != win(r, "tableak")]
    assessable = [n for n, r in results.items() if r["ratio"].get("assessable") or r["tableak"].get("assessable")]
    all_lose = all(lose(r, "ratio") and lose(r, "tableak") for n, r in results.items() if n in assessable)
    outcome = "A" if both else "D" if one else "C" if (not assessable or all_lose) else "B"
    table = {n: {"f1": float(a["f1"].mean()), "df1": float((a["f1"] - base).mean()), "ratio": a["ratio"],
                 "tableak": a["tableak"]} for n, a in arms.items()}
    doc = {"criteria": CRITERIA, "outcome": outcome, "winners_both": both, "winners_one": one,
           "arms": table, "tests": results}
    write(RANGE_OUT / "verdict.json", doc)
    print(f"OUTCOME {outcome}  winners(both) {both}  winners(one) {one}")
    for n, t in table.items():
        print(f"{n:<20} F1 {t['f1']:.3f} dF1 {t['df1']:+.3f} ratio {t['ratio']:.1f} TabLeak {t['tableak'] if t['tableak'] is None else round(t['tableak'], 1)}")
    for n, r in results.items():
        print(n, r)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["utility", "ratio", "tableak", "verdict"])
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    criteria_path = RANGE_OUT / "criteria.json"
    if not criteria_path.exists():
        write(criteria_path, {**CRITERIA, "written_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    for step in a.steps:
        globals()[step](a.workers)
