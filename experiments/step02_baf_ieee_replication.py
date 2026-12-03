"""Capstone replication on BAF and IEEE-CIS of the PaySim study in step01_paysim_core.py.

Same Config-C training, seeds, targets and estimators. Arms: clip-only and DNA mutation at C = 0.01, clip-only and DP
eps = 10 at the dataset's C_med, and a local-only control. Outputs go to results/thesis_runs/<dataset>/.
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
from experiments.step01_paysim_core import (OUT as BASE_OUT, SEEDS, CLIP, train_job, tableak_job, protect_joint,  # noqa: E402
                                            mut_name, write)

DATASETS = ("baf", "ieee_cis")
C_MED = json.loads((ROOT / "results/clip_norms/baseline_clip_values.json").read_text())["values"]
TABLEAK_ARMS = ["dnamut_p0.10", "dnamut_p0.30", "C_cmed_dp_eps10"]


def arm_list(dataset):
    """(name, mode, value, C) for every utility arm; C is None for the local-only control."""
    c_med = C_MED[dataset]["C_med"]
    arms = [(mut_name(mode, p), mode, p, CLIP) for mode, p in
            (("clip", 0.0), ("mut", 0.1), ("mut", 0.3), ("mut", 0.5))]
    arms += [("C_cmed_" + mut_name(mode, p), mode, p, c_med) for mode, p in
             (("clip", 0.0), ("dp", 10))]
    arms += [("local_only", "local", 0.0, None)]   # control: no federation at all
    return arms


def lookup(dataset, name):
    return next(a for a in arm_list(dataset) if a[0] == name)


def pool_run(jobs, label):
    """jobs: list of (key, fn, args, failure_path)."""
    print(f"{label}: {len(jobs)} to run", flush=True)
    start = time.time()
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(fn, *args): (key, failure) for key, fn, args, failure in jobs}
        for n, future in enumerate(as_completed(futures), 1):
            key, failure = futures[future]
            try:
                r = future.result()
                value = r.get("f1", r.get("accuracy", "skip"))
                print(f"[{n}/{len(jobs)}] {key}: {value} ({(time.time() - start) / 60:.1f} min)", flush=True)
            except Exception:
                write(failure, {"traceback": traceback.format_exc()})
                print(f"[{n}/{len(jobs)}] FAILED {key}", flush=True)


def utility(dataset):
    out = BASE_OUT / dataset / "utility"
    jobs = []
    for name, mode, value, c in arm_list(dataset):
        for s in SEEDS:
            path = out / name / f"{s}.json"
            if not path.exists():
                jobs.append((f"{dataset} {name} seed {s}", train_job, (mode, value, s, str(path), c or CLIP, dataset),
                             out / name / f"{s}.failure.json"))
    pool_run(jobs, f"{dataset} utility")


def tableak(dataset):
    out = BASE_OUT / dataset / "tableak"
    jobs = []
    for name in TABLEAK_ARMS:
        c = lookup(dataset, name)[3]
        for i in range(39):
            if not (out / name / f"target_{i:03d}.json").exists():
                jobs.append((f"{dataset} {name} target {i}", tableak_job, (name, i, dataset, c),
                             out / name / f"target_{i:03d}.failure.json"))
    pool_run(jobs, f"{dataset} tableak")


def recovery(dataset):
    """Closed-form ratio recovery on the 39 priority34c ratio targets for every arm (plus DP eps = 10 at C = 0.01)."""
    from core.recovery_setup import PreparedDataset, PREPARED, ratio_model, gradient, ratio_decode
    from core.recovery_setup import native
    from core.privacy.seed_manager import derive_seed
    data = PreparedDataset(dataset, "ratio_batch1")
    targets = json.loads((ROOT / f"results/recovery_targets/{dataset}/targets.json").read_text())["source_ids"]["ratio_batch1"]["n39"]
    source = np.load(PREPARED / dataset / "train_source_ids.npy")
    mapping = {int(v): i for i, v in enumerate(source)}
    arms = [("unprotected", "none", 0, None), ("dp_eps10", "dp", 10, CLIP)]
    rows = {}
    for name, mode, value, c in arms + arm_list(dataset):
        scores = []
        for index, ids in enumerate(targets):
            truth = data.Xtrain[[mapping[v] for v in ids]].clone()
            labels = data.ytrain[[mapping[v] for v in ids]].clone()
            net = ratio_model(data.num_features)
            raw, _ = gradient(net, data.de_standardize(truth), labels, ratio=True)
            if mode == "none":
                observed = list(raw.values())
            else:
                rng = np.random.default_rng(derive_seed(910335, "capstone-multi-recovery", dataset, name, index))
                observed = [torch.from_numpy(a) for a in protect_joint([g.numpy() for g in raw.values()], mode, value, rng, c)]
            try:
                record, _ = ratio_decode(list(raw), observed)
            except (ValueError, FloatingPointError):
                scores.append({"target": index, "accuracy": None})
                continue
            rec = (record - data.mean) / data.std
            scores.append({"target": index, "accuracy": native.measure(data, truth, rec)["accuracy_percent"], "variant": "plain"})
        valid = [s["accuracy"] for s in scores if s["accuracy"] is not None]
        rows[name] = {"mode": mode, "value": value, "C": c, "median": float(np.median(valid)) if valid else None,
                      "mean": float(np.mean(valid)) if valid else None, "n_valid": len(valid), "targets": scores}
        print(f"{dataset} {name}: median {rows[name]['median']}, mean {rows[name]['mean']}, valid {len(valid)}/39", flush=True)
    write(BASE_OUT / dataset / "recovery_ratio_n39.json", rows)


def summary(dataset):
    from scipy import stats
    def f1s(folder):
        return {s: json.loads((folder / f"{s}.json").read_text())["test"]["f1"] for s in SEEDS if (folder / f"{s}.json").exists()}
    base = f1s(ROOT / f"results/earlier_runs/local_bn_fedavg/jobs/{dataset}/baseline")
    folders = {f"dp_eps{e}": ROOT / f"results/earlier_runs/client_dp/jobs/{dataset}/local_dp_global_eps{e}" for e in (1, 3, 10)}
    folders.update({name: BASE_OUT / dataset / "utility" / name for name, *_ in arm_list(dataset)})
    rec_path = BASE_OUT / dataset / "recovery_ratio_n39.json"
    rec = json.loads(rec_path.read_text()) if rec_path.exists() else {}
    def p34(arm):
        paths = [ROOT / f"results/recovery_targets/{dataset}/tableak_batch1/n39/target_{i:03d}/{arm}/result.json" for i in range(39)]
        return [json.loads(p.read_text())["accuracy"]["accuracy_percent"] for p in paths if p.exists()]
    tab = {"unprotected": p34("unprotected"), "dp_eps10": p34("dp_local_eps10")}
    for name in TABLEAK_ARMS:
        tab[name] = [json.loads(x.read_text())["accuracy"] for x in sorted((BASE_OUT / dataset / "tableak" / name).glob("target_*.json"))]
    rows = []
    for name, folder in folders.items():
        arm = f1s(folder)
        paired = [s for s in SEEDS if s in arm and s in base]
        row = {"arm": name, "n_seeds": len(paired)}
        if len(paired) >= 2:
            diff = np.array([arm[s] - base[s] for s in paired])
            half = stats.t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            row.update(f1=float(np.mean([arm[s] for s in paired])), df1=float(diff.mean()),
                       df1_lower=float(diff.mean() - half), df1_upper=float(diff.mean() + half))
        if name in rec:
            row.update(ratio_median=rec[name]["median"], ratio_mean=rec[name]["mean"])
        if tab.get(name):
            row.update(tableak_median=float(np.median(tab[name])), tableak_mean=float(np.mean(tab[name])), tableak_n=len(tab[name]))
        rows.append(row)
    tests = []
    for a, b in (("dnamut_p0.30", "dp_eps10"),):
        fa, fb = f1s(folders[a]), f1s(folders[b])
        s = [k for k in SEEDS if k in fa and k in fb]
        t = {"a": a, "b": b}
        if len(s) >= 2:
            d = np.array([fa[k] - fb[k] for k in s])
            t.update(f1_diff=float(d.mean()), f1_p=float(stats.ttest_1samp(d, 0).pvalue))
        if len(tab.get(a, [])) == 39 and len(tab.get(b, [])) == 39:
            d = np.array(tab[a]) - np.array(tab[b])
            t.update(tableak_diff=float(d.mean()), tableak_p=float(stats.wilcoxon(d).pvalue) if np.any(d) else 1.)
        tests.append(t)
    doc = {"dataset": dataset, "baseline_f1": float(np.mean(list(base.values()))), "C_med": C_MED[dataset]["C_med"],
           "rows": rows, "tests": tests}
    write(BASE_OUT / dataset / "summary.json", doc)
    print(f"== {dataset}: baseline F1 {doc['baseline_f1']:.3f}, C_med {doc['C_med']:.3f}")
    for r in rows:
        print(f"{r['arm']:<24} F1 {r.get('f1', float('nan')):.3f} dF1 {r.get('df1', float('nan')):+.3f}"
              f"  ratio {r.get('ratio_mean', float('nan')):.1f}  TabLeak med/mean {r.get('tableak_median', float('nan')):.1f}"
              f"/{r.get('tableak_mean', float('nan')):.1f}")
    for t in tests:
        print(t)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--steps", nargs="+", default=["utility", "recovery", "tableak", "summary"])
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    WORKERS = a.workers
    for step in a.steps:
        for dataset in a.datasets:
            globals()[step](dataset)
