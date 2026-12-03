"""Final capstone checks (criteria written to range/criteria_final.json before any job runs).

  1 control   A/T/G/C without mutation (dnamut_r3_p0.00): ratio on BAF/IEEE, TabLeak on all three datasets
  2 aware     mechanism-aware TabLeak: the server knows the noise variance of the defense (DP sigma, or the mutation
              noise for the transmitted range and p) and shrinks each tensor (James-Stein) before recovery;
              per target the higher of plain and shrunk recovery is kept, for DP and mutation alike
  3 public    public range +-k C / sqrt(N) (no side information), PaySim: utility + ratio + TabLeak
  4 curve     more mutation arms and DP eps 3000 on BAF/IEEE: utility + ratio + TabLeak, trade-off figure
Steps: utility, tableak, aware, ratio, summary.
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.step01_paysim_core import (OUT, SEEDS, tableak_job, protect_joint, dna_mutation_roundtrip,  # noqa: E402
                                            parse_arm, DP_SD, L_NUC, write)
from experiments import step04_range_followup as fu  # noqa: E402

RANGE_OUT = OUT / "range"
FINAL = RANGE_OUT / "final"
C_MED, GUESS = fu.C_MED, fu.GUESS
DATASETS = ("paysim", "baf", "ieee_cis")

P0 = ("dnamut_r3_p0.00", "mutr3", 0.0)
PUBLIC = [("dnamut_u3_p0.30", "mutu3", 0.3), ("dnamut_u3_p0.50", "mutu3", 0.5), ("dnamut_u10_p0.30", "mutu10", 0.3)]
CURVE = [("dnamut_r3_p0.10", "mutr3", 0.1), ("dnamut_r3_p0.20", "mutr3", 0.2), ("dnamut_r3_p0.40", "mutr3", 0.4),
         ("dnamut_r5_p0.50", "mutr5", 0.5), ("dp_eps3000", "dp", 3000)]
AWARE = {"paysim": ["dnamut_r2_p0.50", "dnamut_r3_p0.30", "dnamut_r3_p0.50", "dnamut_r5_p0.30", "dnamut_r5_p0.50",
                    "dp_eps10", "dp_eps1000", "dp_eps3000", "dp_eps10000", "dp_eps30000", "dp_eps100000"],
         "baf": ["dnamut_r3_p0.30", "dnamut_r3_p0.50", "dnamut_r5_p0.30", "dp_eps10", "dp_eps1000", "dp_eps10000", "dp_eps100000"],
         "ieee_cis": ["dnamut_r3_p0.30", "dnamut_r3_p0.50", "dnamut_r5_p0.30", "dp_eps10", "dp_eps1000", "dp_eps10000", "dp_eps100000"]}

CRITERIA = {
    "written_before_runs": True,
    "rq1": "per dataset, recovery of unprotected, A/T/G/C without mutation (p = 0) and mutation arms, ratio (standard and "
           "least-squares) and TabLeak; mutation 'does the work' if p = 0 stays well above the guess while mutation "
           "arms reach guess + 5",
    "rq2_aware": "the step03_range_vs_dp win rule (TabLeak; Holm over the mutation arms of the dataset; p < 0.05) applied with "
                 "aware TabLeak recovery = per-target max(plain, James-Stein shrunk), for the arms in AWARE; RQ2 survives "
                 "on a dataset if at least one protected mutation arm still wins",
    "rq2_aware_bayes_added": "added before the aware/bayes jobs ran: for mutation arms the aware recovery is the per-target "
                             "max of plain, James-Stein and a posterior-mean decoder of the observed strand (empirical-Bayes "
                             "Gaussian prior); DP keeps plain/James-Stein, which is its Gaussian posterior-mean counterpart",
    "public_range": "dnamut_u* arms: protected (ratio worst-case and TabLeak <= guess + 5) and F1 reported against "
                    "dnamut_r3_p0.30 and the DP grid with the same win rule",
    "curve": "all mutation and DP arms per dataset re-assessed with the win rule (plain TabLeak); figure F1 vs TabLeak",
}


def tdir(dataset):
    return fu.tableak_dir(dataset)


def plain_name(dataset, name):
    return "C_cmed_dp_eps10" if name == "dp_eps10" else name


def utility(workers):
    jobs = fu.utility_jobs(PUBLIC, SEEDS, RANGE_OUT / "utility", "paysim", C_MED["paysim"])
    for d in ("baf", "ieee_cis"):
        jobs += fu.utility_jobs(CURVE, SEEDS, OUT / d / "range" / "utility", d, C_MED[d])
    fu.pool(jobs, "utility", workers)


def tableak(workers):
    jobs = []
    for d in DATASETS:
        jobs += fu.tableak_jobs([P0], d, C_MED[d])
    jobs += fu.tableak_jobs(PUBLIC, "paysim", C_MED["paysim"])
    for d in ("baf", "ieee_cis"):
        jobs += fu.tableak_jobs(CURVE, d, C_MED[d])
    fu.pool(jobs, "tableak", workers)


_UNIT = {}


def mutation_noise_var(p, r):
    """Per-coordinate variance of the debiased mutation noise for range +-r (Monte Carlo on a uniform input, cached)."""
    if p not in _UNIT:
        rng = np.random.default_rng(12345)
        u = rng.uniform(-1, 1, 400_000)
        _UNIT[p] = float(np.var(dna_mutation_roundtrip(u, np.full(L_NUC, p), rng, 1.0) - u))
    return _UNIT[p] * r * r


def shrink(observed, raw, mode, p, c):
    """James-Stein per tensor with the noise variance the server knows (the range for mutr comes from side information)."""
    flat = np.concatenate([g.numpy().reshape(-1).astype(np.float64) for g in raw])
    norm = float(np.linalg.norm(flat))
    flat = flat * min(1.0, c / norm) if norm > 0 else flat   # the range is computed on the clipped update, as in protect_joint
    out, start = [], 0
    for g, y in zip(raw, observed):
        part = flat[start:start + g.numel()]
        start += g.numel()
        if mode == "dp":
            var = (DP_SD[int(p)] / 0.01 * c) ** 2
        else:
            r = float(mode[4:]) * float(np.sqrt(np.mean(part ** 2)))
            var = mutation_noise_var(p, r)
        y64 = y.double()
        energy = float((y64 ** 2).sum())
        factor = max(1e-3, 1.0 - y.numel() * var / energy) if energy > 0 else 1.0
        out.append((y64 * factor).to(y.dtype))
    return out


_MATCH = None


def bayes_decode(estimate, p, r, prior_mean=None, prior_var=None):
    """Posterior-mean decoder for DNA mutation on one tensor.

    The server sees the mutated strand; it is recovered exactly from the debiased estimate. For every one of the 4^L
    levels q, P(observed strand | q) = prod_j (1-p if digit_j(q) == observed_j else p/3). The prior over the clean value
    is Gaussian with the tensor's mean and (observed variance - known noise variance).
    """
    global _MATCH
    levels = 4 ** L_NUC - 1
    if _MATCH is None:
        powers = 4 ** np.arange(L_NUC - 1, -1, -1)
        digits = (np.arange(levels + 1)[:, None] // powers) % 4
        _MATCH = (digits[:, None, :] == digits[None, :, :]).sum(-1)          # [observed level, candidate level]
    est = np.asarray(estimate, np.float64).reshape(-1)
    observed = np.rint((est + r) * levels / (2 * r) * (1 - 4 * p / 3) + 2 * p * levels / 3).astype(np.int64)
    values = -r + np.arange(levels + 1) * (2 * r / levels)
    mean = float(est.mean()) if prior_mean is None else prior_mean
    log_lik = _MATCH[observed] * np.log(3 * (1 - p) / p)
    if prior_var is None:
        # Empirical Bayes: the prior SD maximizing the marginal likelihood of the observed strands (grid, server-side only).
        best = None
        for sd in r * np.logspace(-3, 0.5, 24):
            lp = -0.5 * (values - mean) ** 2 / sd ** 2
            lp -= np.log(np.exp(lp).sum())
            joint = log_lik + lp[None, :]
            top = joint.max(1)
            marginal = float((top + np.log(np.exp(joint - top[:, None]).sum(1))).sum())
            if best is None or marginal > best[0]:
                best = (marginal, sd * sd)
        prior_var = best[1]
    log_post = log_lik - 0.5 * (values - mean) ** 2 / prior_var
    log_post -= log_post.max(1, keepdims=True)
    w = np.exp(log_post)
    return (w @ values / w.sum(1)).reshape(np.shape(estimate))


def bayes_job(name, index, dataset):
    """Mechanism-specific decoder for mutation arms (posterior mean per coordinate), then TabLeak."""
    torch.set_num_threads(1)
    from core.recovery_setup import PreparedDataset, PREPARED, gradient
    from core.recovery_setup import native
    from core.privacy.seed_manager import derive_seed
    path = tdir(dataset) / "aware_bayes" / name / f"target_{index:03d}.json"
    if path.exists():
        return json.loads(path.read_text())
    started = time.time()
    data = PreparedDataset(dataset, "tableak_batch1")
    ids = json.loads((ROOT / f"results/recovery_targets/{dataset}/targets.json").read_text())["source_ids"]["tableak_batch1"]["n39"][index]
    source = np.load(PREPARED / dataset / "train_source_ids.npy")
    mapping = {int(v): i for i, v in enumerate(source)}
    truth = data.Xtrain[[mapping[v] for v in ids]].clone()
    labels = data.ytrain[[mapping[v] for v in ids]].clone()
    net = native.make_model(data.num_features)
    raw, _ = gradient(net, truth, labels, ratio=False)
    mode, p = parse_arm(name)
    c = C_MED[dataset]
    rng = np.random.default_rng(derive_seed(910333, "capstone-tableak", name, index))
    tensors = [g.numpy() for g in raw.values()]
    observed = protect_joint(tensors, mode, p, rng, c)
    flat = np.concatenate([t.reshape(-1).astype(np.float64) for t in tensors])
    norm = float(np.linalg.norm(flat))
    flat = flat * min(1.0, c / norm) if norm > 0 else flat
    decoded, start = [], 0
    for t, y in zip(tensors, observed):
        part = flat[start:start + t.size]
        start += t.size
        r = float(mode[4:]) * float(np.sqrt(np.mean(part ** 2)))   # transmitted range (side information)
        decoded.append(torch.from_numpy(bayes_decode(y.astype(np.float64), p, r).astype(np.float32)) if r > 0
                       else torch.from_numpy(y))
    seed = derive_seed(340400, "p34c-attack", dataset, "tableak_batch1", "n39", index)
    rec, _, losses = native.native_recover(net, data, decoded, labels, seed, mode="plain")
    score = native.measure(data, truth, rec)["accuracy_percent"]
    doc = {"arm": name, "target": index, "accuracy": score, "objective": float(min(losses)),
           "elapsed_seconds": time.time() - started}
    write(path, doc)
    return doc


def bayes(workers):
    jobs = []
    for d in DATASETS:
        for name in AWARE[d]:
            if not name.startswith("dnamut"):
                continue
            for i in range(39):
                out = tdir(d) / "aware_bayes" / name / f"target_{i:03d}.json"
                if not out.exists():
                    jobs.append((f"{d} bayes {name} target {i}", bayes_job, (name, i, d), out.with_suffix(".failure.json")))
    fu.pool(jobs, "bayes", workers)


def aware_job(name, index, dataset):
    torch.set_num_threads(1)
    from core.recovery_setup import PreparedDataset, PREPARED, gradient
    from core.recovery_setup import native
    from core.privacy.seed_manager import derive_seed
    path = tdir(dataset) / "aware" / name / f"target_{index:03d}.json"
    if path.exists():
        return json.loads(path.read_text())
    started = time.time()
    data = PreparedDataset(dataset, "tableak_batch1")
    ids = json.loads((ROOT / f"results/recovery_targets/{dataset}/targets.json").read_text())["source_ids"]["tableak_batch1"]["n39"][index]
    source = np.load(PREPARED / dataset / "train_source_ids.npy")
    mapping = {int(v): i for i, v in enumerate(source)}
    truth = data.Xtrain[[mapping[v] for v in ids]].clone()
    labels = data.ytrain[[mapping[v] for v in ids]].clone()
    net = native.make_model(data.num_features)
    raw, _ = gradient(net, truth, labels, ratio=False)
    mode, p = parse_arm(name)
    c = C_MED[dataset]
    # Same noise draw as the plain run (tableak_job seeds by the plain arm name).
    rng = np.random.default_rng(derive_seed(910333, "capstone-tableak", plain_name(dataset, name), index))
    observed = [torch.from_numpy(a) for a in protect_joint([g.numpy() for g in raw.values()], mode, p, rng, c)]
    shrunk = shrink(observed, list(raw.values()), mode, p, c)
    seed = derive_seed(340400, "p34c-attack", dataset, "tableak_batch1", "n39", index)
    rec, _, losses = native.native_recover(net, data, shrunk, labels, seed, mode="plain")
    score = native.measure(data, truth, rec)["accuracy_percent"]
    plain = json.loads((tdir(dataset) / plain_name(dataset, name) / f"target_{index:03d}.json").read_text())["accuracy"]
    doc = {"arm": name, "target": index, "shrunk": score, "plain": plain, "accuracy": max(score, plain),
           "objective": float(min(losses)), "elapsed_seconds": time.time() - started}
    write(path, doc)
    return doc


def aware(workers):
    jobs = []
    for d in DATASETS:
        for name in AWARE[d]:
            for i in range(39):
                out = tdir(d) / "aware" / name / f"target_{i:03d}.json"
                if not out.exists():
                    jobs.append((f"{d} aware {name} target {i}", aware_job, (name, i, d), out.with_suffix(".failure.json")))
    fu.pool(jobs, "aware", workers)


def ratio(_workers=None):
    """Re-run the follow-up ratio step with the new arms added (same noise keys, so existing arms reproduce)."""
    sideinfo, dataset_mut = fu.SIDEINFO, fu.DATASET_MUT
    fu.SIDEINFO, fu.DATASET_MUT = sideinfo + PUBLIC, dataset_mut + [P0] + CURVE   # read by fu.ratio's plan
    try:
        fu.ratio()
    finally:
        fu.SIDEINFO, fu.DATASET_MUT = sideinfo, dataset_mut


def summary(_workers=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats

    def f1s(folder):
        return np.array([json.loads((folder / f"{s}.json").read_text())["test"]["f1"] for s in SEEDS])

    def tab_values(d, name, aware=False):
        folder = tdir(d) / "aware" / name if aware else tdir(d) / plain_name(d, name)
        files = [folder / f"target_{i:03d}.json" for i in range(39)]
        if not all(f.exists() for f in files):
            return None
        values = np.array([json.loads(f.read_text())["accuracy"] for f in files])
        if aware and name.startswith("dnamut"):
            # Mutation also faces its own decoder (posterior mean per coordinate); keep the best of all variants.
            bayes_files = [tdir(d) / "aware_bayes" / name / f"target_{i:03d}.json" for i in range(39)]
            if not all(f.exists() for f in bayes_files):
                return None
            values = np.maximum(values, [json.loads(f.read_text())["accuracy"] for f in bayes_files])
        return values

    def unprotected_tab(d):
        files = [ROOT / f"results/recovery_targets/{d}/tableak_batch1/n39/target_{i:03d}/unprotected/result.json" for i in range(39)]
        return float(np.mean([json.loads(f.read_text())["accuracy"]["accuracy_percent"] for f in files]))

    def util_folder(d, name):
        if name == "dp_eps10":
            return OUT / ("utility" if d == "paysim" else f"{d}/utility") / "C_cmed_dp_eps10"
        return RANGE_OUT / "utility" / name if d == "paysim" else OUT / d / "range" / "utility" / name

    def local(d):
        return f1s(OUT / ("utility" if d == "paysim" else f"{d}/utility") / "local_only")

    def win_rule(d, mut, dp, est):
        """est: callable name -> mean recovery or None. Returns per-arm result with Holm p."""
        rr = json.loads((RANGE_OUT / f"ratio_followup_{d}.json").read_text())
        g_ratio, g_tab = GUESS[d]
        res, raw = {}, {}
        for x in mut:
            ratio_worst = max(rr[x]["standard"]["mean"], rr[x]["least_squares"]["mean"])
            tx = est(x)
            protected = tx is not None and ratio_worst <= g_ratio + 5 and tx <= g_tab + 5
            r = {"protected": protected, "ratio_worst": ratio_worst, "tableak": tx}
            cands = [y for y in dp if est(y) is not None and est(y) <= tx] if protected else []
            if cands:
                best = max(cands, key=lambda y: f1s(util_folder(d, y)).mean())
                diff = f1s(util_folder(d, x)) - f1s(util_folder(d, best))
                r.update(best_dp=best, f1_diff=float(diff.mean()), p_two_sided=float(stats.ttest_1samp(diff, 0).pvalue))
                raw[x] = r["p_two_sided"]
            res[x] = r
        running = 0.
        for i, (x, pv) in enumerate(sorted(raw.items(), key=lambda t: t[1])):
            running = max(running, min(1., (len(raw) - i) * pv))
            res[x]["p_holm"] = running
            res[x]["wins"] = res[x]["f1_diff"] > 0 and running < .05
        return res

    doc = {"criteria": json.loads((RANGE_OUT / "criteria_final.json").read_text())}
    # RQ1
    rq1 = {}
    for d in DATASETS:
        rr = json.loads((RANGE_OUT / f"ratio_followup_{d}.json").read_text())
        row = {"guess": GUESS[d], "unprotected": {"ratio": rr["unprotected"]["standard"]["mean"], "tableak": unprotected_tab(d)}}
        for name in ("dnamut_r3_p0.00", "dnamut_r3_p0.30", "dnamut_r3_p0.50"):
            t = tab_values(d, name)
            row[name] = {"ratio": rr[name]["standard"]["mean"], "ratio_ls": rr[name]["least_squares"]["mean"],
                         "tableak": float(t.mean()) if t is not None else None}
        rq1[d] = row
    doc["rq1"] = rq1
    # RQ2 plain (full curve) and aware
    all_mut = {"paysim": [a[0] for a in fu.RANGE_MUT] + [a[0] for a in PUBLIC],
               "baf": [a[0] for a in fu.DATASET_MUT + CURVE if a[1] != "dp"],
               "ieee_cis": [a[0] for a in fu.DATASET_MUT + CURVE if a[1] != "dp"]}
    all_dp = {"paysim": [a[0] for a in fu.DP],
              "baf": ["dp_eps10", "dp_eps1000", "dp_eps3000", "dp_eps10000", "dp_eps100000"],
              "ieee_cis": ["dp_eps10", "dp_eps1000", "dp_eps3000", "dp_eps10000", "dp_eps100000"]}
    doc["rq2_plain"], doc["rq2_aware"], doc["arms"] = {}, {}, {}
    for d in DATASETS:
        plain = lambda n, d=d: (lambda t: None if t is None else float(t.mean()))(tab_values(d, n))
        aw = lambda n, d=d: (lambda t: None if t is None else float(t.mean()))(tab_values(d, n, aware=True))
        doc["rq2_plain"][d] = win_rule(d, all_mut[d], all_dp[d], plain)
        am = [n for n in AWARE[d] if n.startswith("dnamut")]
        ad = [n for n in AWARE[d] if n.startswith("dp")]
        doc["rq2_aware"][d] = win_rule(d, am, ad, aw)
        doc["arms"][d] = {n: {"f1": float(f1s(util_folder(d, n)).mean()), "tableak": plain(n), "tableak_aware": aw(n)}
                          for n in all_mut[d] + all_dp[d]}
        doc["arms"][d]["local_only"] = {"f1": float(local(d).mean())}
    write(FINAL / "final_summary.json", doc)

    # Figure: F1 vs TabLeak recovery per dataset.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, d in zip(axes, DATASETS):
        arms = doc["arms"][d]
        for group, color, marker, label in (("dnamut_r", "#1b7f5a", "o", "DNA mutation (range ±k·RMS)"),
                                            ("dnamut_u", "#7a4fb5", "s", "DNA mutation (public range)"),
                                            ("dp_eps", "#c0392b", "^", "DP (Gaussian)")):
            pts = sorted([(a["tableak"], a["f1"], n) for n, a in arms.items() if n.startswith(group) and a.get("tableak") is not None])
            if not pts:
                continue
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], c=color, marker=marker, label=label, zorder=3)
            if group == "dp_eps":
                ax.plot([p[0] for p in pts], [p[1] for p in pts], c=color, lw=1, alpha=.6)
                for x, y, n in pts:
                    ax.annotate(n.replace("dp_eps", "ε="), (x, y), fontsize=7, xytext=(3, -9), textcoords="offset points")
        ax.axhline(arms["local_only"]["f1"], color="#555", ls="--", lw=1, label="local training")
        ax.axvline(GUESS[d][1], color="#999", ls=":", lw=1, label="data-free guess")
        ax.set_title({"paysim": "PaySim", "baf": "BAF", "ieee_cis": "IEEE-CIS"}[d])
        ax.set_xlabel("TabLeak record recovery (%)  ← more protection")
        ax.set_ylabel("test F1")
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FINAL / "tradeoff_tableak_3datasets.png", dpi=160)

    print(json.dumps({k: v for k, v in doc.items() if k not in ("criteria",)}, indent=1, default=float)[:30000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["utility", "tableak", "aware", "bayes", "ratio", "summary"])
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    FINAL.mkdir(parents=True, exist_ok=True)
    criteria_path = RANGE_OUT / "criteria_final.json"
    if not criteria_path.exists():
        write(criteria_path, {**CRITERIA, "written_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    for step in a.steps:
        globals()[step](a.workers)
