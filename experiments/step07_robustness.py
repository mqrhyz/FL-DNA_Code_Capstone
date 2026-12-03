"""Checks after the external review (criteria in range/criteria_robust.json, written before any job of this file runs).

  analysis   no new runs: protection threshold guess + 2/5/10, bootstrap CIs of mean recovery, the DP comparator
             required to be at least as protective under every estimator, aware recovery picked by the attack
             objective (no ground truth) next to the per-target maximum, share of well-recovered targets, and the
             fraction of coordinates clipped by the +-3 RMS range
  localadam  local-only control with the Adam state kept across rounds, K = 3, 10, 20
  bases      DNA (base 4, 4 digits) against base 2 (8 digits), base 16 (2 digits) and base 256 (1 digit) randomized
             response at the same per-value eps as DNA mutation with p = 0.5 and 0.6 (range +-3 RMS)
  public     public range u3 with p = 0.5 on BAF and IEEE-CIS (PaySim already ran)
  trained    TabLeak on a trained model (batch 1) and on batches of 8 (untrained and trained model)
Steps: analysis, localadam, bases, public, trained, ratio, summary.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.step01_paysim_core import (OUT, SEEDS, protect_joint, digit_rr_roundtrip, rrb_digits,  # noqa: E402
                                            parse_arm, DP_SD, L_NUC, write)
from experiments import step04_range_followup as fu  # noqa: E402
from experiments import step05_aware_recovery as fin  # noqa: E402
from experiments import step06_choose_p as pt  # noqa: E402

RANGE_OUT = OUT / "range"
ROBUST = RANGE_OUT / "robust"
C_MED, GUESS, DATASETS = fu.C_MED, fu.GUESS, fin.DATASETS
KS = (3, 10, 20)

LEVELS = (0.5, 0.6)
BASES = [(f"digitrr_b{b}_dna{p:.2f}", f"rrb{b}", p) for p in LEVELS for b in (2, 16, 256)]
DNA_LEVEL = {p: f"dnamut_r3_p{p:.2f}" for p in LEVELS}
DNA_EXTRA = {"paysim": [pt.r3(0.6)], "baf": [], "ieee_cis": [pt.r3(0.6)]}      # BAF r3 p0.60 comes from step06_choose_p
U3 = ("dnamut_u3_p0.50", "mutu3", 0.5)
TRAINED_ARMS = ["unprotected", "dnamut_r3_p0.50", "dnamut_u3_p0.50", "dp_eps1000", "dp_eps3000", "dp_eps10000"]
N_BATCH8 = 20

CRITERIA = {
    "written_before_runs": True,
    "analysis": "descriptive re-analysis of existing results: protection at guess + 2, 5 and 10; 95% bootstrap CI "
                "(2000 resamples of targets) of every mean recovery; win rule with the DP comparator required to "
                "have plain TabLeak, aware TabLeak and worst ratio recovery all <= the mutation arm's; aware recovery "
                "also reported with the variant chosen per target by the lowest attack objective (what a server can "
                "do without ground truth); share of targets with recovery >= 80%; clipped fraction of the +-3 RMS "
                "range on the batch-1 gradients",
    "localadam": "local-only with persistent Adam, K = 3, 10, 20, 11 seeds; RQ3 differences are reported against the "
                 "stronger of the two local baselines per K",
    "bases": "per dataset and eps level (DNA p = 0.5, 0.6): DNA vs base 2, 16, 256 at the same per-value eps "
             "4 ln(3(1-p)/p). Recovery: plain TabLeak and decoder-aware TabLeak = per-target max(plain, posterior-mean "
             "decoder of the observed digits); James-Stein is not run for these arms (it was below plain on average "
             "for every mutation arm). DNA 'is better' at a level if, against every alternative base whose aware "
             "recovery <= DNA's, the paired F1 difference (11 seeds) is > 0 with Holm-corrected p < 0.05 over the "
             "alternatives; an alternative with higher F1 and recovery <= DNA's means DNA is dominated. Reported per "
             "dataset; the overall claim needs the strong level (p = 0.6) on at least 2 of 3 datasets",
    "public": "u3 p0.50 on BAF and IEEE-CIS: utility, ratio, plain TabLeak, aware TabLeak (max of plain, James-Stein, "
              "posterior mean), then the final win rule against the DP grid",
    "trained": "TabLeak recovery for unprotected, r3 p0.50, u3 p0.50 and DP eps 1000/3000/10000 under: trained model "
               "batch 1 (39 targets), untrained batch 8 and trained batch 8 (20 batches each); the trained model is the "
               "attack network trained centrally for 100 Adam steps (lr 1e-3, batch 1024; longer training makes the "
               "TabLeak objective non-finite on PaySim); targets where the attack is non-finite are counted as "
               "attack failures and reported separately; reported descriptively against guess + 5 and unprotected",
    "ratio": "ratio standard and least-squares recovery for every new arm (same noise keys as before)",
}


# ---------------------------------------------------------------- mechanisms (server-side knowledge)

def scheme(mode, p):
    """(base, digits, keep, other) of the digit randomized response behind a mutation arm."""
    if mode.startswith("rrb"):
        base = int(mode[3:])
        n = rrb_digits(base)
        eps = L_NUC * np.log(3 * (1 - p) / p) / n
    else:
        base, n, eps = 4, L_NUC, np.log(3 * (1 - p) / p)
    other = 1.0 / (np.exp(eps) + base - 1)
    return base, n, np.exp(eps) * other, other


def ranges(mode, flat, sizes, c):
    """Range of every tensor as the server knows it (flat is the clipped update)."""
    if mode.startswith("mutu"):
        return [float(mode[4:]) * c / np.sqrt(flat.size)] * len(sizes)
    k = 3.0 if mode.startswith("rrb") else float(mode[4:])
    out, start = [], 0
    for n in sizes:
        out.append(k * float(np.sqrt(np.mean(flat[start:start + n] ** 2))))
        start += n
    return out


_UNIT = {}


def unit_var(mode, p):
    key = (mode if mode.startswith("rrb") else "dna", p)
    if key not in _UNIT:
        base, n, keep, other = scheme(mode, p)
        rng = np.random.default_rng(12345)
        u = rng.uniform(-1, 1, 400_000)
        _UNIT[key] = float(np.var(digit_rr_roundtrip(u, base, n, np.log(keep / other), rng, 1.0) - u))
    return _UNIT[key]


_MATCH = {}


def bayes_decode(estimate, base, n, keep, other, r):
    """Posterior mean of each coordinate given its observed digits (generalizes step05_aware_recovery.bayes_decode)."""
    levels = base ** n - 1
    if (base, n) not in _MATCH:
        powers = base ** np.arange(n - 1, -1, -1)
        digits = (np.arange(levels + 1)[:, None] // powers) % base
        _MATCH[(base, n)] = (digits[:, None, :] == digits[None, :, :]).sum(-1)
    match = _MATCH[(base, n)]
    est = np.asarray(estimate, np.float64).reshape(-1)
    offset = other * base * (base - 1) / 2 * float((base ** np.arange(n)).sum())
    observed = np.clip(np.rint((est + r) * levels / (2 * r) * (keep - other) + offset), 0, levels).astype(np.int64)
    values = -r + np.arange(levels + 1) * (2 * r / levels)
    mean = float(est.mean())
    log_lik = match[observed] * np.log(keep / other)
    best = None
    for sd in r * np.logspace(-3, 0.5, 24):
        lp = -0.5 * (values - mean) ** 2 / sd ** 2
        lp -= np.log(np.exp(lp).sum())
        joint = log_lik + lp[None, :]
        top = joint.max(1)
        marginal = float((top + np.log(np.exp(joint - top[:, None]).sum(1))).sum())
        if best is None or marginal > best[0]:
            best = (marginal, sd * sd)
    log_post = log_lik - 0.5 * (values - mean) ** 2 / best[1]
    log_post -= log_post.max(1, keepdims=True)
    w = np.exp(log_post)
    return (w @ values / w.sum(1)).reshape(np.shape(estimate))


def _target(dataset, index):
    from core.recovery_setup import PreparedDataset, PREPARED
    from core.recovery_setup import native
    data = PreparedDataset(dataset, "tableak_batch1")
    ids = json.loads((ROOT / f"results/recovery_targets/{dataset}/targets.json").read_text())["source_ids"]["tableak_batch1"]["n39"][index]
    source = np.load(PREPARED / dataset / "train_source_ids.npy")
    mapping = {int(v): i for i, v in enumerate(source)}
    rows = [mapping[v] for v in ids]
    return data, native, data.Xtrain[rows].clone(), data.ytrain[rows].clone()


def decoder_job(name, index, dataset, kind):
    """kind 'bayes': posterior-mean decoder; kind 'js': James-Stein with the known noise variance. Same noise draw as
    the plain TabLeak run of the arm."""
    torch.set_num_threads(1)
    from core.recovery_setup import gradient
    from core.privacy.seed_manager import derive_seed
    path = fin.tdir(dataset) / ("aware_bayes" if kind == "bayes" else "aware") / name / f"target_{index:03d}.json"
    if path.exists():
        return json.loads(path.read_text())
    started = time.time()
    data, native, truth, labels = _target(dataset, index)
    net = native.make_model(data.num_features)
    raw, _ = gradient(net, truth, labels, ratio=False)
    mode, p = parse_arm(name)
    c = C_MED[dataset]
    tensors = [g.numpy() for g in raw.values()]
    rng = np.random.default_rng(derive_seed(910333, "capstone-tableak", name, index))
    observed = protect_joint(tensors, mode, p, rng, c)
    flat = np.concatenate([t.reshape(-1).astype(np.float64) for t in tensors])
    norm = float(np.linalg.norm(flat))
    flat = flat * min(1.0, c / norm) if norm > 0 else flat
    base, n, keep, other = scheme(mode, p)
    decoded = []
    for y, r in zip(observed, ranges(mode, flat, [t.size for t in tensors], c)):
        y64 = y.astype(np.float64)
        if r <= 0:
            out = y64
        elif kind == "bayes":
            out = bayes_decode(y64, base, n, keep, other, r)
        else:
            energy = float((y64 ** 2).sum())
            out = y64 * (max(1e-3, 1.0 - y64.size * unit_var(mode, p) * r * r / energy) if energy > 0 else 1.0)
        decoded.append(torch.from_numpy(out.astype(np.float32)))
    seed = derive_seed(340400, "p34c-attack", dataset, "tableak_batch1", "n39", index)
    rec, _, losses = native.native_recover(net, data, decoded, labels, seed, mode="plain")
    score = native.measure(data, truth, rec)["accuracy_percent"]
    doc = {"arm": name, "target": index, "decoder": kind, "accuracy": score, "objective": float(min(losses)),
           "elapsed_seconds": time.time() - started}
    if kind == "js":
        plain = json.loads((fin.tdir(dataset) / name / f"target_{index:03d}.json").read_text())["accuracy"]
        doc.update(shrunk=score, plain=plain, accuracy=max(score, plain))
    write(path, doc)
    return doc


def decoder_jobs(arms, dataset, kinds):
    jobs = []
    for name in arms:
        for kind in kinds:
            for i in range(39):
                out = fin.tdir(dataset) / ("aware_bayes" if kind == "bayes" else "aware") / name / f"target_{i:03d}.json"
                if not out.exists():
                    jobs.append((f"{dataset} {kind} {name} target {i}", decoder_job, (name, i, dataset, kind),
                                 out.with_suffix(".failure.json")))
    return jobs


# ---------------------------------------------------------------- steps

def util_dir(d, k=3):
    if k == 3:
        return RANGE_OUT / "utility" if d == "paysim" else OUT / d / "range" / "utility"
    return RANGE_OUT / f"k{k}" if d == "paysim" else OUT / d / "range" / f"k{k}"


def localadam(workers):
    jobs = []
    for d in DATASETS:
        for k in KS:
            jobs += fu.utility_jobs([("local_adam", "local_adam", 0.0)], SEEDS, util_dir(d, k), d, C_MED[d], k)
    fu.pool(jobs, "localadam", workers)


def base_arms(d):
    return BASES + DNA_EXTRA[d]


def bases(workers):
    fu.pool([j for d in DATASETS for j in fu.utility_jobs(base_arms(d), SEEDS, util_dir(d), d, C_MED[d])],
            "bases utility", workers)
    fu.pool([j for d in DATASETS for j in fu.tableak_jobs(base_arms(d), d, C_MED[d])], "bases tableak", workers)
    fu.pool([j for d in DATASETS for j in decoder_jobs([a[0] for a in base_arms(d)] + list(DNA_LEVEL.values()), d,
                                                       ["bayes"])], "bases bayes", workers)


def public(workers):
    ds = ("baf", "ieee_cis")
    fu.pool([j for d in ds for j in fu.utility_jobs([U3], SEEDS, util_dir(d), d, C_MED[d])], "public utility", workers)
    fu.pool([j for d in ds for j in fu.tableak_jobs([U3], d, C_MED[d])], "public tableak", workers)
    fu.pool([j for d in DATASETS for j in decoder_jobs([U3[0]], d, ["bayes", "js"])], "public aware", workers)


# ---- trained model and batches of 8

PROXY_STEPS = 100


def proxy_job(dataset):
    """Attack network trained centrally for PROXY_STEPS Adam steps (batch 1024): a stand-in for a partly trained model.
    Longer training (5 epochs, or 100+ steps on PaySim) drives the batch loss to ~1e-3 and TabLeak's cosine objective
    becomes non-finite, so the attack cannot run at all."""
    torch.set_num_threads(1)
    from core.recovery_setup import PreparedDataset
    from core.recovery_setup import native
    path = ROBUST / dataset / "trained_model.pt"
    if path.exists():
        return {"accuracy": "skip"}
    data = PreparedDataset(dataset, "tableak_batch1")
    net = native.make_model(data.num_features)
    torch.manual_seed(910790)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    x, y = data.Xtrain, data.ytrain
    history = []
    order = torch.randperm(len(x))
    for step in range(PROXY_STEPS):
        idx = order[step * 1024:(step + 1) * 1024]
        opt.zero_grad()
        loss = loss_fn(net(x[idx]), y[idx])
        loss.backward()
        opt.step()
        history.append(float(loss))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.state_dict(), path)
    write(path.with_suffix(".json"), {"steps": PROXY_STEPS, "batch": 1024, "train_loss": history})
    return {"accuracy": history[-1]}


def batch8_targets(dataset):
    path = ROBUST / dataset / "batch8_targets.json"
    if not path.exists():
        from core.recovery_setup import PREPARED
        doc = json.loads((ROOT / f"results/recovery_targets/{dataset}/targets.json").read_text())["source_ids"]
        reserved = {int(v) for cell in doc.values() for group in cell.values() for ids in group for v in ids}
        source = np.load(PREPARED / dataset / "train_source_ids.npy")
        pool_ids = np.array([int(v) for v in source if int(v) not in reserved])
        rng = np.random.default_rng(910781)
        picked = rng.choice(pool_ids, size=8 * N_BATCH8, replace=False)
        write(path, {"seed": 910781, "batches": [list(map(int, picked[i * 8:(i + 1) * 8])) for i in range(N_BATCH8)]})
    return json.loads(path.read_text())["batches"]


def trained_job(dataset, name, state, batch, index):
    torch.set_num_threads(1)
    from core.recovery_setup import PreparedDataset, PREPARED, gradient
    from core.recovery_setup import native
    from core.privacy.seed_manager import derive_seed
    path = ROBUST / dataset / f"tableak_{state}_b{batch}" / name / f"target_{index:03d}.json"
    if path.exists():
        return json.loads(path.read_text())
    started = time.time()
    data = PreparedDataset(dataset, "tableak_batch1")
    if batch == 1:
        ids = json.loads((ROOT / f"results/recovery_targets/{dataset}/targets.json").read_text())["source_ids"]["tableak_batch1"]["n39"][index]
    else:
        ids = batch8_targets(dataset)[index]
    source = np.load(PREPARED / dataset / "train_source_ids.npy")
    mapping = {int(v): i for i, v in enumerate(source)}
    rows = [mapping[v] for v in ids]
    truth, labels = data.Xtrain[rows].clone(), data.ytrain[rows].clone()
    net = native.make_model(data.num_features)
    if state == "trained":
        net.load_state_dict(torch.load(ROBUST / dataset / "trained_model.pt"))
    raw, _ = gradient(net, truth, labels, ratio=False)
    if name == "unprotected":
        payload = list(raw.values())
    else:
        mode, p = parse_arm(name)
        rng = np.random.default_rng(derive_seed(910780, "capstone-robust", dataset, state, batch, name, index))
        payload = [torch.from_numpy(a) for a in protect_joint([g.numpy() for g in raw.values()], mode, p, rng, C_MED[dataset])]
    seed = derive_seed(340400, "p34c-attack", dataset, "tableak_batch1", "n39", index) if batch == 1 else \
        derive_seed(910782, "capstone-robust-attack", dataset, batch, index)
    try:
        rec, _, losses = native.native_recover(net, data, payload, labels, seed, mode="plain")
    except FloatingPointError as error:   # vanishing gradient at a trained model: the attack itself cannot run
        doc = {"arm": name, "state": state, "batch": batch, "target": index, "accuracy": None, "error": str(error),
               "elapsed_seconds": time.time() - started}
        write(path, doc)
        return doc
    score = native.measure(data, truth, rec)["accuracy_percent"]
    doc = {"arm": name, "state": state, "batch": batch, "target": index, "accuracy": score,
           "objective": float(min(losses)), "elapsed_seconds": time.time() - started}
    write(path, doc)
    return doc


def trained(workers):
    fu.pool([(f"{d} proxy", proxy_job, (d,), ROBUST / d / "trained_model.failure.json") for d in DATASETS],
            "trained proxy", workers)
    for d in DATASETS:
        batch8_targets(d)
    jobs = []
    for d in DATASETS:
        for state, batch, count in (("trained", 1, 39), ("untrained", 8, N_BATCH8), ("trained", 8, N_BATCH8)):
            for name in TRAINED_ARMS:
                for i in range(count):
                    out = ROBUST / d / f"tableak_{state}_b{batch}" / name / f"target_{i:03d}.json"
                    if not out.exists():
                        jobs.append((f"{d} {state} b{batch} {name} target {i}", trained_job, (d, name, state, batch, i),
                                     out.with_suffix(".failure.json")))
    fu.pool(jobs, "trained tableak", workers)


def ratio(_workers=None):
    """Re-run the follow-up ratio step with every arm so far (same noise keys, so existing arms reproduce)."""
    sideinfo, dataset_mut, dataset_dp = fu.SIDEINFO, fu.DATASET_MUT, fu.DATASET_DP

    def unique(arms):
        seen, out = set(), []
        for a in arms:
            if a[0] not in seen:
                seen.add(a[0])
                out.append(a)
        return out
    fu.SIDEINFO = unique(sideinfo + fin.PUBLIC + pt.NEW["paysim"] + BASES + DNA_EXTRA["paysim"])
    fu.DATASET_MUT = unique(dataset_mut + [fin.P0] + fin.CURVE + pt.NEW["baf"] + pt.NEW["ieee_cis"]
                            + [("dnamut_r5_p0.50", "mutr5", 0.5), U3, pt.r3(0.6)] + BASES)
    fu.DATASET_DP = unique(dataset_dp + [("dp_eps3000", "dp", 3000)])
    try:
        fu.ratio()
    finally:
        fu.SIDEINFO, fu.DATASET_MUT, fu.DATASET_DP = sideinfo, dataset_mut, dataset_dp


# ---------------------------------------------------------------- analysis and summary

def per_target(d, name, kind):
    """Per-target recovery: 'plain', 'oracle' (max over plain/JS/Bayes), 'objective' (variant with the lowest attack
    objective), or 'decoder' (max of plain and Bayes only, for the base comparison)."""
    def load(folder, key="accuracy"):
        files = [folder / f"target_{i:03d}.json" for i in range(39)]
        return [json.loads(f.read_text()) for f in files] if all(f.exists() for f in files) else None
    plain = load(fin.tdir(d) / fin.plain_name(d, name))
    if plain is None:
        return None
    variants = [[(x["accuracy"], x.get("objective", np.inf)) for x in plain]]
    if kind == "plain":
        return np.array([v[0] for v in variants[0]])
    js = load(fin.tdir(d) / "aware" / name)
    if js is not None and kind != "decoder":
        variants.append([(x["shrunk"], x["objective"]) for x in js])
    if name.startswith(("dnamut", "digitrr")):
        bayes = load(fin.tdir(d) / "aware_bayes" / name)
        if bayes is None:
            return None
        variants.append([(x["accuracy"], x["objective"]) for x in bayes])
    elif js is None:
        return None
    if kind in ("oracle", "decoder"):
        return np.max([[v[0] for v in var] for var in variants], 0)
    return np.array([min(cands, key=lambda t: t[1])[0] for cands in zip(*variants)])


def ci(values, rng):
    boot = rng.choice(values, (2000, len(values))).mean(1)
    return [float(values.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def f1s(folder, seeds=SEEDS):
    files = [folder / f"{s}.json" for s in seeds]
    return np.array([json.loads(f.read_text())["test"]["f1"] for f in files]) if all(f.exists() for f in files) else None


def holm(raw):
    out, running = {}, 0.
    for i, (key, pv) in enumerate(sorted(raw.items(), key=lambda t: t[1])):
        running = max(running, min(1., (len(raw) - i) * pv))
        out[key] = running
    return out


def win_rule(d, muts, dps, rec, delta=5, strict=False):
    """rec(name, kind) -> mean recovery or None. strict: DP comparator also <= under plain, aware and worst ratio."""
    from scipy import stats
    rr = json.loads((RANGE_OUT / f"ratio_followup_{d}.json").read_text())
    worst = lambda n: max(rr[n]["standard"]["mean"], rr[n]["least_squares"]["mean"]) if n in rr else None   # noqa: E731
    g_ratio, g_tab = GUESS[d]
    res, raw = {}, {}
    for x in muts:
        tx, px, wx = rec(x, "oracle"), rec(x, "plain"), worst(x)
        protected = None not in (tx, px, wx) and wx <= g_ratio + delta and max(tx, px) <= g_tab + delta
        r = {"protected": protected, "aware": tx, "plain": px, "ratio_worst": wx}
        cands = []
        if protected:
            for y in dps:
                ty = rec(y, "oracle")
                if ty is None or ty > tx:
                    continue
                if strict and (rec(y, "plain") is None or rec(y, "plain") > px or worst(y) is None or worst(y) > wx):
                    continue
                cands.append(y)
        if cands:
            best = max(cands, key=lambda y: f1s(pt.fin_util(d, y)).mean())
            diff = f1s(pt.fin_util(d, x)) - f1s(pt.fin_util(d, best))
            r.update(best_dp=best, f1_diff=float(diff.mean()), p_two_sided=float(stats.ttest_1samp(diff, 0).pvalue))
            raw[x] = r["p_two_sided"]
        res[x] = r
    for x, ph in holm(raw).items():
        res[x]["p_holm"], res[x]["wins"] = ph, res[x]["f1_diff"] > 0 and ph < .05
    return res


def clipped_fraction(d):
    from core.recovery_setup import gradient
    out = {"r3": [], "u3": []}
    for i in range(39):
        data, native, truth, labels = _target(d, i)
        raw, _ = gradient(native.make_model(data.num_features), truth, labels, ratio=False)
        tensors = [g.numpy().reshape(-1).astype(np.float64) for g in raw.values()]
        flat = np.concatenate(tensors)
        norm = float(np.linalg.norm(flat))
        flat = flat * min(1.0, C_MED[d] / norm) if norm > 0 else flat
        for key, mode in (("r3", "mutr3"), ("u3", "mutu3")):
            rs = np.concatenate([np.full(t.size, r) for t, r in zip(tensors, ranges(mode, flat, [t.size for t in tensors], C_MED[d]))])
            out[key].append([float((np.abs(flat) > rs).mean()),
                             float((np.clip(np.abs(flat) - rs, 0, None) ** 2).sum() / (flat ** 2).sum())])
    return {k: {"coordinates": float(np.mean([v[0] for v in vals])), "energy_beyond": float(np.mean([v[1] for v in vals]))}
            for k, vals in out.items()}


def analysis(_workers=None):
    rng = np.random.default_rng(910799)
    final = json.loads((RANGE_OUT / "final" / "final_summary.json").read_text())
    cache = {}

    def per(d, n, kind):
        if (d, n, kind) not in cache:
            cache[(d, n, kind)] = per_target(d, n, kind)
        return cache[(d, n, kind)]

    def rec(d):
        return lambda n, kind: None if per(d, n, kind) is None else float(per(d, n, kind).mean())

    doc = {"criteria": json.loads((RANGE_OUT / "criteria_robust.json").read_text()), "datasets": {}}
    for d in DATASETS:
        arms = [n for n in final["arms"][d] if n != "local_only"]
        muts = [n for n in fin.AWARE[d] if n.startswith("dnamut")]
        dps = [n for n in fin.AWARE[d] if n.startswith("dp")]
        row = {"recovery": {}, "thresholds": {}, "strict_comparator": win_rule(d, muts, dps, rec(d), 5, strict=True)}
        for n in arms:
            entry = {}
            for kind in ("plain", "oracle", "objective"):
                v = per(d, n, kind)
                if v is not None:
                    entry[kind] = ci(v, rng)
                    entry[kind + "_share_ge80"] = float((v >= 80).mean())
            row["recovery"][n] = entry
        for delta in (2, 5, 10):
            row["thresholds"][f"guess+{delta}"] = win_rule(d, muts, dps, rec(d), delta)
        row["objective_selected"] = win_rule(
            d, muts, dps, lambda n, kind, r=rec(d): r(n, "objective" if kind == "oracle" else kind), 5)
        row["clipped"] = clipped_fraction(d)
        doc["datasets"][d] = row
    write(ROBUST / "analysis.json", doc)
    for d, row in doc["datasets"].items():
        print(d, "clipped", row["clipped"])
        for name, key in (("strict", "strict_comparator"), ("objective", "objective_selected")):
            print(" ", name, {x: (r.get("wins"), round(r.get("f1_diff", 0), 3)) for x, r in row[key].items() if r["protected"]})
        for t, res in row["thresholds"].items():
            print(" ", t, {x: r.get("wins") for x, r in res.items()})


def summary(_workers=None):
    from scipy import stats
    rng = np.random.default_rng(910798)
    doc = {"criteria": json.loads((RANGE_OUT / "criteria_robust.json").read_text())}

    def mean_of(d, n, kind):
        v = per_target(d, n, kind)
        return None if v is None else float(v.mean())

    # local Adam
    rq3 = {}
    for d in DATASETS:
        rq3[d] = {}
        for k in KS:
            folder = util_dir(d, k)
            loc = f1s(OUT / ("utility" if d == "paysim" else f"{d}/utility") / "local_only") if k == 3 else f1s(folder / "local_only")
            adam = f1s(folder / "local_adam")
            rq3[d][k] = {"local_reset": None if loc is None else float(loc.mean()),
                         "local_adam": None if adam is None else float(adam.mean())}
    doc["localadam"] = rq3
    # bases
    out = {}
    for d in DATASETS:
        out[d] = {}
        for p in LEVELS:
            names = [DNA_LEVEL[p]] + [f"digitrr_b{b}_dna{p:.2f}" for b in (2, 16, 256)]
            rows = {}
            for n in names:
                f = f1s(pt.fin_util(d, n))
                plain, dec = per_target(d, n, "plain"), per_target(d, n, "decoder")
                rows[n] = {"f1": None if f is None else float(f.mean()),
                           "tableak": None if plain is None else ci(plain, rng),
                           "tableak_decoder": None if dec is None else ci(dec, rng)}
            dna = names[0]
            raw, verdict = {}, {}
            if rows[dna]["f1"] is not None and rows[dna]["tableak_decoder"] is not None:
                for n in names[1:]:
                    if rows[n]["f1"] is None or rows[n]["tableak_decoder"] is None:
                        continue
                    diff = f1s(pt.fin_util(d, dna)) - f1s(pt.fin_util(d, n))
                    as_safe = bool(rows[n]["tableak_decoder"][0] <= rows[dna]["tableak_decoder"][0])
                    verdict[n] = {"as_protective": as_safe, "f1_diff": float(diff.mean()),
                                  "p_two_sided": float(stats.ttest_1samp(diff, 0).pvalue),
                                  "dominates_dna": bool(as_safe and diff.mean() < 0)}
                    if as_safe:
                        raw[n] = verdict[n]["p_two_sided"]
                for n, ph in holm(raw).items():
                    verdict[n]["p_holm"] = ph
                better = bool(raw) and all(verdict[n]["f1_diff"] > 0 and verdict[n]["p_holm"] < .05 for n in raw)
                dominated = any(v["dominates_dna"] for v in verdict.values())
                rows["verdict"] = {"vs": verdict, "dna_better": better, "dna_dominated": dominated}
            out[d][f"p{p:.2f}"] = rows
    doc["bases"] = out
    # public range
    doc["public"] = {}
    for d in DATASETS:
        rr = json.loads((RANGE_OUT / f"ratio_followup_{d}.json").read_text())
        n = U3[0]
        f = f1s(pt.fin_util(d, n))
        doc["public"][d] = {"f1": None if f is None else float(f.mean()), "plain": mean_of(d, n, "plain"),
                            "aware": mean_of(d, n, "oracle"), "aware_objective": mean_of(d, n, "objective"),
                            "ratio_worst": max(rr[n]["standard"]["mean"], rr[n]["least_squares"]["mean"]) if n in rr else None}
        dps = [x for x in pt.DP_GRID[d] if per_target(d, x, "oracle") is not None]
        doc["public"][d]["win_rule"] = win_rule(d, [n], dps, lambda x, kind: mean_of(d, x, kind))[n]
    # trained / batch 8
    tr = {}
    for d in DATASETS:
        tr[d] = {}
        for state, batch, count in (("untrained", 1, 39), ("trained", 1, 39), ("untrained", 8, N_BATCH8), ("trained", 8, N_BATCH8)):
            cell = {}
            for name in TRAINED_ARMS:
                if state == "untrained" and batch == 1:
                    if name == "unprotected":
                        files = [ROOT / f"results/recovery_targets/{d}/tableak_batch1/n39/target_{i:03d}/unprotected/result.json" for i in range(39)]
                        vals = [json.loads(f.read_text())["accuracy"]["accuracy_percent"] for f in files] if all(f.exists() for f in files) else None
                    else:
                        v = per_target(d, name, "plain")
                        vals = None if v is None else list(v)
                else:
                    files = [ROBUST / d / f"tableak_{state}_b{batch}" / name / f"target_{i:03d}.json" for i in range(count)]
                    vals = [json.loads(f.read_text())["accuracy"] for f in files] if all(f.exists() for f in files) else None
                failed = 0 if vals is None else sum(v is None for v in vals)
                vals = None if vals is None else [v for v in vals if v is not None]
                cell[name] = None if not vals else {"mean_ci": ci(np.array(vals), rng), "attack_failed": failed}
            tr[d][f"{state}_b{batch}"] = cell
    doc["trained"] = tr
    write(ROBUST / "robust_summary.json", doc)
    print(json.dumps({k: v for k, v in doc.items() if k != "criteria"}, indent=1, default=float)[:25000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["analysis", "localadam", "bases", "public", "trained", "ratio", "summary"])
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    ROBUST.mkdir(parents=True, exist_ok=True)
    criteria_path = RANGE_OUT / "criteria_robust.json"
    if not criteria_path.exists():
        write(criteria_path, {**CRITERIA, "written_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    for step in a.steps:
        globals()[step](a.workers)
