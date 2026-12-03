"""Step 01: DNA mutation on PaySim.

Two measurements per arm, both on the same frozen pipelines:
  * utility: FedAvg training with local batch norm (50 rounds, 3 clients, 11 seeds); each client clips its update
    and sends it as a mutated DNA strand (or with Gaussian DP noise for the comparison arm);
  * privacy: closed-form ratio recovery and TabLeak on the 39 PaySim target records of results/recovery_targets/.

Also: the clip-radius (C) sweep and the cost benchmark. Baseline and client-side DP results are read from
results/earlier_runs/ and results/recovery_targets/.

Usage (from Capstone_Code/):
  python experiments/step01_paysim_core.py --check-mutation
  python experiments/step01_paysim_core.py --utility-mutation --workers 8
  python experiments/step01_paysim_core.py --recovery-mutation --recovery-dp
  python experiments/step01_paysim_core.py --summary
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import sys
import time
import traceback
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import multiprocessing as mp

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

OUT = ROOT / "results/thesis_runs"
SEEDS = list(range(321000, 321011))  # the 11 seeds shared by P34A baseline and P34B DP


def write(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


# ---------------------------------------------------------------- DNA mutation

CLIP, L_NUC = 0.01, 4                   # joint L2 clip (same C as the DP arm); nucleotides per coordinate
NUC = np.array(list("ATGC"))            # dna_mapper: 00 A, 01 T, 10 G, 11 C
NUC_VALUE = {"A": 0, "T": 1, "G": 2, "C": 3}
MUT_ARMS = [("clip", 0.0), ("mut", 0.0), ("mut", 0.1), ("mut", 0.3), ("mut", 0.5), ("mut", 0.74)]
MUT_MODES = ("clip", "mut", "dp", "mutr2", "mutr3", "mutr5", "mutq3", "mutu3", "mutu10",
             "rrb2", "rrb16", "rrb256")


def mut_name(mode, p):
    if mode == "dp":
        return f"dp_eps{int(p)}"
    return {"clip": "clip_only", "mut": f"dnamut_p{p:.2f}"}[mode]


def digit_rates(mode, p):
    return np.full(L_NUC, p)


def dna_mutation_roundtrip(vec, rates, rng, c=CLIP):
    """Client: quantize to L nucleotides and mutate; server: decode A/T/G/C and debias. Returns the server's estimate."""
    n = len(rates)
    levels = 4 ** n - 1
    u = (np.clip(vec, -c, c) + c) / (2 * c) * levels
    low = np.floor(u)
    q = (low + (rng.random(u.size) < (u - low))).astype(np.int64)   # unbiased stochastic rounding
    powers = 4 ** np.arange(n - 1, -1, -1)                     # most significant nucleotide first
    digits = (q[:, None] // powers) % 4
    for k, rate in enumerate(rates):                                  # point mutation to one of the other 3 bases
        hit = rng.random(q.size) < rate
        digits[hit, k] = (digits[hit, k] + rng.integers(1, 4, int(hit.sum()))) % 4
    strand = NUC[digits]                                             # what is uploaded: an A/T/G/C string per coordinate
    observed = np.vectorize(NUC_VALUE.get)(strand) if strand.size < 64 else (
        (strand == "T") * 1 + (strand == "G") * 2 + (strand == "C") * 3)
    estimate = (observed - 2 * rates) / (1 - 4 * rates / 3)          # E[obs] = d(1 - 4p/3) + 2p
    return -c + (estimate @ powers) * (2 * c / levels)


def digit_rr_roundtrip(vec, base, n, eps, rng, c):
    """Same quantization as dna_mutation_roundtrip, with base**n levels: k-ary randomized response (k = base) on each of
    the n digits at eps per digit, then debiasing. base 4, n 4, eps = ln(3(1-p)/p) is the DNA mutation."""
    levels = base ** n - 1
    u = (np.clip(vec, -c, c) + c) / (2 * c) * levels
    low = np.floor(u)
    q = (low + (rng.random(u.size) < (u - low))).astype(np.int64)
    powers = base ** np.arange(n - 1, -1, -1)
    digits = (q[:, None] // powers) % base
    other = 1.0 / (np.exp(eps) + base - 1)                    # probability of each of the other base - 1 symbols
    keep = np.exp(eps) * other
    hit = rng.random(digits.shape) < 1 - keep
    digits[hit] = (digits[hit] + rng.integers(1, base, int(hit.sum()))) % base
    estimate = (digits - other * base * (base - 1) / 2) / (keep - other)   # E[obs] = d(keep - other) + other * sum(v)
    return -c + (estimate @ powers) * (2 * c / levels)


def rrb_digits(base):
    return {2: 8, 4: 4, 16: 2, 256: 1}[base]


def protect_joint(updates, mode, p, rng, c=CLIP):
    """Joint L2 clip at c over all tensors, then DNA quantization + mutation (mut arms) or Gaussian noise (dp, p = eps)."""
    flat = np.concatenate([u.reshape(-1).astype(np.float64) for u in updates])
    norm = float(np.linalg.norm(flat))
    flat = flat * min(1.0, c / norm) if norm > 0 else flat
    if mode == "mut":
        flat = dna_mutation_roundtrip(flat, digit_rates(mode, p), rng, c)
    elif mode.startswith("mutu"):
        # Public range: +-k * C / sqrt(N) for every coordinate (depends only on C and the model size, no side information).
        r = float(mode[4:]) * c / np.sqrt(flat.size)
        flat = dna_mutation_roundtrip(flat, np.full(L_NUC, p), rng, r)
    elif mode.startswith(("mutr", "mutq")):
        # Narrow per-tensor range: +-k times the tensor's RMS (sent as side information), L = 4 nucleotides.
        # mutq: the range is rounded up to a power of two, so the side information is only an exponent.
        k, start = float(mode[4:]), 0
        for u in updates:
            part = flat[start:start + u.size]
            r = k * float(np.sqrt(np.mean(part ** 2)))
            if mode.startswith("mutq") and r > 0:
                r = 2.0 ** np.ceil(np.log2(r))
            if r > 0:
                flat[start:start + u.size] = dna_mutation_roundtrip(part, np.full(L_NUC, p), rng, r)
            start += u.size
    elif mode.startswith("rrb"):
        # Base ablation: 256 levels written in another base, at the per-value eps of DNA mutation with probability p
        # (4 ln(3(1-p)/p), split evenly over the digits); range +-3 RMS per tensor as in mutr3.
        base, start = int(mode[3:]), 0
        n = rrb_digits(base)
        eps = L_NUC * np.log(3 * (1 - p) / p) / n
        for u in updates:
            part = flat[start:start + u.size]
            r = 3.0 * float(np.sqrt(np.mean(part ** 2)))
            if r > 0:
                flat[start:start + u.size] = digit_rr_roundtrip(part, base, n, eps, rng, r)
            start += u.size
    elif mode == "dp":
        flat = flat + rng.normal(0.0, DP_SD[int(p)] / 0.01 * c, flat.size)   # noise SD scales with C (same sigma)
    out, start = [], 0
    for u in updates:
        out.append(flat[start:start + u.size].reshape(u.shape).astype(np.float32))
        start += u.size
    return out


def check_mutation():
    rng = np.random.default_rng(1)
    x = rng.uniform(-CLIP, CLIP, 200_000)
    for mode, p in MUT_ARMS[1:]:
        est = dna_mutation_roundtrip(x, digit_rates(mode, p), rng)
        print(f"{mut_name(mode, p)}: bias {np.mean(est - x):+.2e}  noise SD {np.std(est - x) / CLIP:.3f} C"
              f"  eps per nucleotide {np.log(3 * (1 - p) / p) if p > 0 else float('inf'):.2f}")


# ---------------------------------------------------------------- utility

def train_job(mode, m, seed, path_string, c=CLIP, dataset="paysim", k=3):
    from core import data_prep_and_fedavg as p
    from core.local_bn_training import domains, guard, broadcast, assert_payload, checked_probabilities
    path = Path(path_string)
    if path.exists():
        return {"path": path_string, "skipped": True}
    started = time.time()
    rounds, alpha, lr = 50, 0.95, 1e-3
    persistent = mode == "local_adam"   # local-only control whose Adam state is kept across rounds
    mode = "local" if persistent else mode
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    prepared = p.OUT / "prepared" / dataset
    x = np.load(prepared / "train_x.npy", mmap_mode="r")
    y = np.load(prepared / "train_y.npy", mmap_mode="r")
    categories = np.load(prepared / "train_categories.npy")
    partitions = p._mild_non_iid_client_indices(p.pd.DataFrame({"type": categories}), y, k, seed)
    loaders = [p.DataLoader(p.TensorDataset(torch.from_numpy(np.array(x[idx], copy=True)),
              torch.from_numpy(np.array(y[idx], copy=True)[:, None])), batch_size=1024,
              shuffle=True, num_workers=0, drop_last=False,
              generator=torch.Generator().manual_seed(seed + client)) for client, idx in enumerate(partitions)]
    initial = p.FraudMLP(x.shape[1]).cpu()
    bn, allowed = domains(initial)
    clients = [copy.deepcopy(initial) for _ in range(k)]
    global_parameters = OrderedDict((name, initial.state_dict()[name].clone()) for name in allowed)
    loss_function = p.BinaryFocalLoss(alpha=alpha, gamma=2.)
    optimizers = [torch.optim.Adam(net.parameters(), lr=lr) for net in clients] if persistent else None
    for round_number in range(1, rounds + 1):
        states = []
        for client, (local, loader) in enumerate(zip(clients, loaders)):
            if mode != "local":
                broadcast(local, global_parameters, bn, allowed)
            local.train()
            optimizer = optimizers[client] if persistent else torch.optim.Adam(local.parameters(), lr=lr)
            for features, labels in loader:
                optimizer.zero_grad()
                loss = loss_function(local(features), labels)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite loss")
                loss.backward()
                optimizer.step()
            guard(local, f"round{round_number}/client{client}/trained")
            state = OrderedDict((name, local.state_dict()[name].detach().clone()) for name in allowed)
            sent = OrderedDict()
            if mode == "local":
                continue
            if mode in MUT_MODES:
                rng = np.random.default_rng(p.derive_seed(seed, "capstone-dna-mutation", round_number, client))
                updates = [(t - global_parameters[n]).numpy() for n, t in state.items()]
                for (name, tensor), moved in zip(state.items(), protect_joint(updates, mode, m, rng, c)):
                    sent[name] = global_parameters[name] + torch.from_numpy(moved).to(tensor.dtype)
                assert_payload(sent, bn, allowed)
                states.append(sent)
                continue
            raise ValueError("unknown mode " + mode)
        if mode != "local":
            global_parameters = p.fed_avg(states, list(map(len, partitions)))
    client_docs = []
    for client, local in enumerate(clients):
        if mode != "local":   # local-only control: each client keeps its own model, nothing is shared
            broadcast(local, global_parameters, bn, allowed)
        values = {}
        for split in ("validation", "test"):
            probability = checked_probabilities(local, np.load(prepared / (split + "_x.npy"), mmap_mode="r"))
            labels = np.load(prepared / (split + "_y.npy"))
            if split == "validation":
                threshold = float(p.tune_threshold(labels, probability))
            values[split] = p.metrics(labels, probability, threshold)
        client_docs.append({"client": client, "threshold": threshold, **values})
    doc = {"status": "COMPLETED", "dataset": dataset, "mode": mode, "mix": m, "seed": seed, "C": c, "num_clients": k, "persistent_adam": persistent,
           "clients": client_docs,
           "elapsed_seconds": time.time() - started}
    for split in ("validation", "test"):
        doc[split] = {k: float(np.mean([c[split][k] for c in client_docs])) for k in ("f1", "auc_roc", "pr_auc")}
    write(path, doc)
    return {"path": path_string, "skipped": False, "f1": doc["test"]["f1"]}


def utility(workers, arm_list=None):
    arm_name = mut_name
    arm_list = arm_list or MUT_ARMS
    jobs = [(mode, m, s) for mode, m in arm_list for s in SEEDS]
    todo = [j for j in jobs if not (OUT / "utility" / arm_name(j[0], j[1]) / f"{j[2]}.json").exists()]
    print(f"utility: {len(jobs) - len(todo)} done, {len(todo)} to run", flush=True)
    start = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(train_job, mode, m, s, str(OUT / "utility" / arm_name(mode, m) / f"{s}.json")):
                   (mode, m, s) for mode, m, s in todo}
        for n, future in enumerate(as_completed(futures), 1):
            mode, m, s = futures[future]
            try:
                r = future.result()
                print(f"[{n}/{len(todo)}] {arm_name(mode, m)} seed {s} F1 {r.get('f1', 'skip')} "
                      f"({(time.time() - start) / 60:.1f} min)", flush=True)
            except Exception:
                write(OUT / "utility" / arm_name(mode, m) / f"{s}.failure.json", {"traceback": traceback.format_exc()})
                print(f"[{n}/{len(todo)}] FAILED {arm_name(mode, m)} seed {s}", flush=True)


# ---------------------------------------------------------------- recovery

def recovery_mutation():
    from core.recovery_setup import PreparedDataset, PREPARED, ratio_model, gradient, ratio_decode
    from core.recovery_setup import native
    from core.privacy.seed_manager import derive_seed
    data = PreparedDataset("paysim", "ratio_batch1")
    manifest = json.loads((ROOT / "results/recovery_targets/paysim/targets.json").read_text())
    targets = manifest["source_ids"]["ratio_batch1"]["n39"]
    source = np.load(PREPARED / "paysim" / "train_source_ids.npy")
    mapping = {int(v): i for i, v in enumerate(source)}
    rows = {}
    for mode, p in MUT_ARMS:
        scores = []
        for index, ids in enumerate(targets):
            truth = data.Xtrain[[mapping[v] for v in ids]].clone()
            labels = data.ytrain[[mapping[v] for v in ids]].clone()
            net = ratio_model(data.num_features)
            raw, _ = gradient(net, data.de_standardize(truth), labels, ratio=True)
            rng = np.random.default_rng(derive_seed(910332, "capstone-mutation-recovery", mut_name(mode, p), index))
            payload = [torch.from_numpy(a) for a in protect_joint([g.numpy() for g in raw.values()], mode, p, rng)]
            try:
                record, _ = ratio_decode(list(raw), payload)
                score = native.measure(data, truth, (record - data.mean) / data.std)["accuracy_percent"]
            except (ValueError, FloatingPointError):
                score = None
            scores.append({"target": index, "accuracy": score})
        valid = [s["accuracy"] for s in scores if s["accuracy"] is not None]
        name = mut_name(mode, p)
        rows[name] = {"mode": mode, "p": p, "median": float(np.median(valid)), "mean": float(np.mean(valid)),
                      "n_valid": len(valid), "targets": scores}
        print(f"{name}: median {rows[name]['median']:.1f}, mean {rows[name]['mean']:.1f}, valid {len(valid)}/39", flush=True)
    write(OUT / "recovery_paysim_ratio_n39_mutation.json", rows)


TABLEAK_ARMS = ["dnamut_p0.00", "dnamut_p0.10", "dnamut_p0.30"]


def parse_arm(name):
    if name.startswith(("dnamut_r", "dnamut_q", "dnamut_u")):
        return "mut" + name[7] + name[8:].split("_p")[0], float(name.split("_p")[1])
    if name.startswith("dp_eps"):
        return "dp", int(name[6:])
    if name.startswith("digitrr_b"):                 # digitrr_b{base}_dna{p}: per-value eps of DNA mutation at p
        return "rrb" + name[9:].split("_")[0], float(name.split("_dna")[1])
    return "mut", float(name.split("_p")[1])


def tableak_job(name, index, dataset="paysim", c=None):
    """priority34c tableak_batch1 job (same targets, model, estimator seed) with a capstone defense."""
    torch.set_num_threads(1)
    from core.recovery_setup import PreparedDataset, PREPARED, gradient
    from core.recovery_setup import native
    from core.privacy.seed_manager import derive_seed
    path = (OUT if dataset == "paysim" else OUT / dataset) / "tableak" / name / f"target_{index:03d}.json"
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
    if name.startswith("C_") and dataset == "paysim":
        mode, value, c = c_lookup(name)
    elif name.startswith("C_"):
        mode, value = parse_arm(name.split("_", 2)[2])
    else:
        mode, value = parse_arm(name)
    c = CLIP if c is None else c
    rng = np.random.default_rng(derive_seed(910333, "capstone-tableak", name, index))
    variants = [("plain", [torch.from_numpy(a) for a in protect_joint([g.numpy() for g in raw.values()], mode, value, rng, c)])]
    seed = derive_seed(340400, "p34c-attack", dataset, "tableak_batch1", "n39", index)
    best = None
    for variant, observed in variants:
        rec, _, losses = native.native_recover(net, data, observed, labels, seed, mode="plain")
        if best is None or min(losses) < best[0]:
            best = (float(min(losses)), variant, rec)
    score = native.measure(data, truth, best[2])["accuracy_percent"]
    doc = {"arm": name, "target": index, "accuracy": score, "variant": best[1], "objective": best[0],
           "elapsed_seconds": time.time() - started}
    write(path, doc)
    return doc


def tableak(workers, arm_list=None):
    todo = [(a, i) for a in (arm_list or TABLEAK_ARMS) for i in range(39) if not (OUT / "tableak" / a / f"target_{i:03d}.json").exists()]
    print(f"tableak: {len(todo)} jobs", flush=True)
    start = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(tableak_job, a, i): (a, i) for a, i in todo}
        for n, future in enumerate(as_completed(futures), 1):
            a, i = futures[future]
            try:
                r = future.result()
                print(f"[{n}/{len(todo)}] {a} target {i}: {r['accuracy']:.1f} ({(time.time() - start) / 60:.1f} min)", flush=True)
            except Exception:
                write(OUT / "tableak" / a / f"target_{i:03d}.failure.json", {"traceback": traceback.format_exc()})
                print(f"[{n}/{len(todo)}] FAILED {a} target {i}", flush=True)


DP_SD = {1: 0.6930, 3: 0.2400, 10: 0.08031273039270019,   # joint clip C=0.01, 50 rounds, delta=1e-5
         1000: 0.0035197361203596913, 1000000: 0.00010033988266583718,   # priority35b_design.account
         3000: 0.0019423441157714696, 10000: 0.0010345061828063154, 30000: 0.0005887712757806421,
         100000: 0.00031963903923863635,   # same formula, off the frozen grid (frontier fill)
         30: 0.03278707569370402, 100: 0.013953038273947622, 300: 0.007014266325612166,   # fine DP grid
         5000: 0.0014837022039762354, 7000: 0.0012446835355461332}


def recovery_dp():
    """Client-side DP arm of priority34c (local_payload) at eps 1, 3, 10 with fresh noise seeds."""
    from core.recovery_setup import PreparedDataset, PREPARED, ratio_model, gradient, ratio_decode
    from core.recovery_setup import native
    from core.privacy.seed_manager import derive_seed
    data = PreparedDataset("paysim", "ratio_batch1")
    manifest = json.loads((ROOT / "results/recovery_targets/paysim/targets.json").read_text())
    targets = manifest["source_ids"]["ratio_batch1"]["n39"]
    source = np.load(PREPARED / "paysim" / "train_source_ids.npy")
    mapping = {int(v): i for i, v in enumerate(source)}
    rows = {}
    for eps, sd in DP_SD.items():
        scores = []
        for index, ids in enumerate(targets):
            truth = data.Xtrain[[mapping[v] for v in ids]].clone()
            labels = data.ytrain[[mapping[v] for v in ids]].clone()
            net = ratio_model(data.num_features)
            raw, _ = gradient(net, data.de_standardize(truth), labels, ratio=True)
            norm = float(torch.sqrt(sum(g.double().square().sum() for g in raw.values())))
            factor = min(1., .01 / norm) if norm > 0 else 1.
            generator = torch.Generator().manual_seed(derive_seed(910331, "capstone-dp", eps, index))
            payload = [((g.double() * factor * (1 - 4 * np.finfo(np.float32).eps))
                        + torch.randn(g.shape, dtype=torch.float64, generator=generator) * sd).to(g)
                       for g in raw.values()]
            record, _ = ratio_decode(list(raw), payload)
            score = native.measure(data, truth, (record - data.mean) / data.std)["accuracy_percent"]
            scores.append({"target": index, "accuracy": score})
        valid = [s["accuracy"] for s in scores]
        rows[f"dp_eps{eps}"] = {"epsilon": eps, "noise_sd": sd, "median": float(np.median(valid)),
                                "mean": float(np.mean(valid)), "n_valid": len(valid), "targets": scores}
        print(f"dp eps{eps}: median {rows[f'dp_eps{eps}']['median']:.1f}, mean {np.mean(valid):.1f}", flush=True)
    write(OUT / "recovery_paysim_ratio_n39_dp.json", rows)


# ---------------------------------------------------------------- clip-radius sweep

C_MED = json.loads((ROOT / "results/clip_norms/baseline_clip_values.json").read_text())["values"]["paysim"]
C_VALUES = {"cmed": C_MED["C_med"]}
# Only the two arms used by the thesis: clip at C_med with no noise (row "no protection") and DP eps 10 at C_med.
CSWEEP = [("cmed", "clip", 0.0), ("cmed", "dp", 10)]
CSWEEP_TABLEAK = [("cmed", "dp", 10)]


def c_name(tag, mode, p):
    return f"C_{tag}_{mut_name(mode, p)}"


def c_lookup(name):
    tag, mode, p = next(a for a in CSWEEP + CSWEEP_TABLEAK if c_name(*a) == name)
    return mode, p, C_VALUES.get(tag, CLIP)


def utility_c(workers):
    jobs = [(c_name(*a), a, s) for a in CSWEEP for s in SEEDS]
    todo = [j for j in jobs if not (OUT / "utility" / j[0] / f"{j[2]}.json").exists()]
    print(f"utility C-sweep: {len(jobs) - len(todo)} done, {len(todo)} to run", flush=True)
    start = time.time()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(train_job, mode, p, s, str(OUT / "utility" / name / f"{s}.json"), C_VALUES[tag]):
                   (name, s) for name, (tag, mode, p), s in todo}
        for n, future in enumerate(as_completed(futures), 1):
            name, s = futures[future]
            try:
                r = future.result()
                print(f"[{n}/{len(todo)}] {name} seed {s} F1 {r.get('f1', 'skip')} ({(time.time() - start) / 60:.1f} min)", flush=True)
            except Exception:
                write(OUT / "utility" / name / f"{s}.failure.json", {"traceback": traceback.format_exc()})
                print(f"[{n}/{len(todo)}] FAILED {name} seed {s}", flush=True)


def recovery_c():
    """Ratio recovery for the C-sweep arms; also records how often the clip binds on the single gradient."""
    from core.recovery_setup import PreparedDataset, PREPARED, ratio_model, gradient, ratio_decode
    from core.recovery_setup import native
    from core.privacy.seed_manager import derive_seed
    data = PreparedDataset("paysim", "ratio_batch1")
    targets = json.loads((ROOT / "results/recovery_targets/paysim/targets.json").read_text())["source_ids"]["ratio_batch1"]["n39"]
    source = np.load(PREPARED / "paysim" / "train_source_ids.npy")
    mapping = {int(v): i for i, v in enumerate(source)}
    rows = {}
    for tag, mode, p in CSWEEP:
        name, c = c_name(tag, mode, p), C_VALUES[tag]
        scores, bound = [], 0
        for index, ids in enumerate(targets):
            truth = data.Xtrain[[mapping[v] for v in ids]].clone()
            labels = data.ytrain[[mapping[v] for v in ids]].clone()
            net = ratio_model(data.num_features)
            raw, _ = gradient(net, data.de_standardize(truth), labels, ratio=True)
            bound += float(torch.sqrt(sum(g.double().square().sum() for g in raw.values()))) > c
            rng = np.random.default_rng(derive_seed(910334, "capstone-c-recovery", name, index))
            payload = [torch.from_numpy(a) for a in protect_joint([g.numpy() for g in raw.values()], mode, p, rng, c)]
            try:
                record, _ = ratio_decode(list(raw), payload)
                score = native.measure(data, truth, (record - data.mean) / data.std)["accuracy_percent"]
            except (ValueError, FloatingPointError):
                score = None
            scores.append({"target": index, "accuracy": score})
        valid = [s["accuracy"] for s in scores if s["accuracy"] is not None]
        rows[name] = {"C": c, "mode": mode, "p": p, "median": float(np.median(valid)), "mean": float(np.mean(valid)),
                      "n_valid": len(valid), "clip_binds": bound, "targets": scores}
        print(f"{name}: median {rows[name]['median']:.1f}, mean {rows[name]['mean']:.1f}, clip binds {bound}/39", flush=True)
    write(OUT / "recovery_paysim_ratio_n39_csweep.json", rows)


# ---------------------------------------------------------------- cost

def split_roundtrip(vec, rates, rng, c=CLIP):
    """dna_mutation_roundtrip split into client (encode + mutate -> packed 2-bit strand) and server (decode + debias)."""
    n = len(rates)
    levels, powers = 4 ** n - 1, 4 ** np.arange(n - 1, -1, -1)
    def client():
        u = (np.clip(vec, -c, c) + c) / (2 * c) * levels
        low = np.floor(u)
        q = (low + (rng.random(u.size) < (u - low))).astype(np.int64)
        digits = (q[:, None] // powers) % 4
        for k, rate in enumerate(rates):
            hit = rng.random(q.size) < rate
            digits[hit, k] = (digits[hit, k] + rng.integers(1, 4, int(hit.sum()))) % 4
        flat = digits.astype(np.uint8).reshape(-1)
        flat = np.pad(flat, (0, -flat.size % 4))
        return (flat[0::4] << 6 | flat[1::4] << 4 | flat[2::4] << 2 | flat[3::4]).astype(np.uint8)   # 4 nucleotides/byte
    def server(packed, size):
        digits = np.stack([packed >> 6, packed >> 4 & 3, packed >> 2 & 3, packed & 3], 1).reshape(-1)[:size * n]
        estimate = (digits.reshape(size, n) - 2 * rates) / (1 - 4 * rates / 3)
        return -c + (estimate @ powers) * (2 * c / levels)
    return client, server


def bench(repeats=50):
    from core import data_prep_and_fedavg as p
    from core.local_bn_training import domains
    model = p.FraudMLP(13)
    _, allowed = domains(model)
    shapes = [tuple(model.state_dict()[n].shape) for n in allowed]
    rng = np.random.default_rng(0)
    updates = [(rng.normal(size=sh) * 1e-2).astype(np.float32) for sh in shapes]
    d = sum(u.size for u in updates)
    def timed(fn):
        fn()
        t = time.perf_counter()
        for _ in range(repeats):
            out = fn()
        return (time.perf_counter() - t) / repeats * 1e3, out
    rows = {"n_coordinates": d, "n_tensors": len(updates), "repeats": repeats}
    rows["clip_only_ms"], _ = timed(lambda: protect_joint(updates, "clip", 0, rng))
    rows["dp_eps10_ms"], _ = timed(lambda: protect_joint(updates, "dp", 10, rng))
    rows["dnamut_p0.30_roundtrip_ms"], _ = timed(lambda: protect_joint(updates, "mut", .3, rng))
    flat = np.concatenate([u.ravel() for u in updates]).astype(np.float64)
    for L in (4,):
        client, server = split_roundtrip(flat * min(1, CLIP / np.linalg.norm(flat)), np.full(L, .3), rng)
        rows[f"dnamut_L{L}_client_ms"], packed = timed(client)
        rows[f"dnamut_L{L}_server_ms"], _ = timed(lambda: server(packed, d))
        rows[f"dnamut_L{L}_payload_bytes"] = int(packed.nbytes)
    rows["float32_payload_bytes"] = 4 * d
    rows["ascii_strand_L4_bytes"] = 4 * d
    times = [json.loads(x.read_text())["elapsed_seconds"] for x in (OUT / "utility" / "clip_only").glob("*.json")]
    rows["local_training_ms_per_client_round_approx"] = float(np.mean(times)) / 50 / 3 * 1e3
    rows["note"] = ("single process, numpy, Apple CPU; other jobs were running, so absolute times are indicative. "
                    "Training time is the whole job (3 clients, 50 rounds, sequential) divided by 150 and includes evaluation.")
    write(OUT / "cost_benchmark.json", rows)
    for k, v in rows.items():
        print(k, round(v, 3) if isinstance(v, float) else v)


def summary():
    from scipy import stats
    def f1s(folder):
        out = {}
        for s in SEEDS:
            path = folder / f"{s}.json"
            if path.exists():
                d = json.loads(path.read_text())
                out[s] = (d["test"]["f1"], d["test"]["auc_roc"])
        return out
    base = f1s(ROOT / "results/earlier_runs/local_bn_fedavg/jobs/paysim/baseline")
    # F1 of the first DP rows: the server-side DP runs (the stored summary.json was built from these).
    folders = {f"dp_eps{e}": ROOT / f"results/earlier_runs/server_dp/jobs/paysim/dp_global_eps{e}" for e in (1, 3, 10)}
    folders.update({mut_name(mode, q): OUT / "utility" / mut_name(mode, q) for mode, q in MUT_ARMS})
    rec = json.loads((OUT / "recovery_paysim_ratio_n39_dp.json").read_text())
    rec.update(json.loads((OUT / "recovery_paysim_ratio_n39_mutation.json").read_text()))
    rows = []
    for name, folder in folders.items():
        arm = f1s(folder)
        paired = [s for s in SEEDS if s in arm and s in base]
        row = {"arm": name, "n_seeds": len(paired), "recovery_median": rec[name]["median"],
               "recovery_mean": rec[name]["mean"]}
        if len(paired) >= 2:
            for k, label in ((0, "f1"), (1, "auc")):
                diff = np.array([arm[s][k] - base[s][k] for s in paired])
                half = stats.t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
                row.update({f"{label}": float(np.mean([arm[s][k] for s in paired])),
                            f"d{label}": float(diff.mean()), f"d{label}_lower": float(diff.mean() - half),
                            f"d{label}_upper": float(diff.mean() + half)})
        rows.append(row)
    doc = {"baseline_f1": float(np.mean([v[0] for v in base.values()])),
           "baseline_auc": float(np.mean([v[1] for v in base.values()])),
           "data_free_mean_mode_recovery": 66.7, "rows": rows}
    write(OUT / "summary.json", doc)
    for r in rows:
        print(f"{r['arm']:<16} n={r['n_seeds']:>2}  F1 {r.get('f1', float('nan')):.4f}  "
              f"dF1 {r.get('df1', float('nan')):+.4f} [{r.get('df1_lower', float('nan')):+.4f}, {r.get('df1_upper', float('nan')):+.4f}]  "
              f"recovery median {r['recovery_median']:.1f} mean {r['recovery_mean']:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recovery-dp", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--utility-c", action="store_true")
    ap.add_argument("--recovery-c", action="store_true")
    ap.add_argument("--tableak-c", action="store_true")
    ap.add_argument("--check-mutation", action="store_true")
    ap.add_argument("--tableak", action="store_true")
    ap.add_argument("--tableak-one", nargs=2)
    ap.add_argument("--utility-mutation", action="store_true")
    ap.add_argument("--recovery-mutation", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a, _ = ap.parse_known_args()
    if a.recovery_dp:
        recovery_dp()
    if a.check_mutation:
        check_mutation()
    if a.utility_mutation:
        utility(a.workers)
    if a.tableak_one:
        print(tableak_job(a.tableak_one[0], int(a.tableak_one[1])))
    if a.tableak:
        tableak(a.workers)
    if a.recovery_mutation:
        recovery_mutation()
    if a.utility_c:
        utility_c(a.workers)
    if a.recovery_c:
        recovery_c()
    if a.tableak_c:
        tableak(a.workers, [c_name(*t) for t in CSWEEP_TABLEAK])
    if a.bench:
        bench()
    if a.summary:
        summary()


if __name__ == "__main__":
    main()
