"""Capstone follow-up: v1 mix-ratio sweep and DNA-seed ablation on PaySim.

Two measurements per arm, both reusing the paper's frozen pipelines:
  * utility: Config-C FedAvg training (local BN, 50 rounds, K=3), identical to
    local_bn_training.train_job except for the upload transform;
  * privacy: closed-form ratio recovery on the 39 fresh PaySim ratio_batch1
    targets of priority34c, scored with the same feature-accuracy metric.

Arms: v1 with seed_mode="dna" (the paper's per-block seed, data-dependent via
nucleotide counts) or seed_mode="index" (same formula without the nucleotide
terms: key + tensor/block index only), for mix ratios m in MIXES. Baseline,
v1 at m=0.08 and client-side DP results are read from results/earlier_runs/ and
results/recovery_targets/ (earlier project phases priority34a/34b/34c).

Usage (from Capstone_Code/):
  python experiments/step01_paysim_core.py --check
  python experiments/step01_paysim_core.py --utility --workers 8
  python experiments/step01_paysim_core.py --recovery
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

from core.dna_encoder import transform_defense as td
from core.dna_encoder.transform_defense import DNATransformConfig, transform_update_array

OUT = ROOT / "results/thesis_runs"
MIXES = (0.08, 0.2, 0.35, 0.5, 0.75, 1.0)
SEEDS = list(range(321000, 321011))  # the 11 seeds shared by P34A baseline and P34B DP
KEEP, SHRINK, BLOCK = 0.88, 0.45, 256


def arms():
    result = []
    for mode in ("dna", "index"):
        for m in MIXES:
            if mode == "dna" and m == 0.08:
                continue  # reused from priority34a
            result.append((mode, m))
    return result


def arm_name(mode, m):
    return f"v1_{mode}_m{m:.2f}"


def write(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def block_seed(block, base_seed, tensor_index, block_index, mode):
    if mode == "dna":
        return td._dna_block_seed_from_float32_block(block, base_seed, tensor_index, block_index)
    if mode == "index":
        return int((base_seed + 1_000_003 * tensor_index + 97_409 * block_index) % (2**31))
    raise ValueError("unknown seed mode " + mode)


def transform_v1(array, m, seed, tensor_index, mode):
    """transform_update_array with a configurable mix ratio and seed source."""
    flat = np.asarray(array, dtype=np.float32).reshape(-1).copy()
    out = flat.copy()
    for blocks, start in enumerate(range(0, flat.size, BLOCK)):
        block = flat[start:start + BLOCK]
        rng = np.random.default_rng(block_seed(block, seed, tensor_index, blocks, mode))
        permuted = block[rng.permutation(block.size)]
        attenuated = permuted.copy()
        if block.size > 1:
            threshold = np.quantile(np.abs(permuted), 1.0 - KEEP)
            attenuated[np.abs(permuted) < threshold] *= SHRINK
        out[start:start + block.size] = ((1.0 - m) * block + m * attenuated).astype(np.float32, copy=False)
    return out.reshape(np.shape(array)).astype(np.float32, copy=False)


def check():
    rng = np.random.default_rng(0)
    for shape in [(128, 13), (128,), (64, 128), (1,)]:
        x = rng.normal(size=shape).astype(np.float32)
        ref = transform_update_array(x, DNATransformConfig(block_size=256, mix_ratio=.08, keep_ratio=KEEP,
                                                           shrink_factor=SHRINK, seed=12345), tensor_index=2)[0]
        mine = transform_v1(x, .08, 12345, 2, "dna")
        assert np.array_equal(ref, mine), shape
    print("transform_v1(dna, m=0.08) is bit-identical to transform_update_array")


# ---------------------------------------------------------------- DNA mutation

CLIP, L_NUC = 0.01, 4                   # joint L2 clip (same C as the DP arm); nucleotides per coordinate
NUC = np.array(list("ATGC"))            # dna_mapper: 00 A, 01 T, 10 G, 11 C
NUC_VALUE = {"A": 0, "T": 1, "G": 2, "C": 3}
MUT_ARMS = [("clip", 0.0), ("mut", 0.0), ("mut", 0.1), ("mut", 0.3), ("mut", 0.5), ("mut", 0.74), ("mutpw", 0.3)]
MUT8_ARMS = [("mut8", 0.0), ("mut8", 0.1), ("mut8", 0.3)]   # finer quantization: 8 nucleotides = 65,535 levels
MUT_MODES = ("clip", "mut", "mutpw", "mut8", "dp", "mutr2", "mutr3", "mutr5", "mutq3", "mutu3", "mutu10",
             "rrb2", "rrb16", "rrb256")


def n_nuc(mode):
    return 8 if mode == "mut8" else L_NUC


def mut_name(mode, p):
    if mode == "dp":
        return f"dp_eps{int(p)}"
    return {"clip": "clip_only", "mut": f"dnamut_p{p:.2f}", "mutpw": f"dnamut_pw_p{p:.2f}",
            "mut8": f"dnamut_L8_p{p:.2f}"}[mode]


def digit_rates(mode, p):
    # mutpw: the most significant nucleotide mutates at p/4, the others at p.
    return np.array([p / 4] + [p] * (L_NUC - 1)) if mode == "mutpw" else np.full(n_nuc(mode), p)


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
    if mode in ("mut", "mutpw", "mut8"):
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
    for mode, p in MUT_ARMS[1:] + MUT8_ARMS:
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
    cosines = []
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
            # Same per-round, per-client key as priority34a (dna_v1_conservative).
            key = p.derive_seed(p.derive_seed(seed, "rq2-dna-transform"), "dna_transform", round_number, client)
            for i, (name, tensor) in enumerate(state.items()):
                update = (tensor - global_parameters[name]).numpy().astype(np.float32, copy=False)
                moved = transform_v1(update, m, key, i, mode)
                denom = float(np.linalg.norm(update) * np.linalg.norm(moved))
                if denom > 0:
                    cosines.append(float(np.dot(update.ravel(), moved.ravel()) / denom))
                sent[name] = global_parameters[name] + torch.from_numpy(moved.copy()).to(tensor.dtype)
            assert_payload(sent, bn, allowed)
            states.append(sent)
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
           "mean_update_cosine": float(np.mean(cosines)) if cosines else None,
           "elapsed_seconds": time.time() - started}
    for split in ("validation", "test"):
        doc[split] = {k: float(np.mean([c[split][k] for c in client_docs])) for k in ("f1", "auc_roc", "pr_auc")}
    write(path, doc)
    return {"path": path_string, "skipped": False, "f1": doc["test"]["f1"]}


def any_name(mode, m):
    return mut_name(mode, m) if mode in MUT_MODES else arm_name(mode, m)


def utility(workers, mutation=False, arm_list=None):
    arm_name = any_name
    arm_list = arm_list or (MUT_ARMS if mutation else arms())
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

def ratio_objective(net, record, labels, names, observed, gradient):
    candidate, _ = gradient(net, record, labels, ratio=True)
    a = torch.cat([g.double().reshape(-1) for g in candidate.values()])
    b = torch.cat([g.double().reshape(-1) for g in observed])
    return float(1. - torch.dot(a, b) / (torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)))


def debias(payload, m):
    # Generalizes priority33b_comparators.debias_blocks (written for m = 0.08).
    out = []
    for tensor in payload:
        flat = tensor.flatten()
        out.append(torch.cat([(part - m * part.mean()) / (1 - m) for part in flat.split(BLOCK)]).reshape_as(tensor))
    return out


def recovery():
    from core.recovery_setup import PreparedDataset, PREPARED, ratio_model, gradient, ratio_decode, V1
    from core.recovery_setup import native
    data = PreparedDataset("paysim", "ratio_batch1")
    manifest = json.loads((ROOT / "results/recovery_targets/paysim/targets.json").read_text())
    targets = manifest["source_ids"]["ratio_batch1"]["n39"]
    source = np.load(PREPARED / "paysim" / "train_source_ids.npy")
    mapping = {int(v): i for i, v in enumerate(source)}
    rows = {}
    for mode, m in [("dna", 0.08)] + arms():
        name = arm_name(mode, m)
        scores = []
        for index, ids in enumerate(targets):
            truth = data.Xtrain[[mapping[v] for v in ids]].clone()
            labels = data.ytrain[[mapping[v] for v in ids]].clone()
            net = ratio_model(data.num_features)
            raw, _ = gradient(net, data.de_standardize(truth), labels, ratio=True)
            names = list(raw)
            payload = [torch.from_numpy(transform_v1(g.numpy(), m, V1.seed, i, mode).copy())
                       for i, g in enumerate(raw.values())]
            variants = [("plain", payload)] + ([("structure_debias", debias(payload, m))] if m < 1 else [])
            candidates = []
            for variant, observed in variants:
                try:
                    record, _ = ratio_decode(names, observed)
                    objective = ratio_objective(net, record, labels, names, observed, gradient)
                except (ValueError, FloatingPointError):
                    continue
                if np.isfinite(objective):
                    candidates.append((objective, variant, (record - data.mean) / data.std))
            if not candidates:
                scores.append({"target": index, "accuracy": None, "variant": None})
                continue
            objective, variant, rec = min(candidates, key=lambda c: c[0])
            score = native.measure(data, truth, rec)["accuracy_percent"]
            scores.append({"target": index, "accuracy": score, "variant": variant})
        valid = [s["accuracy"] for s in scores if s["accuracy"] is not None]
        rows[name] = {"mode": mode, "mix": m, "median": float(np.median(valid)) if valid else None,
                      "mean": float(np.mean(valid)) if valid else None, "n_valid": len(valid), "targets": scores}
        print(f"{name}: median {rows[name]['median']}, mean {rows[name]['mean']:.1f}, valid {len(valid)}/39", flush=True)
    write(OUT / "recovery_paysim_ratio_n39.json", rows)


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
    for mode, p in MUT_ARMS + MUT8_ARMS:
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


TABLEAK_ARMS = ["dnamut_p0.00", "dnamut_p0.10", "dnamut_p0.30", "v1_dna_m0.50", "v1_dna_m0.75", "v1_dna_m1.00"]


def parse_arm(name):
    if name.startswith(("dnamut_r", "dnamut_q", "dnamut_u")):
        return "mut" + name[7] + name[8:].split("_p")[0], float(name.split("_p")[1])
    if name.startswith("dp_eps"):
        return "dp", int(name[6:])
    if name.startswith("digitrr_b"):                 # digitrr_b{base}_dna{p}: per-value eps of DNA mutation at p
        return "rrb" + name[9:].split("_")[0], float(name.split("_dna")[1])
    if name.startswith("v1_"):
        return name.split("_")[1], float(name.split("_m")[1])
    if name.startswith("dnamut_L8_"):
        return "mut8", float(name.split("_p")[1])
    if name.startswith("dnamut_pw_"):
        return "mutpw", float(name.split("_p")[1])
    return "mut", float(name.split("_p")[1])


def tableak_job(name, index, dataset="paysim", c=None):
    """priority34c tableak_batch1 job (same targets, model, estimator seed) with a capstone defense."""
    torch.set_num_threads(1)
    from core.recovery_setup import PreparedDataset, PREPARED, gradient, V1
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
    if mode in ("dna", "index"):
        payload = [torch.from_numpy(transform_v1(g.numpy(), value, V1.seed, i, mode).copy()) for i, g in enumerate(raw.values())]
        variants = [("plain", payload)] + ([("structure_debias", debias(payload, value))] if value < 1 else [])
    else:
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
C_VALUES = {"c0.1": 0.1, "cmedhalf": C_MED["C_med_half"], "cmed": C_MED["C_med"]}
CSWEEP = ([(tag, "clip", 0.0) for tag in C_VALUES] + [(tag, "dp", 10) for tag in C_VALUES]
          + [(tag, "mut", 0.3) for tag in C_VALUES] + [("cmed", "mut", 0.1), ("cmed", "mut", 0.5)]
          + [("cmed", "mut8", 0.1), ("cmed", "mut8", 0.3)])
CSWEEP_TABLEAK = [("cmed", "mut", 0.3), ("cmed", "dp", 10), ("c0.01", "dp", 10), ("cmed", "mut8", 0.3)]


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
    rows["v1_m0.08_ms"], _ = timed(lambda: [transform_v1(u, .08, 1234, i, "dna") for i, u in enumerate(updates)])
    rows["v1_index_m0.08_ms"], _ = timed(lambda: [transform_v1(u, .08, 1234, i, "index") for i, u in enumerate(updates)])
    rows["clip_only_ms"], _ = timed(lambda: protect_joint(updates, "clip", 0, rng))
    rows["dp_eps10_ms"], _ = timed(lambda: protect_joint(updates, "dp", 10, rng))
    rows["dnamut_p0.30_roundtrip_ms"], _ = timed(lambda: protect_joint(updates, "mut", .3, rng))
    flat = np.concatenate([u.ravel() for u in updates]).astype(np.float64)
    for L in (4, 8):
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
    folders = {arm_name("dna", 0.08): ROOT / "results/earlier_runs/local_bn_fedavg/jobs/paysim/dna_v1_conservative"}
    folders.update({arm_name(mode, m): OUT / "utility" / arm_name(mode, m) for mode, m in arms()})
    folders.update({f"dp_eps{e}": ROOT / f"results/earlier_runs/client_dp/jobs/paysim/local_dp_global_eps{e}" for e in (1, 3, 10)})
    folders.update({mut_name(mode, q): OUT / "utility" / mut_name(mode, q) for mode, q in MUT_ARMS})
    rec = json.loads((OUT / "recovery_paysim_ratio_n39.json").read_text())
    rec.update(json.loads((OUT / "recovery_paysim_ratio_n39_dp.json").read_text()))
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
    ablation = []
    for m in MIXES:
        a = [t["accuracy"] for t in rec[arm_name("dna", m)]["targets"]]
        b = [t["accuracy"] for t in rec[arm_name("index", m)]["targets"]]
        d = np.array(a) - np.array(b)
        nonzero = d[d != 0]
        p = float(stats.binomtest(int((nonzero > 0).sum()), len(nonzero)).pvalue) if len(nonzero) else 1.0
        ablation.append({"mix": m, "dna_mean": float(np.mean(a)), "index_mean": float(np.mean(b)),
                         "dna_lower_targets": int((d < 0).sum()), "dna_higher_targets": int((d > 0).sum()),
                         "ties": int((d == 0).sum()), "sign_test_p": p})
    doc = {"baseline_f1": float(np.mean([v[0] for v in base.values()])),
           "baseline_auc": float(np.mean([v[1] for v in base.values()])),
           "data_free_mean_mode_recovery": 66.7, "rows": rows, "seed_ablation_recovery": ablation}
    write(OUT / "summary.json", doc)
    for r in rows:
        print(f"{r['arm']:<16} n={r['n_seeds']:>2}  F1 {r.get('f1', float('nan')):.4f}  "
              f"dF1 {r.get('df1', float('nan')):+.4f} [{r.get('df1_lower', float('nan')):+.4f}, {r.get('df1_upper', float('nan')):+.4f}]  "
              f"recovery median {r['recovery_median']:.1f} mean {r['recovery_mean']:.1f}")
    for a in ablation:
        print(a)
    plot(doc)


def plot(doc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = {r["arm"]: r for r in doc["rows"]}
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    for mode, color, label in (("dna", "#7B5EA7", "DNA v1 (seed DNA)"), ("index", "#A0AEC0", "v1, seed thường (ablation)")):
        pts = [rows[arm_name(mode, m)] for m in MIXES if "df1" in rows[arm_name(mode, m)]]
        xs, ys = [-r["df1"] for r in pts], [r["recovery_mean"] for r in pts]
        ax.plot(xs, ys, "-o", color=color, label=label, ms=5, lw=1.6, zorder=3 if mode == "dna" else 2)
        if mode == "dna":
            for r, x, y in zip(pts, xs, ys):
                ax.annotate(f"m={float(r['arm'].split('_m')[1]):g}", (x, y), textcoords="offset points",
                            xytext={0.08: (10, -1), 0.2: (10, -10)}.get(float(r['arm'].split('_m')[1]), (8, -3)), fontsize=8, color=color)
    dp = [rows[f"dp_eps{e}"] for e in (10, 3, 1)]
    ax.plot([-r["df1"] for r in dp], [r["recovery_mean"] for r in dp], "-s", color="#2B6CB0", label="DP (ε = 10, 3, 1)", ms=5, lw=1.6)
    for e, r, off in zip((10, 3, 1), dp, ((6, 3), (6, -4), (-6, 7))):
        ax.annotate(f"ε={e}", (-r["df1"], r["recovery_mean"]), textcoords="offset points", xytext=off, fontsize=8, color="#2B6CB0")
    mut = [rows[mut_name("mut", q)] for q in (0.0, 0.1, 0.3, 0.5, 0.74) if "df1" in rows[mut_name("mut", q)]]
    if mut:
        ax.plot([-r["df1"] for r in mut], [r["recovery_mean"] for r in mut], "-^", color="#C05621", label="Đột biến DNA (p)", ms=6, lw=1.6)
        for r in mut:
            ax.annotate(f"p={r['arm'].split('_p')[1].rstrip('0').rstrip('.') or '0'}", (-r["df1"], r["recovery_mean"]),
                        textcoords="offset points", xytext=(6, 5), fontsize=8, color="#C05621")
    pw = rows.get(mut_name("mutpw", 0.3), {})
    if "df1" in pw:
        ax.scatter([-pw["df1"]], [pw["recovery_mean"]], marker="D", color="#DD6B20", s=28, zorder=4, label="Đột biến DNA, nucleotide đầu p/4 (p=0,3)")
    ax.axhline(doc["data_free_mean_mode_recovery"], ls="--", color="#718096", lw=1)
    ax.text(0.15, doc["data_free_mean_mode_recovery"] - 2.2, "mức đoán mù (mean/mode) = 66,7%", fontsize=8, color="#718096", ha="center")
    ax.scatter([0], [100], color="#2D3748", zorder=4, s=25)
    ax.annotate("không phòng vệ", (0, 100), textcoords="offset points", xytext=(8, 2), fontsize=8)
    ax.text(0.30, 75.5, "Hai phép đo riêng: F1 từ train FL 50 vòng (11 seed);\nkhôi phục từ 1 gradient lúc khởi tạo (ratio, 39 mẫu)",
            fontsize=7, color="#4A5568", ha="right", va="top")
    ax.set_xlabel("F1 bị mất so với baseline (PaySim, Config-C)")
    ax.set_ylabel("Độ chính xác khôi phục giao dịch (%)\n(ratio, trung bình 39 mẫu)")
    ax.set_title("Đường cân bằng: bảo vệ gradient và độ chính xác", fontsize=11)
    ax.grid(alpha=.25)
    co = rows.get("clip_only", {})
    if "df1" in co:
        ax.scatter([-co["df1"]], [co["recovery_mean"]], marker="x", color="#2D3748", s=36, zorder=4)
        ax.annotate("chỉ clip C=0,01", (-co["df1"], co["recovery_mean"]), textcoords="offset points", xytext=(-9, -3), fontsize=8, ha="right")
    ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.86))
    fig.tight_layout()
    fig.savefig(OUT / "tradeoff_paysim.png")
    print("plot", OUT / "tradeoff_paysim.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recovery-dp", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--utility-c", action="store_true")
    ap.add_argument("--recovery-c", action="store_true")
    ap.add_argument("--tableak-c", action="store_true")
    ap.add_argument("--check-mutation", action="store_true")
    ap.add_argument("--utility-l8", action="store_true")
    ap.add_argument("--tableak", action="store_true")
    ap.add_argument("--tableak-one", nargs=2)
    ap.add_argument("--utility-mutation", action="store_true")
    ap.add_argument("--recovery-mutation", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--utility", action="store_true")
    ap.add_argument("--recovery", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--one", nargs=2, metavar=("ARM", "SEED"))
    a, _ = ap.parse_known_args()
    if a.check:
        check()
    if a.one:
        mode, m = a.one[0].split("_")[1], float(a.one[0].split("_m")[1])
        print(train_job(mode, m, int(a.one[1]), str(OUT / "check" / f"{a.one[0]}_{a.one[1]}.json")))
    if a.utility:
        utility(a.workers)
    if a.recovery:
        recovery()
    if a.recovery_dp:
        recovery_dp()
    if a.check_mutation:
        check_mutation()
    if a.utility_mutation:
        utility(a.workers, mutation=True)
    if a.utility_l8:
        utility(a.workers, arm_list=MUT8_ARMS)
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


def tableak_summary():
    """TabLeak (b1) medians/means next to F1 loss; DP eps10, none and v1 m=0.08 reused from priority34c."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    def p34(arm):
        return [json.loads((ROOT / f"results/recovery_targets/paysim/tableak_batch1/n39/target_{i:03d}/{arm}/result.json")
                           .read_text())["accuracy"]["accuracy_percent"] for i in range(39)]
    acc = {"v1_dna_m0.08": p34("dna_v1_conservative"), "dp_eps10": p34("dp_local_eps10")}
    for a in TABLEAK_ARMS:
        acc[a] = [json.loads((OUT / "tableak" / a / f"target_{i:03d}.json").read_text())["accuracy"] for i in range(39)]
    rows = {r["arm"]: r for r in json.loads((OUT / "summary.json").read_text())["rows"]}
    doc = {a: {"median": float(np.median(v)), "mean": float(np.mean(v)), "df1": rows[a]["df1"]} for a, v in acc.items()}
    write(OUT / "tableak_summary.json", doc)
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=200)
    series = [("DNA v1 (m)", "#7B5EA7", "o", ["v1_dna_m0.08", "v1_dna_m0.50", "v1_dna_m0.75", "v1_dna_m1.00"]),
              ("Đột biến DNA (p)", "#C05621", "^", ["dnamut_p0.00", "dnamut_p0.10", "dnamut_p0.30"]),
              ("DP ε = 10", "#2B6CB0", "s", ["dp_eps10"])]
    for label, color, marker, names in series:
        xs, ys = [-doc[n]["df1"] for n in names], [doc[n]["mean"] for n in names]
        ax.plot(xs, ys, "-" + marker, color=color, label=label, ms=6, lw=1.6)
        for n, x, y in zip(names, xs, ys):
            tag = n.split("_m")[1] if "_m" in n else (n.split("_p")[1] if "_p" in n else "")
            if tag:
                ax.annotate(("m=" if "_m" in n else "p=") + f"{float(tag):g}", (x, y), textcoords="offset points",
                            xytext=(7, 3), fontsize=8, color=color)
    ax.scatter([0], [100], color="#2D3748", s=25, zorder=4)
    ax.annotate("không phòng vệ", (0, 100), textcoords="offset points", xytext=(8, -10), fontsize=8)
    ax.axhline(66.7, ls="--", color="#718096", lw=1)
    ax.text(0.15, 68.5, "mức đoán mù (mean/mode) = 66,7%", fontsize=8, color="#718096", ha="center")
    ax.set_xlabel("F1 bị mất so với baseline (PaySim, Config-C, 11 seed)")
    ax.set_ylabel("Độ chính xác khôi phục giao dịch (%)\n(TabLeak, 1 bản ghi, trung bình 39 mẫu)")
    ax.set_title("Kiểm tra bằng công cụ mạnh hơn: TabLeak", fontsize=11)
    ax.grid(alpha=.25)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "tradeoff_paysim_tableak.png")
    for a, d in doc.items():
        print(f"{a:<14} TabLeak median {d['median']:.1f} mean {d['mean']:.1f}  dF1 {d['df1']:+.3f}")


if __name__ == "__main__" and "--tableak-summary" in sys.argv:
    tableak_summary()


def c_summary():
    from scipy import stats
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    def f1s(folder):
        return {s: json.loads((folder / f"{s}.json").read_text())["test"]["f1"] for s in SEEDS if (folder / f"{s}.json").exists()}
    base = f1s(ROOT / "results/earlier_runs/local_bn_fedavg/jobs/paysim/baseline")
    folders = {(0.01, "clip_only"): OUT / "utility/clip_only", (0.01, "dnamut_p0.30"): OUT / "utility/dnamut_p0.30",
               (0.01, "dnamut_p0.10"): OUT / "utility/dnamut_p0.10", (0.01, "dnamut_p0.50"): OUT / "utility/dnamut_p0.50",
               (0.01, "dp_eps10"): ROOT / "results/earlier_runs/client_dp/jobs/paysim/local_dp_global_eps10"}
    for tag, mode, p in CSWEEP:
        folders[(C_VALUES[tag], mut_name(mode, p))] = OUT / "utility" / c_name(tag, mode, p)
    tab = {}
    for name in [c_name(*t) for t in CSWEEP_TABLEAK] + ["dnamut_p0.30"]:
        vals = [json.loads(x.read_text())["accuracy"] for x in (OUT / "tableak" / name).glob("target_*.json")]
        if vals:
            tab[name] = {"n": len(vals), "median": float(np.median(vals)), "mean": float(np.mean(vals)), "values": vals}
    rows = []
    for (c, arm), folder in folders.items():
        arm_f1 = f1s(folder)
        paired = [s for s in SEEDS if s in arm_f1]
        diff = np.array([arm_f1[s] - base[s] for s in paired])
        half = stats.t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else float("nan")
        rows.append({"C": c, "arm": arm, "n_seeds": len(paired), "f1": float(np.mean([arm_f1[s] for s in paired])),
                     "df1": float(diff.mean()), "df1_lower": float(diff.mean() - half), "df1_upper": float(diff.mean() + half)})
    # mutation p=0.3 vs DP eps=10 at the same C (paired F1)
    paired_tests = []
    for c in sorted({r["C"] for r in rows}):
        a, b = f1s(folders[(c, "dnamut_p0.30")]), f1s(folders[(c, "dp_eps10")])
        s = [k for k in SEEDS if k in a and k in b]
        d = np.array([a[k] - b[k] for k in s])
        paired_tests.append({"C": c, "mut_minus_dp_f1": float(d.mean()), "p_value": float(stats.ttest_1samp(d, 0).pvalue), "n": len(s)})
    doc = {"baseline_f1": float(np.mean(list(base.values()))), "C_values": C_VALUES, "rows": rows,
           "mut_p0.30_vs_dp_eps10": paired_tests, "tableak": tab}
    write(OUT / "csweep_summary.json", doc)
    for r in rows:
        print(f"C={r['C']:.4f} {r['arm']:<14} F1 {r['f1']:.3f} dF1 {r['df1']:+.3f} [{r['df1_lower']:+.3f},{r['df1_upper']:+.3f}] n={r['n_seeds']}")
    for t in paired_tests:
        print(f"C={t['C']:.4f} mut0.3 - dp10 F1 {t['mut_minus_dp_f1']:+.3f} p={t['p_value']:.2g}")
    for k, v in tab.items():
        print(f"TabLeak {k}: median {v['median']:.1f} mean {v['mean']:.1f} n={v['n']}")
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    styles = [("clip_only", "Chỉ clip (không bảo vệ)", "#718096", "x"), ("dnamut_p0.30", "Đột biến DNA p = 0.3", "#C05621", "o"),
              ("dp_eps10", "DP ε = 10", "#2B6CB0", "s")]
    for arm, label, color, marker in styles:
        pts = sorted((r["C"], r["f1"], r["df1_lower"], r["df1_upper"]) for r in rows if r["arm"] == arm)
        cs, f = [x[0] for x in pts], [x[1] for x in pts]
        err = [[x[1] - (doc["baseline_f1"] + x[2]) for x in pts], [(doc["baseline_f1"] + x[3]) - x[1] for x in pts]]
        ax.errorbar(cs, f, yerr=err, color=color, marker=marker, label=label, capsize=3, lw=1.8)
    for arm, marker in (("dnamut_p0.10", "^"), ("dnamut_p0.50", "v")):
        pts = sorted((r["C"], r["f1"]) for r in rows if r["arm"] == arm)
        ax.plot(*zip(*pts), color="#C05621", marker=marker, ls=":", alpha=.7, label=f"Đột biến DNA p = {arm[-4:]}")
    ax.axhline(doc["baseline_f1"], color="k", ls="--", lw=1, label="Baseline (không bảo vệ)")
    ax.axvline(C_VALUES["cmed"], color="#A0AEC0", lw=.8)
    ax.text(C_VALUES["cmed"] * 1.03, .43, "C_med", color="#4A5568", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Ngưỡng clip C (thang log)")
    ax.set_ylabel("F1 trên tập test (TB 3 client, 11 seed)")
    ax.set_title("PaySim: F1 theo ngưỡng clip C")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "csweep_paysim.png", dpi=170)
    print("wrote", OUT / "csweep_paysim.png")


if __name__ == "__main__" and "--c-summary" in sys.argv:
    c_summary()
