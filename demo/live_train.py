"""Live federated training for the demo: one arm, streamed round by round as JSON lines on stdout.

Same code path, seed and random-number order as demo/train_models.py (and step01_paysim_core.train_job), so the final
models equal the thesis run on seed 321100. Additions are read-only: after each round the organization-1 model is copied,
given the new global weights and scored on the test set (threshold tuned on validation), and a short excerpt of what
each organization sent is printed (numbers, or the A/T/G/C letters before and after mutation).

Usage (from Capstone_Code/):  python demo/live_train.py dna
"""
import copy
import json
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SEED = 321100
ARMS = {"unprotected": ("clip", 0.0, "noclip"), "dna": ("mutr3", 0.35, "dnamut_r3_p0.35"), "dp": ("dp", 5000, "dp_eps5000"),
        "local": ("local", 0.0, "local_only")}
NUC = np.array(list("ATGC"))


def emit(**kw):
    print(json.dumps(kw, ensure_ascii=False), flush=True)


def protect_with_strands(updates, mode, m, rng, c):
    """step01_paysim_core.protect_joint for modes clip / mutr3 / dp, same arithmetic and RNG order; also returns
    the first 8 values of the first tensor as 4-letter strands (before, after mutation)."""
    from experiments.step01_paysim_core import DP_SD
    flat = np.concatenate([u.reshape(-1).astype(np.float64) for u in updates])
    norm = float(np.linalg.norm(flat))
    flat = flat * min(1.0, c / norm) if norm > 0 else flat
    shown, changed, letters = None, 0, 0
    if mode == "mutr3":
        start = 0
        for i, u in enumerate(updates):
            part = flat[start:start + u.size]
            r = 3.0 * float(np.sqrt(np.mean(part ** 2)))
            if r > 0:
                v = (np.clip(part, -r, r) + r) / (2 * r) * 255
                low = np.floor(v)
                q = (low + (rng.random(v.size) < (v - low))).astype(np.int64)
                powers = 4 ** np.arange(3, -1, -1)
                digits = (q[:, None] // powers) % 4
                original = digits.copy()
                for k in range(4):
                    hit = rng.random(q.size) < m
                    digits[hit, k] = (digits[hit, k] + rng.integers(1, 4, int(hit.sum()))) % 4
                changed, letters = changed + int((digits != original).sum()), letters + int(digits.size)
                est = (digits - 2 * m) / (1 - 4 * m / 3)
                flat[start:start + u.size] = -r + (est @ powers) * (2 * r / 255)
                if i == 0:
                    shown = ("".join(NUC[original[:8].reshape(-1)]), "".join(NUC[digits[:8].reshape(-1)]))
            start += u.size
    elif mode == "dp":
        flat = flat + rng.normal(0.0, DP_SD[int(m)] / 0.01 * c, flat.size)
    out, start = [], 0
    for u in updates:
        out.append(flat[start:start + u.size].reshape(u.shape).astype(np.float32))
        start += u.size
    if shown is not None:
        shown = (shown[0], shown[1], changed, letters)
    return out, shown, norm


def main(name, threads=2):
    from core import data_prep_and_fedavg as p
    from core.local_bn_training import domains, guard, broadcast, assert_payload, checked_probabilities
    from experiments.step04_range_followup import C_MED
    mode, m, ref = ARMS[name]
    c = 1e9 if ref == "noclip" else C_MED["paysim"]
    seed, k, rounds, alpha, lr = SEED, 3, 50, 0.95, 1e-3
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(threads)
    prepared = p.OUT / "prepared" / "paysim"
    x = np.load(prepared / "train_x.npy", mmap_mode="r")
    y = np.load(prepared / "train_y.npy", mmap_mode="r")
    vx, vy = np.load(prepared / "validation_x.npy"), np.load(prepared / "validation_y.npy")
    tx, ty = np.load(prepared / "test_x.npy"), np.load(prepared / "test_y.npy")
    categories = np.load(prepared / "train_categories.npy")
    partitions = p._mild_non_iid_client_indices(p.pd.DataFrame({"type": categories}), y, k, seed)
    emit(event="start", arm=name, rounds=rounds, organizations=[int(len(i)) for i in partitions],
         frauds=[int(np.asarray(y)[i].sum()) for i in partitions])
    loaders = [p.DataLoader(p.TensorDataset(torch.from_numpy(np.array(x[idx], copy=True)),
              torch.from_numpy(np.array(y[idx], copy=True)[:, None])), batch_size=1024,
              shuffle=True, num_workers=0, drop_last=False,
              generator=torch.Generator().manual_seed(seed + client)) for client, idx in enumerate(partitions)]
    initial = p.FraudMLP(x.shape[1]).cpu()
    bn, allowed = domains(initial)
    clients = [copy.deepcopy(initial) for _ in range(k)]
    global_parameters = OrderedDict((n, initial.state_dict()[n].clone()) for n in allowed)
    loss_function = p.BinaryFocalLoss(alpha=alpha, gamma=2.)
    for round_number in range(1, rounds + 1):
        started, states, info = time.time(), [], []
        for client, (local, loader) in enumerate(zip(clients, loaders)):
            if mode != "local":
                broadcast(local, global_parameters, bn, allowed)
            local.train()
            optimizer = torch.optim.Adam(local.parameters(), lr=lr)
            total, batches = 0.0, 0
            for features, labels in loader:
                optimizer.zero_grad()
                loss = loss_function(local(features), labels)
                loss.backward()
                optimizer.step()
                total, batches = total + float(loss), batches + 1
            guard(local, f"round{round_number}/client{client}/trained")
            row = {"organization": client + 1, "loss": total / batches}
            if mode != "local":
                state = OrderedDict((n, local.state_dict()[n].detach().clone()) for n in allowed)
                rng = np.random.default_rng(p.derive_seed(seed, "capstone-dna-mutation", round_number, client))
                updates = [(t - global_parameters[n]).numpy() for n, t in state.items()]
                moved, shown, norm = protect_with_strands(updates, mode, m, rng, c)
                sent = OrderedDict()
                for (n, tensor), mv in zip(state.items(), moved):
                    sent[n] = global_parameters[n] + torch.from_numpy(mv).to(tensor.dtype)
                assert_payload(sent, bn, allowed)
                states.append(sent)
                row.update({"norm": norm, "clean": [float(v) for v in updates[0].reshape(-1)[:6]],
                            "sent": [float(v) for v in moved[0].reshape(-1)[:6]], "params": int(sum(u.size for u in updates))})
                if shown:
                    row.update({"dna": shown[0], "dna_sent": shown[1]})
            info.append(row)
        if mode != "local":
            global_parameters = p.fed_avg(states, list(map(len, partitions)))
        probe = copy.deepcopy(clients[0])          # read-only score of what organization 1 would use after this round
        if mode != "local":
            broadcast(probe, global_parameters, bn, allowed)
        threshold = float(p.tune_threshold(vy, checked_probabilities(probe, vx)))
        pt = checked_probabilities(probe, tx)
        flag = pt >= threshold
        emit(event="round", arm=name, round=round_number, seconds=time.time() - started, organizations=info,
             f1=p.metrics(ty, pt, threshold)["f1"], tp=int((flag & (ty == 1)).sum()), fp=int((flag & (ty == 0)).sum()),
             frauds=int(ty.sum()))
    emit(event="done", arm=name)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
