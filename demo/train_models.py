"""Retrain the three PaySim models shown in the demo and save them.

Same code path as experiments/step01_paysim_core.train_job (K=3, 50 rounds, local BN, C = C_med), on fresh seed
321100, for: unprotected FedAvg (noclip, C = 1e9), DNA mutation r3 p=0.35, DP eps=5000, and local-only training
(each organization trains alone, fresh Adam each round, as the thesis local baseline). The only addition is that
client 0's model and threshold are saved. The script checks that the test F1 it gets equals the stored thesis run
(results/thesis_runs/range/fresh/<arm>/321100.json).

Usage (from Capstone_Code/):  python demo/train_models.py
"""
import copy
import json
import random
import sys
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "demo/models"
SEED = 321100
ARMS = {"unprotected": ("clip", 0.0, "noclip"), "dna": ("mutr3", 0.35, "dnamut_r3_p0.35"), "dp": ("dp", 5000, "dp_eps5000"),
        "local": ("local", 0.0, "local_only")}


def run(name):
    from core import data_prep_and_fedavg as p
    from core.local_bn_training import domains, guard, broadcast, assert_payload, checked_probabilities
    from experiments.step01_paysim_core import protect_joint
    from experiments.step04_range_followup import C_MED
    mode, m, ref = ARMS[name]
    c = 1e9 if ref == "noclip" else C_MED["paysim"]
    seed, k, rounds, alpha, lr = SEED, 3, 50, 0.95, 1e-3
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    prepared = p.OUT / "prepared" / "paysim"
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
    global_parameters = OrderedDict((n, initial.state_dict()[n].clone()) for n in allowed)
    loss_function = p.BinaryFocalLoss(alpha=alpha, gamma=2.)
    for round_number in range(1, rounds + 1):
        states = []
        for client, (local, loader) in enumerate(zip(clients, loaders)):
            if mode != "local":
                broadcast(local, global_parameters, bn, allowed)
            local.train()
            optimizer = torch.optim.Adam(local.parameters(), lr=lr)
            for features, labels in loader:
                optimizer.zero_grad()
                loss = loss_function(local(features), labels)
                loss.backward()
                optimizer.step()
            guard(local, f"round{round_number}/client{client}/trained")
            if mode == "local":   # local-only control: nothing is uploaded or averaged
                continue
            state = OrderedDict((n, local.state_dict()[n].detach().clone()) for n in allowed)
            rng = np.random.default_rng(p.derive_seed(seed, "capstone-dna-mutation", round_number, client))
            updates = [(t - global_parameters[n]).numpy() for n, t in state.items()]
            sent = OrderedDict()
            for (n, tensor), moved in zip(state.items(), protect_joint(updates, mode, m, rng, c)):
                sent[n] = global_parameters[n] + torch.from_numpy(moved).to(tensor.dtype)
            assert_payload(sent, bn, allowed)
            states.append(sent)
        if mode != "local":
            global_parameters = p.fed_avg(states, list(map(len, partitions)))
    f1s, saved = [], None
    for client, local in enumerate(clients):
        if mode != "local":
            broadcast(local, global_parameters, bn, allowed)
        pv = checked_probabilities(local, np.load(prepared / "validation_x.npy", mmap_mode="r"))
        threshold = float(p.tune_threshold(np.load(prepared / "validation_y.npy"), pv))
        pt = checked_probabilities(local, np.load(prepared / "test_x.npy", mmap_mode="r"))
        test = p.metrics(np.load(prepared / "test_y.npy"), pt, threshold)
        f1s.append(test["f1"])
        if client == 0:
            ptr = checked_probabilities(local, x)
            train = p.metrics(np.asarray(y), ptr, threshold)
            saved = {"threshold": threshold, "test": test, "train": train}
            torch.save(local.state_dict(), OUT / f"{name}.pt")
    stored = json.loads((ROOT / f"results/thesis_runs/range/fresh/{ref}/{SEED}.json").read_text())
    doc = {"arm": name, "reference_arm": ref, "seed": SEED, "C": c, "client0": saved,
           "mean_test_f1": float(np.mean(f1s)), "stored_mean_test_f1": stored["test"]["f1"],
           "matches_thesis_run": bool(abs(float(np.mean(f1s)) - stored["test"]["f1"]) < 1e-9)}
    (OUT / f"{name}.json").write_text(json.dumps(doc, indent=2))
    return doc


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [a for a in (sys.argv[1:] or ARMS) if not (OUT / f"{a}.json").exists()]
    with ProcessPoolExecutor(max(1, len(todo))) as ex:
        for d in ex.map(run, todo):
            print(d["arm"], "mean test F1", round(d["mean_test_f1"], 4), "stored", round(d["stored_mean_test_f1"], 4),
                  "match" if d["matches_thesis_run"] else "MISMATCH", "| client0 train F1",
                  round(d["client0"]["train"]["f1"], 3), "test F1", round(d["client0"]["test"]["f1"], 3), flush=True)
