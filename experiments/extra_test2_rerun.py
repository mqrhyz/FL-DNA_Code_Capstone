"""Step 3: 11 fresh seeds x {FedAvg (noclip), DNA mutation, DP, local only, centralized} x {PaySim, BAF, IEEE-CIS},
each model scored on the thesis test set AND on test 2 (results/test2/<dataset>, built by extra_test2_build.py).

Federated arms: the training loop is the one of experiments/step01_paysim_core.train_job (same seeds, partitions,
50 rounds, local BN, focal loss alpha 0.95 gamma 2, Adam 1e-3, batch 1024, joint clip at C_med, protect_joint), so the
thesis-test F1 must reproduce the saved fresh-seed results where they exist (checked by test2_report.py).
Arm parameters per dataset = thesis Table RQ2 (PaySim p 0.35 / eps 5000, BAF p 0.55 / eps 300, IEEE-CIS p 0.30 /
eps 7000).
Centralized (new, reference only): one FraudMLP on the whole train split (union of the three clients' data), same
loss, optimizer and batch size, 50 epochs (each row is seen 50 times, as in 50 federated rounds of one local epoch).

Threshold: tuned on validation (data_prep_and_fedavg tune_threshold) per client model, never on a test set.
Outputs (new folder only): results/test2/rerun/<dataset>/<arm>/<seed>.json with per-client metrics on validation,
test and test2 (test2_metrics.metrics, no bootstrap) and <seed>_scores.npz (float16 probabilities, test and test2).
Usage (from Capstone_Code/):  python experiments/extra_test2_rerun.py [--workers 6] [--datasets paysim baf ieee_cis]
"""
import argparse
import copy
import json
import multiprocessing as mp
import random
import sys
import time
import traceback
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results/test2/rerun"
SEEDS = list(range(321100, 321111))   # = step04_range_followup.FRESH_SEEDS
ARMS = {"paysim": (0.35, 5000), "baf": (0.55, 300), "ieee_cis": (0.30, 7000)}
ROUNDS, ALPHA, LR, K = 50, 0.95, 1e-3, 3


def arms(dataset):
    p, eps = ARMS[dataset]
    return [("noclip", "clip", 0.0), (f"dnamut_r3_p{p:.2f}", "mutr3", p), (f"dp_eps{eps}", "dp", eps),
            ("local_only", "local", 0.0), ("centralized", "central", 0.0)]


def _score_all(model, prepared, dataset, checked_probabilities, tune_threshold):
    from experiments.extra_test2_metrics import metrics
    test2 = ROOT / "results/test2" / dataset
    sets = {"validation": (prepared / "validation_x.npy", prepared / "validation_y.npy"),
            "test": (prepared / "test_x.npy", prepared / "test_y.npy"),
            "test2": (test2 / "test2_x.npy", test2 / "test2_y.npy")}
    out, scores, threshold = {}, {}, None
    for split, (xp, yp) in sets.items():
        prob = checked_probabilities(model, np.load(xp, mmap_mode="r"))
        y = np.load(yp)
        if split == "validation":
            threshold = float(tune_threshold(y, prob))
        out[split] = metrics(y, prob, threshold, boot=1, rank_boot=0)
        out[split].pop("ci95", None)
        if split != "validation":
            scores[split] = prob.astype(np.float16)
    return threshold, out, scores


def train(arm, mode, m, seed, dataset, c):
    import torch
    from core import data_prep_and_fedavg as p
    from core.local_bn_training import domains, guard, broadcast, assert_payload, checked_probabilities
    from experiments.step01_paysim_core import protect_joint, MUT_MODES
    path = OUT / dataset / arm / f"{seed}.json"
    if path.exists():
        return {"skipped": True}
    started = time.time()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    prepared = p.OUT / "prepared" / dataset
    x = np.load(prepared / "train_x.npy", mmap_mode="r")
    y = np.load(prepared / "train_y.npy", mmap_mode="r")
    categories = np.load(prepared / "train_categories.npy")
    partitions = p._mild_non_iid_client_indices(p.pd.DataFrame({"type": categories}), y, K, seed)
    loss_function = p.BinaryFocalLoss(alpha=ALPHA, gamma=2.)
    if mode == "central":
        idx = np.sort(np.concatenate(partitions))
        loader = p.DataLoader(p.TensorDataset(torch.from_numpy(np.array(x[idx], copy=True)),
                              torch.from_numpy(np.array(y[idx], copy=True)[:, None])), batch_size=1024,
                              shuffle=True, num_workers=0, drop_last=False, generator=torch.Generator().manual_seed(seed))
        net = p.FraudMLP(x.shape[1]).cpu()
        optimizer = torch.optim.Adam(net.parameters(), lr=LR)
        for epoch in range(1, ROUNDS + 1):
            net.train()
            for features, labels in loader:
                optimizer.zero_grad()
                loss = loss_function(net(features), labels)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite loss")
                loss.backward()
                optimizer.step()
            guard(net, f"epoch{epoch}")
        models = [net]
    else:
        # ---- identical to step01_paysim_core.train_job for modes clip / mutr3 / dp / local ----
        loaders = [p.DataLoader(p.TensorDataset(torch.from_numpy(np.array(x[i], copy=True)),
                   torch.from_numpy(np.array(y[i], copy=True)[:, None])), batch_size=1024,
                   shuffle=True, num_workers=0, drop_last=False,
                   generator=torch.Generator().manual_seed(seed + client)) for client, i in enumerate(partitions)]
        initial = p.FraudMLP(x.shape[1]).cpu()
        bn, allowed = domains(initial)
        models = [copy.deepcopy(initial) for _ in range(K)]
        global_parameters = OrderedDict((name, initial.state_dict()[name].clone()) for name in allowed)
        for round_number in range(1, ROUNDS + 1):
            states = []
            for client, (local, loader) in enumerate(zip(models, loaders)):
                if mode != "local":
                    broadcast(local, global_parameters, bn, allowed)
                local.train()
                optimizer = torch.optim.Adam(local.parameters(), lr=LR)
                for features, labels in loader:
                    optimizer.zero_grad()
                    loss = loss_function(local(features), labels)
                    if not torch.isfinite(loss):
                        raise ValueError("nonfinite loss")
                    loss.backward()
                    optimizer.step()
                guard(local, f"round{round_number}/client{client}/trained")
                if mode == "local":
                    continue
                state = OrderedDict((name, local.state_dict()[name].detach().clone()) for name in allowed)
                assert mode in MUT_MODES
                rng = np.random.default_rng(p.derive_seed(seed, "capstone-dna-mutation", round_number, client))
                updates = [(t - global_parameters[n]).numpy() for n, t in state.items()]
                sent = OrderedDict()
                for (name, tensor), moved in zip(state.items(), protect_joint(updates, mode, m, rng, c)):
                    sent[name] = global_parameters[name] + torch.from_numpy(moved).to(tensor.dtype)
                assert_payload(sent, bn, allowed)
                states.append(sent)
            if mode != "local":
                global_parameters = p.fed_avg(states, list(map(len, partitions)))
        if mode != "local":
            for local in models:
                broadcast(local, global_parameters, bn, allowed)
    clients, npz = [], {}
    for client, net in enumerate(models):
        threshold, values, scores = _score_all(net, prepared, dataset, checked_probabilities, p.tune_threshold)
        clients.append({"client": client, "threshold": threshold, **values})
        npz.update({f"client{client}_{k}": v for k, v in scores.items()})
    doc = {"status": "COMPLETED", "dataset": dataset, "arm": arm, "mode": mode, "param": m, "seed": seed, "C": c,
           "clients": clients, "elapsed_seconds": time.time() - started}
    for split in ("validation", "test", "test2"):
        doc[split] = {k: float(np.mean([cl[split][k] for cl in clients]))
                      for k in ("f1", "pr_auc", "roc_auc", "recall_at_fpr5", "recall_at_fpr1", "precision", "recall")}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_name(f"{seed}_scores.npz"), **npz)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.replace(path)
    return {"f1_test": doc["test"]["f1"], "f1_test2": doc["test2"]["f1"], "s": doc["elapsed_seconds"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--datasets", nargs="+", default=["paysim", "baf", "ieee_cis"])
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    a = ap.parse_args()
    from experiments.step04_range_followup import C_MED
    jobs = []
    for d in a.datasets:
        for arm, mode, m in arms(d):
            c = 1e9 if arm == "noclip" else C_MED[d]
            for s in SEEDS[:a.seeds]:
                if not (OUT / d / arm / f"{s}.json").exists():
                    jobs.append((f"{d} {arm} {s}", (arm, mode, m, s, d, c)))
    print(f"{len(jobs)} runs to do", flush=True)
    start = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        futures = {ex.submit(train, *args): key for key, args in jobs}
        for n, f in enumerate(as_completed(futures), 1):
            key = futures[f]
            try:
                r = f.result()
                print(f"[{n}/{len(jobs)}] {key}: {r} ({(time.time() - start) / 60:.1f} min)", flush=True)
            except Exception:
                d, arm, s = key.split()
                fail = OUT / d / arm / f"{s}.failure.txt"
                fail.parent.mkdir(parents=True, exist_ok=True)
                fail.write_text(traceback.format_exc())
                print(f"[{n}/{len(jobs)}] FAILED {key}", flush=True)


if __name__ == "__main__":
    main()
