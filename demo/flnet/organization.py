"""One organization node of the FL-DNA federation (Flower client).

Keeps its transactions local, trains one epoch per round, protects the update (DNA mutation, Gaussian DP or none)
and sends it to the Flower server over gRPC. Evaluation: the organization scores the new global model on the test set with
its own BatchNorm statistics (threshold tuned on validation), as in the thesis.

Run:  python demo/flnet/organization.py --organization 1 --server 127.0.0.1:8080 --mode dna
"""
import argparse
import copy
import json
import time

import numpy as np
import torch

from common import ALPHA, LR, PREPARED, RUNTIME, SEED, Reporter, organization_file, clip_for, domains, initial_model, to_state

import flwr as fl  # noqa: E402

MODE_ARG = {"dna": ("mutr3", None), "dp": ("dp", 5000), "unprotected": ("clip", 0.0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--organization", type=int, required=True)
    ap.add_argument("--server", default="127.0.0.1:8080")
    ap.add_argument("--mode", default="dna", choices=list(MODE_ARG))
    ap.add_argument("--p", type=float, default=0.35)
    ap.add_argument("--dash", default="")
    a = ap.parse_args()
    report = Reporter(a.dash, f"organization{a.organization}")
    torch.set_num_threads(1)

    from core import data_prep_and_fedavg as p
    from core.local_bn_training import broadcast, checked_probabilities
    from live_train import protect_with_strands
    from core.privacy.seed_manager import derive_seed

    data = np.load(organization_file(a.organization))
    x, y = data["x"], data["y"]
    client = a.organization - 1
    loader = p.DataLoader(p.TensorDataset(torch.from_numpy(x), torch.from_numpy(y[:, None])), batch_size=1024,
                          shuffle=True, num_workers=0, drop_last=False,
                          generator=torch.Generator().manual_seed(SEED + client))
    model = initial_model()
    bn, allowed = domains(model)
    loss_fn = p.BinaryFocalLoss(alpha=ALPHA, gamma=2.)
    mode, m = MODE_ARG[a.mode]
    m = a.p if a.mode == "dna" else m
    c = clip_for(a.mode)
    vx, vy = np.load(PREPARED / "validation_x.npy"), np.load(PREPARED / "validation_y.npy")
    tx, ty = np.load(PREPARED / "test_x.npy"), np.load(PREPARED / "test_y.npy")
    print(f"[organization{a.organization}] dữ liệu cục bộ: {len(y):,} giao dịch, {int(y.sum())} gian lận. Chế độ gửi: {a.mode}", flush=True)
    report("online", rows=int(len(y)), frauds=int(y.sum()), mode=a.mode, p=a.p)

    class Organization(fl.client.NumPyClient):
        def get_parameters(self, config):
            return [model.state_dict()[n].numpy() for n in allowed]

        def fit(self, parameters, config):
            rnd = int(config["server_round"])
            started = time.time()
            report("training", round=rnd)
            global_parameters = to_state(allowed, parameters)
            broadcast(model, global_parameters, bn, allowed)
            model.train()
            opt = torch.optim.Adam(model.parameters(), lr=LR)
            total, batches = 0.0, 0
            for features, labels in loader:
                opt.zero_grad()
                loss = loss_fn(model(features), labels)
                loss.backward()
                opt.step()
                total, batches = total + float(loss), batches + 1
            state = [model.state_dict()[n].detach().clone() for n in allowed]
            updates = [(t - global_parameters[n]).numpy() for n, t in zip(allowed, state)]
            rng = np.random.default_rng(derive_seed(SEED, "capstone-dna-mutation", rnd, client))
            moved, shown, norm = protect_with_strands(updates, mode, m, rng, c)
            sent = [(global_parameters[n] + torch.from_numpy(mv)).numpy() for n, mv in zip(allowed, moved)]
            nparams = int(sum(u.size for u in updates))
            info = {"round": rnd, "loss": total / batches, "norm": norm, "params": nparams, "seconds": time.time() - started,
                    "clean": [float(v) for v in updates[0].reshape(-1)[:6]], "sent": [float(v) for v in moved[0].reshape(-1)[:6]],
                    "bytes": int(sum(s.nbytes for s in sent))}
            if shown:
                info.update({"dna": shown[0], "dna_sent": shown[1], "changed": shown[2], "letters": shown[3]})
            print(f"[organization{a.organization}] vòng {rnd}: học xong {len(y):,} giao dịch trong {info['seconds']:.1f}s, loss {info['loss']:.5f}, "
                  f"gửi {nparams:,} tham số ({a.mode})", flush=True)
            report("sent", **info)
            return sent, int(len(y)), {"loss": info["loss"], "organization": a.organization}

        def evaluate(self, parameters, config):
            rnd = int(config.get("server_round", 0))
            probe = copy.deepcopy(model)
            broadcast(probe, to_state(allowed, parameters), bn, allowed)
            thr = float(p.tune_threshold(vy, checked_probabilities(probe, vx)))
            pt = checked_probabilities(probe, tx)
            flag = pt >= thr
            f1 = p.metrics(ty, pt, thr)["f1"]
            res = {"f1": f1, "tp": int((flag & (ty == 1)).sum()), "fp": int((flag & (ty == 0)).sum()), "frauds": int(ty.sum()),
                   "threshold": thr, "organization": a.organization}
            out = RUNTIME / "models"
            out.mkdir(parents=True, exist_ok=True)
            torch.save(probe.state_dict(), out / f"organization{a.organization}.pt")
            (out / f"organization{a.organization}.json").write_text(json.dumps({**res, "round": rnd, "mode": a.mode}))
            print(f"[organization{a.organization}] đánh giá vòng {rnd}: F1 {f1:.3f}, bắt {res['tp']}/{res['frauds']}", flush=True)
            report("evaluated", round=rnd, **res)
            q = np.clip(pt, 1e-7, 1 - 1e-7)
            return float(-np.mean(ty * np.log(q) + (1 - ty) * np.log(1 - q))), int(len(ty)), res

    fl.client.start_client(server_address=a.server, client=Organization().to_client(), insecure=True)
    report("offline")


if __name__ == "__main__":
    main()
