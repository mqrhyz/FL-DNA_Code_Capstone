"""Precompute the record-recovery part of the demo (PaySim, TabLeak, batch 1).

Same model, targets (the 39 fixed batch-1 targets), attack and score as the thesis RQ1 TabLeak runs and
experiments/extra_worked_example.py. For every target: TabLeak on the unprotected gradient and on the gradient
after DNA mutation r3 p=0.35 and after Gaussian DP eps=5000 (one noise draw per target and arm, fixed seed). Also stores the original
CSV row of each target so the demo can show real amounts.

Usage (from Capstone_Code/):  for k in 0..8: python demo/prepare_recovery.py worker k 9 &  ; then ... merge
Output: demo/data/recovery_paysim.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "demo/data"
ARMS = (("unprotected", "none", 0.0), ("dna", "mutr3", 0.35), ("dp", "dp", 5000))
N = 39


def job(index):
    import torch
    torch.set_num_threads(1)
    from experiments.step01_paysim_core import protect_joint
    from experiments import step07_robustness as rb
    from experiments import step10_trained_model_and_multistep as rc
    from core.recovery_setup import PreparedDataset, gradient, native
    from core.tabular_recovery import post_process_continuous
    from core.privacy.seed_manager import derive_seed
    dataset = "paysim"
    data = PreparedDataset(dataset, "tableak_batch1")
    ids = rc._b1_ids(dataset, index)
    truth, labels = rc._rows(dataset, data, ids)
    net = native.make_model(data.num_features)
    raw, _ = gradient(net, truth, labels, ratio=False)
    seed = derive_seed(340400, "p34c-attack", dataset, "tableak_batch1", "n39", index)

    def decoded(x):
        return [str(v) for v in data.decode_batch(x)[0]]

    out = {"target": index, "source_id": int(ids[0]), "label": int(labels[0]), "truth": decoded(truth), "runs": {}}
    for arm, mode, p in ARMS:
        if mode == "none":
            payload = list(raw.values())
        else:
            rng = np.random.default_rng(derive_seed(930300, "demo", dataset, index, arm))
            payload = [torch.from_numpy(a) for a in
                       protect_joint([g.numpy() for g in raw.values()], mode, p, rng, rb.C_MED[dataset])]
        rec, _, _ = native.native_recover(net, data, payload, labels, seed, mode="plain")
        m = native.measure(data, truth, rec)
        out["runs"][arm] = {"recovered": decoded(post_process_continuous(rec.detach().clone(), data)),
                                   "score": m["accuracy_percent"], "per_feature": m["per_feature_accuracy_percent"]}
    return out


def guess():
    from core.recovery_setup import PreparedDataset, native
    from core.tabular_recovery import post_process_continuous
    data = PreparedDataset("paysim", "tableak_batch1")
    mean = data.Xtrain.float().mean(0, keepdim=True)
    tol = data.create_tolerance_map()
    return {"features": list(data.train_features),
            "guess": [str(v) for v in data.decode_batch(post_process_continuous(mean.clone(), data))[0]],
            "tolerance_sd": 0.319, "tolerance_map": {k: (float(v) if not isinstance(v, (list, dict)) else str(v))
                                                    for k, v in tol.items()} if isinstance(tol, dict) else str(tol)}


def merge():
    import pandas as pd
    parts = sorted((OUT / "recovery_parts").glob("target_*.json"))
    records = [json.loads(f.read_text()) for f in parts]
    if len(records) != N:
        raise SystemExit(f"only {len(records)}/{N} targets done")
    cols = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFraud"]
    df = pd.read_csv(ROOT / "datasets/creditcard.csv", usecols=cols)
    for r in records:
        r["csv_row"] = {k: (v.item() if hasattr(v, "item") else v) for k, v in df.iloc[r["source_id"]].items()}
    doc = {"arms": [a[0] for a in ARMS], "n": len(records), **guess(), "records": records}
    (OUT / "recovery_paysim.json").write_text(json.dumps(doc, indent=1))
    print("wrote", OUT / "recovery_paysim.json")


if __name__ == "__main__":
    # python demo/prepare_recovery.py worker K W   -> targets K, K+W, K+2W, ... (one file per target, resumable)
    # python demo/prepare_recovery.py merge
    if sys.argv[1] == "worker":
        k, w = int(sys.argv[2]), int(sys.argv[3])
        (OUT / "recovery_parts").mkdir(parents=True, exist_ok=True)
        for index in range(k, N, w):
            path = OUT / "recovery_parts" / f"target_{index:03d}.json"
            if path.exists():
                continue
            r = job(index)
            path.write_text(json.dumps(r))
            print(index, {a: round(v["score"], 1) for a, v in r["runs"].items()}, flush=True)
    else:
        merge()
