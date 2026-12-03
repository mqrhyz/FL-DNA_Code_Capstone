"""Organization view data: the 3-organization split of the PaySim training set used by the saved models (seed 321100, the thesis
mild non-IID split), per-organization statistics, 300 sample transactions per organization (original CSV values), and which organization
holds each of the 39 fixed recovery targets.

Usage (from Capstone_Code/):  python demo/prepare_organizations.py
Output: demo/data/organizations_paysim.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SEED, K = 321100, 3

if __name__ == "__main__":
    from core import data_prep_and_fedavg as p
    prepared = p.OUT / "prepared" / "paysim"
    y = np.load(prepared / "train_y.npy")
    categories = np.load(prepared / "train_categories.npy")
    source = np.load(prepared / "train_source_ids.npy")
    partitions = p._mild_non_iid_client_indices(p.pd.DataFrame({"type": categories}), y, K, SEED)
    cols = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
            "newbalanceDest", "isFraud"]
    df = pd.read_csv(ROOT / "datasets/creditcard.csv", usecols=cols)
    targets = json.loads((ROOT / "results/recovery_targets/paysim/targets.json").read_text())["source_ids"]["tableak_batch1"]["n39"]
    row_of = {int(v): i for i, v in enumerate(source)}
    organizations = []
    for b, idx in enumerate(partitions):
        idx = np.asarray(idx)
        types = pd.Series(categories[idx]).value_counts().to_dict()
        rng = np.random.default_rng(SEED + b)
        pick = np.concatenate([rng.choice(idx[y[idx] == 1], 20, replace=False),
                               rng.choice(idx[y[idx] == 0], 280, replace=False)])
        pick = pick[rng.permutation(len(pick))]
        sample = [{k: (v.item() if hasattr(v, "item") else v) for k, v in df.iloc[int(source[i])].items()} for i in pick]
        members = set(idx.tolist())
        owned = [t for t, ids in enumerate(targets) if row_of[int(ids[0])] in members]
        organizations.append({"organization": b + 1, "rows": int(len(idx)), "frauds": int(y[idx].sum()),
                      "types": {str(k): int(v) for k, v in types.items()}, "sample": sample, "targets": owned})
        print("organization", b + 1, len(idx), int(y[idx].sum()), "targets", owned)
    out = ROOT / "demo/data/organizations_paysim.json"
    out.write_text(json.dumps({"seed": SEED, "organizations": organizations}))
    print("wrote", out)
