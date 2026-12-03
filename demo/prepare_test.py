"""Original CSV rows for the PaySim test transactions the demo can draw from: all 129 test frauds and 3000 legitimate
test transactions picked at random (fixed seed). The demo scores them live with the saved models.

Usage (from Capstone_Code/):  python demo/prepare_test.py
Output: demo/data/test_pool_paysim.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PREPARED = ROOT / "results/prepared_data/prepared/paysim"

if __name__ == "__main__":
    y = np.load(PREPARED / "test_y.npy")
    source = np.load(PREPARED / "test_source_ids.npy")
    fraud = np.flatnonzero(y == 1)
    legit = np.random.default_rng(20261201).choice(np.flatnonzero(y == 0), 3000, replace=False)
    rows = np.sort(np.concatenate([fraud, legit]))
    cols = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
            "newbalanceDest", "isFraud"]
    df = pd.read_csv(ROOT / "datasets/creditcard.csv", usecols=cols)
    pool = []
    for r in rows:
        rec = {k: (v.item() if hasattr(v, "item") else v) for k, v in df.iloc[int(source[r])].items()}
        assert int(rec["isFraud"]) == int(y[r]), "label mismatch"
        pool.append({"test_row": int(r), **rec})
    out = ROOT / "demo/data/test_pool_paysim.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n_test": int(len(y)), "n_fraud_test": int(y.sum()), "pool": pool}))
    print("wrote", out, len(pool), "rows,", int(y[rows].sum()), "frauds")
