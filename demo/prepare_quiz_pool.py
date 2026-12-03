"""Builds demo/data/quiz_raw.npz for the "random transactions" page: the raw CSV columns of EVERY row of PaySim test 2
(results/test2/paysim, 1,172,525 rows never used for training, threshold selection or parameter selection), in the
same order as test2_x.npy, so the page can draw rows uniformly at random (no fixed fraud ratio) or look up any row by
its line in the original file, and score the preprocessed features live with the demo models.
Usage (from Capstone_Code/demo):  python prepare_quiz_pool.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
T2 = ROOT / "results/test2/paysim"
OUT = Path(__file__).resolve().parent / "data/quiz_raw.npz"
NUM = ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


def main():
    ids, y = np.load(T2 / "test2_source_ids.npy"), np.load(T2 / "test2_y.npy")
    raw = pd.read_csv(ROOT / "datasets/creditcard.csv", usecols=NUM + ["type", "isFraud"]).iloc[ids]
    if not np.array_equal(raw.isFraud.to_numpy(), y.astype(int)):
        raise RuntimeError("labels in test 2 do not match the raw file")
    code = raw.type.map({t: i for i, t in enumerate(TYPES)}).to_numpy(np.int8)
    np.savez_compressed(OUT, ids=ids, y=y.astype(np.int8), type=code, types=np.array(TYPES),
                        **{c: raw[c].to_numpy(np.float64) for c in NUM})
    print(OUT, len(ids), "rows,", int(y.sum()), "frauds,", OUT.stat().st_size // (1 << 20), "MB")


if __name__ == "__main__":
    main()
