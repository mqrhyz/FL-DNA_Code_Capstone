"""Second held-out test set (test 2) for PaySim, IEEE-CIS and BAF.

Test 2 = the rows of each dataset's ORIGINAL test partition that capped_parts did not select (the thesis used a
stratified 500,000-row subsample of train/validation/test). The original partitions are rebuilt with the exact code
and seeds of core/data_prep_and_fedavg.prepare_dataset; the rows are transformed with the SAVED train-only
preprocessing (preprocessing.json), nothing is refit.

Checks before anything is written:
  1. the rebuilt selected test rows equal the saved test_source_ids.npy (split reproduced exactly);
  2. transforming those rows with the saved preprocessing reproduces the saved test_x.npy;
  3. test 2 shares no source id with the saved train, validation or test rows;
  4. the raw files still match the SHA-256 recorded in the original audit.

Writes only results/test2/<dataset>/{test2_x,test2_y,test2_source_ids}.npy and audit.json.
Usage (from Capstone_Code/):  python experiments/extra_test2_build.py [paysim ieee_cis baf]
"""
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.data.load_creditcard import BASE_FEATURE_COLUMNS, _build_features  # noqa: E402
from core.data_prep_and_fedavg import RAW, capped_parts  # noqa: E402

PREPARED = ROOT / "results/prepared_data/prepared"
OUT = ROOT / "results/test2"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(dataset):
    """Same frame, labels, source ids and partitions as prepare_dataset (before capping)."""
    if dataset == "paysim":
        df = pd.read_csv(ROOT / RAW[dataset][0], usecols=BASE_FEATURE_COLUMNS + ["isFraud"])
        y = df.isFraud.to_numpy(dtype=np.int64)
        source = np.arange(len(df), dtype=np.int64)
        train, temporary = train_test_split(source, test_size=.35, stratify=y, random_state=320032)
        val, test = train_test_split(temporary, test_size=.20 / .35, stratify=y[temporary], random_state=320032)
        parts = [train, val, test]
        if not df[[c for c in BASE_FEATURE_COLUMNS if c != "type"]].isna().any().any():
            features = _build_features(df)
        else:
            features = df[BASE_FEATURE_COLUMNS].copy()
            features["balance_diff_orig"] = features.oldbalanceOrg - features.newbalanceOrig
            features["balance_diff_dest"] = features.newbalanceDest - features.oldbalanceDest
    elif dataset == "ieee_cis":
        transactions = pd.read_csv(ROOT / RAW[dataset][0], low_memory=False)
        identity = pd.read_csv(ROOT / RAW[dataset][1], low_memory=False)
        df = transactions.merge(identity, on="TransactionID", how="left", validate="one_to_one", sort=False)
        del transactions, identity
        y = df.isFraud.to_numpy(dtype=np.int64)
        source = df.TransactionID.to_numpy(dtype=np.int64)
        order = np.argsort(df.TransactionDT.to_numpy(), kind="stable")
        n = len(df)
        parts = [order[:int(.65 * n)], order[int(.65 * n):int(.8 * n)], order[int(.8 * n):]]
        features = df.drop(columns=["TransactionID", "isFraud"])
    else:
        df = pd.read_csv(ROOT / RAW[dataset][0], low_memory=False)
        y = df.fraud_bool.to_numpy(dtype=np.int64)
        source = np.arange(len(df), dtype=np.int64)
        order = np.argsort(df.month.to_numpy(), kind="stable")
        months = df.month.to_numpy()[order]
        parts = [order[months <= 4], order[months == 5], order[months >= 6]]
        features = df.drop(columns="fraud_bool").copy()
        categorical = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
        for column in list(features.columns):
            if column not in categorical and (features[column] == -1).any():
                features[column + ":missing"] = (features[column] == -1).astype(np.float32)
                features[column] = features[column].replace(-1, np.nan)
    return features, y, source, parts


def transform(subset, meta):
    """Applies the saved train-only preprocessing (same order and rules as data_prep_and_fedavg preprocess)."""
    numeric = meta["numeric"]
    medians = pd.Series(meta["medians"])
    center, scale = np.asarray(meta["robust_center"]), np.asarray(meta["robust_scale"])
    values = subset[numeric].fillna(medians).to_numpy(dtype=np.float64)
    blocks = [((values - center) / scale).astype(np.float32)]
    for column in meta["categorical"]:
        v = subset[column].fillna("__MISSING__").astype(str)
        if column in meta["one_hot_levels"]:
            blocks.append(np.column_stack([(v == level).to_numpy(dtype=np.float32) for level in meta["one_hot_levels"][column]]))
        else:
            blocks.append(v.map(meta["frequencies"][column]).fillna(0.).to_numpy(dtype=np.float32)[:, None])
    array = np.concatenate(blocks, axis=1)
    if not np.isfinite(array).all():
        raise ValueError("nonfinite features")
    return array


def build(dataset):
    started = time.time()
    src = PREPARED / dataset
    original = json.loads((src / "audit.json").read_text())
    meta = json.loads((src / "preprocessing.json").read_text())
    raw_ok = {p: sha(ROOT / p) == h for p, h in original["raw_sha256"].items()}
    if not all(raw_ok.values()):
        raise RuntimeError(f"{dataset}: raw file changed since the thesis split")
    features, y, source, parts = load(dataset)
    if list(map(len, parts)) != original["original_partition_counts"]:
        raise RuntimeError(f"{dataset}: partition sizes differ from the original audit")
    selected = capped_parts(parts, y)
    saved = {k: np.load(src / f"{k}_source_ids.npy") for k in ("train", "validation", "test")}
    reproduced = all(np.array_equal(source[p], saved[k]) for p, k in zip(selected, ("train", "validation", "test")))
    if not reproduced:
        raise RuntimeError(f"{dataset}: rebuilt selection differs from the saved source ids")
    features = features.drop(columns=original["dropped_gt90pct_missing"])
    old_x = transform(features.iloc[selected[2]], meta)
    saved_x = np.load(src / "test_x.npy")
    max_diff = float(np.abs(old_x - saved_x).max())
    if old_x.shape != saved_x.shape or max_diff > 1e-5:
        raise RuntimeError(f"{dataset}: saved preprocessing does not reproduce test_x (max diff {max_diff})")
    chosen = set(selected[2].tolist())
    rest = np.array([j for j in parts[2] if j not in chosen], dtype=np.int64)   # keeps partition (time) order
    x2, y2, ids2 = transform(features.iloc[rest], meta), y[rest].astype(np.float32), source[rest]
    ids2_set = set(ids2.tolist())
    overlap = {k: len(ids2_set & set(v.tolist())) for k, v in saved.items()}
    if any(overlap.values()):
        raise RuntimeError(f"{dataset}: test 2 overlaps {overlap}")
    out = OUT / dataset
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, arr in (("test2_x.npy", x2), ("test2_y.npy", y2), ("test2_source_ids.npy", ids2)):
        np.save(out / name, arr, allow_pickle=False)
        files[name] = sha(out / name)
    doc = {"dataset": dataset, "definition": "rows of the original test partition not selected by capped_parts",
           "split_contract": original["split_contract"], "rows": int(len(rest)), "frauds": int(y2.sum()),
           "fraud_rate": float(y2.mean()), "features": int(x2.shape[1]),
           "original_test_rows": int(len(parts[2])), "thesis_test_rows": int(len(selected[2])),
           "thesis_test_frauds": int(np.load(src / "test_y.npy").sum()),
           "checks": {"raw_sha256_match": raw_ok, "selection_reproduced": reproduced,
                      "saved_preprocessing_reproduces_test_x_max_abs_diff": max_diff,
                      "overlap_with_thesis_split": overlap},
           "preprocessing": str((src / "preprocessing.json").relative_to(ROOT)),
           "preprocessing_sha256": sha(src / "preprocessing.json"),
           "files_sha256": files, "seconds": round(time.time() - started, 1),
           "completed_at": datetime.now(timezone.utc).isoformat()}
    (out / "audit.json").write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: doc[k] for k in ("dataset", "rows", "frauds", "fraud_rate", "checks")}, ensure_ascii=False), flush=True)
    return doc


if __name__ == "__main__":
    for d in (sys.argv[1:] or ["paysim", "ieee_cis", "baf"]):
        build(d)
