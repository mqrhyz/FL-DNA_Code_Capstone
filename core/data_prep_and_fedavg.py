"""Data preparation for the three datasets (PaySim, BAF, IEEE-CIS) and the training helpers shared by the thesis scripts.

prepare_dataset() builds the prepared arrays checked by tools/prepare_data.py. The model, focal loss, FedAvg,
threshold and seed helpers are imported here so the experiment scripts can reach them as `p.<name>`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset

from core.data.load_creditcard import BASE_FEATURE_COLUMNS, NUMERIC_COLUMNS, _build_features, _mild_non_iid_client_indices
from core.fl_common import BinaryFocalLoss, fed_avg, tune_threshold
from core.models.fraud_mlp import FraudMLP
from core.privacy.seed_manager import derive_seed

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

OUT = ROOT / "results/prepared_data"
DATASETS = ("paysim", "ieee_cis", "baf")
RAW = {
    "paysim": ["datasets/creditcard.csv"],
    "ieee_cis": ["datasets/ieee-fraud-detection/train_transaction.csv", "datasets/ieee-fraud-detection/train_identity.csv"],
    "baf": ["datasets/baf/Base.csv"],
}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError("writes restricted to new Priority32 artifacts")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def event(kind, **fields):
    OUT.mkdir(parents=True, exist_ok=True)
    record = {"at": now(), "event": kind, **fields}
    with (OUT / "runs.jsonl").open("a") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    print(json.dumps(record), flush=True)


def capped_parts(parts, labels, cap=500000, seed=320032):
    total = sum(map(len, parts))
    if total <= cap:
        return parts
    desired = np.array([len(p) * cap / total for p in parts])
    counts = np.floor(desired).astype(int)
    for i in np.argsort(-(desired-counts), kind="stable")[:cap-int(counts.sum())]:
        counts[i] += 1
    result = []
    for i, (indices, count) in enumerate(zip(parts, counts)):
        chosen, _ = train_test_split(indices, train_size=int(count), stratify=labels[indices], random_state=seed+i)
        # Preserve partition order, not numeric ID order (IEEE time / BAF month).
        selected = set(chosen.tolist())
        result.append(np.array([j for j in indices if j in selected], dtype=np.int64))
    assert sum(map(len, result)) == cap
    return result


def preprocess(frame, parts, categorical):
    """Fit all transforms on train; return ordered arrays and reproducible metadata."""
    train = frame.iloc[parts[0]]
    numeric = [c for c in frame if c not in categorical]
    medians = train[numeric].median().fillna(0.)
    scaler = RobustScaler()
    train_numeric = train[numeric].fillna(medians).to_numpy(dtype=np.float64)
    scaler.fit(train_numeric)
    names = list(numeric)
    levels, frequencies = {}, {}
    for column in categorical:
        values = train[column].fillna("__MISSING__").astype(str)
        categories = sorted(values.unique().tolist())
        if len(categories) <= 20:
            levels[column] = categories
            names.extend([f"{column}={value}" for value in categories])
        else:
            frequencies[column] = {str(k): float(v) for k, v in values.value_counts(normalize=True).items()}
            names.append(f"{column}:frequency")
    arrays = []
    for indices in parts:
        subset = frame.iloc[indices]
        blocks = [scaler.transform(subset[numeric].fillna(medians).to_numpy(dtype=np.float64)).astype(np.float32)]
        for column in categorical:
            values = subset[column].fillna("__MISSING__").astype(str)
            if column in levels:
                blocks.append(np.column_stack([(values == value).to_numpy(dtype=np.float32) for value in levels[column]]))
            else:
                blocks.append(values.map(frequencies[column]).fillna(0.).to_numpy(dtype=np.float32)[:, None])
        array = np.concatenate(blocks, axis=1)
        if not np.isfinite(array).all():
            raise ValueError("nonfinite features")
        arrays.append(array)
    meta = {"feature_names": names, "numeric": numeric, "categorical": categorical,
            "medians": medians.to_dict(), "robust_center": scaler.center_.tolist(),
            "robust_scale": scaler.scale_.tolist(), "one_hot_levels": levels, "frequencies": frequencies}
    return arrays, meta


def prepare_dataset(dataset):
    destination = OUT / "prepared" / dataset
    complete = destination / "audit.json"
    if complete.exists():
        doc = json.loads(complete.read_text())
        if any(sha(ROOT / p) != h for p, h in doc["raw_sha256"].items()):
            raise RuntimeError("raw input changed on resume")
        if any(sha(destination / p) != h for p, h in doc["prepared_sha256"].items()):
            raise RuntimeError("prepared data changed on resume")
        event("validated_preparation_skip", dataset=dataset)
        return doc
    raw_hashes = {p: sha(ROOT/p) for p in RAW[dataset]}
    dropped, sentinel = [], []
    if dataset == "paysim":
        df = pd.read_csv(ROOT/RAW[dataset][0], usecols=BASE_FEATURE_COLUMNS+["isFraud"])
        y = df.isFraud.to_numpy(dtype=np.int64)
        source = np.arange(len(df), dtype=np.int64)
        train, temporary = train_test_split(source, test_size=.35, stratify=y, random_state=320032)
        val, test = train_test_split(temporary, test_size=.20/.35, stratify=y[temporary], random_state=320032)
        parts = [train, val, test]
        # The unchanged loader's feature helper is safe only with no missing numeric data.
        if not df[[c for c in BASE_FEATURE_COLUMNS if c != "type"]].isna().any().any():
            features = _build_features(df)
        else:
            features = df[BASE_FEATURE_COLUMNS].copy()
            features["balance_diff_orig"] = features.oldbalanceOrg-features.newbalanceOrig
            features["balance_diff_dest"] = features.newbalanceDest-features.oldbalanceDest
        category = "type"
        categorical = [category]
        split_contract = "stratified65/15/20"
    elif dataset == "ieee_cis":
        transactions = pd.read_csv(ROOT/RAW[dataset][0], low_memory=False)
        identity = pd.read_csv(ROOT/RAW[dataset][1], low_memory=False)
        if transactions.TransactionID.duplicated().any() or identity.TransactionID.duplicated().any():
            raise ValueError("duplicate IEEE source identifiers")
        df = transactions.merge(identity, on="TransactionID", how="left", validate="one_to_one", sort=False)
        del transactions, identity
        y = df.isFraud.to_numpy(dtype=np.int64)
        source = df.TransactionID.to_numpy(dtype=np.int64)
        order = np.argsort(df.TransactionDT.to_numpy(), kind="stable")
        n = len(df)
        parts = [order[:int(.65*n)], order[int(.65*n):int(.8*n)], order[int(.8*n):]]
        features = df.drop(columns=["TransactionID", "isFraud"])
        category = "ProductCD"
        categorical = features.select_dtypes(include=["object", "string"]).columns.tolist()
        split_contract = "stable TransactionDT65/15/20; left join identity"
    else:
        df = pd.read_csv(ROOT/RAW[dataset][0], low_memory=False)
        y = df.fraud_bool.to_numpy(dtype=np.int64)
        source = np.arange(len(df), dtype=np.int64)
        if not df.month.isin(range(8)).all():
            raise ValueError("unexpected BAF month")
        order = np.argsort(df.month.to_numpy(), kind="stable")
        months = df.month.to_numpy()[order]
        parts = [order[months <= 4], order[months == 5], order[months >= 6]]
        features = df.drop(columns="fraud_bool").copy()
        categorical = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
        for column in list(features.columns):
            if column not in categorical and (features[column] == -1).any():
                sentinel.append(column)
                features[column+":missing"] = (features[column] == -1).astype(np.float32)
                features[column] = features[column].replace(-1, np.nan)
        category = "payment_type"
        split_contract = "months0-4 train;5 validation;6-7 test"
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("binary label absent or invalid")
    original_counts = list(map(len, parts))
    parts = capped_parts(parts, y)
    if dataset == "ieee_cis":
        dropped = features.columns[(features.iloc[parts[0]].isna().mean() > .90)].tolist()
        features = features.drop(columns=dropped)
        categorical = [c for c in categorical if c not in dropped]
    arrays, preprocessing = preprocess(features, parts, categorical)
    if dataset == "ieee_cis" and arrays[0].shape[1] > 512:
        raise ValueError(f"IEEE dimension {arrays[0].shape[1]} exceeds512")
    source_sets = [set(source[p].tolist()) for p in parts]
    overlaps = {f"{i}:{j}": len(source_sets[i]&source_sets[j]) for i in range(3) for j in range(i+1, 3)}
    assert not any(overlaps.values())
    destination.mkdir(parents=True, exist_ok=True)
    prepared_files = []
    for name, indices, array in zip(("train", "validation", "test"), parts, arrays):
        for suffix, values in (("x", array), ("y", y[indices].astype(np.float32)), ("source_ids", source[indices])):
            path = destination / f"{name}_{suffix}.npy"
            np.save(path, values, allow_pickle=False)
            prepared_files.append(path)
    categories = features.iloc[parts[0]][category].fillna("__MISSING__").astype(str)
    np.save(destination/"train_categories.npy", categories.to_numpy(dtype=str), allow_pickle=False)
    prepared_files.append(destination/"train_categories.npy")
    write(destination/"preprocessing.json", preprocessing)
    prepared_files.append(destination/"preprocessing.json")
    doc = {"dataset": dataset, "raw_sha256": raw_hashes, "row_count": len(y), "fraud_rate": float(y.mean()),
           "feature_count": arrays[0].shape[1], "split_contract": split_contract, "original_partition_counts": original_counts,
           "selected_partitions": {name: {"rows": len(p), "fraud_rate": float(y[p].mean())} for name, p in zip(("train", "validation", "test"), parts)},
           "source_overlap": overlaps, "dropped_gt90pct_missing": dropped, "minus_one_sentinel_columns": sentinel,
           "natural_category": category, "primary_client_mapping": {c: i%3 for i, c in enumerate(sorted(categories.unique()))},
           "prepared_sha256": {str(p.relative_to(destination)): sha(p) for p in prepared_files}, "completed_at": now()}
    write(complete, doc)
    return doc


def probabilities(model, array):
    model.eval()
    blocks = []
    with torch.no_grad():
        for start in range(0, len(array), 4096):
            blocks.append(torch.sigmoid(model(torch.from_numpy(np.array(array[start:start+4096], copy=True)))).reshape(-1).numpy())
    return np.concatenate(blocks)


def metrics(y, probability, threshold):
    return {"f1": float(f1_score(y, probability >= threshold, zero_division=0)),
            "auc_roc": float(roc_auc_score(y, probability)), "pr_auc": float(average_precision_score(y, probability)),
            "rows": len(y), "fraud_rate": float(np.mean(y))}
