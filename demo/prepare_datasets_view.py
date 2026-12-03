"""Builds demo/data/datasets_view.json for the /data page: for PaySim, BAF and IEEE-CIS,
- the split counts (rows, frauds, category mix) of the thesis train / validation / test and of test 2, computed from
  the saved source ids and the raw CSV (nothing is refit or re-split here);
- a small fixed sample of RAW rows per split (all columns readable as in the original file): 40 frauds and 260
  legitimate rows drawn with a fixed seed, each with its source id (CSV row index, or TransactionID for IEEE-CIS);
- the step-3 results (results/test2/rerun/summary.json), if present.
Usage (from Capstone_Code/):  python demo/prepare_datasets_view.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / "results/prepared_data/prepared"
TEST2 = ROOT / "results/test2"
OUT = Path(__file__).resolve().parent / "data/datasets_view.json"
SEED, N_FRAUD, N_LEGIT = 20261201, 40, 260

SPEC = {
    "paysim": {"name": "PaySim", "files": ["datasets/creditcard.csv"], "label": "isFraud", "category": "type",
               "cols": ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
                        "oldbalanceDest", "newbalanceDest", "isFraud"],
               "about": "Mô phỏng giao dịch ví điện tử (6.362.620 dòng, 744 giờ). Chia ngẫu nhiên phân tầng 65/15/20, "
                        "rồi lấy mẫu phân tầng 500.000 dòng."},
    "baf": {"name": "BAF (Bank Account Fraud)", "files": ["datasets/baf/Base.csv"], "label": "fraud_bool",
            "category": "payment_type",
            "cols": ["month", "income", "customer_age", "payment_type", "employment_status", "housing_status",
                     "credit_risk_score", "proposed_credit_limit", "device_os", "velocity_24h", "fraud_bool"],
            "about": "Hồ sơ mở tài khoản ngân hàng (1.000.000 dòng, 8 tháng). Chia theo thời gian: tháng 0–4 train, "
                     "tháng 5 validation, tháng 6–7 test, rồi lấy mẫu phân tầng 500.000 dòng."},
    "ieee_cis": {"name": "IEEE-CIS", "files": ["datasets/ieee-fraud-detection/train_transaction.csv"],
                 "label": "isFraud", "category": "ProductCD", "id": "TransactionID",
                 "cols": ["TransactionID", "TransactionDT", "TransactionAmt", "ProductCD", "card4", "card6",
                          "P_emaildomain", "addr1", "dist1", "isFraud"],
                 "about": "Giao dịch thẻ thương mại điện tử của Vesta (590.540 dòng, 476 thuộc tính sau xử lý; ở đây chỉ "
                          "hiện 10 cột). Chia theo thời gian TransactionDT 65/15/20, rồi lấy mẫu phân tầng 500.000 dòng."},
}
SPLITS = [("train", "Train", "Huấn luyện mô hình (chia cho 3 tổ chức)"),
          ("validation", "Validation", "Chọn ngưỡng cảnh báo"),
          ("test", "Test (luận văn)", "Chấm điểm một lần sau 50 vòng"),
          ("test2", "Test 2 (mới)", "Phần còn lại của khối test gốc, chưa từng dùng")]


def clean(v):
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), 2)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def build(key, spec, results):
    usecols = list(dict.fromkeys(spec["cols"] + [spec["label"], spec["category"]] + ([spec["id"]] if "id" in spec else [])))
    df = pd.read_csv(ROOT / spec["files"][0], usecols=usecols, low_memory=False)
    if "id" in spec:
        df = df.set_index(spec["id"], drop=False)
    audit = json.loads((PREP / key / "audit.json").read_text())
    t2 = json.loads((TEST2 / key / "audit.json").read_text())
    rng = np.random.default_rng(SEED)
    splits = []
    for name, title, role in SPLITS:
        ids = np.load((TEST2 / key / "test2_source_ids.npy") if name == "test2" else PREP / key / f"{name}_source_ids.npy")
        part = df.loc[ids] if "id" in spec else df.iloc[ids]
        y = part[spec["label"]].to_numpy()
        mix = part[spec["category"]].astype(str).value_counts().sort_index()
        fr, lg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        pick = np.sort(np.r_[rng.choice(fr, min(N_FRAUD, len(fr)), replace=False),
                             rng.choice(lg, min(N_LEGIT, len(lg)), replace=False)])
        sample = part.iloc[pick]
        splits.append({"key": name, "title": title, "role": role, "rows": int(len(part)), "frauds": int(y.sum()),
                       "fraud_rate": float(y.mean()),
                       "mix": {k: int(v) for k, v in mix.items()},
                       "sample_ids": [int(i) for i in ids[pick]],
                       "sample": [[clean(v) for v in r] for r in sample[spec["cols"]].itertuples(index=False)]})
    used = sum(s["rows"] for s in splits)
    return {"key": key, "name": spec["name"], "about": spec["about"], "label": spec["label"], "columns": spec["cols"],
            "category": spec["category"], "raw_rows": int(audit["row_count"]),
            "original_partitions": audit["original_partition_counts"], "split_contract": audit["split_contract"],
            "features_after_preprocessing": int(audit["feature_count"]), "raw_sha256": audit["raw_sha256"],
            "not_used": int(audit["row_count"]) - used, "splits": splits,
            "test2_checks": t2["checks"], "results": results.get(key)}


def main():
    summary = TEST2 / "rerun/summary.json"
    res = {}
    if summary.exists():
        for d, doc in json.loads(summary.read_text()).items():
            res[d] = {arm: {k: r[k]["mean"] for k in ("test_f1", "test2_f1", "test_pr_auc", "test2_pr_auc",
                                                       "test2_recall_at_fpr5")} | {"seeds": r["seeds"],
                                                       "ci_test2_f1": r["test2_f1"]["ci95"]}
                      for arm, r in doc["arms"].items()}
    out = {"datasets": [build(k, s, res) for k, s in SPEC.items()],
           "sample_rule": f"{N_FRAUD} gian lận + {N_LEGIT} hợp lệ mỗi tập, rút ngẫu nhiên với seed {SEED}"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n")
    for d in out["datasets"]:
        print(d["key"], [(s["key"], s["rows"], s["frauds"]) for s in d["splits"]], "not used", d["not_used"])
    print(OUT, OUT.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
