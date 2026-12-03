"""Core logic of the FL-DNA Guard demo system (no UI). Used by demo/server.py.

Everything here reuses the thesis pipeline: the saved PaySim models (demo/train_models.py), the TabLeak setup of the
RQ1 runs (recovery_setup adapter, 39 fixed targets), and a protection routine that is bit-identical to
experiments/step01_paysim_core.protect_joint (it also returns the A/T/G/C strands for display).
"""
import importlib.util
import json
import sys
import threading
import time
import uuid
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEMO = ROOT / "demo"
PREPARED = ROOT / "results/prepared_data/prepared/paysim"

NUC = np.array(list("ATGC"))
C_MED = 1.0199140906333923          # PaySim clip threshold in the thesis (median unprotected update norm)
P_SELECTED, DP_EPS = 0.35, 5000
GUESS, THRESHOLD = 66.7, 71.7
FEATURES = ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
            "balance_diff_orig", "balance_diff_dest", "type"]
LABEL = {"step": "Thời điểm (giờ thứ)", "type": "Loại giao dịch", "amount": "Số tiền",
         "oldbalanceOrg": "Số dư người gửi, trước", "newbalanceOrig": "Số dư người gửi, sau",
         "oldbalanceDest": "Số dư người nhận, trước", "newbalanceDest": "Số dư người nhận, sau",
         "balance_diff_orig": "Số dư người gửi giảm", "balance_diff_dest": "Số dư người nhận tăng"}
ORDER = ["type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "step",
         "balance_diff_orig", "balance_diff_dest"]
TYPE_VI = {"CASH_OUT": "Rút tiền", "TRANSFER": "Chuyển khoản", "PAYMENT": "Thanh toán", "CASH_IN": "Nạp tiền",
           "DEBIT": "Ghi nợ"}
METHODS = OrderedDict([("unprotected", "FedAvg không bảo vệ"), ("dna", "FedAvg + đột biến DNA"),
                       ("dp", "FedAvg + Gaussian DP"), ("local", "Tự huấn luyện")])
METHOD_DETAIL = {"unprotected": "gửi nguyên bản cập nhật", "dna": "p = 0,35, 4 chữ A/T/G/C mỗi số",
                 "dp": "nhiễu Gaussian, ε = 5000", "local": "không chia sẻ bản cập nhật"}
# Thesis values: TabLeak mean feature accuracy over the 39 fixed targets and mean test F1 over 11 fresh seeds.
THESIS = {"unprotected": {"tableak": 100.0, "f1": 0.781}, "dna": {"tableak": 63.0, "f1": 0.744},
          "dp": {"tableak": 52.1, "f1": 0.618}, "local": {"tableak": None, "f1": 0.771}}

_lock = threading.Lock()
INBOX = []          # updates received by the server, newest first
PENDING = {}        # updates prepared at an organization, not yet sent


# ------------------------------------------------------------------ cached data

def _json(rel):
    path = DEMO / rel
    return json.loads(path.read_text()) if path.exists() else None


@lru_cache(None)
def preprocessing():
    return json.loads((PREPARED / "preprocessing.json").read_text())


@lru_cache(None)
def organizations():
    return _json("data/organizations_paysim.json")


@lru_cache(None)
def pool():
    return _json("data/test_pool_paysim.json")["pool"]


@lru_cache(None)
def recovery():
    doc = _json("data/recovery_paysim.json")
    return {r["target"]: r for r in doc["records"]} if doc else {}


@lru_cache(None)
def models():
    spec = importlib.util.spec_from_file_location("flda_fraud_mlp", ROOT / "core/models/fraud_mlp.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = OrderedDict()
    for key in METHODS:
        meta = _json(f"models/{key}.json")
        if meta is None:
            continue
        net = module.FraudMLP(len(preprocessing()["feature_names"])).cpu()
        net.load_state_dict(torch.load(DEMO / f"models/{key}.pt"))
        out[key] = (net.eval(), meta)
    return out


def probabilities(net, array):
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(net(torch.from_numpy(np.array(array[i:i + 8192], dtype=np.float32))))
                               .reshape(-1).numpy() for i in range(0, len(array), 8192)])


@lru_cache(None)
def test_labels():
    return np.load(PREPARED / "test_y.npy")


@lru_cache(None)
def test_scores():
    x = np.load(PREPARED / "test_x.npy", mmap_mode="r")
    return {k: probabilities(net, x) for k, (net, _) in models().items()}


@lru_cache(None)
def attack_setup():
    from core.recovery_setup import PreparedDataset, native
    return PreparedDataset("paysim", "tableak_batch1"), native


@lru_cache(None)
def target_ids():
    return json.loads((ROOT / "results/recovery_targets/paysim/targets.json").read_text())["source_ids"]["tableak_batch1"]["n39"]


@lru_cache(None)
def train_row_of():
    return {int(v): i for i, v in enumerate(np.load(PREPARED / "train_source_ids.npy"))}


# ------------------------------------------------------------------ helpers

def target_rows(index):
    data, _ = attack_setup()
    rows = [train_row_of()[int(v)] for v in target_ids()[index]]
    return data.Xtrain[rows].clone(), data.ytrain[rows].clone()


def target_gradient(index):
    from core.recovery_setup import gradient
    data, native = attack_setup()
    truth, labels = target_rows(index)
    net = native.make_model(data.num_features)
    raw, _ = gradient(net, truth, labels, ratio=False)
    return net, truth, labels, raw


def to_raw(name, value):
    if name == "type":
        return str(value)
    pre = preprocessing()
    i = pre["numeric"].index(name)
    return float(value) * pre["robust_scale"][i] + pre["robust_center"][i]


@lru_cache(None)
def tolerance(name):
    """TabLeak tolerance for a continuous feature: 0.319 training SD (adapter space), in original units."""
    data, _ = attack_setup()
    i = data.train_feature_index_map[name][1][0]
    pre = preprocessing()
    return 0.319 * float(data.std[i]) * pre["robust_scale"][pre["numeric"].index(name)]


def record_view(values, marks=None):
    """Decoded TabLeak-space values (list in FEATURES order) -> display rows."""
    rows = []
    for name in ORDER:
        v = to_raw(name, values[FEATURES.index(name)])
        row = {"key": name, "label": LABEL[name],
               "value": TYPE_VI.get(v, v) if name == "type" else v}
        if marks is not None:
            row["ok"] = bool(marks[name] >= 50)
            row["tol"] = None if name == "type" else tolerance(name)
        rows.append(row)
    out = {"rows": rows}
    if marks is not None:
        out["correct"] = int(sum(r["ok"] for r in rows))
    return out


def decoded(x):
    data, _ = attack_setup()
    return [str(v) for v in data.decode_batch(x)[0]]


def method_seed(index, method):
    from core.privacy.seed_manager import derive_seed
    return derive_seed(930300, "demo", "paysim", index, method)


def protect(raw, mode, p, rng):
    """Same arithmetic and random-number order as step01_paysim_core.protect_joint (joint clip at C, then per-tensor
    range 3 RMS and 4-nucleotide mutation, or Gaussian DP); also returns the strands."""
    from experiments.step01_paysim_core import DP_SD
    flat = np.concatenate([g.numpy().reshape(-1).astype(np.float64) for g in raw.values()])
    norm = float(np.linalg.norm(flat))
    flat = flat * min(1.0, C_MED / norm) if norm > 0 else flat
    clean, strands = flat.copy(), OrderedDict()
    if mode == "dna":
        start = 0
        for name, g in raw.items():
            n = g.numel()
            part = flat[start:start + n]
            r = 3.0 * float(np.sqrt(np.mean(part ** 2)))
            if r > 0:
                u = (np.clip(part, -r, r) + r) / (2 * r) * 255
                low = np.floor(u)
                q = (low + (rng.random(u.size) < (u - low))).astype(np.int64)
                powers = 4 ** np.arange(3, -1, -1)
                digits = (q[:, None] // powers) % 4
                original = digits.copy()
                for k in range(4):
                    hit = rng.random(q.size) < p
                    digits[hit, k] = (digits[hit, k] + rng.integers(1, 4, int(hit.sum()))) % 4
                est = (digits - 2 * p) / (1 - 4 * p / 3)
                flat[start:start + n] = -r + (est @ powers) * (2 * r / 255)
                strands[name] = (original, digits, r)
            start += n
    elif mode == "dp":
        flat = flat + rng.normal(0.0, DP_SD[int(p)] / 0.01 * C_MED, flat.size)
    payload, start = OrderedDict(), 0
    for name, g in raw.items():
        n = g.numel()
        payload[name] = torch.from_numpy(flat[start:start + n].reshape(g.shape).astype(np.float32))
        start += n
    return payload, clean, strands


# ------------------------------------------------------------------ API operations

def overview():
    ms = models()
    return {"kpi": {"organizations": 3, "rounds": 50, "p": P_SELECTED, "f1": THESIS["dna"]["f1"],
                    "f1_gain_vs_dp": THESIS["dna"]["f1"] - THESIS["dp"]["f1"], "recovery": THESIS["dna"]["tableak"],
                    "guess": GUESS, "threshold": THRESHOLD, "records": sum(b["rows"] for b in organizations()["organizations"])},
            "methods": [{"key": k, "name": n, "detail": METHOD_DETAIL[k], "recovery": THESIS[k]["tableak"],
                         "f1": THESIS[k]["f1"]} for k, n in METHODS.items()],
            "models": [{"key": k, "name": METHODS[k], "f1": m["client0"]["test"]["f1"],
                        "match": m["matches_thesis_run"], "mean_f1": m["mean_test_f1"]} for k, (_, m) in ms.items()],
            "organizations": [{k: b[k] for k in ("organization", "rows", "frauds", "types")} for b in organizations()["organizations"]],
            "inbox": len(INBOX)}


def organization_info(organization):
    b = organizations()["organizations"][organization - 1]
    rec = recovery()
    sample = [{**t, "type_vi": TYPE_VI.get(t["type"], t["type"])} for t in b["sample"]]
    return {"organization": organization, "rows": b["rows"], "frauds": b["frauds"], "types": b["types"],
            "targets": b["targets"], "default_target": 37 if 37 in b["targets"] else b["targets"][0], "sample": sample,
            "target_rows": [{"target": t, **rec[t]["csv_row"], "type_vi": TYPE_VI.get(rec[t]["csv_row"]["type"], "")}
                            for t in b["targets"] if t in rec]}


def make_update(organization, target, mode, p):
    if target not in organizations()["organizations"][organization - 1]["targets"]:
        raise ValueError("giao dịch không thuộc tổ chức này")
    if mode not in ("dna", "dp", "unprotected"):
        raise ValueError("chế độ bảo vệ không hợp lệ")
    p = float(p) if mode == "dna" else (DP_EPS if mode == "dp" else 0.0)
    if mode == "dna" and not 0.05 <= p <= 0.6:
        raise ValueError("p phải trong khoảng 0,05 đến 0,6")
    net, truth, labels, raw = target_gradient(target)
    with torch.no_grad():
        prob = float(torch.softmax(net(truth), 1)[0, 1])
    payload, clean, strands = protect(raw, mode, p, np.random.default_rng(method_seed(target, mode)))
    first = next(iter(raw))
    sent = payload[first].numpy().reshape(-1)
    preview = {"layer": first, "values": []}
    if strands:
        original, mutated, r = strands[first]
        preview.update({"range": r, "original": "".join(NUC[original.reshape(-1)[:320]]),
                        "mutated": "".join(NUC[mutated.reshape(-1)[:320]])})
    first_n = raw[first].numel()
    picks = [i for i in range(first_n) if abs(clean[i]) > 1e-12][:6] or list(range(6))
    for i in picks:
        row = {"index": i, "clean": float(clean[i]), "sent": float(sent[i])}
        if strands:
            row.update({"dna": "".join(NUC[strands[first][0][i]]), "dna_sent": "".join(NUC[strands[first][1][i]])})
        preview["values"].append(row)
    total = sum(v[0].size for v in strands.values())
    changed = sum(int((v[0] != v[1]).sum()) for v in strands.values())
    msg = {"id": uuid.uuid4().hex[:8], "time": time.strftime("%H:%M:%S"), "organization": organization, "target": target, "mode": mode,
           "p": p, "params": int(clean.size), "nucleotides": int(total), "changed": int(changed)}
    with _lock:
        PENDING[msg["id"]] = {**msg, "payload": payload, "strands": strands}
    return {**msg, "transaction": record_view(decoded(truth)), "inputs": [float(v) for v in truth[0].numpy()],
            "label": int(labels[0]), "prob": prob, "preview": preview}


def send(msg_id):
    with _lock:
        if msg_id not in PENDING:
            raise KeyError("bản cập nhật không tồn tại hoặc đã gửi")
        m = PENDING.pop(msg_id)
        m["time"] = time.strftime("%H:%M:%S")
        INBOX.insert(0, m)
    return {"id": msg_id, "time": m["time"], "inbox": len(INBOX)}


def inbox():
    return [{k: m[k] for k in ("id", "time", "organization", "target", "mode", "p", "params", "nucleotides", "changed")}
            for m in INBOX]


def find(msg_id):
    for m in list(INBOX) + list(PENDING.values()):
        if m["id"] == msg_id:
            return m
    raise KeyError("không tìm thấy bản cập nhật")


def strand_file(msg_id):
    m = find(msg_id)
    lines = [f"# FL-DNA Guard | ngan hang {m['organization']} | giao dich #{m['target'] + 1} | p = {m['p']:.2f} | "
             "0->A 1->T 2->G 3->C, 4 chu moi so"]
    for name, (o, mut, r) in m["strands"].items():
        lines.append(f">{name} range=+-{r:.6g} n={o.shape[0]}")
        s = "".join(NUC[mut.reshape(-1)])
        lines += [s[i:i + 80] for i in range(0, len(s), 80)]
    return "\n".join(lines) + "\n"


def recover(msg_id, live=False):
    m = find(msg_id)
    data, native = attack_setup()
    truth, labels = target_rows(m["target"])
    stored = recovery().get(m["target"])
    if not live and stored and (m["mode"] != "dna" or abs(m["p"] - P_SELECTED) < 1e-9):
        run = stored["runs"][m["mode"]]
        values, marks, source, seconds = run["recovered"], run["per_feature"], "stored", None
    else:
        from core.tabular_recovery import post_process_continuous
        from core.privacy.seed_manager import derive_seed
        torch.set_num_threads(4)
        net = native.make_model(data.num_features)
        seed = derive_seed(340400, "p34c-attack", "paysim", "tableak_batch1", "n39", m["target"])
        started = time.time()
        rec, _, _ = native.native_recover(net, data, list(m["payload"].values()), labels, seed, mode="plain")
        score = native.measure(data, truth, rec)
        values = decoded(post_process_continuous(rec.detach().clone(), data))
        marks, source, seconds = score["per_feature_accuracy_percent"], "live", time.time() - started
    return {"id": msg_id, "mode": m["mode"], "source": source, "seconds": seconds,
            "truth": record_view(decoded(truth)), "recovered": record_view(values, marks), "guess": GUESS}


def detect_one(t):
    for k in ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "step"):
        t[k] = float(t[k])
    if t["type"] not in TYPE_VI:
        raise ValueError("loại giao dịch không hợp lệ")
    pre = preprocessing()
    raw = {**t, "balance_diff_orig": t["oldbalanceOrg"] - t["newbalanceOrig"],
           "balance_diff_dest": t["newbalanceDest"] - t["oldbalanceDest"]}
    num = [(raw[n] - c) / s for n, c, s in zip(pre["numeric"], pre["robust_center"], pre["robust_scale"])]
    x = np.array([num + [float(t["type"] == k) for k in pre["one_hot_levels"]["type"]]], dtype=np.float32)
    out = []
    for k, (net, meta) in models().items():
        prob = float(probabilities(net, x)[0])
        thr = meta["client0"]["threshold"]
        out.append({"key": k, "name": METHODS[k], "prob": prob, "threshold": thr, "fraud": prob >= thr})
    return out


def random_test(fraud=None):
    rng = np.random.default_rng()
    items = [x for x in pool() if fraud is None or x["isFraud"] == int(fraud)]
    return dict(items[int(rng.integers(len(items)))])


def test_metrics():
    y = test_labels()
    out = []
    for k, (net, meta) in models().items():
        flag = test_scores()[k] >= meta["client0"]["threshold"]
        out.append({"key": k, "name": METHODS[k], "tp": int((flag & (y == 1)).sum()), "fn": int((~flag & (y == 1)).sum()),
                    "fp": int((flag & (y == 0)).sum()), "f1": meta["client0"]["test"]["f1"],
                    "train_f1": meta["client0"]["train"]["f1"], "threshold": meta["client0"]["threshold"]})
    return {"n": int(len(y)), "frauds": int(y.sum()), "models": out}


def report():
    rec = recovery()
    rows = []
    metrics = {m["key"]: m for m in test_metrics()["models"]}
    for k, name in METHODS.items():
        sys_rec = None
        if k != "local" and rec:
            sys_rec = float(np.mean([r["runs"][k]["score"] for r in rec.values()]))
        rows.append({"key": k, "name": name, "detail": METHOD_DETAIL[k], "thesis_recovery": THESIS[k]["tableak"],
                     "system_recovery": sys_rec, "thesis_f1": THESIS[k]["f1"], **{f"m_{a}": b for a, b in metrics.get(k, {}).items()}})
    return {"rows": rows, "guess": GUESS, "threshold": THRESHOLD, "n_records": len(rec), **{k: v for k, v in test_metrics().items() if k != "models"}}


# ------------------------------------------------------------------ live operations screen (web/index.html)

def owner_of(target):
    for b in organizations()["organizations"]:
        if target in b["targets"]:
            return b["organization"]
    raise KeyError("không có giao dịch này")


def leak(target):
    """One customer's real transaction and what the server rebuilds from each kind of update (stored RQ1-style runs)."""
    rec = recovery()
    r = rec[target]
    truth = record_view(r["truth"])
    out = {"target": target, "organization": owner_of(target), "label": r["label"], "truth": truth, "guess": GUESS, "runs": {}}
    for k in ("unprotected", "dna", "dp"):
        run = r["runs"][k]
        out["runs"][k] = record_view(run["recovered"], run["per_feature"])
    out["all"] = [{"target": t, "organization": owner_of(t),
                   **{k: int(sum(v >= 50 for v in x["runs"][k]["per_feature"].values())) for k in ("unprotected", "dna", "dp")}}
                  for t, x in sorted(rec.items())]
    out["mean"] = {k: float(np.mean([x["runs"][k]["score"] for x in rec.values()])) for k in ("unprotected", "dna", "dp")}
    out["thesis"] = {k: THESIS[k]["tableak"] for k in ("unprotected", "dna", "dp")}
    return out


def leak_live(target, mode):
    m = make_update(owner_of(target), target, mode, P_SELECTED)
    try:
        return recover(m["id"], live=True)
    finally:
        with _lock:
            PENDING.pop(m["id"], None)


def fl_scores():
    """Scores of the organization-1 model produced by the last Flower run (demo/runtime/models), if any."""
    meta_path = DEMO / "runtime/models/organization1.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    spec = importlib.util.spec_from_file_location("flda_fraud_mlp", ROOT / "core/models/fraud_mlp.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.FraudMLP(13)
    net.load_state_dict(torch.load(DEMO / "runtime/models/organization1.pt"))
    net.eval()
    return meta, probabilities(net, np.load(PREPARED / "test_x.npy"))


def stream(n=400, fraud_share=0.08, seed=None):
    """Replay of test-set transactions (never seen in training) scored by the saved models."""
    rng = np.random.default_rng(seed)
    items = pool()
    frauds = [x for x in items if x["isFraud"]]
    legit = [x for x in items if not x["isFraud"]]
    k = int(round(n * fraud_share))
    pick = [frauds[i] for i in rng.choice(len(frauds), min(k, len(frauds)), replace=False)] + \
           [legit[i] for i in rng.choice(len(legit), n - min(k, len(frauds)), replace=False)]
    rng.shuffle(pick)
    scores = test_scores()
    thr = {key: meta["client0"]["threshold"] for key, (_, meta) in models().items()}
    rows = []
    for x in pick:
        rows.append({**{f: x[f] for f in ("step", "type", "amount", "nameOrig", "nameDest", "oldbalanceOrg", "newbalanceOrig",
                                          "oldbalanceDest", "newbalanceDest", "isFraud")},
                     "type_vi": TYPE_VI.get(x["type"], x["type"]),
                     "prob": {key: float(scores[key][x["test_row"]]) for key in thr}})
    out = {"thresholds": thr, "rows": rows, "full": test_metrics(), "fl": None}
    fl = fl_scores()
    if fl:
        meta, probs = fl
        out["thresholds"]["fl"] = meta["threshold"]
        for r, x in zip(rows, pick):
            r["prob"]["fl"] = float(probs[x["test_row"]])
        out["fl"] = meta
    return out
