"""Live record recovery on one of the 39 fixed PaySim test records (thesis RQ1 setting: one record, batch 1, known label,
seeded initialization). Runs the thesis estimators with the thesis code:

- Ratio: the standard estimator (first-layer weight / bias gradient) is the column, as in the thesis "ratio" metric; the
  least-squares estimator over every first-layer row ("ratio_ls") is reported beside it. The thesis averages each
  estimator separately over the 39 records, so no per-record best-of-two is taken (experiments/step05_aware_recovery.ratio).
- Fixed guess: the training mean scored with the same criterion, the data-free guess of
  experiments/step10_trained_model_and_multistep.guess (its mean over the 39 records is review3/guess.json "batch1").
- TabLeak: core/recovery_setup native_recover on the TabLeak network, same attack seed per record.
- Aware: the server knows the mechanism; per-record maximum of plain TabLeak, James-Stein shrinkage
  (step05_aware_recovery.shrink) and, for DNA mutation, the posterior-mean decoder (step05_aware_recovery.bayes_decode).

The TabLeak runs (about a minute each) go to a process pool so the three variants run side by side.
"""
import multiprocessing
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np

import demo_core as core

DP_EPS = core.DP_EPS
VARIANT_NAME = {"plain": "TabLeak thường", "js": "co nhiễu James–Stein", "bayes": "giải mã hậu nghiệm DNA"}


def _param(mode, p):
    return p if mode == "dna" else DP_EPS


def _protected(raw, mode, p, index, salt=""):
    """Unprotected sends the raw gradient (as in the thesis RQ1 runs); otherwise core.protect = protect_joint."""
    if mode == "unprotected":
        return list(raw.values())
    rng = np.random.default_rng(core.method_seed(index, mode + salt))
    payload, _, _ = core.protect(raw, mode, _param(mode, p), rng)
    return list(payload.values())


def tableak_job(index, mode, p, variant):
    """Runs in a worker process."""
    import torch
    torch.set_num_threads(2)
    from experiments import step05_aware_recovery as fin
    from core.tabular_recovery import post_process_continuous
    from core.privacy.seed_manager import derive_seed
    started = time.time()
    data, native = core.attack_setup()
    net, truth, labels, raw = core.target_gradient(index)
    observed = _protected(raw, mode, p, index)
    tensors = list(raw.values())
    if variant == "js":
        observed = fin.shrink(observed, tensors, "mutr3" if mode == "dna" else "dp", _param(mode, p), core.C_MED)
    elif variant == "bayes":
        flat = np.concatenate([g.numpy().reshape(-1).astype(np.float64) for g in tensors])
        norm = float(np.linalg.norm(flat))
        flat = flat * min(1.0, core.C_MED / norm) if norm > 0 else flat
        decoded, start = [], 0
        for g, y in zip(tensors, observed):
            part = flat[start:start + g.numel()]
            start += g.numel()
            r = 3.0 * float(np.sqrt(np.mean(part ** 2)))   # transmitted range (side information)
            decoded.append(torch.from_numpy(fin.bayes_decode(y.numpy().astype(np.float64), p, r).astype(np.float32))
                           if r > 0 else y)
        observed = decoded
    seed = derive_seed(340400, "p34c-attack", "paysim", "tableak_batch1", "n39", index)
    rec, _, losses = native.native_recover(net, data, observed, labels, seed, mode="plain")
    m = native.measure(data, truth, rec)
    return {"variant": variant, "score": float(m["accuracy_percent"]), "marks": m["per_feature_accuracy_percent"],
            "values": core.decoded(post_process_continuous(rec.detach().clone(), data)),
            "objective": float(min(losses)), "seconds": time.time() - started}


@lru_cache(None)
def _ratio_setup():
    from core.recovery_setup import PreparedDataset, ratio_model, gradient, ratio_decode, native
    from experiments.step04_range_followup import ls_ratio
    return PreparedDataset("paysim", "ratio_batch1"), ratio_model, gradient, ratio_decode, ls_ratio, native


def ratio_run(index, mode, p):
    """Both ratio estimators on the same record. The standard one is the column (thesis "ratio"); least squares is
    reported beside it (thesis "ratio_ls"). Neither is chosen per record."""
    import torch
    data, ratio_model, gradient, ratio_decode, ls_ratio, native = _ratio_setup()
    started = time.time()
    row = core.train_row_of()[int(core.target_ids()[index][0])]
    truth, labels = data.Xtrain[[row]].clone(), data.ytrain[[row]].clone()
    raw, _ = gradient(ratio_model(data.num_features), data.de_standardize(truth), labels, ratio=True)
    payload = _protected(raw, mode, p, index, "-ratio")
    visible = dict(zip(raw, payload))
    out = {}
    for est in ("standard", "least_squares"):
        try:
            record = ratio_decode(list(raw), payload)[0] if est == "standard" else \
                ls_ratio(visible["network.0.weight"].numpy(), visible["network.0.bias"].numpy())
            rec = (record - data.mean) / data.std
            if not torch.isfinite(rec).all():
                raise FloatingPointError("non-finite record")
            m = native.measure(data, truth, rec)
            out[est] = {"variant": est, "score": float(m["accuracy_percent"]), "marks": m["per_feature_accuracy_percent"],
                        "values": [str(v) for v in data.decode_batch(rec)[0]]}
        except (ValueError, FloatingPointError, ArithmeticError, KeyError):
            out[est] = {"variant": est, "score": None, "marks": None, "values": None}
    main = out["standard"]
    main["ls_score"] = out["least_squares"]["score"]
    main["seconds"] = time.time() - started
    return main


@lru_cache(None)
def guess_view(index):
    """Training-mean guess for one record, scored with the TabLeak criterion (no update is looked at)."""
    data, native = core.attack_setup()
    truth, _ = core.target_rows(index)
    mean = data.Xtrain.float().mean(0, keepdim=True)
    m = native.measure(data, truth, mean.clone())
    v = core.record_view(core.decoded(mean), m["per_feature_accuracy_percent"])
    return {"score": float(m["accuracy_percent"]), "rows": v["rows"], "correct": v["correct"]}


def _view(res):
    if res.get("values") is None:
        return {"rows": None, "correct": None}
    v = core.record_view(res["values"], res["marks"])
    return {"rows": v["rows"], "correct": v["correct"]}


class Lab:
    def __init__(self):
        self.lock = threading.Lock()
        self.pool = None
        self.job = 0
        self.state = {"phase": "idle", "job": 0, "config": None}

    @lru_cache(None)
    def targets(self):
        out = []
        for i in range(39):
            truth, labels = core.target_rows(i)
            rows = core.record_view(core.decoded(truth))["rows"]
            get = {r["key"]: r["value"] for r in rows}
            out.append({"index": i, "fraud": int(labels[0]), "type": get["type"], "amount": get["amount"]})
        return out

    def status(self):
        with self.lock:
            s = dict(self.state)
            if s.get("started") and s["phase"] == "running":
                s["elapsed"] = time.time() - s["started"]
            return s

    def start(self, index, mode, p):
        with self.lock:
            if self.state["phase"] == "running":
                raise ValueError("đang chạy một lượt khôi phục, đợi lượt đó xong")
            self.job += 1
            truth, labels = core.target_rows(index)
            self.state = {"phase": "running", "job": self.job, "config": {"index": index, "mode": mode, "p": p},
                          "started": time.time(), "elapsed": 0.0, "fraud": int(labels[0]),
                          "truth": [dict(r, tol=None if r["key"] == "type" else core.tolerance(r["key"]),
                                         sd=None if r["key"] == "type" else core.tolerance(r["key"]) / 0.319)
                                    for r in core.record_view(core.decoded(truth))["rows"]], "guess": core.GUESS,
                          "fixed_guess": guess_view(index), "steps": {k: {"status": "running"} for k in ("ratio", "tableak", "aware")}, "error": None}
            if mode == "unprotected":
                self.state["steps"]["aware"] = {"status": "na"}
        threading.Thread(target=self._run, args=(self.job, index, mode, p), daemon=True).start()
        return self.status()

    def _set(self, job, key, value):
        with self.lock:
            if self.state["job"] == job:
                self.state["steps"][key] = value

    def _run(self, job, index, mode, p):
        try:
            if self.pool is None:
                self.pool = ProcessPoolExecutor(3, mp_context=multiprocessing.get_context("spawn"))
            variants = ["plain"] + ([] if mode == "unprotected" else ["js"]) + (["bayes"] if mode == "dna" and p > 0 else [])
            futures = {v: self.pool.submit(tableak_job, index, mode, p, v) for v in variants}
            r = ratio_run(index, mode, p)
            self._set(job, "ratio", {"status": "done", "score": r["score"], "seconds": r["seconds"], "variant": "chuẩn",
                                     "ls_score": r["ls_score"], **_view(r)})
            results = {}
            plain = futures["plain"].result()
            results["plain"] = plain
            self._set(job, "tableak", {"status": "done", "score": plain["score"], "seconds": plain["seconds"], **_view(plain)})
            if mode != "unprotected":
                for v in variants[1:]:
                    results[v] = futures[v].result()
                best = max(results.values(), key=lambda x: x["score"])
                self._set(job, "aware", {"status": "done", "score": best["score"], "variant": VARIANT_NAME[best["variant"]],
                                         "seconds": max(x["seconds"] for x in results.values()),
                                         "all": {VARIANT_NAME[k]: x["score"] for k, x in results.items()}, **_view(best)})
            with self.lock:
                if self.state["job"] == job:
                    self.state["phase"] = "done"
                    self.state["elapsed"] = time.time() - self.state["started"]
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            with self.lock:
                if self.state["job"] == job:
                    self.state.update(phase="error", error=f"{type(e).__name__}: {e}")

    def shutdown(self):
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
