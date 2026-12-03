"""Runnable evaluation for the datasets page (/data). One job at a time, in a background thread; the page polls status.

Two modes:
- "live" (PaySim only): the four saved demo models (organization 1, seed 321100) score the thesis test set or test 2 right now,
  chunk by chunk, each with the threshold it chose on validation. Confusion counts and F1 build up as rows are scored.
- "seeds" (all three datasets): replays the 11 fresh seeds of step 3 (results/test2/rerun). The risk scores each
  trained model produced were saved there (float16); metrics are recomputed now from those scores, the labels and each
  client's validation threshold, then compared with the stored result files (float16 rounding moves a run's F1 by at most about 0.001).
  Models are not retrained: retraining 165 runs takes hours.

A short pause between steps keeps the animation readable; the real compute time is reported separately.
"""
import json
import threading
import time
from pathlib import Path

import numpy as np

import demo_core as core

ROOT = core.ROOT
RERUN = ROOT / "results/test2/rerun"
ARMS = {"paysim": ["centralized", "noclip", "local_only", "dnamut_r3_p0.35", "dp_eps5000"],
        "baf": ["centralized", "noclip", "local_only", "dnamut_r3_p0.55", "dp_eps300"],
        "ieee_cis": ["centralized", "noclip", "local_only", "dnamut_r3_p0.30", "dp_eps7000"]}
SEEDS = list(range(321100, 321111))
PAUSE = {"live": 0.12, "seeds": 0.06}


LIVE_ONLY = ("train_organization1", "train", "validation")   # live mode only: step 3 saved no train/validation scores


def _xy(dataset, split):
    if split == "train_organization1":   # organisation 1's own partition, the data its models trained on (thesis split, seed 321100)
        import importlib.util
        spec = importlib.util.spec_from_file_location("flnet_common", Path(__file__).resolve().parent / "flnet/common.py")
        common = importlib.util.module_from_spec(spec); spec.loader.exec_module(common)
        return common.organization_file(1), None
    if split in ("train", "validation"):
        d = ROOT / "results/prepared_data/prepared" / dataset
        return d / f"{split}_x.npy", d / f"{split}_y.npy"
    if split == "test":
        d = ROOT / "results/prepared_data/prepared" / dataset
        return d / "test_x.npy", d / "test_y.npy"
    d = ROOT / "results/test2" / dataset
    return d / "test2_x.npy", d / "test2_y.npy"


def _f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


class Runner:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = {"running": False}
        self.stop = threading.Event()

    def status(self):
        with self.lock:
            return json.loads(json.dumps(self.state))

    def _set(self, **kw):
        with self.lock:
            self.state.update(kw)

    def start(self, mode, dataset, split):
        if mode not in ("live", "seeds"):
            raise ValueError("mode")
        if dataset not in ARMS or split not in ("test", "test2") + LIVE_ONLY:
            raise ValueError("dataset")
        if split in LIVE_ONLY and (mode != "live" or dataset != "paysim"):
            raise ValueError("split")
        if mode == "live" and dataset != "paysim":
            raise ValueError("live")
        with self.lock:
            if self.state.get("running"):
                return json.loads(json.dumps(self.state))
            self.stop.clear()
            self.state = {"running": True, "mode": mode, "dataset": dataset, "split": split, "started": time.time(),
                          "done": 0, "total": 1, "compute_seconds": 0.0, "error": None}
        threading.Thread(target=self._run, args=(mode, dataset, split), daemon=True).start()
        return self.status()

    def cancel(self):
        self.stop.set()

    def _run(self, mode, dataset, split):
        try:
            (self._live if mode == "live" else self._seeds)(dataset, split)
        except Exception as e:  # shown on the page
            self._set(error=f"{type(e).__name__}: {e}")
        finally:
            self._set(running=False, cancelled=self.stop.is_set(), elapsed=time.time() - self.state["started"])

    def _live(self, dataset, split):
        xp, yp = _xy(dataset, split)
        if yp is None:
            z = np.load(xp)
            x, y = z["x"], z["y"].astype(bool)
        else:
            x, y = np.load(xp, mmap_mode="r"), np.load(yp).astype(bool)
        n = len(y)
        step = 25_000 if n <= 200_000 else 50_000
        models = [(k, net, float(meta["client0"]["threshold"])) for k, (net, meta) in core.models().items()]
        acc = {k: {"key": k, "threshold": t, "tp": 0, "fp": 0, "fn": 0, "tn": 0} for k, _, t in models}
        self._set(total=n, rows=n, frauds=int(y.sum()), models=list(acc.values()), history=[])
        compute = 0.0
        for a in range(0, n, step):
            if self.stop.is_set():
                return
            t0 = time.time()
            xb, yb = np.array(x[a:a + step], dtype=np.float32), y[a:a + step]
            point = {"rows": int(min(a + step, n)), "f1": {}}
            for k, net, t in models:
                p = core.probabilities(net, xb) >= t
                c = acc[k]
                c["tp"] += int((p & yb).sum()); c["fp"] += int((p & ~yb).sum())
                c["fn"] += int((~p & yb).sum()); c["tn"] += int((~p & ~yb).sum())
                point["f1"][k] = _f1(c["tp"], c["fp"], c["fn"])
            compute += time.time() - t0
            with self.lock:
                self.state["history"].append(point)
                self.state.update(done=point["rows"], models=list(acc.values()), compute_seconds=compute)
            time.sleep(PAUSE["live"])
        if split in ("test", "test2"):   # stored by step 2; train/validation have no stored reference
            ref = json.loads((ROOT / "results/test2/demo_models/paysim.json").read_text())["models"]
            self._set(reference={k: ref[k][split]["f1"] for k in acc if k in ref})

    def _seeds(self, dataset, split):
        y = np.load(_xy(dataset, split)[1]).astype(bool)
        arms = ARMS[dataset]
        self._set(total=len(SEEDS) * len(arms), rows=int(len(y)), frauds=int(y.sum()),
                  arms=arms, runs={a: [] for a in arms}, max_diff=0.0)
        compute, worst = 0.0, 0.0
        for seed in SEEDS:
            for arm in arms:
                if self.stop.is_set():
                    return
                t0 = time.time()
                doc = json.loads((RERUN / dataset / arm / f"{seed}.json").read_text())
                z = np.load(RERUN / dataset / arm / f"{seed}_scores.npz")
                tp = fp = fn = 0
                f1s = []
                k = len(doc["clients"])   # 3 client models; centralized has one
                for c in range(k):
                    p = z[f"client{c}_{split}"].astype(np.float32) >= doc["clients"][c]["threshold"]
                    a, b, d = int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum())
                    f1s.append(_f1(a, b, d)); tp += a; fp += b; fn += d
                f1 = float(np.mean(f1s))
                worst = max(worst, abs(f1 - doc[split]["f1"]))
                compute += time.time() - t0
                with self.lock:
                    self.state["runs"][arm].append({"seed": seed, "f1": f1, "stored": doc[split]["f1"],
                                                    "tp": tp / k, "fp": fp / k, "fn": fn / k})
                    self.state.update(done=self.state["done"] + 1, compute_seconds=compute, max_diff=worst)
                time.sleep(PAUSE["seeds"])
