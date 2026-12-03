"""Shared setup for the Flower deployment of FL-DNA (server and organization processes).

Same model, loss, optimiser, data split, clip C and protection routine as the thesis runs (step01_paysim_core /
demo/live_train.py). Each organization process only loads its own partition file (demo/runtime/organizations/organization{n}.npz).
"""
import json
import sys
import time
import urllib.request
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "demo"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DEMO))
SEED, K, ROUNDS, ALPHA, LR = 321100, 3, 50, 0.95, 1e-3
RUNTIME = DEMO / "runtime"
PREPARED = ROOT / "results/prepared_data/prepared/paysim"


def initial_model():
    """The thesis initial model: same seeding order as train_models.py before FraudMLP is built."""
    import random
    from core import data_prep_and_fedavg as p
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    x = np.load(PREPARED / "train_x.npy", mmap_mode="r")
    return p.FraudMLP(x.shape[1]).cpu()


def domains(model):
    from core.local_bn_training import domains as d
    return d(model)


def clip_for(mode):
    from experiments.step04_range_followup import C_MED
    return 1e9 if mode == "unprotected" else C_MED["paysim"]


def organization_file(organization):
    """Write each organization's own partition once (same split function and seed as the thesis)."""
    path = RUNTIME / "organizations" / f"organization{organization}.npz"
    if not path.exists():
        from core import data_prep_and_fedavg as p
        path.parent.mkdir(parents=True, exist_ok=True)
        x = np.load(PREPARED / "train_x.npy", mmap_mode="r")
        y = np.load(PREPARED / "train_y.npy", mmap_mode="r")
        categories = np.load(PREPARED / "train_categories.npy")
        parts = p._mild_non_iid_client_indices(p.pd.DataFrame({"type": categories}), y, K, SEED)
        for i, idx in enumerate(parts):
            np.savez(RUNTIME / "organizations" / f"organization{i + 1}.npz", x=np.array(x[idx]), y=np.array(y[idx]))
    return path


class Reporter:
    """Sends events to the dashboard (fire and forget)."""

    def __init__(self, url, node):
        self.url, self.node = url, node

    def __call__(self, kind, **data):
        if not self.url:
            return
        body = json.dumps({"node": self.node, "kind": kind, "at": time.time(), **data}).encode()
        try:
            req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=2).read()
        except Exception:  # noqa: BLE001
            pass


def to_state(names, arrays):
    return OrderedDict((n, torch.from_numpy(np.asarray(a).copy())) for n, a in zip(names, arrays))
