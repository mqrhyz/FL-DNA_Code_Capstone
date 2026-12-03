"""Step 2: score the four saved PaySim demo models (bank 1, seed 321100) on the thesis test set, on test 2, and on
11 disjoint stratified chunks of test 2 (each about the size of the thesis test set), to show how much the scores move
from one independent test set to another.

Threshold = the one each model tuned on validation (demo/models/*.json, client0); never re-tuned.
Writes results/test2/demo_models/paysim.json.
Usage (from Capstone_Code/):  PYTHONPATH=demo/_vendor python experiments/extra_test2_demo_models.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demo"))
import demo_core as core  # noqa: E402
from experiments.extra_test2_metrics import metrics  # noqa: E402

CHUNKS, CHUNK_SEED = 11, 20261201
OUT = ROOT / "results/test2/demo_models/paysim.json"


def chunks(y):
    """Disjoint stratified chunks: frauds and legitimate rows shuffled separately, then dealt out evenly."""
    rng = np.random.default_rng(CHUNK_SEED)
    fraud, legit = rng.permutation(np.flatnonzero(y == 1)), rng.permutation(np.flatnonzero(y == 0))
    return [np.sort(np.r_[f, l]) for f, l in zip(np.array_split(fraud, CHUNKS), np.array_split(legit, CHUNKS))]


def main():
    started = time.time()
    x1, y1 = np.load(core.PREPARED / "test_x.npy"), np.load(core.PREPARED / "test_y.npy")
    x2, y2 = np.load(ROOT / "results/test2/paysim/test2_x.npy"), np.load(ROOT / "results/test2/paysim/test2_y.npy")
    parts = chunks(y2)
    out = {"chunks": {"count": CHUNKS, "seed": CHUNK_SEED, "rows": [int(len(p)) for p in parts],
                      "frauds": [int(y2[p].sum()) for p in parts]}, "models": {}}
    for k, (net, meta) in core.models().items():
        thr = meta["client0"]["threshold"]
        s1, s2 = core.probabilities(net, x1), core.probabilities(net, x2)
        doc = {"threshold": thr, "test": metrics(y1, s1, thr, rank_boot=200),
               "test2": metrics(y2, s2, thr, rank_boot=40),
               "test2_chunks": [metrics(y2[p], s2[p], thr, boot=1, rank_boot=0) for p in parts]}
        for key in ("f1", "pr_auc", "roc_auc", "recall_at_fpr5", "recall_at_fpr1", "precision", "recall"):
            v = np.array([c[key] for c in doc["test2_chunks"]])
            doc.setdefault("chunk_summary", {})[key] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                                                         "min": float(v.min()), "max": float(v.max())}
        out["models"][k] = doc
        for name in ("test", "test2"):
            r, c = doc[name], doc[name]["ci95"]
            print(f"{k:12s} {name:5s} F1 {r['f1']:.3f} [{c['f1'][0]:.3f}-{c['f1'][1]:.3f}]  PR-AUC {r['pr_auc']:.3f} "
                  f"[{c['pr_auc'][0]:.3f}-{c['pr_auc'][1]:.3f}]  ROC-AUC {r['roc_auc']:.4f}  R@FPR5 {r['recall_at_fpr5']:.3f}  "
                  f"R@FPR1 {r['recall_at_fpr1']:.3f}  TP {r['tp']}/{r['frauds']} FP {r['fp']}", flush=True)
        cs = doc["chunk_summary"]["f1"]
        print(f"{k:12s} 11 chunks F1 mean {cs['mean']:.3f} sd {cs['sd']:.3f} min {cs['min']:.3f} max {cs['max']:.3f}  "
              f"({time.time() - started:.0f}s)", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
