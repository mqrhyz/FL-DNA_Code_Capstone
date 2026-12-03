"""Two follow-up checks for Review 3 (criteria fixed here before any job of this file runs).

  trainedsel  TabLeak on the trained model (batch 1, 39 targets, as in step07_robustness 'trained') at the SELECTED
              mutation level of each dataset: PaySim r3 p0.35, BAF r3 p0.55, IEEE-CIS r3 p0.30. Question: does the
              selected p still keep recovery within guess + 5 once the model is partly trained?
  delta       Recovery from a multi-step local update instead of one gradient. A client holding 8 records
              (the 20 batch-8 target sets of step07_robustness) runs one local epoch of Adam (lr 1e-3, minibatch 1,
              8 steps, fixed shuffle) from the public initialization; the server sees delta = new - initial weights
              (BN-free attack network, so every parameter is uploaded). TabLeak (cosine objective, batch 8) attacks
              -delta, unprotected and at the selected p. This is a small-client proxy of the full update: a real
              client holds about 10^5 rows, which no estimator here can attack record by record.
  guess       Data-free guess (training mean / mode record) scored on the batch-1 targets (sanity: must match the
              thesis values) and on the batch-8 targets, so batch-8 results can be read against guess + 5.
Reported descriptively: mean feature accuracy and 95% bootstrap CI over targets (2000 resamples).
Outputs under results/thesis_runs/range/review3/.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.step01_paysim_core import protect_joint, parse_arm, write  # noqa: E402
from experiments import step04_range_followup as fu  # noqa: E402
from experiments import step07_robustness as rb  # noqa: E402

OUT = rb.RANGE_OUT / "review3"
SELECTED = {"paysim": "dnamut_r3_p0.35", "baf": "dnamut_r3_p0.55", "ieee_cis": "dnamut_r3_p0.30"}
DATASETS = ("paysim", "baf", "ieee_cis")
N_B1, N_B8 = 39, rb.N_BATCH8


def _rows(dataset, data, ids):
    from core.recovery_setup import PREPARED
    source = np.load(PREPARED / dataset / "train_source_ids.npy")
    mapping = {int(v): i for i, v in enumerate(source)}
    rows = [mapping[v] for v in ids]
    return data.Xtrain[rows].clone(), data.ytrain[rows].clone()


def _b1_ids(dataset, index):
    return json.loads((ROOT / f"results/recovery_targets/{dataset}/targets.json").read_text())["source_ids"]["tableak_batch1"]["n39"][index]


def trainedsel_job(dataset, index):
    # same code path, seeds and trained model as step07_robustness.trained_job; only the arm is new
    return rb.trained_job(dataset, SELECTED[dataset], "trained", 1, index)


def delta_job(dataset, name, index):
    torch.set_num_threads(1)
    from core.recovery_setup import PreparedDataset, native, strict_model
    from core.privacy.seed_manager import derive_seed
    path = OUT / dataset / "delta_b8" / name / f"target_{index:03d}.json"
    if path.exists():
        return json.loads(path.read_text())
    started = time.time()
    data = PreparedDataset(dataset, "tableak_batch1")
    truth, labels = _rows(dataset, data, rb.batch8_targets(dataset)[index])
    net = native.make_model(data.num_features)
    strict_model(net)
    initial = {k: v.detach().clone() for k, v in net.named_parameters()}
    local = native.make_model(data.num_features)
    local.load_state_dict(net.state_dict())
    local.train()
    optimizer = torch.optim.Adam(local.parameters(), lr=1e-3)
    order = np.random.default_rng(derive_seed(930100, "review3-delta-order", dataset, index)).permutation(len(labels))
    for i in order:
        optimizer.zero_grad()
        loss = torch.nn.CrossEntropyLoss()(local(truth[i:i + 1]), labels[i:i + 1])
        loss.backward()
        optimizer.step()
    raw = [-(p.detach() - initial[k]) for k, p in local.named_parameters()]     # minus delta points along the gradient
    norm = float(torch.sqrt(sum((g.double() ** 2).sum() for g in raw)))
    if name == "unprotected":
        payload = raw
    else:
        mode, p = parse_arm(name)
        rng = np.random.default_rng(derive_seed(930101, "review3-delta-noise", dataset, name, index))
        payload = [torch.from_numpy(a) for a in protect_joint([g.numpy() for g in raw], mode, p, rng, rb.C_MED[dataset])]
    seed = derive_seed(910782, "capstone-robust-attack", dataset, 8, index)
    try:
        rec, _, losses = native.native_recover(net, data, payload, labels, seed, mode="plain")
    except FloatingPointError as error:
        doc = {"arm": name, "target": index, "accuracy": None, "error": str(error), "delta_norm": norm,
               "elapsed_seconds": time.time() - started}
        write(path, doc)
        return doc
    score = native.measure(data, truth, rec)["accuracy_percent"]
    doc = {"arm": name, "target": index, "accuracy": score, "objective": float(min(losses)), "delta_norm": norm,
           "local_steps": len(labels), "elapsed_seconds": time.time() - started}
    write(path, doc)
    return doc


def guess(_workers=None):
    from core.recovery_setup import PreparedDataset, native
    doc = {}
    for d in DATASETS:
        data = PreparedDataset(d, "tableak_batch1")
        mean = data.Xtrain.float().mean(0, keepdim=True)
        b1 = []
        for i in range(N_B1):
            truth, _ = _rows(d, data, _b1_ids(d, i))
            b1.append(native.measure(data, truth, mean.clone())["accuracy_percent"])
        b8 = []
        for ids in rb.batch8_targets(d):
            truth, _ = _rows(d, data, ids)
            b8.append(native.measure(data, truth, mean.repeat(len(ids), 1))["accuracy_percent"])
        doc[d] = {"batch1": float(np.mean(b1)), "batch8": float(np.mean(b8)), "thesis_tableak_guess": fu.GUESS[d][1]}
        print(d, doc[d], flush=True)
    write(OUT / "guess.json", doc)


def run_trainedsel(workers):
    jobs = []
    for d in DATASETS:
        for i in range(N_B1):
            out = rb.ROBUST / d / "tableak_trained_b1" / SELECTED[d] / f"target_{i:03d}.json"
            if not out.exists():
                jobs.append((f"{d} trained b1 {SELECTED[d]} target {i}", trainedsel_job, (d, i), out.with_suffix(".failure.json")))
    fu.pool(jobs, "trained selected p", workers)


def run_delta(workers):
    for d in DATASETS:
        rb.batch8_targets(d)
    jobs = []
    for d in DATASETS:
        for name in ("unprotected", SELECTED[d]):
            for i in range(N_B8):
                out = OUT / d / "delta_b8" / name / f"target_{i:03d}.json"
                if not out.exists():
                    jobs.append((f"{d} delta b8 {name} target {i}", delta_job, (d, name, i), out.with_suffix(".failure.json")))
    fu.pool(jobs, "delta", workers)


def summary(_workers=None):
    rng = np.random.default_rng(930199)
    def stat(folder):
        vals = [json.loads(f.read_text()).get("accuracy") for f in sorted(folder.glob("target_*.json"))]
        ok = [v for v in vals if v is not None]
        if not ok:
            return {"n": len(vals), "failed": len(vals)}
        boots = [float(np.mean(rng.choice(ok, len(ok)))) for _ in range(2000)]
        return {"n": len(vals), "failed": len(vals) - len(ok), "mean": float(np.mean(ok)),
                "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
    g = json.loads((OUT / "guess.json").read_text()) if (OUT / "guess.json").exists() else {}
    doc = {"guess": g}
    for d in DATASETS:
        doc[d] = {
            "trained_b1": {a: stat(rb.ROBUST / d / "tableak_trained_b1" / a) for a in ("unprotected", "dnamut_r3_p0.50", SELECTED[d])
                           if (rb.ROBUST / d / "tableak_trained_b1" / a).exists()},
            "untrained_b8_gradient": {"unprotected": stat(rb.ROBUST / d / "tableak_untrained_b8" / "unprotected")},
            "delta_b8": {a: stat(OUT / d / "delta_b8" / a) for a in ("unprotected", SELECTED[d]) if (OUT / d / "delta_b8" / a).exists()},
        }
    write(OUT / "summary.json", doc)
    print(json.dumps(doc, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["guess", "trainedsel", "delta", "summary"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    steps = {"guess": guess, "trainedsel": run_trainedsel, "delta": run_delta, "summary": summary}
    for step in a.steps:
        steps[step](a.workers)
