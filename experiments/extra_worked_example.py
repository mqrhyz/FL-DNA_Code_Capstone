"""One worked example for the Review 3 slides: a single PaySim batch-1 target, its features, what TabLeak recovers from
the unprotected gradient and from the gradient after DNA mutation r3 p0.35, and the data-free guess (mean / mode
record). Same model, target list and attack as the RQ1 TabLeak runs; the noise draw is this file's own. Illustrative
only: the thesis numbers are means over 39 targets.
Output: results/thesis_runs/range/review3/example_paysim.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.step01_paysim_core import protect_joint, parse_arm, write  # noqa: E402
from experiments import step07_robustness as rb  # noqa: E402
from experiments import step10_trained_model_and_multistep as rc  # noqa: E402


def main(dataset="paysim", index=int(sys.argv[1]) if len(sys.argv) > 1 else 0, arm="dnamut_r3_p0.35"):
    torch.set_num_threads(4)
    from core.recovery_setup import PreparedDataset, gradient, native
    from core.tabular_recovery import post_process_continuous
    from core.privacy.seed_manager import derive_seed
    data = PreparedDataset(dataset, "tableak_batch1")
    truth, labels = rc._rows(dataset, data, rc._b1_ids(dataset, index))
    net = native.make_model(data.num_features)
    raw, _ = gradient(net, truth, labels, ratio=False)
    seed = derive_seed(340400, "p34c-attack", dataset, "tableak_batch1", "n39", index)
    out = {"dataset": dataset, "target": index, "label": int(labels[0]), "features": list(data.train_features)}
    def decoded(x):
        return [str(v) for v in data.decode_batch(x)[0]]
    out["truth"] = decoded(truth)
    mean = data.Xtrain.float().mean(0, keepdim=True)
    out["guess"] = decoded(post_process_continuous(mean.clone(), data))
    out["guess_score"] = native.measure(data, truth, mean.clone())["accuracy_percent"]
    for name in ("unprotected", arm):
        if name == "unprotected":
            payload = list(raw.values())
        else:
            mode, p = parse_arm(name)
            rng = np.random.default_rng(derive_seed(930200, "review3-example", dataset, name, index))
            payload = [torch.from_numpy(a) for a in protect_joint([g.numpy() for g in raw.values()], mode, p, rng, rb.C_MED[dataset])]
        rec, _, _ = native.native_recover(net, data, payload, labels, seed, mode="plain")
        m = native.measure(data, truth, rec)
        out[name] = {"recovered": decoded(post_process_continuous(rec.detach().clone(), data)), "score": m["accuracy_percent"],
                     "per_feature": m["per_feature_accuracy_percent"]}
        print(name, m["accuracy_percent"], flush=True)
    write(rc.OUT / f"example_{dataset}_{index:03d}.json", out)


if __name__ == "__main__":
    main()
