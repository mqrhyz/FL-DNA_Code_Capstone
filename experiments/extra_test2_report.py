"""Summarizes results/test2/rerun: per dataset and arm, mean over the 11 fresh seeds (each seed = mean over the three
client models; one model for centralized) with a 95% t-interval across seeds, on the thesis test set and on test 2.
Paired differences (same seeds) DNA - DP, DNA - FedAvg, DNA - local, centralized - FedAvg with paired t-test.
Reproduction check: thesis-test F1 per seed against the saved thesis fresh-seed files, where they exist.
Writes results/test2/rerun/summary.json and summary.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.extra_test2_rerun import OUT, SEEDS, arms  # noqa: E402

KEYS = ("f1", "pr_auc", "roc_auc", "recall_at_fpr5", "recall_at_fpr1")
NAMES = {"noclip": "FedAvg (no protection)", "local_only": "Local only", "centralized": "Centralized"}
THESIS = ROOT / "results/thesis_runs"


def thesis_file(d, arm, s):
    base = THESIS / "range/fresh" if d == "paysim" else THESIS / d / "range/fresh"
    return base / arm / f"{s}.json"


def ci(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return [float("nan")] * 2
    h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [float(v.mean() - h), float(v.mean() + h)]


def main():
    doc, md = {}, []
    for d in ("paysim", "baf", "ieee_cis"):
        rows, vals = {}, {}
        for arm, _, _ in arms(d):
            runs = {s: json.loads((OUT / d / arm / f"{s}.json").read_text()) for s in SEEDS
                    if (OUT / d / arm / f"{s}.json").exists()}
            if not runs:
                continue
            seeds = sorted(runs)
            r = {"seeds": len(seeds)}
            for split in ("test", "test2"):
                for k in KEYS:
                    v = np.array([runs[s][split][k] for s in seeds])
                    vals[(arm, split, k)] = dict(zip(seeds, v))
                    r[f"{split}_{k}"] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
                                         "ci95": ci(v)}
            rep = [abs(runs[s]["test"]["f1"] - json.loads(thesis_file(d, arm, s).read_text())["test"]["f1"])
                   for s in seeds if thesis_file(d, arm, s).exists()]
            r["reproduction"] = {"compared": len(rep), "max_abs_f1_diff": max(rep) if rep else None}
            rows[arm] = r
        a = {x[0]: x[0] for x in arms(d)}
        dna, dp = arms(d)[1][0], arms(d)[2][0]
        pairs = {}
        for name, (u, w) in {"dna_minus_dp": (dna, dp), "dna_minus_fedavg": (dna, "noclip"),
                             "dna_minus_local": (dna, "local_only"), "central_minus_fedavg": ("centralized", "noclip")}.items():
            for split in ("test", "test2"):
                for k in ("f1", "pr_auc", "recall_at_fpr5"):
                    x, y = vals.get((u, split, k)), vals.get((w, split, k))
                    if not x or not y:
                        continue
                    common = sorted(set(x) & set(y))
                    diff = np.array([x[s] - y[s] for s in common])
                    p = float(stats.ttest_1samp(diff, 0).pvalue) if len(diff) > 1 else None
                    pairs[f"{name}_{split}_{k}"] = {"n": len(common), "mean": float(diff.mean()), "ci95": ci(diff), "p": p}
        doc[d] = {"arms": rows, "paired": pairs}
        md.append(f"\n## {d}\n\n| Method | n | F1 test | F1 test 2 | PR-AUC test 2 | ROC-AUC test 2 | R@FPR5 test 2 | R@FPR1 test 2 | reproduced |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        f = lambda r, key: f"{r[key]['mean']:.3f} [{r[key]['ci95'][0]:.3f}–{r[key]['ci95'][1]:.3f}]"
        for arm, r in rows.items():
            rp = r["reproduction"]
            md.append(f"| {NAMES.get(arm, arm)} | {r['seeds']} | {f(r, 'test_f1')} | {f(r, 'test2_f1')} | {f(r, 'test2_pr_auc')} | "
                      f"{r['test2_roc_auc']['mean']:.4f} | {f(r, 'test2_recall_at_fpr5')} | {f(r, 'test2_recall_at_fpr1')} | "
                      + (f"{rp['compared']} seeds, diff ≤ {rp['max_abs_f1_diff']:.1e}" if rp["compared"] else "new") + " |")
        md.append("\n| Difference (paired by seed) | test | test 2 |\n|---|---|---|")
        for name in ("dna_minus_dp", "dna_minus_fedavg", "dna_minus_local", "central_minus_fedavg"):
            for k in ("f1", "pr_auc", "recall_at_fpr5"):
                cells = []
                for split in ("test", "test2"):
                    q = pairs.get(f"{name}_{split}_{k}")
                    cells.append(f"{q['mean']:+.3f} [{q['ci95'][0]:+.3f}, {q['ci95'][1]:+.3f}], p={q['p']:.1e}" if q and q["p"] is not None else "-")
                md.append(f"| {name} {k} | {cells[0]} | {cells[1]} |")
    (OUT / "summary.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    (OUT / "summary.md").write_text("# Step 3: 11 fresh seeds, test and test 2\n" + "\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
