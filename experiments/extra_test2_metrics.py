"""Detection metrics with 95% confidence intervals, shared by the test-2 evaluations.

- F1, precision, recall at a fixed threshold (the one tuned on validation; never re-tuned on test).
- PR-AUC (average precision) and ROC-AUC: threshold-free.
- Recall at a fixed false-positive rate (1% and 5%): the threshold is the (1 - FPR) quantile of the legitimate scores
  of the set being scored, so the set has exactly that alert rate on legitimate rows.
Confidence intervals: stratified bootstrap (fraud and legitimate rows resampled separately, sizes kept).
For the fixed-threshold metrics the bootstrap is exact through binomial draws of TP and FP; the ranking metrics use
explicit resamples.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _f1(tp, fp, fn):
    return np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)


def recall_at_fpr(y, s, fpr):
    thr = np.quantile(s[y == 0], 1 - fpr)
    return float(np.mean(s[y == 1] > thr))


def metrics(y, score, threshold, boot=2000, rank_boot=200, seed=0):
    y = np.asarray(y).astype(np.int64)
    s = np.asarray(score, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    n1, n0 = len(pos), len(neg)
    tp, fp = int((pos >= threshold).sum()), int((neg >= threshold).sum())
    fn = n1 - tp
    out = {"rows": int(len(y)), "frauds": n1, "threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn,
           "precision": tp / max(tp + fp, 1), "recall": tp / max(n1, 1), "f1": float(_f1(tp, fp, fn)),
           "pr_auc": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s)),
           "recall_at_fpr1": recall_at_fpr(y, s, .01), "recall_at_fpr5": recall_at_fpr(y, s, .05)}
    rng = np.random.default_rng(seed)
    btp = rng.binomial(n1, tp / n1, boot)
    bfp = rng.binomial(n0, fp / n0, boot)
    ci = {"f1": _f1(btp, bfp, n1 - btp), "recall": btp / n1, "precision": btp / np.maximum(btp + bfp, 1)}
    rank = {"pr_auc": [], "roc_auc": [], "recall_at_fpr1": [], "recall_at_fpr5": []}
    yy = np.r_[np.ones(n1, np.int64), np.zeros(n0, np.int64)]
    for _ in range(rank_boot):
        sp, sn = pos[rng.integers(0, n1, n1)], neg[rng.integers(0, n0, n0)]
        ss = np.r_[sp, sn]
        rank["pr_auc"].append(average_precision_score(yy, ss))
        rank["roc_auc"].append(roc_auc_score(yy, ss))
        for f, k in ((.01, "recall_at_fpr1"), (.05, "recall_at_fpr5")):
            rank[k].append(float(np.mean(sp > np.quantile(sn, 1 - f))))
    ci.update({k: np.asarray(v) for k, v in rank.items()})
    out["ci95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in ci.items() if len(v)}
    return out
