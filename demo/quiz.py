"""Random transactions scored live: rows of PaySim test 2 drawn uniformly at random (no fixed fraud ratio, so most draws
contain no fraud at all, as in real traffic), or one row chosen by its line in the original file. The four demo models
score the preprocessed features now, each with the threshold it chose on validation (models/*.json, client0).
"""
import secrets
from functools import lru_cache
from pathlib import Path

import numpy as np

import demo_core as core

T2 = core.ROOT / "results/test2/paysim"
RAW = Path(__file__).resolve().parent / "data/quiz_raw.npz"
NUM = ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]


@lru_cache(None)
def data():
    z = np.load(RAW)
    d = {k: z[k] for k in z.files}
    d["x"] = np.load(T2 / "test2_x.npy", mmap_mode="r")
    d["order"] = np.argsort(d["ids"])
    return d


def _rows(idx):
    d = data()
    idx = np.asarray(idx, dtype=np.int64)
    x = np.array(d["x"][np.sort(idx)], dtype=np.float32)[np.argsort(np.argsort(idx))]
    scores = {k: core.probabilities(net, x) for k, (net, _) in core.models().items()}
    out = []
    for j, i in enumerate(idx):
        out.append({"line": int(d["ids"][i]), "fraud": int(d["y"][i]),
                    "type": str(d["types"][d["type"][i]]), "type_vi": core.TYPE_VI.get(str(d["types"][d["type"][i]])),
                    **{c: float(d[c][i]) for c in NUM},
                    "scores": {k: float(v[j]) for k, v in scores.items()}})
    return out


def info():
    d = data()
    return {"pool_rows": int(len(d["ids"])), "pool_frauds": int(d["y"].sum()),
            "models": [{"key": k, "name": core.METHODS[k], "threshold": float(m["client0"]["threshold"])}
                       for k, (_, m) in core.models().items()]}


@lru_cache(None)
def _split():
    y = data()["y"]
    return np.flatnonzero(y == 1), np.flatnonzero(y == 0)


def fraud_count_law(n):
    """Number of frauds in a uniform draw of n rows without replacement: hypergeometric(N, K, n).
    Returns (k values, P(k), P(k | k >= 1))."""
    from scipy.stats import hypergeom
    fraud, legit = _split()
    big_n, big_k = len(fraud) + len(legit), len(fraud)
    k = np.arange(0, min(n, big_k) + 1)
    p = hypergeom(big_n, big_k, n).pmf(k)
    cond = np.where(k >= 1, p, 0.0)
    return k, p, cond / cond.sum()


def draw(n, seed=None, at_least_one=False):
    """Uniform draw of n rows of test 2. With at_least_one, the draw is uniform CONDITIONED on containing at least one
    fraud: the fraud count k comes from the hypergeometric law truncated to k >= 1 (usually 1, sometimes more, never a
    fixed ratio), then k frauds and n - k legitimate rows are drawn uniformly and shuffled. Exactly equivalent to
    redrawing uniform samples until one contains a fraud, without the thousands of redraws."""
    if not 1 <= n <= 1000:
        raise ValueError("số giao dịch phải từ 1 đến 1000")
    seed = secrets.randbelow(10 ** 9) if seed is None else int(seed)
    rng = np.random.default_rng(seed)
    if at_least_one:
        fraud, legit = _split()
        ks, p, cond = fraud_count_law(n)
        k = int(rng.choice(ks, p=cond))
        idx = rng.permutation(np.r_[rng.choice(fraud, k, replace=False), rng.choice(legit, n - k, replace=False)])
        law = {"p_any_fraud_uniform": float(1 - p[0]),
               "p_exactly_one_given_any": float(cond[1]) if len(cond) > 1 else None}
    else:
        idx = rng.choice(len(data()["ids"]), n, replace=False)
        law = {"p_any_fraud_uniform": float(1 - fraud_count_law(n)[1][0])}
    return {"seed": seed, "n": n, "at_least_one": bool(at_least_one), "law": law, "rows": _rows(idx), **info()}


def lookup(line):
    d = data()
    pos = np.searchsorted(d["ids"][d["order"]], line)
    if pos >= len(d["ids"]) or d["ids"][d["order"][pos]] != line:
        raise ValueError(f"dòng {line} không thuộc test 2 (có thể thuộc train, validation, test luận văn hoặc phần không dùng)")
    return {"seed": None, "n": 1, "rows": _rows([d["order"][pos]]), **info()}
