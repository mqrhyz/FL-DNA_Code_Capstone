"""What a protected update looks like, on all three datasets: the round-1 update of each of the K = 3 clients
(seed 321000) protected with DNA mutation (r3) and Gaussian DP at the pair compared in Table II (no higher recovery
for DP): PaySim p 0.35 / eps 5000, BAF p 0.55 / eps 300, IEEE-CIS p 0.30 / eps 7000. Reports the noise size relative
to the update, overall and per tensor. Output: range/update_noise.json and range/figures/fig6_update_noise.png."""
import copy
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.step01_paysim_core import OUT, protect_joint, write  # noqa: E402
from experiments import step04_range_followup as fu  # noqa: E402

SEED, K = 321000, 3
PAIRS = {"paysim": (0.35, 5000), "baf": (0.55, 300), "ieee_cis": (0.30, 7000)}
F1 = {"paysim": (0.744, 0.618, 0.778), "baf": (0.207, 0.056, 0.226), "ieee_cis": (0.276, 0.168, 0.344)}  # Table II
NAMES = {"paysim": "PaySim", "baf": "BAF", "ieee_cis": "IEEE-CIS"}
MUT, DP = "#C0392B", "#5D6D7E"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})


def client_updates(dataset):
    from core import data_prep_and_fedavg as p
    from core.local_bn_training import domains
    np.random.seed(SEED); torch.manual_seed(SEED)
    prepared = p.OUT / "prepared" / dataset
    x = np.load(prepared / "train_x.npy", mmap_mode="r")
    y = np.load(prepared / "train_y.npy", mmap_mode="r")
    categories = np.load(prepared / "train_categories.npy")
    parts = p._mild_non_iid_client_indices(p.pd.DataFrame({"type": categories}), y, K, SEED)
    initial = p.FraudMLP(x.shape[1]).cpu()
    _, allowed = domains(initial)
    names, out = list(allowed), []
    for client, idx in enumerate(parts):
        loader = p.DataLoader(p.TensorDataset(torch.from_numpy(np.array(x[idx], copy=True)),
                              torch.from_numpy(np.array(y[idx], copy=True)[:, None])), batch_size=1024, shuffle=True,
                              generator=torch.Generator().manual_seed(SEED + client))
        local = copy.deepcopy(initial)
        local.train()
        optimizer = torch.optim.Adam(local.parameters(), lr=1e-3)
        loss_function = p.BinaryFocalLoss(alpha=0.95, gamma=2.)
        for features, labels in loader:
            optimizer.zero_grad()
            loss_function(local(features), labels).backward()
            optimizer.step()
        out.append([(local.state_dict()[n] - initial.state_dict()[n]).numpy() for n in names])
    return names, out


def ratios(updates, p_mut, eps, c, seed):
    flat = np.concatenate([u.ravel() for u in updates]).astype(np.float64)
    clipped = [u * min(1.0, c / float(np.linalg.norm(flat))) for u in updates]
    mut = protect_joint(updates, "mutr3", p_mut, np.random.default_rng(seed), c)
    dp = protect_joint(updates, "dp", eps, np.random.default_rng(seed + 1), c)
    cat = lambda t: np.concatenate([a.ravel() for a in t])
    allu = cat(clipped)
    overall = {k: float(np.linalg.norm(cat(v) - allu) / np.linalg.norm(allu)) for k, v in (("mut", mut), ("dp", dp))}
    per = [{"mut": float(np.linalg.norm(m - u) / np.linalg.norm(u)), "dp": float(np.linalg.norm(d - u) / np.linalg.norm(u))}
           for u, m, d in zip(clipped, mut, dp)]
    return overall, per


def main():
    doc = {"seed": SEED, "round": 1, "pairs": PAIRS, "datasets": {}}
    for d, (p_mut, eps) in PAIRS.items():
        names, ups = client_updates(d)
        rows = [ratios(u, p_mut, eps, fu.C_MED[d], 10 * i) for i, u in enumerate(ups)]
        per = {n: {k: float(np.median([r[1][j][k] for r in rows])) for k in ("mut", "dp")} for j, n in enumerate(names)}
        doc["datasets"][d] = {"C": fu.C_MED[d], "p": p_mut, "eps": eps,
                              "overall_per_client": [r[0] for r in rows],
                              "overall_mean": {k: float(np.mean([r[0][k] for r in rows])) for k in ("mut", "dp")},
                              "per_tensor_median": per,
                              "max_tensor": {k: max(v[k] for v in per.values()) for k in ("mut", "dp")}}
        print(d, doc["datasets"][d]["overall_mean"], doc["datasets"][d]["max_tensor"])
    write(OUT / "range" / "update_noise.json", doc)
    plot(doc)


def bars(ax, vals_m, vals_d, fmt, ylabel, title):
    xs = np.arange(3)
    for off, vals, color, lab in ((-0.2, vals_m, MUT, "Đột biến DNA"), (0.2, vals_d, DP, "DP")):
        ax.bar(xs + off, vals, 0.38, color=color, label=lab)
        for x0, v in zip(xs + off, vals):
            ax.text(x0, v, fmt(v), ha="center", va="bottom", fontsize=12, weight="bold", color=color)
    ax.set_xticks(xs, [NAMES[d] for d in PAIRS], fontsize=12)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", weight="bold", fontsize=13)
    ax.tick_params(axis="x", length=0)


def plot(doc):
    ds = list(PAIRS)
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8))
    bars(a, [doc["datasets"][d]["overall_mean"]["mut"] for d in ds], [doc["datasets"][d]["overall_mean"]["dp"] for d in ds],
         lambda v: f"×{v:.1f}".replace(".", ","), "Nhiễu gấp bao nhiêu lần bản cập nhật",
         "A. Nhiễu thêm vào gradient  (thấp hơn = tốt hơn)")
    a.legend(frameon=False, fontsize=11, loc="upper left")
    bars(b, [100 * F1[d][0] / F1[d][2] for d in ds], [100 * F1[d][1] / F1[d][2] for d in ds],
         lambda v: f"{v:.0f}%", "F1 giữ lại so với không bảo vệ (%)", "B. Độ chính xác còn lại  (cao hơn = tốt hơn)")
    b.axhline(100, ls="--", color="#333", lw=1)
    b.set_ylim(0, 112)
    fig.text(0.5, -0.03, "Cùng mức lộ dữ liệu: PaySim p = 0,35 / ε = 5000;  BAF p = 0,55 / ε = 300;  "
             "IEEE-CIS p = 0,30 / ε = 7000", ha="center", fontsize=10.5, color="#444")
    fig.tight_layout()
    fig.savefig(OUT / "range" / "figures" / "fig6_update_noise.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
