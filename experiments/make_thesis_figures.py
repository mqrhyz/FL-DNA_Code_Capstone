"""English figures for the capstone IEEE paper (Latex/figures/capstone_*.pdf): pipeline with a worked example, RQ1
recovery bars, RQ2 trade-off (fine DP grid), RQ3 difference to local training with the unprotected FedAvg gain."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.step01_paysim_core import OUT, SEEDS  # noqa: E402
from experiments import step06_choose_p as pt  # noqa: E402
from experiments.step08_fine_dp_grid import FINE  # noqa: E402

FIG = ROOT / "thesis_figures"   # the thesis copies these files to Latex/figures/
FIG.mkdir(exist_ok=True)
NAMES = {"paysim": "PaySim", "baf": "BAF", "ieee_cis": "IEEE-CIS"}
COLORS = {"paysim": "#2F6FB0", "baf": "#D9822B", "ieee_cis": "#3A9A5B"}
MUT, DP = "#C0392B", "#5D6D7E"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif",
                     "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def pipeline():
    fig, ax = plt.subplots(figsize=(7.1, 1.75))
    ax.set_xlim(0, 14.4), ax.set_ylim(0, 3.5), ax.axis("off")
    steps = [("Local\ntraining", "update $\\Delta$", "#EAF2FB"),
             ("Joint clip\nat $C$", "", "#EAF2FB"),
             ("Quantize,\n256 levels", "0.137 $\\to$ 186", "#FDF2E9"),
             ("Base 4:\n4 nucleotides", "2322 $\\to$ GCGG", "#FDF2E9"),
             ("Mutate each\nbase w.p. $p$", "GCGG $\\to$ GTGG", "#FADBD8"),
             ("Decode,\ndebias", "$\\hat v = 0.104$", "#E8F6EF"),
             ("FedAvg", "global model", "#E8F6EF")]
    w, gap = 1.8, 0.27
    for i, (title, example, color) in enumerate(steps):
        x = 0.05 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 1.45), w, 1.5, boxstyle="round,pad=0.02,rounding_size=0.1", fc=color, ec="#333",
                                    lw=0.7))
        ax.text(x + w / 2, 2.2, title, ha="center", va="center", fontsize=7)
        if example:
            ax.text(x + w / 2, 1.05, example, ha="center", va="center", fontsize=7,
                    color=MUT if i == 4 else "#333")
        if i:
            ax.annotate("", xy=(x - 0.02, 2.2), xytext=(x - gap + 0.02, 2.2),
                        arrowprops=dict(arrowstyle="-|>", lw=0.8, color="#333"))
    ax.text(5.0, 3.25, "client", ha="center", fontsize=8, weight="bold", color="#2F6FB0")
    ax.text(12.1, 3.25, "server", ha="center", fontsize=8, weight="bold", color="#3A9A5B")
    ax.plot([10.27, 10.27], [0.55, 3.35], ls="--", lw=0.7, color="#777")
    ax.text(7.1, 0.25, "example value (range $r = 0.30$): only the uploaded strand is mutated; one value is perturbed "
            "strongly, the mean over many values is unbiased", ha="center", fontsize=7, style="italic", color="#555")
    save(fig, "capstone_pipeline")


def rq1():
    cols = ["none", "$0$", "$0.3$", "$0.5$"]
    vals = {"paysim": [100, 98.0, 68.7, 46.7], "baf": [100, 87.3, 58.6, 43.9], "ieee_cis": [100, 97.9, 64.4, 55.2]}
    guess = {"paysim": 66.7, "baf": 40.5, "ieee_cis": 66.7}
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.9), sharey=True)
    for ax, d in zip(axes, vals):
        bars = ax.bar(range(4), vals[d], color=["#7F8C8D", "#BDC3C7", "#E59866", MUT], width=0.75)
        ax.bar_label(bars, fmt="%.0f", padding=1, fontsize=6.5)
        ax.axhline(guess[d], ls="--", color="#333", lw=0.7)
        ax.set_xticks(range(4), cols, fontsize=6.5)
        ax.set_xlabel("mutation $p$", fontsize=7)
        ax.set_title(NAMES[d], fontsize=8)
        ax.set_ylim(0, 112)
    axes[0].set_ylabel("TabLeak recovery (%)")
    fig.tight_layout(w_pad=0.3)
    save(fig, "capstone_rq1")


def rq2():
    chosen = pt.choice()
    best_dp = json.loads((OUT / "range" / "dpfine" / "dpfine_summary.json").read_text())["datasets"]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.3))
    for ax, d in zip(axes, pt.DATASETS):
        g = pt.GUESS[d][1]
        mut = sorted((row["p"], row["tableak_aware"], row["f1"]) for row in chosen[d]["grid"].values()
                     if row["tableak_aware"] is not None)
        dps = []
        for y in pt.DP_GRID[d] + [f"dp_eps{e}" for e in FINE[d]]:
            t = pt.mean_or_none(pt._tab(d, y, True))
            if t is not None:
                f = np.mean([json.loads((pt.fin_util(d, y) / f"{s}.json").read_text())["test"]["f1"] for s in SEEDS])
                dps.append((int(y[6:]), t, f))
        dps.sort(key=lambda t: t[1])
        ax.axvspan(0, g + 5, color="#E8F6EF", zorder=0)
        ax.plot([t[1] for t in dps], [t[2] for t in dps], "s-", color=DP, ms=2.5, lw=1, label="Gaussian DP")
        ax.plot([t[1] for t in mut], [t[2] for t in mut], "o-", color=MUT, ms=2.5, lw=1, label="DNA mutation")
        opt = chosen[d]["grid"][chosen[d]["optimum"]]
        ax.plot(opt["tableak_aware"], opt["f1"], "*", ms=10, color=MUT, mec="k", mew=0.5, zorder=5,
                label="selected $p$")
        cmp = next(t for t in dps if f"dp_eps{t[0]}" == best_dp[d]["best_dp"])
        ax.plot(cmp[1], cmp[2], "o", ms=7, mfc="none", mec="k", mew=0.8, zorder=5, label="DP comparator")
        # vertical gap between the selected mutation arm and its DP comparator
        ax.annotate("", xy=(cmp[1], opt["f1"]), xytext=(cmp[1], cmp[2]),
                    arrowprops=dict(arrowstyle="<->", lw=0.8, color="#333"))
        ax.text(cmp[1] + 1.5, (opt["f1"] + cmp[2]) / 2, f"+{best_dp[d]['f1_diff_fresh']:.2f}", ha="left",
                va="center", fontsize=7, weight="bold")   # fresh-seed difference, as in Table II
        ax.text(0.98, 0.04, f"p = {opt['p']:g}\nvs $\\varepsilon$ = {cmp[0]:g}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=6.5)
        ax.set_title(NAMES[d], fontsize=8)
        ax.set_xlim(30, 100)
    axes[0].set_ylabel("test F1")
    fig.supxlabel("TabLeak recovery when the server knows the mechanism (%)   (shaded: protected)", fontsize=7.5, y=0.02)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(w_pad=1.0, rect=(0, 0.03, 1, 0.95))
    save(fig, "capstone_rq2")


def rq2_bars():
    """F1 kept relative to unprotected FedAvg: selected mutation arm vs its DP comparator at no higher recovery (fresh
    seeds, Table II); unprotected F1 from the selection seeds."""
    rows = {"paysim": (0.744, 65.0, 0.617, 61.0, "0.35", "5000", 0.778),
            "baf": (0.207, 41.0, 0.056, 40.3, "0.55", "300", 0.226),
            "ieee_cis": (0.276, 68.4, 0.168, 65.2, "0.30", "7000", 0.344)}
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    w, ticks, labels = 0.4, [], []
    for i, (d, (fm, rm, fd, rd, p, e, fl)) in enumerate(rows.items()):
        for j, (f, r, color, lab) in enumerate(((fm, rm, MUT, f"$p$={p}"), (fd, rd, DP, f"$\\varepsilon$={e}"))):
            x = i + (j - 0.5) * w * 1.08
            v = 100 * f / fl
            ax.bar(x, v, w, color=color, label=("DNA mutation" if j == 0 else "Gaussian DP") if i == 0 else None)
            ax.text(x, v - 2.5, f"{v:.0f}%", ha="center", va="top", fontsize=7, weight="bold", color="white")
            ticks.append(x)
            labels.append(f"{lab}\n{r:.0f}%")
        ax.text(i, -0.25, NAMES[d], ha="center", va="top", fontsize=7.5, weight="bold",
                transform=ax.get_xaxis_transform())
    ax.text(-0.62, -0.115, "recovery", ha="right", va="top", fontsize=5.5, color="#555",
            transform=ax.get_xaxis_transform())
    ax.axhline(100, ls="--", color="#333", lw=0.7)
    ax.text(2.62, 100, "no\nprotection", fontsize=5.5, va="center", ha="left")
    ax.set_xticks(ticks, labels, fontsize=5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 3.0)
    ax.set_ylim(0, 112)
    ax.set_ylabel("F1 kept vs. no protection (%)")
    ax.legend(fontsize=6.5, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.45, 1.13))
    fig.tight_layout()
    save(fig, "capstone_rq2_bars")


def rq3():
    # Mutation (PaySim, IEEE-CIS p 0.3; BAF p 0.5) minus the stronger local baseline, and unprotected FedAvg
    # (clip at C_med) minus the same stronger local baseline (rq3prot_summary.json, kclients_summary.json).
    k = [3, 10, 20]
    mut = {"paysim": [-0.015, 0.027, 0.022], "baf": [-0.019, 0.000, 0.002], "ieee_cis": [-0.064, -0.026, -0.011]}
    fl = {"paysim": [0.004, 0.040, 0.033], "baf": [0.008, 0.003, 0.003], "ieee_cis": [0.010, 0.014, 0.023]}
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.9), sharey=True)
    for ax, d in zip(axes, mut):
        ax.axhline(0, color="#333", lw=0.6)
        ax.fill_between(k, fl[d], mut[d], color=COLORS[d], alpha=0.12, lw=0)
        ax.plot(k, fl[d], "^--", color="#777", lw=0.9, ms=3, label="FedAvg, no protection")
        ax.plot(k, mut[d], "o-", color=COLORS[d], lw=1.4, ms=3.5, label="FedAvg + mutation")
        ax.set_xticks(k)
        ax.set_title(NAMES[d], fontsize=8)
    axes[0].set_ylabel("F1 minus local training")
    axes[1].set_xlabel("number of clients $K$")
    h = [axes[0].lines[1], axes[0].lines[2]]
    fig.legend(h, ["FedAvg, no protection", "FedAvg + mutation (shaded: cost)"], loc="upper center", ncol=2,
               fontsize=6, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(w_pad=0.4, rect=(0, 0, 1, 0.93))
    save(fig, "capstone_rq3")


def rq3_grid():
    """Mutation minus the stronger local baseline per dataset and K, colored by outcome; small text: unprotected
    FedAvg gain over local training (robust_summary.json, kclients_summary.json)."""
    k = [3, 10, 20]
    data = ["paysim", "baf", "ieee_cis"]
    # protected p: PaySim 0.35, BAF 0.55, IEEE-CIS 0.30 (range/rq3prot_summary.json)
    mut = {"paysim": [-0.025, 0.027, 0.004], "baf": [-0.011, -0.002, 0.000], "ieee_cis": [-0.064, -0.025, -0.011]}
    pval = {"paysim": [0.001, 0.001, 0.64], "baf": [0.19, 0.24, 0.99], "ieee_cis": [0.001, 0.001, 0.019]}
    fl = {"paysim": [0.004, 0.040, 0.033], "baf": [0.008, 0.003, 0.003], "ieee_cis": [0.010, 0.014, 0.023]}
    tint = {"better": (0.80, 0.92, 0.80), "tie": (0.92, 0.92, 0.92), "worse": (0.98, 0.84, 0.82)}

    def verdict(d, j):
        return ("better" if mut[d][j] > 0 else "worse") if pval[d][j] < 0.05 else "tie"
    grid = np.array([[tint[verdict(d, j)] for j in range(3)] for d in data])
    fig, ax = plt.subplots(figsize=(3.5, 1.85))
    ax.imshow(grid, aspect="auto")
    for i, d in enumerate(data):
        for j in range(3):
            ax.text(j, i - 0.13, f"{verdict(d, j)}  {mut[d][j]:+.3f}", ha="center", va="center", fontsize=7,
                    weight="bold")
            ax.text(j, i + 0.25, f"(FL alone {fl[d][j]:+.3f})", ha="center", va="center", fontsize=5.5, color="#444")
    ax.set_xticks(range(3), [f"$K$ = {x}" for x in k], fontsize=7)
    ax.set_yticks(range(3), [NAMES[d] for d in data], fontsize=7)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 3), minor=True)
    ax.set_yticks(np.arange(-0.5, 3), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    save(fig, "capstone_rq3_grid")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (pipeline, rq1, rq2, rq2_bars, rq3, rq3_grid):
        f()
    print("figures in", FIG)
