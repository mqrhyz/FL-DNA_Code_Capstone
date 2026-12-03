"""Defence figures for the capstone (Vietnamese labels): pipeline, one mutation worked example, RQ1 bars,
RQ2 trade-off with the protected zone, RQ3 difference to local training. Output: range/figures/."""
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

FIG = OUT / "range" / "figures"
NAMES = {"paysim": "PaySim", "baf": "BAF", "ieee_cis": "IEEE-CIS"}
COLORS = {"paysim": "#2F6FB0", "baf": "#D9822B", "ieee_cis": "#3A9A5B"}
MUT, DP = "#C0392B", "#5D6D7E"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="#333", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10.5)


def arrow(ax, a, b, style="-|>", ls="-"):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle=style, lw=1.4, color="#333", ls=ls))


def pipeline():
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 13), ax.set_ylim(0, 5.2), ax.axis("off")
    steps = [("Dữ liệu riêng\ncủa mỗi bên", "#EAF2FB"), ("Huấn luyện cục bộ\n→ bản cập nhật\n(gradient)", "#EAF2FB"),
             ("Cắt chuẩn +\nlượng tử 256 mức", "#FDF2E9"), ("Mã hoá DNA\n1 số → 4 nucleotide\n(A/T/G/C)", "#FDF2E9"),
             ("Đột biến điểm\nmỗi nucleotide đổi\nvới xác suất p", "#FADBD8")]
    for i, (t, c) in enumerate(steps):
        box(ax, 0.2 + i * 2.55, 3.2, 2.2, 1.5, t, c)
        if i:
            arrow(ax, (0.2 + i * 2.55 - 0.33, 3.95), (0.2 + i * 2.55 - 0.02, 3.95))
    ax.text(6.5, 4.95, "PHÍA BÊN THAM GIA (client)", ha="center", fontsize=11, weight="bold", color="#2F6FB0")
    box(ax, 7.85, 0.5, 2.6, 1.5, "Server: giải mã\nA/T/G/C → số,\nkhử lệch", "#E8F6EF")
    box(ax, 4.6, 0.5, 2.6, 1.5, "FedAvg: trung bình\ncác bản cập nhật\n→ mô hình chung", "#E8F6EF")
    box(ax, 10.6, 0.5, 2.3, 1.5, "Thử khôi phục\nbản ghi từ bản\ncập nhật (TabLeak)", "#F2F3F4")
    ax.text(6.5, 0.15, "PHÍA SERVER", ha="center", fontsize=11, weight="bold", color="#3A9A5B")
    arrow(ax, (11.4, 3.2), (9.3, 2.02))
    ax.text(10.75, 2.65, "gửi chuỗi\nđã đột biến", ha="center", fontsize=9.5)
    arrow(ax, (7.85, 1.25), (7.22, 1.25))
    arrow(ax, (11.6, 3.2), (11.75, 2.02), ls="--")
    ax.text(12.5, 2.65, "đo mức\nrò rỉ", ha="center", fontsize=9.5, color="#555")
    arrow(ax, (4.6, 1.25), (1.3, 3.18))
    ax.text(2.2, 1.6, "gửi mô hình chung\ncho vòng sau (50 vòng)", ha="center", fontsize=9.5)
    fig.savefig(FIG / "fig1_pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def mutation_example():
    """One coordinate, range [-r, r] with r = 0.30, value 0.137: level, digits, strand, one mutation, decoded value."""
    nuc = "ATGC"
    r, g, p = 0.30, 0.137, 0.30
    level = int(round((g + r) / (2 * r) * 255))
    digits = [(level // 4 ** k) % 4 for k in (3, 2, 1, 0)]
    mutated = list(digits)
    mutated[1] = (mutated[1] + 2) % 4                     # example: the second nucleotide mutates
    m_level = sum(d * 4 ** k for d, k in zip(mutated, (3, 2, 1, 0)))
    obs = np.array(mutated, float)
    est = (obs - 2 * p) / (1 - 4 * p / 3)
    debiased = -r + float(est @ [64, 16, 4, 1]) * 2 * r / 255
    plain = -r + m_level * 2 * r / 255
    rows = [("1. Giá trị gradient", f"{g:.3f}"),
            ("2. Lượng tử về 256 mức trong [−0.30, 0.30]", f"mức {level}"),
            ("3. Viết theo cơ số 4 (4 chữ số)", " ".join(str(d) for d in digits)),
            ("4. Mã hoá DNA (0=A, 1=T, 2=G, 3=C)", " ".join(nuc[d] for d in digits)),
            (f"5. Đột biến điểm (mỗi nucleotide, p = {p})", " ".join(nuc[d] for d in mutated) + "   (nucleotide thứ 2 bị đổi)"),
            ("6. Server đọc lại không khử lệch", f"mức {m_level} → {plain:.3f}"),
            ("7. Server khử lệch (dùng p)", f"{debiased:.3f}"),
            ("", "Một giá trị bị sai lệch nhiều, nhưng trung bình\ntrên rất nhiều giá trị thì không lệch")]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.axis("off")
    for i, (a, b) in enumerate(rows):
        y = 1 - (i + 0.5) / len(rows)
        ax.text(0.0, y, a, fontsize=12, va="center", transform=ax.transAxes)
        ax.text(0.52, y, b, fontsize=13, va="center", transform=ax.transAxes,
                color=MUT if i in (4, 5) else "#222")
    ax.set_title("Ví dụ đột biến DNA trên một giá trị gradient (số minh hoạ)", loc="left", fontsize=13, weight="bold")
    fig.savefig(FIG / "fig2_mutation_example.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def rq1():
    # TabLeak feature accuracy (%), plain estimator, 39 targets, batch 1 (range/final/final_summary.json and ptune grid)
    cols = ["Không\nbảo vệ", "Chỉ mã hoá\nDNA (p = 0)", "Đột biến\np = 0.3", "Đột biến\np = 0.5"]
    vals = {"paysim": [100, 98.0, 68.7, 46.7], "baf": [100, 87.3, 58.6, 43.9], "ieee_cis": [100, 97.9, 64.4, 55.2]}
    guess = {"paysim": 66.7, "baf": 40.5, "ieee_cis": 66.7}
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, d in zip(axes, vals):
        bars = ax.bar(range(4), vals[d], color=["#7F8C8D", "#BDC3C7", "#E59866", MUT])
        ax.bar_label(bars, fmt="%.0f", padding=2)
        ax.axhline(guess[d], ls="--", color="#333", lw=1)
        ax.text(-0.45, guess[d] + 1.5, f"đoán mò {guess[d]}", ha="left", fontsize=9)
        ax.set_xticks(range(4), cols, fontsize=9.5)
        ax.set_title(NAMES[d], weight="bold")
        ax.set_ylim(0, 110)
    axes[0].set_ylabel("% đặc trưng khôi phục được (TabLeak)")
    fig.suptitle("RQ1: chỉ mã hoá DNA gần như không bảo vệ; đột biến đưa mức khôi phục về gần đoán mò", weight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_rq1_recovery.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def rq2():
    chosen = pt.choice()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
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
        ax.text(31, 0.5, "vùng được\nbảo vệ", ha="left", va="center", fontsize=9, color="#1E8449",
                transform=ax.get_xaxis_transform())
        ax.plot([t[1] for t in dps], [t[2] for t in dps], "s-", color=DP, label="DP (Gaussian)")
        best = json.loads((OUT / "range" / "dpfine" / "dpfine_summary.json").read_text())["datasets"][d].get("best_dp")
        for e, t, f in dps:
            if f"dp_eps{e}" not in pt.DP_GRID[d] and f"dp_eps{e}" != best:
                continue
            ax.annotate(f"ε{e:g}", (t, f), textcoords="offset points", xytext=(4, -11), fontsize=8, color=DP)
        ax.plot([t[1] for t in mut], [t[2] for t in mut], "o-", color=MUT, label="Đột biến DNA")
        for p, t, f in (mut[0], mut[-1]):
            ax.annotate(f"p{p:g}", (t, f), textcoords="offset points", xytext=(4, 4), fontsize=8, color=MUT)
        opt = chosen[d]["grid"][chosen[d]["optimum"]]
        ax.plot(opt["tableak_aware"], opt["f1"], "*", ms=17, color=MUT, mec="k", label="p được chọn")
        ax.annotate(f"p = {opt['p']:g}", (opt["tableak_aware"], opt["f1"]), textcoords="offset points",
                    xytext={"paysim": (12, -22), "baf": (-6, -22), "ieee_cis": (12, -4)}[d], ha="left" if d != "baf"
                    else "right", fontsize=9.5, weight="bold", color=MUT)
        ax.set_title(NAMES[d], weight="bold")
        ax.set_xlabel("% khôi phục (TabLeak, server biết cơ chế)  ← tốt hơn")
        ax.set_xlim(30, 100)
    axes[0].set_ylabel("F1 trên tập test  ↑ tốt hơn")
    axes[0].legend(fontsize=9, loc="lower right")
    fig.suptitle("RQ2: ở cùng mức khôi phục, đột biến DNA giữ F1 cao hơn DP", weight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig4_rq2_tradeoff.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def rq2_bars():
    # F1 kept vs unprotected FedAvg: selected mutation arm and its DP comparator at no higher recovery (fresh seeds)
    rows = {"paysim": (0.744, 65.0, 0.618, 61.0, "0,35", "5000", 0.778),
            "baf": (0.207, 41.0, 0.056, 40.3, "0,55", "300", 0.226),
            "ieee_cis": (0.276, 68.4, 0.168, 65.2, "0,30", "7000", 0.344)}
    fig, ax = plt.subplots(figsize=(8, 4.6))
    w, ticks, labels = 0.4, [], []
    for i, (d, (fm, rm, fd, rd, p, e, fl)) in enumerate(rows.items()):
        for j, (f, r, color, lab) in enumerate(((fm, rm, MUT, f"p = {p}"), (fd, rd, DP, f"ε = {e}"))):
            x = i + (j - 0.5) * w * 1.08
            v = 100 * f / fl
            ax.bar(x, v, w, color=color, label=("Đột biến DNA" if j == 0 else "DP Gaussian") if i == 0 else None)
            ax.text(x, v - 3, f"{v:.0f}%", ha="center", va="top", fontsize=11, weight="bold", color="white")
            ticks.append(x)
            labels.append(f"{lab}\nkhôi phục {r:.0f}%")
        ax.text(i, -0.2, NAMES[d], ha="center", va="top", fontsize=12, weight="bold", transform=ax.get_xaxis_transform())
    ax.axhline(100, ls="--", color="#333", lw=1)
    ax.text(2.62, 100, "không\nbảo vệ", fontsize=9, va="center", ha="left")
    ax.set_xticks(ticks, labels, fontsize=8.5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.55, 3.0)
    ax.set_ylim(0, 112)
    ax.set_ylabel("F1 giữ lại so với không bảo vệ (%)")
    ax.legend(fontsize=10, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.45, 1.1))
    fig.tight_layout()
    fig.savefig(FIG / "fig4_rq2_bars.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def rq3():
    # Mutation at the protected p minus the stronger local baseline (range/rq3prot_summary.json); small text: gain of
    # unprotected FedAvg over local training
    k = [3, 10, 20]
    data = ["paysim", "baf", "ieee_cis"]
    mut = {"paysim": [-0.025, 0.027, 0.004], "baf": [-0.011, -0.002, 0.000], "ieee_cis": [-0.064, -0.025, -0.011]}
    pval = {"paysim": [0.001, 0.001, 0.64], "baf": [0.19, 0.24, 0.99], "ieee_cis": [0.001, 0.001, 0.019]}
    fl = {"paysim": [0.004, 0.036, 0.031], "baf": [0.010, 0.008, 0.006], "ieee_cis": [0.010, 0.014, 0.016]}
    word = {"better": "FL tốt hơn", "tie": "hoà", "worse": "tự học tốt hơn"}
    tint = {"better": (0.80, 0.92, 0.80), "tie": (0.92, 0.92, 0.92), "worse": (0.98, 0.84, 0.82)}

    def verdict(d, j):
        return ("better" if mut[d][j] > 0 else "worse") if pval[d][j] < 0.05 else "tie"
    grid = np.array([[tint[verdict(d, j)] for j in range(3)] for d in data])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(grid, aspect="auto")
    for i, d in enumerate(data):
        for j in range(3):
            ax.text(j, i - 0.13, f"{word[verdict(d, j)]}  {mut[d][j]:+.3f}", ha="center", va="center", fontsize=11,
                    weight="bold")
            ax.text(j, i + 0.25, f"(FL không bảo vệ {fl[d][j]:+.3f})", ha="center", va="center", fontsize=8.5,
                    color="#444")
    ax.set_xticks(range(3), [f"K = {x} bên" for x in k], fontsize=11)
    ax.set_yticks(range(3), [f"{NAMES[d]}\np = {p}" for d, p in zip(data, ("0,35", "0,55", "0,30"))], fontsize=11)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 3), minor=True)
    ax.set_yticks(np.arange(-0.5, 3), minor=True)
    ax.grid(which="minor", color="white", lw=3)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_rq3_vs_local.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (pipeline, mutation_example, rq1, rq2, rq2_bars, rq3):
        f()
    print("figures in", FIG)
