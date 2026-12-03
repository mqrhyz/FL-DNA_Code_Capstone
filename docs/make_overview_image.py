"""Draws docs/images/overview.png, the overview picture at the top of the README.

Usage (from Capstone_Code/):  python docs/make_overview_image.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "images/overview.png"
BLUE, RED, GREEN, EDGE, TEXT = "#e8f1fb", "#fde3e1", "#e6f4e8", "#333333", "#222222"


def box(ax, x, y, w, h, text, color, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=color, edgecolor=EDGE, linewidth=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10.5, color=TEXT,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color=EDGE):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, shrinkA=0, shrinkB=0))


def main():
    fig, ax = plt.subplots(figsize=(10.4, 4.5))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 4.5)
    ax.axis("off")
    ax.text(5.2, 4.25, "raw transactions never leave an organization; only the protected update is sent",
            ha="center", fontsize=10.5, color=TEXT)
    w, h = 1.7, 0.8
    xs = (0.25, 2.55, 4.85)
    server = (7.05, 1.5, 1.55, 1.25)
    model = (8.85, 1.72, 1.3, 0.8)
    for i, y in enumerate((3.0, 1.73, 0.46)):
        box(ax, xs[0], y, w, h, f"Organization {i + 1}\nown transactions", BLUE)
        box(ax, xs[1], y, w, h, "train the model\nlocally", BLUE)
        box(ax, xs[2], y, w, h, "DNA mutation\n(or DP noise)", RED, bold=True)
        arrow(ax, xs[0] + w, y + h / 2, xs[1], y + h / 2)
        arrow(ax, xs[1] + w, y + h / 2, xs[2], y + h / 2)
        ax.text((xs[1] + w + xs[2]) / 2, y + h / 2 + 0.1, "update", ha="center", va="bottom", fontsize=8, color="#555555")
        arrow(ax, xs[2] + w, y + h / 2, server[0], server[1] + server[3] / 2 + (1 - i) * 0.3, color="#b03a2e")
    box(ax, *server, "Server\nFedAvg\n(averages the\nupdates)", GREEN)
    box(ax, *model, "shared fraud\nmodel", GREEN)
    arrow(ax, server[0] + server[2], model[1] + model[3] / 2, model[0], model[1] + model[3] / 2)
    ax.text(8.95, 3.6, "honest but curious:\ntries to rebuild a transaction\nfrom one update (TabLeak, ratio)",
            ha="center", va="center", fontsize=9.5, color="#b03a2e", style="italic", linespacing=1.2)
    ax.text(5.2, 0.12, "Question: how much fraud-detection accuracy (F1) is kept, and how much of a record can still be recovered?",
            ha="center", fontsize=9.5, color="#444444")
    fig.savefig(OUT, dpi=110, bbox_inches="tight", facecolor="white")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
