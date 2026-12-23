"""T2-0 figure: how pairwise is the thermal distribution of alloy decorations, and the fill-in test.

    python experiments/t2_figures.py

Reads results/t2/probe_dft8.json (and probe_mace8.json, mace_teacher.json if present);
writes results/t2/fig_t2_probe.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mbo import style

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "t2"


def main():
    style.use()
    r = json.load(open(R / "probe_dft8.json"))
    cells = r["cells"]
    have_mace = (R / "probe_mace8.json").exists()
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 6.2), gridspec_kw={"width_ratios": [1.25, 0.85, 0.95], "wspace": 0.42})

    # (1) share of the dependence by interaction order, one row per alloy cell
    order = sorted(cells, key=lambda k: (["fcc", "hcp", "bcc"].index(k.split("_")[1]), -cells[k]["at_T_star"]["share_2"]))
    y = np.arange(len(order))[::-1]
    s2 = np.array([cells[k]["at_T_star"]["share_2"] for k in order])
    s4 = np.array([cells[k]["at_T_star"]["share_4"] for k in order])
    ax[0].barh(y, 100 * s2, color=style.PAIR, height=0.72, label="pairs")
    ax[0].barh(y, 100 * (s4 - s2), left=100 * s2, color=style.HIGHER, height=0.72, label="three and four sites")
    ax[0].axvline(95, color=style.INK2, linewidth=1, linestyle=(0, (3, 2)))
    ax[0].text(95, len(order) - 0.3, "95%", ha="center", va="bottom", fontsize=8, color=style.INK2)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([k.replace("_", "  ") for k in order], fontsize=7.5)
    ax[0].set_xlim(0, 100)
    ax[0].set_ylim(-0.7, len(order) + 0.6)
    ax[0].set_xlabel("share of the dependence between sites (%)", labelpad=2)
    ax[0].set_title("DFT, 30 alloy cells of 8 sites")
    ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)
    ax[0].grid(axis="y", visible=False)

    # (2) fill-in test: Sugiyama's completion against least squares, same features
    c2 = r["summary"]["part_c_order2"]
    groups = (("median_kl", "distribution error\n(bits)"), ("median_rmse", "energy error\n(meV per atom)"))
    for j, (key, title) in enumerate(groups):
        vals = [c2[f"{key}_lbtc"], c2[f"{key}_ls"]]
        x = np.array([-0.42, 0.42]) + 2.2 * j
        bars = ax[1].bar(x, np.array(vals) / max(vals), color=[style.PAIR, style.NEUTRAL], width=0.78)
        for xi, v in zip(x, vals):
            ax[1].text(xi, v / max(vals) + 0.02, f"{v:.2f}" if v < 5 else f"{v:.0f}", ha="center", fontsize=9)
        if j == 0:
            bars[0].set_label("many-body completion")
            bars[1].set_label("least squares")
    ax[1].set_xticks([0, 2.2])
    ax[1].set_xticklabels([g[1] for g in groups], fontsize=8.5)
    ax[1].set_yticks([])
    ax[1].set_ylim(0, 1.32)
    ax[1].set_xlim(-1.1, 3.3)
    ax[1].set_title("Filling in hidden arrangements")
    ax[1].legend(loc="upper left", fontsize=8, title=f"medians over {c2['n_pairs']} runs; lower is better", title_fontsize=7.5)
    ax[1].grid(visible=False)
    ax[1].spines["left"].set_visible(False)

    # (3) the pretrained energy model against DFT
    if have_mace:
        m = json.load(open(R / "probe_mace8.json"))["cells"]
        keys = [k for k in order if k in m and "share_2" in m[k].get("at_T_star", {})]
        a = np.array([cells[k]["at_T_star"]["share_2"] for k in keys])
        b = np.array([m[k]["at_T_star"]["share_2"] for k in keys])
        lo = min(a.min(), b.min()) - 0.03
        ax[2].plot([lo, 1], [lo, 1], color=style.NEUTRAL, linewidth=1)
        ax[2].fill_between([lo, 1], [lo - 0.05, 0.95], [lo + 0.05, 1.05], color=style.GRID, zorder=0)
        ax[2].scatter(a, b, s=26, color=style.PAIR, edgecolor="white", linewidth=0.6, zorder=3)
        ax[2].set_xlim(lo, 1.01)
        ax[2].set_ylim(lo, 1.01)
        ax[2].set_xlabel("pair share from DFT energies")
        ax[2].set_ylabel("pair share from the pretrained model")
        ax[2].set_title("Can a pretrained model replace DFT?")
        ax[2].text(lo + 0.02, lo + 0.02, "grey band: within 0.05 of DFT", fontsize=7.5, color=style.INK2, va="bottom", rotation=0)
        ax[2].set_aspect("equal")
    else:
        ax[2].axis("off")
    fig.savefig(R / "fig_t2_probe.png")
    print("wrote", R / "fig_t2_probe.png")


if __name__ == "__main__":
    main()
