"""Figures for T2-1a (alloy weight space) and T3-0 (lattice theory), from saved results.

    python experiments/t3_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mbo import style

ROOT = Path(__file__).resolve().parents[1]


def fig_hyper():
    d = json.loads((ROOT / "results" / "t2" / "hyper.json").read_text())
    s, lat = d["summary"], d["latent"]
    style.use()
    fig, ax = plt.subplots(1, 2, figsize=(11.6, 3.7), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.42})
    rows = [("oracle", "Pair model fitted to the answer\n(lower bound)", style.PAIR, 0.35),
            ("MACE", "Pretrained energy model (MACE)", style.NEUTRAL, 1.0),
            ("U", "No interaction", style.NEUTRAL, 1.0),
            ("H", "One model for all alloys\n(pair model predicted from the elements)", style.PAIR, 1.0),
            ("M0", "Average pair model of the other alloys", style.NEUTRAL, 1.0)]
    y = np.arange(len(rows))[::-1]
    for yy, (k, label, col, alpha) in zip(y, rows):
        v = s[k]["kl"]["median"]
        ax[0].barh(yy, v, color=col, alpha=alpha, height=0.62)
        ax[0].text(v + 0.15, yy, f"{v:.2f}" if v < 1 else f"{v:.1f}", va="center", fontsize=8.5)
    ax[0].set_yticks(y, [r[1] for r in rows], fontsize=8)
    ax[0].set_xlabel("distance from the true distribution (bits, median of 30 cells; lower is better)", fontsize=8.5)
    ax[0].set_xlim(0, 12.5)
    ax[0].grid(axis="y", visible=False)
    ax[0].set_title("Alloy never seen in training", loc="left")

    x = np.array(lat["descriptors"]["abs_dX"])
    pc1 = np.array(lat["pc"])[:, 0]
    ax[1].scatter(x, pc1, s=34, color=style.PAIR, edgecolor="white", linewidth=0.6, zorder=3)
    off = {"AlNi": (-26, 2), "CuNi": (-4, 7), "CoNi": (6, 4), "AgCu": (6, -9)}
    for xi, yi, name in zip(x, pc1, lat["systems"]):
        ax[1].annotate(name, (xi, yi), xytext=off.get(name, (5, 3)), textcoords="offset points", fontsize=7.5, color=style.INK2)
    ax[1].set_xlabel("difference in electronegativity of the two elements")
    ax[1].set_ylabel("first latent axis of the fitted pair models")
    rho = lat["spearman"]["PC1"]["abs_dX"]
    ax[1].set_title(f"Latent axis of the 10 alloys (rank correlation {rho:.2f})", loc="left")
    fig.savefig(ROOT / "results" / "t2" / "fig_t2_hyper.png")
    plt.close(fig)


def fig_lattice():
    d = json.loads((ROOT / "results" / "t3" / "lattice.json").read_text())
    kc = d["K_c"]
    style.use()
    fig, ax = plt.subplots(1, 3, figsize=(12.2, 3.4))
    for name, ls, lab in (("ising_L4", (0, (4, 2)), "4 × 4"), ("ising_L6", "-", "6 × 6")):
        r = d["part_b"][name]["rows"]
        K = [x["K"] for x in r]
        v = [100 * (1 - x["share_2"]) for x in r]
        ax[0].plot(K, v, color=style.HIGHER, linestyle=ls, marker="o", markersize=3.5, label=lab + " lattice")
    ax[0].axvline(kc, color=style.INK2, linewidth=1, linestyle=(0, (3, 2)))
    ax[0].text(kc + 0.008, 0.004, "critical coupling", fontsize=7.5, color=style.INK2, va="bottom", rotation=90)
    ax[0].set_ylim(0, 0.1)
    ax[0].set_xlim(0.08, 0.82)
    ax[0].legend(loc="upper right", fontsize=8, handlelength=3)
    ax[0].set_xlabel("coupling K")
    ax[0].set_ylabel("dependence beyond pairs (%)")
    ax[0].set_title("Ising after one coarse-graining step")

    r = d["part_b"]["phi4_L4"]["rows"]
    ax[1].plot([x["m2"] for x in r], [100 * (1 - x["share_2"]) for x in r], color=style.HIGHER, marker="o", markersize=3.5)
    ax[1].set_xlabel("mass parameter m² (λ = 1, five field levels)")
    ax[1].set_ylabel("dependence beyond pairs (%)")
    ax[1].set_ylim(0, 1.0)
    ax[1].set_title("Field theory (4 × 4) after the same step")

    for name, ls, lab in (("ising_L4", (0, (4, 2)), "4 × 4"), ("ising_L6", "-", "6 × 6")):
        r = d["part_c"][name]
        K = np.array([x["K"] for x in r])
        v = np.array([x["fisher_per_site"] for x in r])
        ax[2].plot(K, v, color=style.PAIR, linestyle=ls)
        i = int(v.argmax())
        ax[2].scatter([K[i]], [v[i]], s=28, color=style.PAIR, edgecolor="white", linewidth=0.8, zorder=3)
        ax[2].plot([], [], color=style.PAIR, linestyle=ls, label=f"{lab}: peak at K = {K[i]:.2f}")
    ax[2].axvline(kc, color=style.INK2, linewidth=1, linestyle=(0, (3, 2)))
    ax[2].set_xlabel("coupling K")
    ax[2].set_ylabel("Fisher information per site")
    ax[2].set_ylim(0, 7.4)
    ax[2].legend(loc="upper right", fontsize=8, handlelength=3)
    ax[2].set_title("Fisher information along K")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "t3" / "fig_t3_lattice.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_hyper()
    fig_lattice()


def fig_oqmd():
    d = json.loads((ROOT / "results" / "t2" / "oqmd.json").read_text())
    style.use()
    fig, ax = plt.subplots(1, 2, figsize=(10.6, 3.3), gridspec_kw={"wspace": 0.75})
    rows = [("Flat", "Plain regressor, no lattice model", style.NEUTRAL), ("MACE", "Pretrained energy model (MACE)", style.NEUTRAL),
            ("H", "Network that outputs the lattice model\n(pairs and one triplet term)", style.PAIR),
            ("H2", "Same, pairs only", style.PAIR), ("Zero", "Predict zero", style.NEUTRAL)]
    for a, key, title in ((ax[0], "all", "All 3,488 systems"), (ax[1], "metals", "Metal pairs only")):
        y = np.arange(len(rows))[::-1]
        for yy, (k, lab, col) in zip(y, rows):
            v = d[key][k]["mae"]
            a.barh(yy, v, color=col, height=0.62, alpha=0.55 if k == "H2" else 1.0)
            a.text(v + 6, yy, f"{v:.0f}", va="center", fontsize=8.5)
        a.set_yticks(y, [r[1] for r in rows], fontsize=8)
        a.set_xlim(0, 540)
        a.grid(axis="y", visible=False)
        a.set_xlabel("error on unseen alloy systems (meV per atom; lower is better)", fontsize=8.5)
        a.set_title(title)
    fig.savefig(ROOT / "results" / "t2" / "fig_t2_oqmd.png")
    plt.close(fig)


if __name__ == "__main__":
    fig_oqmd()
