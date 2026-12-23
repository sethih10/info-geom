"""T1 figure: models on the sites (route A) against a many-body model on latent bits (route B).

    python experiments/t1_compare.py && python experiments/t1_figures.py

Reads results/t1/compare.json, A_results.json and B_results.json; writes results/t1/fig_t1.png.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mbo import style

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "t1"


def main():
    style.use()
    c = json.load(open(R / "compare.json"))
    a = json.load(open(R / "A_results.json"))
    b = json.load(open(R / "B_results.json"))
    best = c["B_model"]
    s, o = c["scores"], c["other_paired"]

    fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.5), gridspec_kw={"width_ratios": [1.15, 1.0, 0.9], "wspace": 0.62})

    # (1) held-out score of every model
    rows = [
        ("Independent sites", s["A_indep"], style.NEUTRAL),
        ("Latent bits, no model of the codes", s["B_uniform_prior"], style.LATENT),
        ("Latent bits, two-body", s["B_two_body"], style.LATENT),
        ("Latent bits, three-body", s["B_three_body"], style.LATENT),
        ("Pairwise on sites", s["A_pair"], style.PAIR),
        ("One site after another", s["A_ar"], style.SEQ),
    ]
    for i, (name, v, col) in enumerate(rows):
        y = len(rows) - 1 - i
        ax[0].barh(y, v["mean"], color=col, height=0.62)
        ax[0].text(v["mean"] + 0.15, y, f"{v['mean']:.2f}", va="center", fontsize=8.5)
    ax[0].set_yticks(range(len(rows)))
    ax[0].set_yticklabels([r[0] for r in rows][::-1])
    ax[0].set_xlim(0, 15.6)
    ax[0].set_xlabel("held-out bits per compound (lower is better)")
    ax[0].set_title("Score on 4,005 unseen compounds")
    ax[0].grid(axis="y", visible=False)

    # (2) paired differences against the pairwise model on sites
    d_ar = c["T1A_ar_minus_pair"]
    d_b = c["who_is_better_B_minus_A_pair"]
    d_in = {"mean": -o["A_pair_minus_A_indep"]["mean"], "se": o["A_pair_minus_A_indep"]["se"]}
    diffs = [("Independent sites", d_in, style.NEUTRAL), (f"Latent bits, {best.replace('_', '-')}", d_b, style.LATENT),
             ("One site after another", d_ar, style.SEQ)]
    ax[1].axvspan(-c["threshold_bits"], c["threshold_bits"], color=style.GRID, zorder=0)
    ax[1].axvline(0, color=style.PAIR, linewidth=2)
    for i, (name, v, col) in enumerate(diffs):
        y = len(diffs) - 1 - i
        ax[1].errorbar(v["mean"], y, xerr=2 * v["se"], fmt="o", color=col, markersize=8, capsize=3, linewidth=2)
        ax[1].text(v["mean"] + 0.13, y + 0.24, f"{v['mean']:+.2f} ± {v['se']:.2f}", ha="left" if v["mean"] < 1 else "right",
                   fontsize=8.5, bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
    ax[1].set_yticks(range(len(diffs)))
    ax[1].set_yticklabels([r[0] for r in diffs][::-1])
    ax[1].set_ylim(-0.6, len(diffs) - 0.3)
    ax[1].set_xlim(-0.6, 2.1)
    ax[1].set_xlabel("bits worse than pairwise on sites  →")
    ax[1].set_title("Same compounds, paired")
    ax[1].text(0.26, -0.5, "grey band: tie (±0.2 bits)", ha="left", fontsize=7.5, color=style.INK2)
    ax[1].grid(axis="y", visible=False)

    # (3) how many of the ten top proposals per structure type are real unseen compounds
    pa, pb = a["precision"], b["precision"]
    prec = [("Independent sites", pa["a"]["p_at_10"], style.NEUTRAL),
            (f"Latent bits, {best.replace('_', '-')}", pb[best]["p_at_10"], style.LATENT),
            ("One site after another", pa["c"]["p_at_10"], style.SEQ),
            ("Pairwise on sites", pa["b"]["p_at_10"], style.PAIR)]
    for i, (name, v, col) in enumerate(prec):
        y = len(prec) - 1 - i
        ax[2].barh(y, 100 * v, color=col, height=0.62)
        ax[2].text(100 * v + 1.2, y, f"{100 * v:.0f}%", va="center", fontsize=8.5)
    ax[2].set_yticks(range(len(prec)))
    ax[2].set_yticklabels([r[0] for r in prec][::-1])
    ax[2].set_xlim(0, 64)
    ax[2].set_xlabel("top-10 proposals that are real (%)")
    ax[2].set_title("Proposals, 41 structure types")
    ax[2].grid(axis="y", visible=False)

    fig.savefig(R / "fig_t1.png")
    print("wrote", R / "fig_t1.png")


if __name__ == "__main__":
    main()
