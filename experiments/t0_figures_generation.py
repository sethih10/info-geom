"""Figure for T0-f and T0-h: the models as generators of unseen compounds on MP-20.
Run: python experiments/t0_figures_generation.py"""
import json, pathlib
import numpy as np
import matplotlib.pyplot as plt
from mbo import style
R = pathlib.Path(__file__).resolve().parents[1] / "results" / "t0"
g = json.load(open(R / "mp20_generate.json")); mb = json.load(open(R / "mp20_manybody.json"))
chk = json.load(open(R / "mp20_indep_check.json"))
style.use()
rows = [("independent\nsites", g["models"]["indep"], style.NEUTRAL, 1.0, chk["test_bits"]),
        ("pairwise, no training\n(many-body projection)", mb, style.PAIR, 0.5, mb["test_nll_bits"]),
        ("one after another\n+ network", g["models"]["ar_mlp"], style.SEQ, 1.0, g["models"]["ar_mlp"]["test_nll_bits"]),
        ("pairwise, learned\nelement embeddings", g["models"]["pair"], style.PAIR, 1.0, g["models"]["pair"]["test_nll_bits"])]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[1.3, 1]))
ax = axs[0]
x = np.arange(len(rows))
for off, key, lab in [(-0.2, "precision_at_10", "top 10 per structure type"), (0.2, "precision_at_100", "top 100 per structure type")]:
    vals = [100 * r[1][key] for r in rows]
    bars = ax.bar(x + off, vals, 0.38, color=[r[2] for r in rows])
    for b, r in zip(bars, rows):
        b.set_alpha(r[3] * (1.0 if off < 0 else 0.6))
    for xi, v in zip(x + off, vals):
        ax.text(xi, v + 1, f"{v:.0f}", ha="center", fontsize=8, color=style.INK2)
ax.set_xticks(x, [r[0] for r in rows], fontsize=8); ax.set_ylim(0, 58); ax.grid(axis="x", visible=False)
ax.set_ylabel("proposed unseen compounds that are\nreal held-out compounds (%)")
ax.set_title("MP-20: the models as generators")
ax.text(0.02, 0.93, "left bar: top 10 per structure type;  right bar: top 100.  Chance: 0.02%", transform=ax.transAxes, fontsize=7.5, color=style.INK2)
ax = axs[1]
vals = [r[4] for r in rows]
bars = ax.bar(x, vals, 0.6, color=[r[2] for r in rows])
for b, r in zip(bars, rows):
    b.set_alpha(r[3])
for xi, v in zip(x, vals):
    ax.text(xi, v + 0.25, f"{v:.1f}", ha="center", fontsize=8, color=style.INK2)
ax.set_xticks(x, ["independent", "pairwise,\nno training", "one after\nanother", "pairwise,\nlearned"], fontsize=8)
ax.set_ylim(0, 18); ax.grid(axis="x", visible=False)
ax.set_ylabel("held-out bits per compound\n(lower is better)"); ax.set_title("Same models, likelihood")
fig.tight_layout(); fig.savefig(R / "fig_mp20_generation.png")
