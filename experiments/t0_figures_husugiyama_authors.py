"""Figure for T0-l: Hu and Sugiyama's generator on QM9, authors' code against my reimplementation
and against the references of T0-k. Drawn from saved results only.
Run: python experiments/t0_figures_husugiyama_authors.py"""
import json, pathlib
import numpy as np
import matplotlib.pyplot as plt
from mbo import style
R = pathlib.Path(__file__).resolve().parents[1] / "results" / "t0"
style.use()
J = lambda f: json.load(open(R / f))
mine = J("qm9_husugiyama.json")
au = {s: J(f"qm9_husugiyama_authors_{s}.json")["result"] for s in ("primary", "k3", "k2", "as_t0k")}
rows = [("my reimplementation (Scott width, k = 5)", mine["runs"]["bandwidth 1.0 x Scott, k = 5"], style.PAIR, "///"),
        ("authors' code (Scott width, k = 5)", au["as_t0k"], style.PAIR, None),
        ("authors' code, width 0.05, k = 8 (their main setting)", au["primary"], style.PAIR, None),
        ("authors' code, width 0.05, k = 3", au["k3"], style.PAIR, None),
        ("authors' code, width 0.05, k = 2", au["k2"], style.PAIR, None),
        ("reference: kernel density on the tables themselves", mine["reference"]["kernel density in data space"], style.NEUTRAL, None),
        ("training tables decoded", mine["reference"]["training tables decoded"], style.DATA, None)]
fig, axs = plt.subplots(1, 2, figsize=(12, 3.4), sharey=True)
y = np.arange(len(rows))[::-1]
for ax, key, title in [(axs[0], "valid", "Valid molecules (%)"), (axs[1], "valid_unique_novel", "Valid, unique and not in QM9 (%)")]:
    for yi, (lab, r, col, hatch) in zip(y, rows):
        if key == "valid_unique_novel" and lab.startswith("training"):
            ax.text(1, yi, "n/a", va="center", fontsize=8, color=style.INK2); continue
        v = 100 * r[key]
        ax.barh(yi, v, 0.65, color=col, hatch=hatch, edgecolor="white", linewidth=0.8)
        ax.text(v + 1.2, yi, f"{v:.1f}", va="center", fontsize=8, color=style.INK2)
    ax.set_yticks(y, [l for l, *_ in rows], fontsize=8); ax.set_xlim(0, 108); ax.grid(axis="y", visible=False)
    ax.set_title(title)
fig.text(0.01, -0.03, "Blue = two-body latent code (hatched = my reimplementation), grey = reference, aqua = data. 5,000 generated per row for the authors' code, 10,000 otherwise.",
         fontsize=7.5, color=style.INK2)
fig.tight_layout(); fig.savefig(R / "fig_husugiyama_authors.png"); plt.close(fig)
print({k: (round(v["valid"], 4), round(v["valid_unique_novel"], 4)) for k, v in au.items()})
