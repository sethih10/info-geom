"""Figures for the GEOM-Drugs measurement (T0-i) and the three-dataset summary,
drawn from saved results only. Run: python experiments/t0_figures_geom.py"""
import json, pathlib
import numpy as np
import matplotlib.pyplot as plt
from mbo import style
ROOT = pathlib.Path(__file__).resolve().parents[1]; R = ROOT / "results" / "t0"
style.use()
J = lambda f: json.load(open(R / f))
g, ex, prep = J("geom_skeleton.json"), J("geom_skeleton_exact.json"), J("geom_prep_stats.json")
qo, mp, mpi = J("qm9_skeleton_orbit.json"), J("mp20_pairwise.json"), J("mp20_indep_check.json")
INDEP, PAIR, PAIRX, AR = "independent atoms", "pairwise on bonds, exact Z", "same, trained on exact likelihood", "one atom after another"


def bars(ax, x, vals, cols, width, labels=None, hatches=None, fmt="{:.2f}", pad=0.15):
    for i, (xi, v, c) in enumerate(zip(x, vals, cols)):
        ax.bar(xi, v, width, color=c, hatch=(hatches[i] if hatches else None), edgecolor="white", linewidth=0.8,
               label=(labels[i] if labels else None))
        ax.text(xi, v + pad, fmt.format(v), ha="center", fontsize=7.5, color=style.INK2)


# ---------- GEOM-Drugs: three panels ----------
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.7), gridspec_kw=dict(width_ratios=[0.9, 1.7, 0.9]))
ax = axs[0]
h = {int(k): v for k, v in prep["orbit_size_histogram_top"].items()}; n = prep["molecules"]
groups = [("1\n(nothing\nbroken)", [1]), ("2", [2]), ("3 to 4", [3, 4]), ("5 and\nabove", [k for k in h if k >= 5])]
vals = [100 * sum(h.get(k, 0) for k in ks) / n for _, ks in groups]
bars(ax, range(4), vals, [style.DATA] * 4, 0.65, fmt="{:.1f}", pad=1)
ax.set_xticks(range(4), [gname for gname, _ in groups], fontsize=8); ax.set_ylim(0, 85); ax.grid(axis="x", visible=False)
ax.set_xlabel("orbit size: equivalent ways to place\nthe same elements on the skeleton"); ax.set_ylabel("GEOM-Drugs molecules (%)")
ax.set_title("Symmetry to break")

ax = axs[1]
strata = [("all", f"all\n({g['orbit_level']['n_covered']:,})"), ("orbit_eq_1", f"nothing broken\n({g['orbit_level']['n_covered_orbit_eq_1']:,})"),
          ("orbit_gt_1", f"symmetry broken\n({g['orbit_level']['n_covered_orbit_gt_1']:,})")]
om = g["orbit_level"]["models"]
series = [(INDEP, lambda s: om["indep"]["orbit_level_bits"][s]["mean"], style.NEUTRAL, None),
          (PAIR, lambda s: om["pair"]["orbit_level_bits"][s]["mean"], style.PAIR, None),
          (PAIRX, lambda s: ex["orbit_level"]["orbit_level_bits"][s]["mean"], style.PAIR, "///"),
          (AR, lambda s: om["ar"]["orbit_level_bits"][s]["mean"], style.SEQ, None)]
x = np.arange(3)
for k, (lab, f, col, hatch) in enumerate(series):
    v = [f(s) for s, _ in strata]
    xs = x + (k - 1.5) * 0.2
    ax.bar(xs, v, 0.19, color=col, hatch=hatch, edgecolor="white", linewidth=0.8, label=lab)
    for xi, vv in zip(xs, v):
        ax.text(xi, vv + 0.15, f"{vv:.1f}", ha="center", fontsize=7.5, color=style.INK2)
ax.set_xticks(x, [l for _, l in strata], fontsize=8); ax.set_ylim(0, 14.5); ax.grid(axis="x", visible=False)
ax.set_ylabel("held-out bits per molecule,\nwhole orbit (lower is better)"); ax.legend(fontsize=7.5, ncol=2, loc="upper center")
ax.set_title("Elements from the skeleton, unseen skeletons")

ax = axs[2]
v = [100 * g["models"][m]["sample_identical_to_observed_share"] for m in ("indep", "pair", "ar")]
bars(ax, range(3), v, [style.NEUTRAL, style.PAIR, style.SEQ], 0.65, fmt="{:.1f}", pad=0.5)
ax.set_xticks(range(3), ["independent\natoms", "pairwise\non bonds", "one after\nanother"], fontsize=8); ax.set_ylim(0, 30)
ax.grid(axis="x", visible=False); ax.set_ylabel("samples equal to the\nobserved molecule (%)"); ax.set_title("One sample per skeleton")
fig.tight_layout(); fig.savefig(R / "fig_geom_drugs.png"); plt.close(fig)

# ---------- Summary: the same three kinds of model on three datasets ----------
fig, axs = plt.subplots(1, 3, figsize=(12, 3.7))
panels = [
    ("Crystals: MP-20, 3-site types\n(1,871 unseen compounds)", "held-out bits per compound",
     [mpi["test_bits"], mp["V1"]["models"]["pair"]["test_nll_bits"], mp["V1"]["models"]["ar_mlp"]["test_nll_bits"]], 18),
    ("Small molecules: QM9\n(6,642 molecules, unseen skeletons)", "held-out bits per molecule, whole orbit",
     [qo["models"][m]["orbit_bits_per_molecule"]["all"]["mean"] for m in ("indep", "pair", "ar")], 9),
    ("Drug-like molecules: GEOM-Drugs\n(29,667 molecules, unseen skeletons)", "held-out bits per molecule, whole orbit",
     [om[m]["orbit_level_bits"]["all"]["mean"] for m in ("indep", "pair", "ar")], 12),
]
for ax, (title, ylab, v, top) in zip(axs, panels):
    bars(ax, range(3), v, [style.NEUTRAL, style.PAIR, style.SEQ], 0.62, pad=top * 0.015)
    ax.set_xticks(range(3), ["independent\nsites", "pairwise,\nexact Z", "one site after\nanother"], fontsize=8)
    ax.set_ylim(0, top); ax.grid(axis="x", visible=False); ax.set_ylabel(ylab + "\n(lower is better)"); ax.set_title(title, fontsize=9)
xv = ex["orbit_level"]["orbit_level_bits"]["all"]["mean"]
axs[2].plot([0.69, 1.31], [xv, xv], color=style.INK, lw=1.2, ls="--")
axs[2].text(1.36, xv, f"{xv:.2f} when trained\non exact likelihood", fontsize=7, color=style.INK2, va="center")
axs[1].text(0.02, 0.97, "pair terms between all atoms", transform=axs[1].transAxes, fontsize=7.5, color=style.INK2, va="top")
axs[2].text(0.02, 0.97, "pair terms on bonds only", transform=axs[2].transAxes, fontsize=7.5, color=style.INK2, va="top")
axs[0].text(0.02, 0.97, "pair terms between all sites", transform=axs[0].transAxes, fontsize=7.5, color=style.INK2, va="top")
fig.tight_layout(); fig.savefig(R / "fig_summary.png"); plt.close(fig)
print("wrote fig_geom_drugs.png, fig_summary.png")
