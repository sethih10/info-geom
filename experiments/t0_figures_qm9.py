"""Figures for the QM9 measurements (T0-g, T0-k) and the interaction-order sweep (T0-j),
drawn from saved results only. Run: python experiments/t0_figures_qm9.py"""
import json, pathlib
import numpy as np
import torch
import matplotlib.pyplot as plt
from mbo import style
ROOT = pathlib.Path(__file__).resolve().parents[1]; R = ROOT / "results" / "t0"
style.use()
J = lambda f: json.load(open(R / f))
sk, ob, geo, hs, od = J("qm9_skeleton.json"), J("qm9_skeleton_orbit.json"), J("qm9_geometry.json"), J("qm9_husugiyama.json"), J("mp20_orders.json")
prep = torch.load(ROOT / "data" / "qm9_prep.pt", weights_only=False)
orb = np.array([r["orbit"] for r in prep])
MODELS = [("indep", "independent\natoms", style.NEUTRAL), ("pair", "pairwise,\nexact Z", style.PAIR), ("ar", "one after\nanother", style.SEQ)]

# ---------- QM9: four panels ----------
fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), gridspec_kw=dict(width_ratios=[0.9, 1.5, 0.9, 0.9]))
ax = axs[0]
groups = [("1\n(nothing\nbroken)", orb == 1), ("2", orb == 2), ("3 to 4", (orb >= 3) & (orb <= 4)), ("5 to 24", orb >= 5)]
vals = [100 * g.mean() for _, g in groups]
ax.bar(range(4), vals, 0.65, color=style.DATA)
for i, v in enumerate(vals):
    ax.text(i, v + 1, f"{v:.1f}", ha="center", fontsize=8, color=style.INK2)
ax.set_xticks(range(4), [g for g, _ in groups], fontsize=8); ax.set_ylim(0, 75); ax.grid(axis="x", visible=False)
ax.set_xlabel("orbit size: equivalent ways to place\nthe same elements on the skeleton"); ax.set_ylabel("QM9 molecules (%)")
ax.set_title("Symmetry to break")
ax = axs[1]
strata = [("all", "all\n(6,642)"), ("orbit_eq_1", "nothing broken\n(3,968)"), ("orbit_gt_1", "symmetry broken\n(2,674)")]
x = np.arange(3)
for k, (m, lab, col) in enumerate(MODELS):
    v = [ob["models"][m]["orbit_bits_per_molecule"][s]["mean"] for s, _ in strata]
    ax.bar(x + (k - 1) * 0.27, v, 0.25, color=col, label=lab.replace("\n", " "))
    for xi, vv in zip(x + (k - 1) * 0.27, v):
        ax.text(xi, vv + 0.12, f"{vv:.2f}", ha="center", fontsize=7.5, color=style.INK2)
ax.set_xticks(x, [l for _, l in strata], fontsize=8); ax.set_ylim(0, 10); ax.grid(axis="x", visible=False)
ax.set_ylabel("held-out bits per molecule,\nwhole orbit (lower is better)"); ax.legend(fontsize=7.5, ncol=3, loc="upper center")
ax.set_title("Elements from the skeleton, unseen skeletons")
ax = axs[2]
v = [100 * sk["models"][m]["sample_is_qm9_molecule_share"] for m, _, _ in MODELS]
ax.bar(range(3), v, 0.65, color=[c for _, _, c in MODELS])
for i, vv in enumerate(v):
    ax.text(i, vv + 1.5, f"{vv:.0f}", ha="center", fontsize=8, color=style.INK2)
ax.set_xticks(range(3), [l for _, l, _ in MODELS], fontsize=8); ax.set_ylim(0, 100); ax.grid(axis="x", visible=False)
ax.set_ylabel("samples that are a real\nQM9 molecule (%)"); ax.set_title("One sample per skeleton")
ax = axs[3]
v = [geo["reference_unconditional"]["test_bits_per_mol_all"], geo["predictor1_mlp"]["test"]["bits_per_mol_all"], geo["predictor2_gnn"]["test"]["bits_per_mol_all"]]
ax.bar(range(3), v, 0.65, color=[style.NEUTRAL, style.NEUTRAL, style.NEUTRAL])
for i, vv in enumerate(v):
    ax.text(i, vv * 1.25, f"{vv:.3g}", ha="center", fontsize=8, color=style.INK2)
ax.set_yscale("log"); ax.set_ylim(1e-3, 200); ax.grid(axis="x", visible=False)
ax.set_xticks(range(3), ["no\ngeometry", "3D positions,\nsimple", "3D positions,\nmessage passing"], fontsize=8)
ax.set_ylabel("bits per molecule, independent atoms\n(log scale)"); ax.set_title("Elements from 3D geometry")
fig.tight_layout(); fig.savefig(R / "fig_qm9.png"); plt.close(fig)

# ---------- Sugiyama's framework: two tests ----------
fig, axs = plt.subplots(1, 2, figsize=(11, 3.7))
ax = axs[0]
rows = [("type with\neach site\n(independent)", od["A: type with each site (independent)"]["test_nll_bits"], style.NEUTRAL),
        ("all\ntwo-body", od["B: all two-body"]["test_nll_bits"], style.PAIR),
        ("type with each\nsite pair", od["C: type with each site pair"]["test_nll_bits"], style.HIGHER),
        ("all\nthree-body", od["D: all three-body"]["test_nll_bits"], style.HIGHER),
        ("pairwise, learned\nembeddings", J("mp20_pairwise.json")["V1"]["models"]["pair"]["test_nll_bits"], style.PAIR)]
ax.bar(range(5), [r[1] for r in rows], 0.65, color=[r[2] for r in rows])
for i, r in enumerate(rows):
    ax.text(i, r[1] + 0.25, f"{r[1]:.2f}", ha="center", fontsize=8, color=style.INK2)
ax.axvline(3.5, color=style.GRID, lw=1)
ax.text(1.5, 17.3, "many-body approximation of the table, no training", ha="center", fontsize=7.5, color=style.INK2)
ax.text(4, 17.3, "with a\nnetwork", ha="center", va="center", fontsize=7.5, color=style.INK2)
ax.set_xticks(range(5), [r[0] for r in rows], fontsize=7.5); ax.set_ylim(0, 18.5); ax.grid(axis="x", visible=False)
ax.set_ylabel("held-out bits per compound\n(lower is better)"); ax.set_title("MP-20 compound table: which interaction order?")
ax = axs[1]
runs = hs["runs"]
rows = [("training\nmolecules\ndecoded", hs["reference"]["training tables decoded"], style.DATA),
        ("kernel density\nin data space", hs["reference"]["kernel density in data space"], style.NEUTRAL),
        ("two-body latent,\nstandard\nbandwidth", runs["bandwidth 1.0 x Scott, k = 5"], style.PAIR),
        ("two-body latent,\nbandwidth / 10", runs["bandwidth 0.1 x Scott, k = 5"], style.PAIR)]
x = np.arange(len(rows))
va = [100 * r[1]["valid"] for r in rows]; vn = [100 * r[1]["valid_unique_novel"] for r in rows]
vn[0] = 0.0  # novelty is not defined for the training molecules themselves
b1 = ax.bar(x - 0.2, va, 0.38, color=[r[2] for r in rows]); b2 = ax.bar(x + 0.2, vn, 0.38, color=[r[2] for r in rows], alpha=0.5)
for xi, a, n in zip(x, va, vn):
    ax.text(xi - 0.2, a + 2, f"{a:.1f}" if a < 10 else f"{a:.0f}", ha="center", fontsize=8, color=style.INK2)
    ax.text(xi + 0.2, n + 2, "n/a" if xi == 0 else (f"{n:.1f}" if n < 10 else f"{n:.0f}"), ha="center", fontsize=8, color=style.INK2)
ax.set_xticks(x, [r[0] for r in rows], fontsize=7.5); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 25)); ax.grid(axis="x", visible=False)
ax.set_ylabel("generated molecules (%)")
ax.text(0.98, 0.95, "left bar: valid;  right bar: valid, unique and novel", transform=ax.transAxes, ha="right", fontsize=7.5, color=style.INK2)
ax.set_title("QM9: latent-space generation after Hu and Sugiyama")
fig.tight_layout(); fig.savefig(R / "fig_sugiyama_framework.png"); plt.close(fig)
print("orbit shares", [round(v, 2) for v in vals])
