"""Figures for the trial run T0, drawn from the saved results only.
Run: python experiments/t0_figures.py"""
import collections, json, pathlib
import numpy as np
import matplotlib.pyplot as plt
from mbo import style

R = pathlib.Path(__file__).resolve().parents[1] / "results" / "t0"
style.use()

# ---------- controls (replot) ----------
c = json.load(open(R / "controls.json"))
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.5))
ax = axs[0]
for n, ls, mk in [(6, ":", "o"), (8, "--", "s"), (10, "-", "D")]:
    rows = [r for r in c["part1"] if r["n"] == n]
    ax.plot([r["m"] for r in rows], [100 * r["frac_exact2"] for r in rows], ls, marker=mk, color=style.PAIR,
            label=f"exactly two-body, n = {n} sites")
rows = [r for r in c["part1"] if r["n"] == 10]
ax.plot([r["m"] for r in rows], [100 * r["frac_exact4"] for r in rows], "-", marker="D", color=style.HIGHER,
        label="exact once four-body is added, n = 10")
ax.axvspan(0.5, 3.5, color=style.NEUTRAL, alpha=0.12, lw=0)
ax.text(2, 10, "up to 3 patterns:\nalways pairwise", ha="center", color=style.INK2, fontsize=8)
ax.set_xlabel("patterns in the target (each with its global flip)")
ax.set_ylabel("random targets that are an exact\nground-state set (%)")
ax.set_ylim(0, 105); ax.set_xlim(0.5, 8.5); ax.legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0.0, 0.25))
ax.set_title("Random patterns, no crystal")
ax = axs[1]
for name, mk in [("ring, 8 sites", "o"), ("ring, 12 sites", "s"), ("square torus, 4x4", "D")]:
    rows = [r for r in c["part2"] if r["cell"] == name]
    ax.scatter([r["size"] for r in rows], [100 * r["share"]["2"] for r in rows], marker=mk, s=22,
               facecolor=style.PAIR, edgecolor="white", linewidth=0.5, alpha=0.8, label=name)
ax.set_xscale("log", base=2)
ax.set_xlabel("orbit size |O| (number of domains in the cell)")
ax.set_ylabel("dependence captured by the\ntwo-body model (%)")
ax.set_ylim(-3, 105)
ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5), title="every non-ferromagnetic\norder on:", title_fontsize=7.5)
ax.set_title("All possible collinear orders on small cells")
fig.tight_layout(); fig.savefig(R / "fig_controls.png"); plt.close(fig)

# ---------- MAGNDATA probe ----------
d = json.load(open(R / "magndata_probe.json"))["rows"]
s1 = [r for r in d if r["status"] == "ok"]
fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.4), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
ax = axs[0]
steps = [("fetched", len(d)), ("parsed, ordered", sum(r["status"] not in ("parse_error", "disordered") for r in d)),
         ("collinear", sum(bool(r.get("collinear")) for r in d)), ("S1: collinear, n ≤ 20", len(s1)),
         ("exactly pairwise", sum(r["exact2"] for r in s1))]
y = np.arange(len(steps))[::-1]
cols = [style.DATA] * 4 + [style.PAIR]
ax.barh(y, [v for _, v in steps], color=cols, height=0.6)
for yi, (_, v) in zip(y, steps):
    ax.text(v + 1, yi, str(v), va="center", fontsize=8, color=style.INK2)
ax.set_yticks(y, [k for k, _ in steps]); ax.set_xlim(0, 68); ax.grid(axis="y", visible=False)
ax.set_xlabel("entries"); ax.set_title("60 MAGNDATA entries")
ax = axs[1]
bins = [("2 to 4", 2, 4), ("5 to 8", 5, 8), ("9 to 20", 9, 20)]
obs = [100 * np.mean([r["exact2"] for r in s1 if lo <= r["n_mag"] <= hi]) for _, lo, hi in bins]
nul = [100 * np.mean([r["null_frac_exact2"] for r in s1 if lo <= r["n_mag"] <= hi]) for _, lo, hi in bins]
cnt = [sum(lo <= r["n_mag"] <= hi for r in s1) for _, lo, hi in bins]
x = np.arange(3)
ax.bar(x - 0.2, obs, 0.38, color=style.DATA, label="observed orders")
ax.bar(x + 0.2, nul, 0.38, color=style.NEUTRAL, label="random patterns, same cell")
for xi, o, nn in zip(x, obs, nul):
    ax.text(xi - 0.2, o + 2, f"{o:.0f}", ha="center", fontsize=8, color=style.INK2)
    ax.text(xi + 0.2, nn + 2, f"{nn:.0f}", ha="center", fontsize=8, color=style.INK2)
ax.set_xticks(x, [f"{b[0]}\n({k} entries)" for b, k in zip(bins, cnt)]); ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 25))
ax.set_xlabel("magnetic sites in the cell"); ax.set_ylabel("exactly pairwise (%)"); ax.grid(axis="x", visible=False)
ax.legend(fontsize=7.5, loc="upper center", ncol=1); ax.set_title("Observed versus possible orders")
ax = axs[2]
ms = collections.Counter(r["min_shells"] for r in s1 if r["exact2"])
ks = sorted(ms)
ax.bar(ks, [ms[k] for k in ks], 0.7, color=style.PAIR)
for k in ks:
    ax.text(k, ms[k] + 0.3, str(ms[k]), ha="center", fontsize=8, color=style.INK2)
ax.set_xlabel("neighbour shells of pair couplings needed"); ax.set_ylabel("entries"); ax.grid(axis="x", visible=False)
ax.set_ylim(0, 18); ax.set_title("How far the couplings must reach")
ax.text(0.98, 0.95, f"uniform nearest-neighbour\nantiferromagnet recovers\n{sum(r['nn_afm_recovered'] for r in s1)} of {len(s1)}",
        transform=ax.transAxes, ha="right", va="top", fontsize=8, color=style.INK2)
fig.tight_layout(); fig.savefig(R / "fig_magndata_probe.png"); plt.close(fig)

# ---------- MP-20 pilot ----------
m = json.load(open(R / "mp20_pairwise.json"))
chk = json.load(open(R / "mp20_indep_check.json"))
names = [("indep", "independent\nsites", style.NEUTRAL), ("ar_bilinear", "one after\nanother", style.SEQ),
         ("ar_mlp", "one after another\n+ network", style.SEQ), ("pair", "pairwise,\nexact Z", style.PAIR)]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.5), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]
x = np.arange(len(names))
for off, var, alpha in [(-0.2, "V1", 1.0), (0.2, "V2", 0.55)]:
    vals = [m[var]["models"][k]["test_nll_bits"] for k, _, _ in names]
    ax.bar(x + off, vals, 0.38, color=[cc for _, _, cc in names], alpha=alpha)
    for xi, v in zip(x + off, vals):
        ax.text(xi, v + 0.25, f"{v:.1f}", ha="center", fontsize=7.5, color=style.INK2)
ax.axhline(chk["test_bits"], color=style.NEUTRAL, ls="--", lw=1)
ax.text(3.6, chk["test_bits"] + 0.25, "independent, closed form", ha="right", fontsize=7, color=style.INK2)
ax.axhline(3 * np.log2(89), color=style.NEUTRAL, ls=":", lw=1)
ax.text(3.6, 3 * np.log2(89) + 0.25, "no model: 3 x log2(89 elements)", ha="right", fontsize=7, color=style.INK2)
ax.set_xticks(x, [n for _, n, _ in names], fontsize=8); ax.set_ylim(0, 24); ax.grid(axis="x", visible=False)
ax.set_ylabel("held-out negative log-likelihood\n(bits per compound, lower is better)")
ax.set_title("MP-20, 32 structure types with three sites")
ax.text(0.02, 0.94, "solid: site labels as given (V1);  pale: equal-multiplicity sites sorted (V2)", transform=ax.transAxes, fontsize=7, color=style.INK2)
ax = axs[1]
bars = [("data", 100 * m["V1"]["data_charge_balanced_share"], style.DATA),
        ("independent\nsites", 100 * m["V1"]["models"]["indep"]["charge_balanced_share"], style.NEUTRAL),
        ("one after another\n+ network", 100 * m["V1"]["models"]["ar_mlp"]["charge_balanced_share"], style.SEQ),
        ("pairwise,\nexact Z", 100 * m["V1"]["models"]["pair"]["charge_balanced_share"], style.PAIR)]
ax.bar(range(4), [b[1] for b in bars], 0.6, color=[b[2] for b in bars])
for i, b in enumerate(bars):
    ax.text(i, b[1] + 0.5, f"{b[1]:.1f}", ha="center", fontsize=8, color=style.INK2)
ax.set_xticks(range(4), [b[0] for b in bars], fontsize=8); ax.set_ylim(0, 32); ax.grid(axis="x", visible=False)
ax.set_ylabel("compositions that can be\ncharge-balanced (%)"); ax.set_title("1,000 samples per model (V1)")
fig.tight_layout(); fig.savefig(R / "fig_mp20_pairwise.png"); plt.close(fig)

# ---------- text summary ----------
for var in ("V1", "V2"):
    mm = m[var]["models"]
    pt_i, pt_p = mm["indep"]["per_type"], mm["pair"]["per_type"]
    wins = sum(pt_p[t] < pt_i[t] for t in pt_p)
    print(var, {k: (round(v["test_nll_bits"], 3), round(v["test_sem"], 3)) for k, v in mm.items()},
          f"pair better than indep in {wins} of {len(pt_p)} types; n_test {m[var]['n_test']}")
