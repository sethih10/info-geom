"""T0-b: is the two-body share informative for orbit targets, or fixed by orbit size?

Part 1 (random sets, no symmetry): draw m distinct +/-1 patterns on n sites, add their
  flips, take the uniform distribution on the 2m configurations. Is it exactly pairwise?
Part 2 (every possible order on a small periodic cell): enumerate all +/-1 patterns on a
  ring and on a 4x4 square torus, group them into orbits under the cell's symmetry and
  time reversal, and compute the two-body share of each orbit.
Run: python experiments/t0_controls.py      (seed 0, CPU, about two minutes)
"""
import json, pathlib, time
import numpy as np
import matplotlib.pyplot as plt
from mbo import exact, style, symmetry

out = pathlib.Path(__file__).resolve().parents[1] / "results" / "t0"
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
t0 = time.time()

# ---------- Part 1: random sets of patterns ----------
TRIALS = 200
part1 = []
for n in (6, 8, 10):
    S = exact.all_states(n)
    orb = {2: exact.all_subsets_as_orbits(n, 2), 4: exact.all_subsets_as_orbits(n, 4)}
    Phi = {k: exact.features(S, orb[k]) for k in orb}
    for m in range(1, 9):
        ex2 = ex4 = 0
        sh2 = []
        for _ in range(TRIALS):
            reps = set()
            while len(reps) < m:
                s = tuple(int(x) for x in rng.choice([-1, 1], size=n))
                if tuple(-x for x in s) not in reps:
                    reps.add(s)
            configs = list(reps) + [tuple(-x for x in s) for s in reps]
            r = exact.analyse_set(n, configs, orb, Phi)
            ex2 += r["exact"][2]; ex4 += r["exact"][4]; sh2.append(r["share"][2])
        part1.append(dict(n=n, m=m, trials=TRIALS, frac_exact2=ex2 / TRIALS, frac_exact4=ex4 / TRIALS,
                          mean_share2=float(np.mean(sh2)), min_share2=float(np.min(sh2))))
        print(part1[-1], flush=True)

# ---------- Part 2: all orbits on small periodic cells ----------
def ring_perms(n):
    return [tuple((sgn * i + k) % n for i in range(n)) for k in range(n) for sgn in (1, -1)]

def torus_perms(L):
    idx = lambda x, y: (x % L) * L + (y % L)
    pts = [(x, y) for x in range(L) for y in range(L)]
    d4 = [lambda x, y: (x, y), lambda x, y: (-y, x), lambda x, y: (-x, -y), lambda x, y: (y, -x),
          lambda x, y: (-x, y), lambda x, y: (x, -y), lambda x, y: (y, x), lambda x, y: (-y, -x)]
    return sorted({tuple(idx(*(lambda p: (p[0] + a, p[1] + b))(r(x, y))) for x, y in pts)
                   for r in d4 for a in range(L) for b in range(L)})

def all_orbits(n, perms):
    """Partition the 2^n states into orbits under perms x global flip (vectorised)."""
    S = exact.all_states(n)
    w = (1 << np.arange(n)).astype(np.int64)
    bits = (S > 0).astype(np.int64)
    canon = np.full(2 ** n, 2 ** n, dtype=np.int64)
    for p in perms:
        img = np.zeros_like(bits); img[:, list(p)] = bits      # (g.s)[p[i]] = s[i]
        for b in (img, 1 - img):
            canon = np.minimum(canon, b @ w)
    order = np.argsort(canon, kind="stable")
    cuts = np.flatnonzero(np.diff(canon[order])) + 1
    return S, np.split(order, cuts)

part2 = []
for name, n, perms in [("ring, 8 sites", 8, ring_perms(8)), ("ring, 12 sites", 12, ring_perms(12)),
                       ("square torus, 4x4", 16, torus_perms(4))]:
    S, orbits = all_orbits(n, perms)
    orb = {2: symmetry.subset_orbits(n, perms, 2), 4: symmetry.subset_orbits(n, perms, 4)}
    Phi = {k: exact.features(S, orb[k]) for k in orb}
    for members in orbits:
        if len(members) == 2 and abs(S[members[0]].sum()) == n:
            continue  # ferromagnet: listed separately below, it is trivially pairwise
        mask = np.zeros(2 ** n, dtype=bool); mask[members] = True
        total = n - np.log2(len(members))
        rec = dict(cell=name, n=n, size=int(len(members)), total_bits=float(total), share={}, exact={})
        Phi_cum = np.zeros((2 ** n, 0))
        for k in (2, 4):
            Phi_cum = np.hstack([Phi_cum, Phi[k]])
            t, _ = exact.exposure_margin(Phi_cum, mask)
            rec["exact"][k] = bool(t > 1e-7)
            if rec["exact"][k]:
                rec["share"][k] = 1.0
            else:
                H, _ = exact.maxent_entropy_bits(Phi_cum, Phi_cum[mask].mean(axis=0))
                rec["share"][k] = float((n - H) / total)
        part2.append(rec)
    sub = [r for r in part2 if r["cell"] == name]
    print(f"{name}: group order {2*len(perms)}, pair orbits {len(orb[2])}, quad orbits {len(orb[4])}, "
          f"non-ferro orbits {len(sub)}, exactly pairwise {sum(r['exact'][2] for r in sub)}, "
          f"exact with 4-body {sum(r['exact'][4] for r in sub)}, "
          f"median share2 {np.median([r['share'][2] for r in sub]):.3f}", flush=True)

json.dump(dict(part1=part1, part2=part2, seed=0), open(out / "controls.json", "w"), indent=1)

# ---------- figure ----------
style.use()
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.4))
ax = axs[0]
for n, ls, mk in [(6, ":", "o"), (8, "--", "s"), (10, "-", "D")]:
    rows = [r for r in part1 if r["n"] == n]
    ax.plot([r["m"] for r in rows], [100 * r["frac_exact2"] for r in rows], ls, marker=mk, color=style.PAIR,
            label=f"exactly two-body, n = {n}")
rows = [r for r in part1 if r["n"] == 10]
ax.plot([r["m"] for r in rows], [100 * r["frac_exact4"] for r in rows], "-", marker="D", color=style.HIGHER,
        label="exact once four-body is added, n = 10")
ax.axvspan(0.5, 3.5, color=style.NEUTRAL, alpha=0.12, lw=0)
ax.text(2, 12, "up to 3 patterns:\nalways pairwise", ha="center", color=style.INK2, fontsize=8)
ax.set_xlabel("number of patterns m in the target (each with its global flip)")
ax.set_ylabel("random targets that are an exact\nground-state set (%)")
ax.set_ylim(0, 105); ax.set_xlim(0.5, 8.5); ax.legend(fontsize=7.5, loc="lower left", bbox_to_anchor=(0.0, 0.22))
ax.set_title("Random patterns, no crystal")

ax = axs[1]
for name, mk in [("ring, 8 sites", "o"), ("ring, 12 sites", "s"), ("square torus, 4x4", "D")]:
    rows = [r for r in part2 if r["cell"] == name]
    ax.scatter([r["size"] for r in rows], [100 * r["share"][2] for r in rows], marker=mk, s=22,
               facecolor=style.PAIR, edgecolor="white", linewidth=0.5, alpha=0.8, label=name)
ax.set_xscale("log", base=2)
ax.set_xlabel("orbit size |O| (number of domains in the cell)")
ax.set_ylabel("dependence captured by the\ntwo-body model (%)")
ax.set_ylim(0, 105); ax.legend(fontsize=7.5, loc="lower left", title="every non-ferromagnetic order on:", title_fontsize=7.5)
ax.set_title("All possible collinear orders on small cells")
fig.tight_layout()
fig.savefig(out / "fig_controls.png")
print("seconds", round(time.time() - t0, 1))
