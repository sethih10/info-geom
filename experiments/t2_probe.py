"""T2-0, parts D and C, on DFT energies of 8-site cells (rules: notes/PREREG.md, section T2-0).

    python experiments/t2_probe.py                      # DFT energies from data/ba10_cells.npz
    python experiments/t2_probe.py --cells data/x.npz --tag mace8   # same analysis on other energies

Part D: how much of the dependence in the thermal distribution of decorations is pairwise.
Part C: filling in hidden decorations, low-body tensor completion (Algorithm 1 of Ghalamkari,
        Sugiyama and Kawahara 2023) against a least-squares cluster expansion with the same features.

Writes results/t2/probe_<tag>.json. CPU only, seconds per cell.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import wilcoxon

from mbo import exact, projection, symmetry

ROOT = Path(__file__).resolve().parents[1]
KB = 8.617333262e-5  # eV / K
LN2 = np.log(2.0)


def boltzmann(e_f, T):
    lw = -e_f / (KB * T)
    return np.exp(lw - logsumexp(lw))


def entropy_bits(P):
    m = P > 0
    return float(-(P[m] * np.log2(P[m])).sum())


def kl_bits(P, Q):
    m = P > 0
    return float((P[m] * (np.log(P[m]) - np.log(Q[m]))).sum() / LN2)


def t_star(e_f, target):
    """Temperature at which the entropy of the Boltzmann distribution equals `target` bits."""
    lo, hi = 1.0, 1e7
    if entropy_bits(boltzmann(e_f, lo)) >= target or entropy_bits(boltzmann(e_f, hi)) <= target:
        return None
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        if entropy_bits(boltzmann(e_f, mid)) < target:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def project(Phi, P, theta0=None, tol=1e-11, maxiter=200):
    """m-projection of P onto {Q = exp(Phi theta - log Z)}: damped Newton on the convex dual.
    Returns theta and Q. The gradient is E_Q[phi] - E_P[phi] (equation 5 of the paper)."""
    theta = np.zeros(Phi.shape[1]) if theta0 is None else theta0.copy()
    eta_hat = Phi.T @ P

    def f(th):
        return logsumexp(Phi @ th) - th @ eta_hat

    val = f(theta)
    scale = 1.0 + np.abs(eta_hat).max()
    for _ in range(maxiter):
        lq = Phi @ theta
        Q = np.exp(lq - logsumexp(lq))
        eta = Phi.T @ Q
        g = eta - eta_hat
        if np.abs(g).max() < tol * scale:
            break
        H = (Phi * Q[:, None]).T @ Phi - np.outer(eta, eta)
        step = np.linalg.lstsq(H + 1e-12 * np.eye(len(theta)), g, rcond=1e-13)[0]   # robust when H is near-singular
        dec = g @ step                    # Newton decrement: twice the expected gain
        if dec < 1e-15:                   # at rounding level, take the step and stop
            theta = theta - step
            break
        t = 1.0
        while True:
            new = theta - t * step
            v = f(new)
            if v <= val - 1e-4 * t * dec or t < 1e-6:
                break
            t *= 0.5
        theta, val = new, v
    lq = Phi @ theta
    return theta, np.exp(lq - logsumexp(lq))


def feature_sets(n, perms, dist):
    """Symmetric l-body feature matrices (cumulative), and the nearest-neighbour-only pair model."""
    S = exact.all_states(n)
    orbs = {k: symmetry.subset_orbits(n, perms, k) for k in (1, 2, 3, 4)}
    Phi = {k: exact.features(S, orbs[k]) for k in orbs}
    cum = {1: Phi[1]}
    for k in (2, 3, 4):
        cum[k] = np.concatenate([cum[k - 1], Phi[k]], axis=1)
    d_orb = np.array([dist[o[0][0], o[0][1]] for o in orbs[2]])
    nn = int(np.argmin(d_orb))
    cum["nn"] = np.concatenate([Phi[1], Phi[2][:, [nn]]], axis=1)
    info = {"n_orbits": {k: len(orbs[k]) for k in orbs}, "pair_orbit_distance": d_orb.round(4).tolist(),
            "pair_orbit_size": [len(o) for o in orbs[2]]}
    return cum, info


def part_d(e_f, cum, T):
    P = boltzmann(e_f, T)
    kl = {}
    m = P > 0
    for k in (1, 2, 3, 4, "nn"):
        th, _ = project(cum[k], P)
        lq = cum[k] @ th
        lq = lq - logsumexp(lq)                      # log Q, kept in logs so tiny Q does not underflow
        kl[k] = float((P[m] * (np.log(P[m]) - lq[m])).sum() / LN2)
    d1 = kl[1]
    out = {"T": T, "entropy_bits": entropy_bits(P), "D1_bits": d1, "kl_bits": {str(k): v for k, v in kl.items()}}
    if d1 >= 0.05:
        out.update({f"share_{k}": 1 - kl[k] / d1 for k in (2, 3, 4, "nn")})
    return out, P


def lbtc(w, obs, Phi, tol=1e-5, maxiter=5000):
    """Algorithm 1 of the paper. w: unnormalised weights; obs: mask of observed entries.
    Hidden entries start at the mean observed weight. Phi must not contain a constant column
    (the normaliser plays that role)."""
    X = w.copy()
    X[~obs] = w[obs].mean()
    theta = None
    for it in range(maxiter):
        s = X.sum()
        theta, Q = project(Phi, X / s, theta0=theta)
        new = s * Q                      # m-step
        new[obs] = w[obs]                # e-step
        res = np.linalg.norm(new - X) / np.linalg.norm(X)
        X = new
        if res < tol:
            break
    return X, it + 1


def part_c(e_f, orbit, cum, T, n, seeds=10):
    w = np.exp(-(e_f - e_f.min()) / (KB * T))
    P_true = w / w.sum()
    n_orb = orbit.max() + 1
    rep = np.array([np.where(orbit == o)[0][0] for o in range(n_orb)])
    pure = {int(orbit[0]), int(orbit[2 ** n - 1])}
    free = np.array([o for o in range(n_orb) if o not in pure])
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        hid = rng.choice(free, size=len(free) // 2, replace=False)
        obs = ~np.isin(orbit, hid)
        obs_rep, hid_rep = rep[obs[rep]], rep[~obs[rep]]
        row = {"seed": seed, "n_hidden_orbits": int(len(hid)), "hidden_mass": float(P_true[~obs].sum())}
        for order in (2, 3):
            Phi = cum[order]
            # (L) low-body tensor completion
            X, iters = lbtc(w, obs, Phi)
            # (S) least squares on energies of observed orbit representatives, same features
            A = np.concatenate([np.ones((len(obs_rep), 1)), Phi[obs_rep]], axis=1)
            coef, *_ = np.linalg.lstsq(A, e_f[obs_rep], rcond=None)
            e_ls = np.concatenate([np.ones((2 ** n, 1)), Phi], axis=1) @ coef
            Y = w.copy()
            Y[~obs] = np.exp(-(e_ls[~obs] - e_f.min()) / (KB * T))
            e_lb = e_f.min() - KB * T * np.log(X)
            res = {"lbtc_iterations": iters, "lbtc_converged": bool(iters < 5000), "rank_ls": int(np.linalg.matrix_rank(A)), "n_params": int(A.shape[1])}
            for name, Z, e_hat in (("lbtc", X, e_lb), ("ls", Y, e_ls)):
                res[f"kl_{name}"] = kl_bits(P_true, Z / Z.sum())
                res[f"rmse_meV_atom_{name}"] = float(1000 * np.sqrt(np.mean((e_hat[hid_rep] - e_f[hid_rep]) ** 2)) / n)
                res[f"lowest_ok_{name}"] = bool(np.argmin(e_hat[hid_rep]) == np.argmin(e_f[hid_rep]))
            row[f"order{order}"] = res
        rows.append(row)
    return rows


def summarise_c(cells, order):
    a = np.array([[r[f"order{order}"]["kl_lbtc"], r[f"order{order}"]["kl_ls"],
                   r[f"order{order}"]["rmse_meV_atom_lbtc"], r[f"order{order}"]["rmse_meV_atom_ls"],
                   r[f"order{order}"]["lowest_ok_lbtc"], r[f"order{order}"]["lowest_ok_ls"]]
                  for c in cells.values() if "part_c" in c for r in c["part_c"]], dtype=float)
    if not len(a):
        return {}
    d = a[:, 1] - a[:, 0]          # positive = LBTC better on KL
    nz = d[d != 0]
    p = float(wilcoxon(nz).pvalue) if len(nz) > 5 else None
    frac = float((d > 0).mean())
    verdict = "tie"
    if p is not None and p < 0.01 and frac >= 0.6:
        verdict = "LBTC better"
    if p is not None and p < 0.01 and frac <= 0.4:
        verdict = "least squares better"
    de = a[:, 3] - a[:, 2]         # positive = LBTC better on energy error
    return {"n_pairs": int(len(a)), "median_kl_lbtc": float(np.median(a[:, 0])), "median_kl_ls": float(np.median(a[:, 1])),
            "mean_kl_lbtc": float(a[:, 0].mean()), "mean_kl_ls": float(a[:, 1].mean()),
            "frac_lbtc_lower_kl": frac, "wilcoxon_p_kl": p, "verdict_kl": verdict,
            "median_rmse_lbtc": float(np.median(a[:, 2])), "median_rmse_ls": float(np.median(a[:, 3])),
            "frac_lbtc_lower_rmse": float((de > 0).mean()),
            "wilcoxon_p_rmse": float(wilcoxon(de[de != 0]).pvalue) if (de != 0).sum() > 5 else None,
            "lowest_ok_lbtc": float(a[:, 4].mean()), "lowest_ok_ls": float(a[:, 5].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="data/ba10_cells.npz")
    ap.add_argument("--tag", default="dft8")
    ap.add_argument("--no-c", action="store_true")
    a = ap.parse_args()
    z = np.load(ROOT / a.cells, allow_pickle=True)
    keys = sorted({k.split("/")[0] for k in z.files})
    out = {"cells_file": a.cells, "cells": {}}
    for key in keys:
        perms, orbit, e_f, dist = z[f"{key}/perms"], z[f"{key}/orbit"], z[f"{key}/e_f"], z[f"{key}/dist"]
        n = perms.shape[1]
        cum, info = feature_sets(n, perms, dist)
        c = {"n_sites": n, "group_order": int(len(perms)), "n_decoration_orbits": int(orbit.max() + 1), **info,
             "e_f_min_meV_atom": float(1000 * e_f.min() / n), "e_f_max_meV_atom": float(1000 * e_f.max() / n)}
        # energies must be constant on symmetry orbits
        c["max_energy_spread_within_orbit_eV"] = float(max(np.ptp(e_f[orbit == o]) for o in range(orbit.max() + 1)))
        Ts = t_star(e_f, n / 2)
        c["T_star"] = Ts
        if Ts is not None:
            c["at_T_star"], P = part_d(e_f, cum, Ts)
            # symmetry of the projection (lemma of section 4.5) and a cross-check against IPF
            if n <= 8 and key in keys[:3]:
                Pn = P.reshape((2,) * n).transpose(*range(n - 1, -1, -1))   # axis i = site i
                Qi = projection.project_ipf(Pn, 2, sweeps=400)
                c["ipf_check_kl2_bits"] = projection.kl_bits(Pn, Qi)
            if not a.no_c:
                c["part_c"] = part_c(e_f, orbit, cum, Ts, n)
        c["at_1000K"], _ = part_d(e_f, cum, 1000.0)
        out["cells"][key] = c
        s = c.get("at_T_star", {})
        print(key, f"T*={Ts and round(Ts)}", {k: round(v, 3) for k, v in s.items() if k.startswith(("share", "D1"))}, flush=True)

    def collect(where, k):
        return np.array([c[where][k] for c in out["cells"].values() if where in c and k in c[where]])

    summ = {}
    for where in ("at_T_star", "at_1000K"):
        s2 = collect(where, "share_2")
        if not len(s2):
            continue
        q = np.percentile(s2, [25, 50, 75])
        summ[where] = {
            "n_cells": int(len(out["cells"])), "n_with_dependence": int(len(s2)),
            "share_2_quartiles": q.tolist(), "share_2_iqr": float(q[2] - q[0]),
            "frac_share_2_ge_0.95": float((s2 >= 0.95).mean()),
            "frac_share_3_ge_0.95": float((collect(where, "share_3") >= 0.95).mean()),
            "frac_share_4_ge_0.95": float((collect(where, "share_4") >= 0.95).mean()),
            "frac_share_nn_ge_0.95": float((collect(where, "share_nn") >= 0.95).mean()),
            "share_nn_median": float(np.median(collect(where, "share_nn"))),
            "outcome_A_pair_terms_suffice": bool((s2 >= 0.95).mean() >= 0.7),
            "outcome_C_one_coupling": bool((collect(where, "share_nn") >= 0.95).mean() >= 0.7),
            "no_finding": bool(q[2] - q[0] < 0.02),
        }
    if not a.no_c:
        summ["part_c_order2"] = summarise_c(out["cells"], 2)
        summ["part_c_order3"] = summarise_c(out["cells"], 3)
    out["summary"] = summ
    (ROOT / "results/t2").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / f"results/t2/probe_{a.tag}.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
