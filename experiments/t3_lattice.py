"""T3-0: many-body approximation on a lattice theory, exact on small lattices
(rules: notes/PREREG.md, section "T2-1a and T3-0").

    python experiments/t3_lattice.py

Part A: the pair projection of the theory itself returns the action (sanity).
Part B: sum out one checkerboard sublattice exactly, then measure how much of the dependence
        among the remaining sites is pairwise.
Part C: Fisher information of the pair family along the coupling (Ising).
Writes results/t3/lattice.json. CPU, a few minutes.
"""
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from mbo import exact, symmetry

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("t2_probe", ROOT / "experiments" / "t2_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
LN2 = np.log(2.0)
KC = 0.5 * np.log(1.0 + np.sqrt(2.0))
LEVELS = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])


# ---------- lattice and symmetry ----------
def site(x, y, L):
    return (x % L) * L + (y % L)


def lattice_perms(L):
    """Translations and the eight point operations of the periodic square lattice, as site permutations."""
    pts = [lambda x, y: (x, y), lambda x, y: (-y, x), lambda x, y: (-x, -y), lambda x, y: (y, -x),
           lambda x, y: (-x, y), lambda x, y: (x, -y), lambda x, y: (y, x), lambda x, y: (-y, -x)]
    perms = set()
    for f in pts:
        for tx in range(L):
            for ty in range(L):
                p = [0] * (L * L)
                for x in range(L):
                    for y in range(L):
                        u, v = f(x, y)
                        p[site(x, y, L)] = site(u + tx, v + ty, L)
                perms.add(tuple(p))
    return np.array(sorted(perms))


def nn_pairs(L):
    pairs = set()
    for x in range(L):
        for y in range(L):
            for dx, dy in ((1, 0), (0, 1)):
                pairs.add(tuple(sorted((site(x, y, L), site(x + dx, y + dy, L)))))
    return sorted(pairs)


def sublattice(L):
    """Even sublattice A, odd sublattice B, the A-neighbours of every B site, and the
    permutations of A induced by the lattice operations that keep A."""
    A = [site(x, y, L) for x in range(L) for y in range(L) if (x + y) % 2 == 0]
    B = [site(x, y, L) for x in range(L) for y in range(L) if (x + y) % 2 == 1]
    pos = {s: i for i, s in enumerate(A)}
    nb = []
    for b in B:
        x, y = divmod(b, L)
        nb.append([pos[site(x + dx, y + dy, L)] for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))])
    perms = set()
    for p in lattice_perms(L):
        if all(int(p[a]) in pos for a in A):
            perms.add(tuple(pos[int(p[a])] for a in A))
    return A, B, np.array(nb), np.array(sorted(perms))


def min_image(i, j, sites, L):
    xi, yi = divmod(sites[i], L)
    xj, yj = divmod(sites[j], L)
    dx, dy = abs(xi - xj), abs(yi - yj)
    return float(np.hypot(min(dx, L - dx), min(dy, L - dy)))


# ---------- states and features ----------
def states_q(n, q):
    return np.array(list(itertools.product(range(q), repeat=n)), dtype=np.int8)


def kl_from_logs(lp, lq):
    P = np.exp(lp)
    return float((P * (lp - lq)).sum() / LN2)


def project_safe(Phi, lp, theta0=None, maxiter=400, gtol=1e-9):
    """m-projection of P = exp(lp) onto {Q ∝ exp(Phi theta)}: Newton on the convex dual
    f(theta) = log Z(theta) - theta·E_P[phi], on features scaled to unit spread, with a
    Levenberg fallback and a line search that never accepts an increase.
    Returns theta, log Q, and (converged, largest moment mismatch in scaled units)."""
    P = np.exp(lp)
    mu = P @ Phi
    sd = Phi.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    X = (Phi - mu) / sd                               # E_P[X] = 0, so f(t) = logsumexp(X t)
    t = np.zeros(X.shape[1]) if theta0 is None else theta0 * sd
    val = float(logsumexp(X @ t))
    gmax, converged = np.inf, False
    for _ in range(maxiter):
        lq = X @ t
        Q = np.exp(lq - logsumexp(lq))
        g = X.T @ Q
        gmax = float(np.abs(g).max())
        if gmax < gtol:
            converged = True
            break
        H = (X * Q[:, None]).T @ X - np.outer(g, g)
        moved = False
        eye = np.eye(len(t))
        for lm in (0.0, 1e-8, 1e-6, 1e-4, 1e-2, 1.0, 1e2):          # features have unit spread, so lm is absolute
            try:
                step = np.linalg.solve(H + (lm + 1e-14) * eye, g)
            except np.linalg.LinAlgError:
                continue
            big = np.abs(step).max()
            if big > 2.0:                                           # trust radius: no leap onto a flat plateau
                step = step * (2.0 / big)
            dec = float(g @ step)
            if not np.isfinite(dec) or dec <= 0:
                continue
            a = 1.0
            while a > 1e-6:
                new = t - a * step
                v = float(logsumexp(X @ new))
                if np.isfinite(v) and v <= val - 1e-4 * a * dec:
                    moved = True
                    break
                a *= 0.5
            if moved:
                break
        if not moved:
            break
        if val - v < 1e-15 * max(1.0, abs(val)) and gmax < 1e-7:   # at rounding level
            t, val, converged = new, v, True
            break
        t, val = new, v
    theta = t / sd
    lq = Phi @ theta
    return theta, lq - logsumexp(lq), (converged, gmax)


def fit(Phi, lp, theta0=None):
    theta, lq, info = project_safe(Phi, lp, theta0)
    fit.log.append(info)
    return theta, lq


fit.log = []


def site_basis():
    """Orthonormal polynomials of degree 1..4 on the five levels (uniform weight), by QR of the
    Vandermonde matrix. Degrees 1 and 3 are odd under phi -> -phi, degrees 2 and 4 even."""
    Vm = np.stack([LEVELS ** a for a in range(5)], 1)
    Qm, Rm = np.linalg.qr(Vm)
    Qm = Qm * np.sign(np.diag(Rm))
    return {a: Qm[:, a] * np.sqrt(5.0) for a in (1, 2, 3, 4)}       # values on the five levels


def phi4_features(S, orbits1, orbits2, even_only=True):
    """Tied one-body and pair features for a field on LEVELS, in the basis p_1..p_4 of site_basis().
    One-body: sum of p_a(phi_i). Pair: sum over the orbit of p_a(phi_i) p_b(phi_j) + p_b(phi_i) p_a(phi_j).
    phi -> -phi keeps only even a (one-body) and even a + b (pairs)."""
    basis = site_basis()
    pw = {a: basis[a][S] for a in (1, 2, 3, 4)}     # (states, n)
    one, names1 = [], []
    for a in (2, 4) if even_only else (1, 2, 3, 4):
        for o in orbits1:
            one.append(sum(pw[a][:, T[0]] for T in o))
            names1.append(f"p{a}")
    two, names2 = [], []
    for k, o in enumerate(orbits2):
        for a in (1, 2, 3, 4):
            for b in range(a, 5):
                if even_only and (a + b) % 2:
                    continue
                f = sum(pw[a][:, i] * pw[b][:, j] + pw[b][:, i] * pw[a][:, j] for i, j in o)
                two.append(f * (0.5 if a == b else 1.0))
                names2.append(f"orbit{k}:p{a}p{b}")
    return np.stack(one, 1), np.stack(two, 1), names1, names2


def phi4_action(V, pairs, m2, lam):
    """S = sum_x [ 1/2 sum_mu (phi_{x+mu} - phi_x)^2 + 1/2 m2 phi_x^2 + lam phi_x^4 ]."""
    S = (0.5 * m2 * V ** 2 + lam * V ** 4).sum(1)
    for i, j in pairs:
        S = S + 0.5 * (V[:, i] - V[:, j]) ** 2
    return S


# ---------- part A ----------
def part_a():
    out = {"ising_4x4": [], "phi4_3x3": []}
    L = 4
    perms, pairs = lattice_perms(L), nn_pairs(L)
    S = exact.all_states(L * L)
    o2 = symmetry.subset_orbits(L * L, perms, 2)
    Phi = exact.features(S, o2).astype(float)
    is_nn = [tuple(sorted(o[0])) in set(pairs) for o in o2]
    e = sum(S[:, i].astype(float) * S[:, j] for i, j in pairs)
    for K in (0.1, 0.3, KC, 0.6, 0.8):
        lp = K * e - logsumexp(K * e)
        th, lq = fit(Phi, lp)
        true = np.array([K if f else 0.0 for f in is_nn])
        out["ising_4x4"].append({"K": float(K), "kl_bits": kl_from_logs(lp, lq),
                                 "max_coupling_error": float(np.abs(th - true).max())})
    L = 3
    perms, pairs = lattice_perms(L), nn_pairs(L)
    S = states_q(L * L, 5)
    V = LEVELS[S]
    o1, o2 = symmetry.subset_orbits(L * L, perms, 1), symmetry.subset_orbits(L * L, perms, 2)
    F1, F2, n1, n2 = phi4_features(S, o1, o2)
    Phi = np.concatenate([F1, F2], 1)
    names = n1 + n2
    nn_orbit = next(k for k, o in enumerate(o2) if tuple(sorted(o[0])) in set(pairs))
    for m2 in (-6.0, -4.0, -2.0, 0.0):
        act = phi4_action(V, pairs, m2, 1.0)
        lp = -act - logsumexp(-act)
        th1, _ = fit(F1, lp)
        th, lq = fit(Phi, lp, np.concatenate([th1, np.zeros(F2.shape[1])]))
        conv = fit.log[-1]
        P = np.exp(lp)
        order = np.argsort(-P)
        keep = order[:int(np.searchsorted(np.cumsum(P[order]), 1 - 1e-9)) + 1]   # states holding 1 - 1e-9 of the mass
        logerr = float(np.abs(lq[keep] - lp[keep]).max())
        p_outer = float((P[:, None] * (np.abs(V) == 2)).sum() / V.shape[1])      # chance that a site sits at +-2
        # the action written in the same basis (exact linear solve), to compare coupling by coupling
        Xc = Phi - Phi.mean(0)
        true = np.linalg.lstsq(Xc, -(act - act.mean()), rcond=None)[0]
        resid = float(np.abs(Xc @ true + (act - act.mean())).max())
        out["phi4_3x3"].append({"m2": m2, "kl_bits": kl_from_logs(lp, lq),
                                "max_coupling_error": float(np.abs(th - true).max()),
                                "action_in_basis_residual": resid, "n_features": len(names),
                                "converged": bool(conv[0]), "moment_mismatch": float(conv[1]),
                                "max_logprob_error_on_mass": logerr, "prob_site_at_outer_level": p_outer,
                                "bond_coupling_fitted": float(th[names.index(f"orbit{nn_orbit}:p1p1")]),
                                "bond_coupling_action": float(true[names.index(f"orbit{nn_orbit}:p1p1")])})
    return out


# ---------- part B ----------
def decimated_ising(L, K):
    A, B, nb, perms = sublattice(L)
    S = exact.all_states(len(A)).astype(float)
    lw = np.zeros(len(S))
    for b in range(len(B)):
        x = K * S[:, nb[b]].sum(1)
        lw += np.logaddexp(x, -x)
    return lw - logsumexp(lw), A, perms


def decimated_phi4(L, m2, lam):
    A, B, nb, perms = sublattice(L)
    S = states_q(len(A), 5)
    V = LEVELS[S]
    # each site has four bonds, each bond gives 1/2 phi^2 to both ends: on-site term (2 + m2/2) phi^2 + lam phi^4
    onsite = lambda v: (2.0 + 0.5 * m2) * v ** 2 + lam * v ** 4
    lw = -onsite(V).sum(1)
    for b in range(len(B)):
        h = V[:, nb[b]].sum(1)                                      # field of the four A neighbours
        lw += logsumexp(h[:, None] * LEVELS[None, :] - onsite(LEVELS)[None, :], axis=1)
    return lw - logsumexp(lw), A, perms, S


def part_b_ising(L, Ks):
    _, A, perms = decimated_ising(L, 0.1)
    n = len(A)
    S = exact.all_states(n)
    orbs = {k: symmetry.subset_orbits(n, perms, k) for k in (2, 3, 4)}
    F = {k: exact.features(S, orbs[k]).astype(float) for k in orbs}
    dist = sorted({round(min_image(o[0][0], o[0][1], A, L), 4) for o in orbs[2]})
    rows = []
    F24 = np.concatenate([F[2], F[4]], 1)
    th2 = th4 = None
    for K in Ks:
        lp, _, _ = decimated_ising(L, K)
        d1 = n - float(-(np.exp(lp) * lp).sum() / LN2)             # P^(1) is uniform: all one-site marginals are 1/2
        fit.log.clear()
        th2, lq2 = fit(F[2], lp, th2)                              # warm start from the previous coupling
        kl2 = kl_from_logs(lp, lq2)
        start4 = np.concatenate([th2, np.zeros(F[4].shape[1])]) if th4 is None else th4
        th4, lq4 = fit(F24, lp, start4)
        kl4 = kl_from_logs(lp, lq4)
        row = {"K": float(K), "D1_bits": d1, "kl2_bits": kl2, "kl4_bits": kl4,
               "share_2": 1 - kl2 / d1, "share_4": 1 - kl4 / d1,
               "converged": [bool(c) for c, _ in fit.log], "moment_mismatch": [float(g) for _, g in fit.log]}
        if L == 4:                                                 # check that odd orders add nothing
            _, lq3 = fit(np.concatenate([F[2], F[3]], 1), lp, np.concatenate([th2, np.zeros(F[3].shape[1])]))
            row["kl3_bits"] = kl_from_logs(lp, lq3)
        rows.append(row)
        print(f"ising L={L} K={K:.4f} D1={d1:.4f} share_2={row['share_2']:.6f} share_4={row['share_4']:.6f}", flush=True)
    return {"n_sites_left": n, "group_order": int(len(perms)), "n_orbits": {k: len(orbs[k]) for k in orbs},
            "pair_distances": dist, "rows": rows}


def part_b_phi4(L, m2s, lam=1.0):
    lp, A, perms, S = decimated_phi4(L, -4.0, lam)
    n = len(A)
    o1, o2 = symmetry.subset_orbits(n, perms, 1), symmetry.subset_orbits(n, perms, 2)
    F1, F2, n1, n2 = phi4_features(S, o1, o2)
    rows = []
    F12 = np.concatenate([F1, F2], 1)
    for m2 in m2s[::-1]:                                           # from the disordered side, warm-started
        lp = decimated_phi4(L, m2, lam)[0]
        fit.log.clear()
        th1, lq1 = fit(F1, lp)
        th2, lq2 = fit(F12, lp, np.concatenate([th1, np.zeros(F2.shape[1])]))
        d1, kl2 = kl_from_logs(lp, lq1), kl_from_logs(lp, lq2)
        V = LEVELS[S]
        P = np.exp(lp)
        rows.append({"m2": float(m2), "D1_bits": d1, "kl2_bits": kl2, "share_2": 1 - kl2 / d1,
                     "converged": [bool(c) for c, _ in fit.log], "moment_mismatch": [float(g) for _, g in fit.log],
                     "mean_abs_magnetisation": float((P * np.abs(V.mean(1))).sum())})
        print(f"phi4 L={L} m2={m2:+.1f} D1={d1:.4f} share_2={rows[-1]['share_2']:.6f}", flush=True)
    return {"n_sites_left": n, "group_order": int(len(perms)), "n_pair_orbits": len(o2),
            "n_features": len(n1) + len(n2), "rows": rows[::-1]}


# ---------- part C ----------
def part_c(L, Ks):
    """Fisher information of p_K ∝ exp(K E), E = sum of s_x s_y over bonds: Var(E). Exact by enumeration
    for L = 4; for L = 6 by the transfer matrix along one direction."""
    if L == 4:
        S = exact.all_states(16)
        E = sum(S[:, i].astype(float) * S[:, j] for i, j in nn_pairs(4))
        rows = []
        for K in Ks:
            lp = K * E - logsumexp(K * E)
            P = np.exp(lp)
            m = (P * E).sum()
            rows.append({"K": float(K), "fisher_per_site": float((P * (E - m) ** 2).sum() / 16)})
        return rows
    # transfer matrix: log Z(K) exactly, Fisher information = d^2 log Z / dK^2 by central differences
    R = exact.all_states(L).astype(float)                           # row configurations
    intra = sum(R[:, i] * R[:, (i + 1) % L] for i in range(L))
    inter = R @ R.T

    def log_z(K):
        T = np.exp(K * (0.5 * intra[:, None] + 0.5 * intra[None, :] + inter))
        return float(np.log(np.trace(np.linalg.matrix_power(T, L))))

    h = 1e-3
    return [{"K": float(K), "fisher_per_site": (log_z(K + h) - 2 * log_z(K) + log_z(K - h)) / h ** 2 / L ** 2}
            for K in Ks]


def main():
    Ks = sorted(set(np.round(np.arange(0.10, 0.801, 0.05), 2).tolist() + [float(KC)]))
    m2s = np.arange(-6.0, 0.01, 0.5).tolist()
    out = {"K_c": float(KC), "part_a": part_a()}
    print(json.dumps(out["part_a"], indent=1), flush=True)
    out["part_b"] = {"ising_L4": part_b_ising(4, Ks), "ising_L6": part_b_ising(6, Ks), "phi4_L4": part_b_phi4(4, m2s)}
    fine = np.round(np.arange(0.10, 0.801, 0.01), 2).tolist()
    out["part_c"] = {"ising_L4": part_c(4, fine), "ising_L6": part_c(6, fine)}
    s = {}
    for name, key in (("ising_L4", "K"), ("ising_L6", "K"), ("phi4_L4", "m2")):
        rows = out["part_b"][name]["rows"]
        lo = min(rows, key=lambda r: r["share_2"])
        s[name] = {"min_share_2": lo["share_2"], "at": lo[key], "all_ge_0.95": bool(lo["share_2"] >= 0.95)}
    s["outcome"] = ("pairs suffice after coarse-graining" if all(v["all_ge_0.95"] for v in s.values())
                    else "higher-order terms matter")
    s["ising_L6_min_within_0.1_of_Kc"] = bool(abs(s["ising_L6"]["at"] - KC) <= 0.1)
    for name in ("ising_L4", "ising_L6"):
        pk = max(out["part_c"][name], key=lambda r: r["fisher_per_site"])
        s[f"fisher_peak_{name}"] = pk
    a = out["part_a"]
    allrows = [r for v in out["part_b"].values() for r in v["rows"]]
    s["all_fits_converged"] = bool(all(all(r["converged"]) for r in allrows))
    s["n_rows_not_converged"] = int(sum(not all(r["converged"]) for r in allrows))
    s["part_a_pass"] = bool(all(r["kl_bits"] < 1e-8 and r["max_coupling_error"] < 1e-6
                                for r in a["ising_4x4"] + a["phi4_3x3"]))
    s["part_a_pass_ising"] = bool(all(r["kl_bits"] < 1e-8 and r["max_coupling_error"] < 1e-6 for r in a["ising_4x4"]))
    s["part_a_phi4_kl_pass"] = bool(all(r["kl_bits"] < 1e-8 for r in a["phi4_3x3"]))
    s["part_a_phi4_couplings_pass"] = bool(all(r["max_coupling_error"] < 1e-6 for r in a["phi4_3x3"]))
    out["summary"] = s
    (ROOT / "results" / "t3").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "t3" / "lattice.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
