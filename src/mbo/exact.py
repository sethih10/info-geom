"""Exact enumeration for +/-1 spins: features, log Z, likelihood, sampling, symmetric
max-entropy projection, and an exact test of whether a set of configurations is the
ground-state set of a k-body model.

Model:  log p(s) = sum_a theta_a * phi_a(s) - log Z,
        phi_a(s) = sum over the subsets T in orbit a of prod_{i in T} s_i.
With one orbit per pair this is the Ising model; orbits under a symmetry group give the
tied (symmetric) family of CLAUDE.md section 4.5.
"""
import itertools

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import logsumexp

LN2 = np.log(2.0)


def all_states(n, lo=0, hi=None):
    """Rows lo..hi of the 2^n x n table of +/-1 configurations (chunkable)."""
    hi = 2 ** n if hi is None else hi
    idx = np.arange(lo, hi, dtype=np.int64)[:, None]
    return (((idx >> np.arange(n)) & 1) * 2 - 1).astype(np.int8)


def index_of(s):
    """Row index of a +/-1 configuration in all_states."""
    s = np.asarray(s)
    return int((((s + 1) // 2) << np.arange(len(s))).sum())


def features(S, orbits):
    """phi[:, a] = sum_{T in orbit a} prod_{i in T} S[:, i]."""
    Phi = np.zeros((S.shape[0], len(orbits)), dtype=np.float64)
    for a, orb in enumerate(orbits):
        for T in orb:
            Phi[:, a] += np.prod(S[:, list(T)], axis=1, dtype=np.int8)
    return Phi


def features_chunked(n, orbits, chunk=1 << 18):
    return np.concatenate([features(all_states(n, lo, min(lo + chunk, 2 ** n)), orbits)
                           for lo in range(0, 2 ** n, chunk)])


def log_z(Phi, theta):
    return float(logsumexp(Phi @ theta))


def log_prob(Phi, theta):
    e = Phi @ theta
    return e - logsumexp(e)


def sample(Phi, theta, n, size, rng):
    """Exact samples: draw row indices from the full table of probabilities."""
    p = np.exp(log_prob(Phi, theta))
    idx = rng.choice(len(p), size=size, p=p / p.sum())
    return all_states(n)[idx] if n <= 22 else idx


def maxent_entropy_bits(Phi, mu, maxiter=5000):
    """Entropy (bits) of the max-entropy distribution with E[phi] = mu, by minimising the
    convex dual F(theta) = log Z(theta) - theta . mu. F at any theta is an upper bound on
    the entropy, so information shares derived from it are lower bounds."""
    def f(x):
        e = Phi @ x
        lz = logsumexp(e)
        p = np.exp(e - lz)
        return lz - x @ mu, p @ Phi - mu
    res = minimize(f, np.zeros(Phi.shape[1]), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=maxiter, maxfun=10 * maxiter, ftol=1e-16, gtol=1e-12))
    return res.fun / LN2, res.x


def exposure_margin(Phi, member):
    """Is the set A = {rows where member is True} exactly the set of maximisers of
    theta . phi(s) for some theta? Solve the linear programme
        maximise t  s.t.  theta.phi(a) equal for all a in A,
                          theta.phi(s) <= theta.phi(a) - t for s not in A,  |theta| <= 1.
    Returns t* and theta. t* > 0 iff A is the exact ground-state set of some model in the
    family, iff the uniform distribution on A lies in the closure of the family (its
    share of information at this order is exactly 100%)."""
    A = np.unique(Phi[member], axis=0)
    B = np.unique(Phi[~member], axis=0)
    a0 = A[0]
    m = Phi.shape[1]
    c = np.zeros(m + 1)
    c[-1] = -1.0
    A_ub = np.hstack([B - a0, np.ones((len(B), 1))])
    b_ub = np.zeros(len(B))
    kw = {}
    if len(A) > 1:
        kw = dict(A_eq=np.hstack([A[1:] - a0, np.zeros((len(A) - 1, 1))]), b_eq=np.zeros(len(A) - 1))
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(-1, 1)] * m + [(0, None)], method="highs", **kw)
    if res.status != 0:
        return 0.0, np.zeros(m)
    return float(res.x[-1]), res.x[:m]


def member_mask(n, configs):
    mask = np.zeros(2 ** n, dtype=bool)
    for s in configs:
        mask[index_of(s)] = True
    return mask


def analyse_set(n, configs, orbits_by_order, Phi_by_order=None):
    """Information by interaction order for the uniform distribution on `configs`
    (a list of +/-1 tuples, closed under the global flip so that one-body terms vanish).

    orbits_by_order: {k: list of orbits of k-subsets}. Returns a dict with
      total_bits = n - log2|A|  (dependence among sites, KL(P || P^(1)));
      share[k]   = fraction of total captured by the max-entropy model with all orders <= k;
      exact[k]   = True if A is exactly a ground-state set at orders <= k (share is 1)."""
    mask = member_mask(n, configs)
    total = n - np.log2(mask.sum())
    out = dict(n=n, size=int(mask.sum()), total_bits=float(total), share={}, exact={}, margin={})
    Phi_cum = np.zeros((2 ** n, 0))
    for k in sorted(orbits_by_order):
        Phi_k = Phi_by_order[k] if Phi_by_order else features_chunked(n, orbits_by_order[k])
        Phi_cum = np.hstack([Phi_cum, Phi_k])
        t, _ = exposure_margin(Phi_cum, mask)
        out["margin"][k] = t
        out["exact"][k] = bool(t > 1e-7)
        if out["exact"][k]:
            out["share"][k] = 1.0
        else:
            H, _ = maxent_entropy_bits(Phi_cum, Phi_cum[mask].mean(axis=0))
            out["share"][k] = float((n - H) / total) if total > 0 else 1.0
    return out


def all_subsets_as_orbits(n, k):
    """No symmetry: every k-subset is its own orbit (the untied family)."""
    return [[T] for T in itertools.combinations(range(n), k)]
