"""l-body projection of a small dense joint distribution (CLAUDE.md sections 4.2 to 4.4).

A distribution over n sites is a non-negative array P with n axes that sums to one.
The l-body projection P^(l) is the member of the l-body family closest to P in KL(P || Q).

Two independent solvers are provided and cross-checked in the tests:
  project_ipf   iterative proportional fitting (the reference code of CLAUDE.md section 13)
  project_grad  quasi-Newton descent on the convex dual, F(theta) = log Z(theta) - theta . mu
"""
import itertools

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def kl_bits(P, Q):
    """KL(P || Q) in bits. Cells where P is zero contribute nothing."""
    m = P > 0
    return float(np.sum(P[m] * np.log2(P[m] / Q[m])))


def entropy_bits(P):
    m = P > 0
    return float(-np.sum(P[m] * np.log2(P[m])))


def _others(n, S):
    return tuple(i for i in range(n) if i not in S)


def project_ipf(P, order, sweeps=800, tol=0.0):
    """Iterative proportional fitting: rescale Q until its marginals on every set of
    `order` sites match those of P. Stops early if the worst marginal mismatch < tol."""
    n = P.ndim
    if order >= n:
        return P.copy()
    Q = np.full(P.shape, 1.0 / P.size)
    subsets = list(itertools.combinations(range(n), order))
    margs = [P.sum(axis=_others(n, S), keepdims=True) for S in subsets]
    for _ in range(sweeps):
        worst = 0.0
        for S, mp in zip(subsets, margs):
            mq = Q.sum(axis=_others(n, S), keepdims=True)
            worst = max(worst, float(np.abs(mp - mq).max()))
            Q = Q * np.divide(mp, mq, out=np.zeros_like(mp), where=mq > 0)
        if worst < tol:
            break
    return Q


def project_grad(P, order, maxiter=20000):
    """Minimise the dual F(theta) = log Z(theta) - sum_S <theta_S, P_S> with L-BFGS.

    theta_S is one table per set S of `order` sites. The gradient is (model marginal -
    target marginal), so the minimiser matches all marginals of P on `order` sites.
    If P has zero cells the minimum is reached only as theta -> infinity; the returned Q
    is then a close interior approximation."""
    n = P.ndim
    if order >= n:
        return P.copy()
    shape = P.shape
    subsets = list(itertools.combinations(range(n), order))
    bshapes = [tuple(shape[i] if i in S else 1 for i in range(n)) for S in subsets]
    sizes = [int(np.prod(b)) for b in bshapes]
    offs = np.concatenate([[0], np.cumsum(sizes)])
    mu = np.concatenate([P.sum(axis=_others(n, S)).ravel() for S in subsets])

    def model(x):
        E = np.zeros(shape)
        for k, b in enumerate(bshapes):
            E = E + x[offs[k]:offs[k + 1]].reshape(b)
        logZ = logsumexp(E)
        return E - logZ, logZ

    def f(x):
        logQ, logZ = model(x)
        Q = np.exp(logQ)
        grad = np.concatenate([Q.sum(axis=_others(n, S)).ravel() for S in subsets]) - mu
        return logZ - x @ mu, grad

    res = minimize(f, np.zeros(offs[-1]), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=maxiter, maxfun=10 * maxiter, ftol=1e-16, gtol=1e-13))
    return np.exp(model(res.x)[0])


def decompose(P, method="grad", **kw):
    """Total dependence KL(P || P^(1)) and the part carried by each interaction order,
    in bits. Uses the Pythagorean relation
        KL(P^(k) || P^(k-1)) = KL(P || P^(k-1)) - KL(P || P^(k)).
    Returns (total, {k: bits at order k}, {k: P^(k)})."""
    proj_fn = project_grad if method == "grad" else project_ipf
    n = P.ndim
    proj = {k: proj_fn(P, k, **kw) for k in range(1, n)}
    proj[n] = P
    D = {k: kl_bits(P, proj[k]) for k in range(1, n + 1)}
    by_order = {k: D[k - 1] - D[k] for k in range(2, n + 1)}
    return D[1], by_order, proj


def uniform_on(states, shape):
    """Uniform distribution on a list of configurations (tuples of state indices)."""
    P = np.zeros(shape)
    for s in states:
        P[tuple(s)] = 1.0
    return P / P.sum()
