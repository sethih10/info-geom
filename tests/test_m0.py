"""M0 acceptance tests (CLAUDE.md section 6) and unit tests of the core library."""
import itertools

import numpy as np
import pytest

from mbo import exact, symmetry
from mbo.projection import (decompose, entropy_bits, kl_bits, project_grad, project_ipf,
                            uniform_on)

TOL = 0.01  # bits, fixed in notes/PREREG.md

# name, shape, support of the target, total, {order: bits}
CASES = [
    ("Antiferromagnetic pair", (2, 2), [(0, 1), (1, 0)], 1.0, {2: 1.0}),
    ("Neel order on a square", (2,) * 4, [(0, 1, 0, 1), (1, 0, 1, 0)], 3.0, {2: 3.0, 3: 0.0, 4: 0.0}),
    ("120 degree order on a triangle", (3,) * 3, list(itertools.permutations(range(3))),
     np.log2(27 / 6), {2: np.log2(27 / 6), 3: 0.0}),
    ("Parity rule", (2,) * 3, [s for s in itertools.product((0, 1), repeat=3) if sum(s) % 2 == 0],
     1.0, {2: 0.0, 3: 1.0}),
    ("MgCl2 on three sites", (2,) * 3, [(0, 1, 1), (1, 0, 1), (1, 1, 0)],
     np.log2(9 / 4), {2: np.log2(9 / 4), 3: 0.0}),
    ("Rock salt", (2, 2), [(0, 1), (1, 0)], 1.0, {2: 1.0}),
    ("ABO3 charge rule", (3, 3), [(a, b) for a in range(3) for b in range(3)
                                  if (1, 2, 3)[a] + (5, 4, 3)[b] == 6], np.log2(3), {2: np.log2(3)}),
]


@pytest.mark.parametrize("method", ["grad", "ipf"])
@pytest.mark.parametrize("name,shape,support,total,by_order", CASES, ids=[c[0] for c in CASES])
def test_acceptance_table(name, shape, support, total, by_order, method):
    P = uniform_on(support, shape)
    kw = dict(sweeps=5000) if method == "ipf" else {}
    tot, got, _ = decompose(P, method=method, **kw)
    assert abs(tot - total) < TOL
    for k, v in by_order.items():
        assert abs(got[k] - v) < TOL, (name, k, got[k], v)


def test_mgcl2_independent_model_is_neutral_four_ninths():
    P = uniform_on([(0, 1, 1), (1, 0, 1), (1, 1, 0)], (2, 2, 2))
    P1 = project_ipf(P, 1)
    neutral = sum(P1[s] for s in [(0, 1, 1), (1, 0, 1), (1, 1, 0)])
    assert abs(neutral - 4 / 9) < 1e-9


def test_ipf_and_gradient_agree_on_positive_targets():
    rng = np.random.default_rng(0)
    for shape, order in [((2,) * 4, 2), ((2,) * 4, 3), ((3,) * 3, 2), ((2, 3, 4), 2)]:
        P = rng.random(shape) + 0.05
        P /= P.sum()
        assert np.abs(project_ipf(P, order, sweeps=5000, tol=1e-15) - project_grad(P, order)).max() < 1e-7


def _ring_group(n, q=2, flip=True):
    shift = (tuple((i + 1) % n for i in range(n)), tuple(range(q)))
    mirror = (tuple((-i) % n for i in range(n)), tuple(range(q)))
    gens = [shift, mirror]
    if flip:
        gens.append((tuple(range(n)), (1, 0)))
    return symmetry.closure(gens)


def test_lemma_projection_keeps_symmetry():
    """Section 4.5: if g.P = P for all g, the 2-body projection is also invariant."""
    rng = np.random.default_rng(1)
    G = _ring_group(4)
    assert len(G) == 16
    raw = rng.random((2,) * 4)
    raw /= raw.sum()
    P = symmetry.symmetrise(raw, G)
    assert symmetry.asymmetry(P, G) < 1e-15
    assert symmetry.asymmetry(project_ipf(P, 2, sweeps=20000, tol=1e-16), G) < 1e-12
    # control: a non-symmetric target gives a visibly non-symmetric projection
    assert symmetry.asymmetry(project_ipf(raw, 2, sweeps=2000), G) > 1e-3


def test_time_reversal_removes_order_three():
    """Section 4.7(2): a flip-symmetric two-state target has no order-3 information."""
    rng = np.random.default_rng(2)
    flip = [(tuple(range(4)), (0, 1)), (tuple(range(4)), (1, 0))]
    raw = rng.random((2,) * 4) + 0.05
    P = symmetry.symmetrise(raw / raw.sum(), flip)
    _, by_order, _ = decompose(P, method="ipf", sweeps=20000, tol=1e-15)
    assert abs(by_order[3]) < 1e-6
    assert by_order[2] > 1e-3 and by_order[4] > 1e-3


def test_orbit_and_tied_family():
    G = _ring_group(4)
    O = symmetry.orbit((0, 1, 0, 1), G)
    assert O == [(0, 1, 0, 1), (1, 0, 1, 0)]
    perms = sorted({g[0] for g in G})
    pair_orbits = symmetry.subset_orbits(4, perms, 2)
    assert sorted(len(o) for o in pair_orbits) == [2, 4]  # diagonals; nearest neighbours


def test_tied_fast_path_matches_dense_projection():
    """Symmetric max-entropy with tied parameters equals the untied dense projection
    (consequence of the lemma)."""
    rng = np.random.default_rng(3)
    n = 6
    G = _ring_group(n)
    perms = sorted({g[0] for g in G})
    S = exact.all_states(n)
    w = rng.random(2 ** n) + 0.05
    P = (w / w.sum()).reshape((2,) * n, order="F")  # axis i = site i, index 1 = spin +1
    P = symmetry.symmetrise(P, G)
    p_flat = P.reshape(-1, order="F")
    Phi = exact.features(S, symmetry.subset_orbits(n, perms, 2))
    H_tied, _ = exact.maxent_entropy_bits(Phi, p_flat @ Phi)
    H_dense = entropy_bits(project_ipf(P, 2, sweeps=5000, tol=1e-14))
    assert abs(H_tied - H_dense) < 1e-6
    assert abs((H_tied - entropy_bits(P)) - kl_bits(P, project_ipf(P, 2, sweeps=5000, tol=1e-14))) < 1e-6


def test_exact_logz_and_sampling():
    n = 4
    orbits = exact.all_subsets_as_orbits(n, 2)
    S = exact.all_states(n)
    Phi = exact.features(S, orbits)
    theta = np.zeros(len(orbits))
    assert abs(exact.log_z(Phi, theta) - n * np.log(2)) < 1e-12
    # strong antiferromagnetic ring: samples are the two Neel states
    theta = np.array([-5.0 if (j - i) in (1, 3) else 0.0 for (i, j), in orbits])
    smp = exact.sample(Phi, theta, n, 200, np.random.default_rng(0))
    assert np.mean(np.all(smp[:, :-1] * smp[:, 1:] == -1, axis=1)) > 0.99


def test_ground_state_set_certificate():
    n = 4
    pairs, quads = exact.all_subsets_as_orbits(n, 2), exact.all_subsets_as_orbits(n, 4)
    neel = [(1, -1, 1, -1), (-1, 1, -1, 1)]
    r = exact.analyse_set(n, neel, {2: pairs, 4: quads})
    assert r["exact"][2] and r["share"][2] == 1.0 and abs(r["total_bits"] - 3) < 1e-12
    even = [tuple(s) for s in exact.all_states(n) if np.prod(s) == 1]
    r = exact.analyse_set(n, even, {2: pairs, 4: quads})
    assert not r["exact"][2] and abs(r["share"][2]) < 1e-6 and r["exact"][4]
