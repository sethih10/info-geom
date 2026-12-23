"""T0-c: MAGNDATA probe on at most 60 pre-listed entries (notes/PREREG.md).

For each entry: parse, count magnetic sites n in the magnetic cell, test collinearity,
map spins to +/-1, build the group G (symmetry operations of the cell with moments
removed, as permutations of the magnetic sites, plus the global flip; convention D1),
build the orbit O of the observed pattern, and test whether the uniform distribution on
O is exactly pairwise.

Run (isolated interpreter because the files are downloaded data):
    python -I experiments/t0_magndata_probe.py
"""
import json
import pathlib
import sys
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import spglib  # noqa: E402
from pymatgen.io.cif import CifParser  # noqa: E402

from mbo import exact, symmetry  # noqa: E402

MOMENT_MIN = 0.05      # Bohr magnetons: below this a site counts as non-magnetic
COLLINEAR_TOL = 0.05   # second singular value / first of the moment matrix
N_MAX = 20             # S1 limit on magnetic sites
SYMPREC = 1e-3
N_NULL = 200          # random patterns per entry for the null model


def moments_of(structure):
    out = []
    for site in structure:
        m = site.properties.get("magmom")
        v = np.zeros(3) if m is None else np.asarray(getattr(m, "moment", m), dtype=float).reshape(-1)
        out.append(v if v.size == 3 else np.array([0.0, 0.0, float(v[0])]))
    return np.array(out)


def site_permutations(structure, mag_idx):
    """Symmetry operations of the cell with moments removed, each as a permutation of the
    magnetic sites. Returns (list of permutations, number of operations, ok flag)."""
    cell = (structure.lattice.matrix, structure.frac_coords, [s.specie.Z for s in structure])
    sym = spglib.get_symmetry(cell, symprec=SYMPREC)
    frac = structure.frac_coords[mag_idx]
    lat = structure.lattice.matrix
    perms, ok = set(), True
    for R, t in zip(sym["rotations"], sym["translations"]):
        img = frac @ R.T + t
        d = img[:, None, :] - frac[None, :, :]
        d -= np.round(d)
        dist = np.linalg.norm(d @ lat, axis=2)
        p = dist.argmin(axis=1)
        if dist.min(axis=1).max() > 10 * SYMPREC * 10 or len(set(p)) != len(p):
            ok = False  # a magnetic site is sent to a non-magnetic site of the same element
            continue
        perms.add(tuple(int(x) for x in p))
    return sorted(perms), len(sym["rotations"]), ok


def pair_distance(structure, mag_idx, i, j):
    return float(structure.get_distance(mag_idx[i], mag_idx[j]))


def analyse(path):
    rec = dict(id=path.stem, status="ok")
    try:
        parser = CifParser(str(path), occupancy_tolerance=1.05)
        st = parser.parse_structures(primitive=False)[0]
    except Exception as e:  # report, never hide
        return dict(rec, status="parse_error", error=f"{type(e).__name__}: {str(e)[:120]}")
    rec.update(formula=st.composition.reduced_formula, n_atoms=len(st), ordered=bool(st.is_ordered))
    if not st.is_ordered:
        return dict(rec, status="disordered")
    M = moments_of(st)
    norms = np.linalg.norm(M, axis=1)
    mag_idx = np.flatnonzero(norms > MOMENT_MIN)
    n = len(mag_idx)
    rec["n_mag"] = int(n)
    if n == 0:
        return dict(rec, status="no_moments")
    sv = np.linalg.svd(M[mag_idx], compute_uv=True)
    ratio = float(sv[1][1] / sv[1][0]) if n > 1 else 0.0
    rec.update(collinear=bool(ratio < COLLINEAR_TOL), collinearity_ratio=ratio)
    if not rec["collinear"]:
        return dict(rec, status="non_collinear")
    if n > N_MAX:
        return dict(rec, status="too_large")
    axis = sv[2][0]
    s = np.sign(M[mag_idx] @ axis).astype(int)
    if s[0] < 0:
        s = -s
    rec["pattern"] = "".join("+" if x > 0 else "-" for x in s)
    rec["ferromagnetic"] = bool(abs(s.sum()) == n)
    rec["unequal_moments"] = bool(norms[mag_idx].max() / norms[mag_idx].min() > 1.1)
    perms, n_ops, ok = site_permutations(st, mag_idx)
    rec.update(n_ops=int(n_ops), n_perms=len(perms), group_ok=bool(ok))
    if not ok:
        return dict(rec, status="mixed_magnetic_sites")

    # orbit under site permutations and the global flip
    orbit = set()
    for p in perms:
        t = [0] * n
        for i in range(n):
            t[p[i]] = int(s[i])
        orbit.add(tuple(t))
        orbit.add(tuple(-x for x in t))
    rec["orbit_size"] = len(orbit)
    rec["total_bits"] = float(n - np.log2(len(orbit)))

    # tied pair family, ordered by distance (nearest first)
    pair_orbits = symmetry.subset_orbits(n, perms, 2)
    dists = [min(pair_distance(st, mag_idx, i, j) for i, j in orb) for orb in pair_orbits]
    order = np.argsort(dists)
    pair_orbits = [pair_orbits[k] for k in order]
    rec["pair_orbit_distances"] = [round(dists[k], 3) for k in order]
    Phi = exact.features_chunked(n, pair_orbits) if n > 1 else np.zeros((2, 0))
    mask = exact.member_mask(n, orbit)
    if n == 1 or rec["total_bits"] < 1e-9:
        return dict(rec, exact2=True, share2=1.0, min_shells=0)
    t, _ = exact.exposure_margin(Phi, mask)
    rec["exact2"] = bool(t > 1e-7)

    # baselines (section 7): uniform nearest-neighbour antiferromagnet, uniform ferromagnet
    d = np.array(rec["pair_orbit_distances"])
    e_afm = Phi[:, d <= 1.05 * d[0]].sum(axis=1)          # energy of J = -1 on the nearest shell
    gs = e_afm == e_afm.min()
    rec["nn_afm_recovered"] = bool(np.array_equal(gs, mask))
    rec["nn_afm_contained"] = bool(gs[mask].all())
    rec["nn_afm_ground_states"] = int(gs.sum())
    rec["fm_recovered"] = rec["ferromagnetic"]

    # null: random patterns on the same cell with the same number of up spins.
    # Same test as exposure_margin, on the de-duplicated feature rows (computed once).
    U, inv = np.unique(Phi, axis=0, return_inverse=True)
    inv = inv.ravel()
    row_count = np.bincount(inv, minlength=len(U))
    rng = np.random.default_rng(0)
    hits, sizes = 0, []
    for _ in range(N_NULL):
        r = rng.permutation(s)
        orb_r = set()
        for p in perms:
            tt = [0] * n
            for i in range(n):
                tt[p[i]] = int(r[i])
            orb_r.add(tuple(tt)); orb_r.add(tuple(-x for x in tt))
        sizes.append(len(orb_r))
        m_r = exact.member_mask(n, orb_r)
        ids = np.unique(inv[m_r])
        if row_count[ids].sum() != m_r.sum():
            continue  # a configuration outside the orbit has the same pair features: not exact
        um = np.zeros(len(U), dtype=bool); um[ids] = True
        hits += exact.exposure_margin(U, um)[0] > 1e-7
    rec["null_frac_exact2"] = hits / N_NULL
    rec["null_median_orbit_size"] = float(np.median(sizes))
    if rec["exact2"]:
        rec["share2"] = 1.0
        # exploratory: fewest nearest shells of pair couplings that still single out the orbit
        for m in range(1, len(pair_orbits) + 1):
            if exact.exposure_margin(Phi[:, :m], mask)[0] > 1e-7:
                rec["min_shells"] = m
                rec["min_shell_distance"] = rec["pair_orbit_distances"][m - 1]
                break
    else:
        H, _ = exact.maxent_entropy_bits(Phi, Phi[mask].mean(axis=0))
        rec["share2"] = float((n - H) / rec["total_bits"])
    return rec


if __name__ == "__main__":
    files = sorted((ROOT / "data" / "magndata_probe").glob("*.mcif"),
                   key=lambda p: tuple(int(x) for x in p.stem.split(".")))
    rows = []
    for f in files:
        r = analyse(f)
        rows.append(r)
        print(r["id"], r["status"], r.get("formula"), "n=", r.get("n_mag"), "|O|=", r.get("orbit_size"),
              "exact2=", r.get("exact2"), "shells=", r.get("min_shells"), "afm=", r.get("nn_afm_recovered"), "null=", r.get("null_frac_exact2"), r.get("pattern", ""),
              r.get("error", ""), flush=True)
    out = ROOT / "results" / "t0"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(params=dict(MOMENT_MIN=MOMENT_MIN, COLLINEAR_TOL=COLLINEAR_TOL, N_MAX=N_MAX, SYMPREC=SYMPREC),
                   rows=rows), open(out / "magndata_probe.json", "w"), indent=1)
