"""T2-0, step 1: map every decoration of an 8-site cell to its DFT energy in BA10-18.

    python experiments/t2_ba10_prep.py            # all 30 system-lattices
    python experiments/t2_ba10_prep.py --only AlNi

Reads data/ba10/co/co_0.parquet (ColabFit BA10-18, Hugging Face revision 1219da54).
Writes data/ba10_cells.npz (one group of arrays per system-lattice) and results/t2/ba10_prep.json.
Rules: notes/PREREG.md, section T2-0. No model is fitted here.

Convention: site variable 1 = first element of the system name in alphabetical order (A),
0 = the other (B); decoration index = sum_i s_i 2^i as in mbo.exact.all_states.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import spglib
from pymatgen.analysis.structure_matcher import SpeciesComparator, StructureMatcher
from pymatgen.core import Element, Lattice, Structure

ROOT = Path(__file__).resolve().parents[1]
SG = {225: "fcc", 229: "bcc", 194: "hcp"}
MULT = {"fcc": (2, 2, 2), "bcc": (2, 2, 2), "hcp": (2, 2, 1)}


def load():
    cols = ["configuration_id", "names", "cell", "positions", "atomic_numbers", "energy", "nsites"]
    d = pq.read_table(ROOT / "data/ba10/co/co_0.parquet", columns=cols).to_pandas()
    d = d.drop_duplicates("configuration_id").reset_index(drop=True)
    d["name"] = d.names.map(lambda x: x[0])
    d["system"] = d.name.map(lambda s: s.split("-")[0])
    return d


def arr(x):
    """Parquet gives nested object arrays; make a plain float matrix."""
    return np.array([list(r) for r in x], dtype=float)


def lattice_type(cell, pos):
    """Space group of the structure with all atoms made identical."""
    cell, pos = arr(cell), arr(pos)
    frac = np.linalg.solve(cell.T, pos.T).T
    ds = spglib.get_symmetry_dataset((cell, frac, [1] * len(pos)), symprec=1e-3)
    return SG.get(int(ds.number), f"sg{int(ds.number)}")


def site_perms(struct):
    """Space-group operations of the undecorated supercell as permutations of its sites."""
    lat, frac = struct.lattice.matrix, struct.frac_coords
    sym = spglib.get_symmetry((lat, frac, [1] * len(frac)), symprec=1e-3)
    perms = set()
    for R, t in zip(sym["rotations"], sym["translations"]):
        new = frac @ R.T + t
        d = new[:, None, :] - frac[None, :, :]
        d -= np.round(d)
        p = np.argmin(np.abs(d).sum(-1), axis=1)
        assert np.abs(d[np.arange(len(p)), p]).max() < 1e-3 and len(set(p)) == len(p)
        perms.add(tuple(int(x) for x in p))
    return np.array(sorted(perms))


def orbits_of_decorations(n, perms):
    """orbit id for each of the 2^n decorations, and one representative per orbit."""
    idx = np.arange(2 ** n)
    bits = (idx[:, None] >> np.arange(n)) & 1          # bits[s, i] = s_i
    canon = idx.copy()
    for p in perms:                                    # (g.s)[p[i]] = s[i]
        img = np.zeros_like(bits)
        img[:, p] = bits
        canon = np.minimum(canon, (img << np.arange(n)).sum(1))
    reps, orbit = np.unique(canon, return_inverse=True)
    return orbit, reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    t0 = time.time()
    d = load()
    d["lat"] = [lattice_type(c, p) for c, p in zip(d.cell, d.positions)]
    report = {"n_configurations": int(len(d)), "lattice_counts": d.groupby(["system", "lat"]).size().unstack().to_dict(),
              "cells": {}}
    pure_rows = {}
    for _, r in d.iterrows():
        z = {int(x) for x in r.atomic_numbers}
        if len(z) == 1:
            k = (r.lat, Element.from_Z(z.pop()).symbol)
            if k not in pure_rows or r.nsites < pure_rows[k].nsites:
                pure_rows[k] = r
    report["pure_references"] = {f"{k[1]}_{k[0]}": str(v["name"]) for k, v in sorted(pure_rows.items())}
    sm = StructureMatcher(ltol=0.1, stol=0.1, angle_tol=2, primitive_cell=True, scale=True,
                          attempt_supercell=False, comparator=SpeciesComparator())
    out = {}
    for system in sorted(d.system.unique()):
        if a.only and system != a.only:
            continue
        sub = d[d.system == system]
        zs = sorted({int(z) for zz in sub.atomic_numbers for z in zz})
        syms = sorted(Element.from_Z(z).symbol for z in zs)        # alphabetical: A, B
        A, B = syms
        zA = Element(A).Z
        for lat in ("fcc", "bcc", "hcp"):
            key = f"{system}_{lat}"
            s2 = sub[sub.lat == lat]
            # The data set stores each pure crystal once, under one system's name (identical
            # configurations are de-duplicated), so pure references are looked up by element.
            extra = [pure_rows[(lat, el)] for el in (A, B)
                     if (lat, el) in pure_rows and pure_rows[(lat, el)].name not in set(s2.index)]
            if extra:
                s2 = pd.concat([s2, pd.DataFrame(extra)])
            rec = {"A": A, "B": B, "n_dataset": int(len(s2)), "pure_borrowed": [str(r["name"]) for r in extra]}
            structs, nA = [], []
            for _, r in s2.iterrows():
                sp = [Element.from_Z(int(z)).symbol for z in r.atomic_numbers]
                structs.append(Structure(Lattice(arr(r.cell)), sp, arr(r.positions), coords_are_cartesian=True))
                nA.append(sum(int(z) == zA for z in r.atomic_numbers))
            nA, ns = np.array(nA), s2.nsites.to_numpy()
            e_atom = s2.energy.to_numpy() / ns
            pure = {}
            for el, cnt in ((A, ns), (B, 0 * ns)):
                m = np.where(nA == cnt)[0]
                rec[f"n_pure_{el}"] = int(len(m))
                if len(m):
                    pure[el] = int(m[np.argmin(ns[m])])
            if len(pure) < 2:
                rec["status"] = "dropped: a pure crystal is missing"
                report["cells"][key] = rec
                continue
            parent = structs[pure[A]].copy()
            parent.make_supercell(MULT[lat])
            n = len(parent)
            assert n == 8, n
            perms = site_perms(parent)
            orbit, reps = orbits_of_decorations(n, perms)
            # minimum-image distances in units of the nearest-neighbour distance
            dm = parent.distance_matrix
            dm = dm / dm[dm > 1e-6].min()
            e_f = np.full(2 ** n, np.nan)
            matched, problems = {}, []
            for o, rep in enumerate(reps):
                bits = (rep >> np.arange(n)) & 1
                k = int(bits.sum())
                s = Structure(parent.lattice, [A if b else B for b in bits], parent.frac_coords)
                cand = np.where((nA * n == k * ns) & (n % ns == 0))[0]
                hits = [int(c) for c in cand if sm.fit(s, structs[c])]
                if len(hits) != 1:
                    problems.append({"orbit": o, "rep": int(rep), "n_hits": len(hits)})
                    continue
                c = hits[0]
                if c in matched:
                    problems.append({"orbit": o, "rep": int(rep), "same_entry_as_orbit": matched[c]})
                    continue
                matched[c] = o
                ef_atom = e_atom[c] - (k / n) * e_atom[pure[A]] - (1 - k / n) * e_atom[pure[B]]
                e_f[orbit == o] = n * ef_atom
            rec.update({"n_sites": n, "group_order": int(len(perms)), "n_orbits": int(len(reps)),
                        "n_matched": len(matched), "problems": problems,
                        "status": "ok" if not problems else "dropped: matching failed"})
            report["cells"][key] = rec
            if not problems:
                out[f"{key}/perms"] = perms
                out[f"{key}/orbit"] = orbit
                out[f"{key}/e_f"] = e_f                      # eV per 8-site cell
                out[f"{key}/dist"] = dm
                out[f"{key}/entry"] = np.array([s2.name.iloc[c] for c in sorted(matched, key=matched.get)])
            print(key, rec["status"], rec.get("n_orbits"), rec.get("group_order"), f"{time.time() - t0:.0f}s", flush=True)
    report["n_ok"] = sum(r["status"] == "ok" for r in report["cells"].values())
    report["seconds"] = time.time() - t0
    (ROOT / "results/t2").mkdir(parents=True, exist_ok=True)
    tag = f"_{a.only}" if a.only else ""
    np.savez(ROOT / f"data/ba10_cells{tag}.npz", **out)
    json.dump(report, open(ROOT / f"results/t2/ba10_prep{tag}.json", "w"), indent=1, default=str)
    print("ok", report["n_ok"], "of", len(report["cells"]))


if __name__ == "__main__":
    main()
