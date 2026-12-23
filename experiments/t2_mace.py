"""T2-0, part M: energies from the pretrained model MACE-MPA-0 (rules: notes/PREREG.md, T2-0).

    python experiments/t2_mace.py --stage dataset   # every BA10-18 structure, at its own geometry
    python experiments/t2_mace.py --stage cells16   # 16-site fcc and bcc cells, all decorations
    python experiments/t2_mace.py --stage post      # CPU: teacher check, 8-site cells from MACE

Static energies, float64, no relaxation. Model file: data/mace/mace-mpa-0-medium.model.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import t2_ba10_prep as prep  # noqa: E402

MODEL = ROOT / "data/mace/mace-mpa-0-medium.model"
SYSTEMS = ["AgCu", "AlFe", "AlMg", "AlNi", "AlTi", "CoNi", "CuFe", "CuNi", "FeV", "NbNi"]


def calculator():
    import torch
    from mace.calculators import mace_mp
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return mace_mp(model=str(MODEL), device=dev, default_dtype="float64"), dev


def stage_dataset():
    from ase import Atoms
    d = prep.load()
    calc, dev = calculator()
    t0, e = time.time(), np.zeros(len(d))
    for i, r in enumerate(d.itertuples()):
        at = Atoms(numbers=[int(z) for z in r.atomic_numbers], cell=prep.arr(r.cell), positions=prep.arr(r.positions), pbc=True)
        at.calc = calc
        e[i] = at.get_potential_energy()
        if i % 2000 == 0:
            print(i, f"{time.time() - t0:.0f}s", flush=True)
    np.savez(ROOT / "results/t2/mace_ba10.npz", name=d.name.to_numpy().astype(str), energy=e,
             nsites=d.nsites.to_numpy(), dft_energy=d.energy.to_numpy())
    print("done", len(d), dev, f"{time.time() - t0:.0f}s")


def perms_of(atoms):
    import spglib
    frac = atoms.get_scaled_positions()
    sym = spglib.get_symmetry((np.asarray(atoms.cell), frac, [1] * len(atoms)), symprec=1e-3)
    perms = set()
    for R, t in zip(sym["rotations"], sym["translations"]):
        new = frac @ R.T + t
        dd = new[:, None, :] - frac[None, :, :]
        dd -= np.round(dd)
        p = np.argmin(np.abs(dd).sum(-1), axis=1)
        assert np.abs(dd[np.arange(len(p)), p]).max() < 1e-3 and len(set(p)) == len(p)
        perms.add(tuple(int(x) for x in p))
    return np.array(sorted(perms))


def stage_cells16():
    from ase.build import bulk
    from pymatgen.core import Element
    d = prep.load()
    d["lat"] = [prep.lattice_type(c, p) for c, p in zip(d.cell, d.positions)]
    vol = {}
    for r in d.itertuples():
        z = {int(x) for x in r.atomic_numbers}
        if len(z) == 1 and r.nsites == 1:
            vol[(r.lat, Element.from_Z(z.pop()).symbol)] = abs(np.linalg.det(prep.arr(r.cell)))
    calc, dev = calculator()
    out, meta, t0 = {}, {}, time.time()
    for system in SYSTEMS:
        zs = sorted({int(z) for zz in d[d.system == system].atomic_numbers for z in zz})
        A, B = sorted(Element.from_Z(z).symbol for z in zs)
        for lat, per_cell, rep in (("fcc", 4, (2, 2, 1)), ("bcc", 2, (2, 2, 2))):
            key = f"{system}_{lat}"
            aA, aB = (per_cell * vol[(lat, A)]) ** (1 / 3), (per_cell * vol[(lat, B)]) ** (1 / 3)
            base = bulk("Cu", lat, a=1.0, cubic=True).repeat(rep)
            n = len(base)
            perms = perms_of(base)
            orbit, reps = prep.orbits_of_decorations(n, perms)
            dm = base.get_all_distances(mic=True)
            dm = dm / dm[dm > 1e-6].min()
            e = np.zeros(len(reps))
            for o, r in enumerate(reps):
                bits = (r >> np.arange(n)) & 1
                x = bits.mean()
                at = base.copy()
                at.set_chemical_symbols([A if b else B for b in bits])
                at.set_cell(base.cell * (x * aA + (1 - x) * aB), scale_atoms=True)   # lattice parameter linear in composition
                at.calc = calc
                e[o] = at.get_potential_energy()
            eA, eB = e[orbit[2 ** n - 1]] / n, e[orbit[0]] / n
            nA = np.array([bin(int(r)).count("1") for r in reps])
            ef = e - nA * eA - (n - nA) * eB
            out[f"{key}/perms"], out[f"{key}/orbit"], out[f"{key}/e_f"], out[f"{key}/dist"] = perms, orbit, ef[orbit], dm
            meta[key] = {"A": A, "B": B, "a_A": aA, "a_B": aB, "n_sites": n, "group_order": int(len(perms)), "n_orbits": int(len(reps))}
            print(key, meta[key], f"{time.time() - t0:.0f}s", flush=True)
    np.savez(ROOT / "data/mace_cells16.npz", **out)
    json.dump({"device": dev, "seconds": time.time() - t0, "cells": meta}, open(ROOT / "results/t2/mace_cells16.json", "w"), indent=1)


def stage_post():
    from scipy.stats import spearmanr
    m = np.load(ROOT / "results/t2/mace_ba10.npz")
    e_m = dict(zip(m["name"], m["energy"] / m["nsites"]))
    e_d = dict(zip(m["name"], m["dft_energy"] / m["nsites"]))
    rep = json.load(open(ROOT / "results/t2/ba10_prep.json"))
    pure = rep["pure_references"]
    d = prep.load()
    d["lat"] = [prep.lattice_type(c, p) for c, p in zip(d.cell, d.positions)]
    from pymatgen.core import Element
    res, pooled = {}, []
    for system in SYSTEMS:
        sub = d[d.system == system]
        zs = sorted({int(z) for zz in sub.atomic_numbers for z in zz})
        A, B = sorted(Element.from_Z(z).symbol for z in zs)
        zA = Element(A).Z
        for lat in ("fcc", "bcc", "hcp"):
            s2 = sub[sub.lat == lat]
            x = np.array([np.mean([int(z) == zA for z in zz]) for zz in s2.atomic_numbers])
            keep = (x > 0) & (x < 1)
            names, x = s2.name.to_numpy()[keep], x[keep]
            f = {}
            for tag, e in (("dft", e_d), ("mace", e_m)):
                f[tag] = np.array([e[nm] for nm in names]) - x * e[pure[f"{A}_{lat}"]] - (1 - x) * e[pure[f"{B}_{lat}"]]
            err = 1000 * (f["mace"] - f["dft"])
            res[f"{system}_{lat}"] = {"n": int(len(x)), "mae_meV_atom": float(np.abs(err).mean()),
                                      "spearman": float(spearmanr(f["mace"], f["dft"]).statistic),
                                      "min_dft_meV_atom": float(1000 * f["dft"].min()), "min_mace_meV_atom": float(1000 * f["mace"].min()),
                                      "sign_of_lowest_agrees": bool((f["dft"].min() < 0) == (f["mace"].min() < 0)),
                                      "same_lowest_structure": bool(names[np.argmin(f["dft"])] == names[np.argmin(f["mace"])])}
            pooled.append(err)
    pooled = np.concatenate(pooled)
    v = list(res.values())
    summ = {"pooled_mae_meV_atom": float(np.abs(pooled).mean()), "n_structures": int(len(pooled)),
            "frac_spearman_ge_0.9": float(np.mean([r["spearman"] >= 0.9 for r in v])),
            "frac_sign_agrees": float(np.mean([r["sign_of_lowest_agrees"] for r in v])),
            "frac_same_lowest_structure": float(np.mean([r["same_lowest_structure"] for r in v]))}
    summ["adequate"] = bool(summ["pooled_mae_meV_atom"] <= 15 and summ["frac_spearman_ge_0.9"] >= 0.8 and summ["frac_sign_agrees"] >= 0.8)
    json.dump({"summary": summ, "cells": res}, open(ROOT / "results/t2/mace_teacher.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))
    # the same 8-site cells, with MACE energies in place of DFT
    z = np.load(ROOT / "data/ba10_cells.npz", allow_pickle=True)
    out = {}
    for key in sorted({k.split("/")[0] for k in z.files}):
        system, lat = key.split("_")
        A, B = rep["cells"][key]["A"], rep["cells"][key]["B"]
        orbit, entry, n = z[f"{key}/orbit"], z[f"{key}/entry"], 8
        reps = np.array([np.where(orbit == o)[0][0] for o in range(orbit.max() + 1)])
        xo = np.array([bin(int(r)).count("1") / n for r in reps])
        ef = n * (np.array([e_m[str(nm)] for nm in entry]) - xo * e_m[pure[f"{A}_{lat}"]] - (1 - xo) * e_m[pure[f"{B}_{lat}"]])
        out[f"{key}/perms"], out[f"{key}/orbit"], out[f"{key}/e_f"], out[f"{key}/dist"] = z[f"{key}/perms"], orbit, ef[orbit], z[f"{key}/dist"]
    np.savez(ROOT / "data/mace_cells8.npz", **out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["dataset", "cells16", "post"])
    a = ap.parse_args()
    {"dataset": stage_dataset, "cells16": stage_cells16, "post": stage_post}[a.stage]()
