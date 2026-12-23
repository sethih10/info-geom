"""T2-1b: MACE-MPA-0 static energies for the OQMD structures matched by t2_oqmd_prep.py
and for the one-atom fcc and bcc pure elements.

    sbatch experiments/t2_oqmd_mace.sbatch

Writes results/t2/oqmd_mace.npz (name, energy per atom, kind, element, lattice, OQMD formation energy).
"""
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import spglib
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prep", ROOT / "experiments" / "t2_ba10_prep.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def main():
    from ase import Atoms
    from mace.calculators import mace_mp
    t0 = time.time()
    want = set(pd.read_parquet(ROOT / "data/oqmd_lattice.parquet").oqmd_name)
    cols = ["formation_energy", "cell", "positions", "atomic_numbers", "nsites", "nelements", "names"]
    d = pd.concat([pq.read_table(f, columns=cols, filters=[("nelements", "<=", 2), ("nsites", "<=", 4)]).to_pandas()
                   for f in sorted((ROOT / "data/oqmd_jarvis/co").glob("*.parquet"))], ignore_index=True)
    d["name"] = d.names.map(lambda x: x[0])
    d = d[d.name.isin(want) | ((d.nelements.astype(int) == 1) & (d.nsites.astype(int) == 1))].drop_duplicates("name")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    calc = mace_mp(model=str(ROOT / "data/mace/mace-mpa-0-medium.model"), device=dev, default_dtype="float64")
    out = {k: [] for k in ("name", "energy", "kind", "element", "lattice", "e_f")}
    part = ROOT / "results/t2/oqmd_mace_partial.npz"          # resume after a time limit
    if part.exists():
        old = np.load(part)
        out = {k: old[k].tolist() for k in out}
    done = set(out["name"])
    skipped = set()
    for i, r in enumerate(d.itertuples()):
        if r.name in done:
            continue
        if time.time() - t0 > 780:                            # leave time to save inside a 15-minute job
            np.savez(part, **{k: np.array(v) for k, v in out.items()})
            print("time limit near: saved", len(out["name"]), "structures; submit again to continue", flush=True)
            return
        cell, pos = prep.arr(r.cell), prep.arr(r.positions)
        z = [int(v) for v in r.atomic_numbers]
        kind, lat = "binary", ""
        if len(set(z)) == 1:
            frac = np.linalg.solve(cell.T, pos.T).T
            ds = spglib.get_symmetry_dataset((cell, frac, z), symprec=1e-2)
            sg = int(ds.number) if ds is not None else 0
            if sg not in (225, 229):
                continue
            kind, lat = "pure", "fcc" if sg == 225 else "bcc"
        at = Atoms(numbers=z, cell=cell, positions=pos, pbc=True)
        at.calc = calc
        try:
            e = at.get_potential_energy() / len(z)
        except Exception as err:                     # element outside the model, or a broken cell
            e = np.nan
        out["name"].append(r.name); out["energy"].append(e); out["kind"].append(kind)
        out["element"].append(at.get_chemical_symbols()[0] if kind == "pure" else ""); out["lattice"].append(lat)
        out["e_f"].append(float(r.formation_energy))
        if i % 2000 == 0:
            print(i, len(d), round(time.time() - t0), flush=True)
    np.savez(ROOT / "results/t2/oqmd_mace.npz", **{k: np.array(v) for k, v in out.items()})
    print("done", len(out["name"]), "structures,", int(np.isnan(out["energy"]).sum()), "failed,", round(time.time() - t0), "s", dev)


if __name__ == "__main__":
    main()
