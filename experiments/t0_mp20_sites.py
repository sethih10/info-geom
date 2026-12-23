"""T0-e step 1: turn MP-20 (the standard crystal-generation benchmark) into
"elements on the distinct sites of a structure type".

For each structure: space group and Wyckoff orbits from spglib; the distinct sites are the
Wyckoff orbits; the structure type is (space group, Wyckoff letters with multiplicities).
Run: python -I experiments/t0_mp20_sites.py     (about 3 minutes on 8 processes)
"""
import csv, json, pathlib, sys, warnings
from multiprocessing import Pool
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
csv.field_size_limit(10 ** 9)
SYMPREC = 0.1


def one(args):
    split, mid, formula, cif = args
    import spglib
    from pymatgen.core import Structure
    try:
        st = Structure.from_str(cif, fmt="cif")
        ds = spglib.get_symmetry_dataset((st.lattice.matrix, st.frac_coords, [s.specie.Z for s in st]), symprec=SYMPREC)
        orbits = {}
        for i, rep in enumerate(ds.equivalent_atoms):
            o = orbits.setdefault(int(rep), dict(letter=ds.wyckoffs[i], element=st[i].specie.symbol, mult=0))
            o["mult"] += 1
        sites = sorted(orbits.values(), key=lambda o: (o["letter"], o["mult"], o["element"]))
        return dict(split=split, id=mid, formula=formula, sg=int(ds.number), n_atoms=len(st),
                    letters=[o["letter"] for o in sites], mult=[o["mult"] for o in sites],
                    elements=[o["element"] for o in sites])
    except Exception as e:
        return dict(split=split, id=mid, formula=formula, error=f"{type(e).__name__}: {str(e)[:80]}")


if __name__ == "__main__":
    jobs = []
    for split in ("train", "val", "test"):
        with open(ROOT / "data" / "mp_20" / f"{split}.csv", newline="") as fh:
            for row in csv.DictReader(fh):
                jobs.append((split, row["material_id"], row["pretty_formula"], row["cif"]))
    with Pool(8) as pool:
        rows = pool.map(one, jobs, chunksize=200)
    out = ROOT / "results" / "t0" / "mp20_sites.jsonl"
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print("structures", len(rows), "errors", sum("error" in r for r in rows))
