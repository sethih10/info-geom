"""T2-1b, step 1: find OQMD binary compounds that are decorations of the fcc or bcc lattice.

    python experiments/t2_oqmd_prep.py

Templates: every fcc and bcc derivative structure with at most 4 atoms, taken from BA10-18
(the AgCu set). OQMD entries (ColabFit copy "JARVIS_OQMD_no_CFID", Hugging Face revision
625886d1cb) with one or two elements and at most 4 atoms are matched to them.
Writes data/oqmd_lattice.parquet and results/t2/oqmd_prep.json. No model is fitted here.
"""
import importlib.util
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import spglib
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Element, Structure

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("prep", ROOT / "experiments" / "t2_ba10_prep.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)
arr = prep.arr


def sg_number(cell, frac, numbers, symprec=1e-2):
    ds = spglib.get_symmetry_dataset((cell, frac, numbers), symprec=symprec)
    return int(ds.number) if ds is not None else 0


def correlations(struct, a_symbol, n_shell=3):
    """Per-atom pair correlations <s_i s_j> for the first shells of the parent lattice (s = +1 for A),
    and the triplet correlation on the most compact triangle (two shortest shells)."""
    s = np.array([1.0 if sp.symbol == a_symbol else -1.0 for sp in struct.species])
    d0 = min(nb.nn_distance for nb in struct.get_neighbors(struct[0], 10.0))
    nbs = struct.get_all_neighbors(d0 * 2.05)
    dists = sorted({round(nb.nn_distance / d0, 3) for site in nbs for nb in site})[:n_shell]
    out = {"x": float((s > 0).mean())}
    for k, dk in enumerate(dists):
        v = [s[i] * s[nb.index] for i, site in enumerate(nbs) for nb in site if abs(nb.nn_distance / d0 - dk) < 2e-3]
        out[f"pi{k + 1}"] = float(np.mean(v))
        out[f"z{k + 1}"] = len(v) / len(s)
    # compact triangles: i-j and i-k nearest neighbours, j-k within the second shell
    tri = []
    for i, site in enumerate(nbs):
        nn = [nb for nb in site if abs(nb.nn_distance / d0 - 1) < 2e-3]
        for p in range(len(nn)):
            for q in range(p + 1, len(nn)):
                djk = np.linalg.norm(nn[p].coords - nn[q].coords) / d0
                if djk < dists[1] + 2e-3:
                    tri.append(s[i] * s[nn[p].index] * s[nn[q].index])
    out["tri"] = float(np.mean(tri))
    return out


def templates():
    d = prep.load()
    d = d[(d.system == "AgCu") & (d.nsites.astype(int) <= 4)]
    out = []
    for r in d.itertuples():
        lat = prep.lattice_type(r.cell, r.positions)
        if lat not in ("fcc", "bcc"):
            continue
        cell, pos = arr(r.cell), arr(r.positions)
        z = [int(v) for v in r.atomic_numbers]
        if len(set(z)) < 2:
            continue
        st = Structure(cell, [Element.from_Z(v) for v in z], pos, coords_are_cartesian=True)
        frac = st.frac_coords
        f = correlations(st, "Ag")
        counts = tuple(sorted([z.count(v) for v in set(z)]))
        out.append({"name": r.name, "lattice": lat, "struct": st, "sg": sg_number(cell, frac, z),
                    "nsites": len(z), "counts": counts, **f})
    return out


def main():
    t0 = time.time()
    tpl = templates()
    bucket = defaultdict(list)
    for t in tpl:
        bucket[(t["sg"], t["nsites"], t["counts"])].append(t)
    print(f"{len(tpl)} templates in {len(bucket)} buckets", {l: sum(t['lattice'] == l for t in tpl) for l in ('fcc', 'bcc')}, flush=True)

    cols = ["formation_energy", "cell", "positions", "atomic_numbers", "nsites", "nelements", "names"]
    frames = []
    for f in sorted((ROOT / "data/oqmd_jarvis/co").glob("*.parquet")):
        d = pq.read_table(f, columns=cols, filters=[("nelements", "<=", 2), ("nsites", "<=", 4)]).to_pandas()
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["formation_energy"] = d.formation_energy.astype(float)
    print(f"{len(d)} OQMD entries with <= 2 elements and <= 4 atoms", flush=True)

    sm = StructureMatcher(ltol=0.3, stol=0.3, angle_tol=10, primitive_cell=True, scale=True)
    pure, rows, n_bin, n_bucket = {}, [], 0, 0
    for r in d.itertuples():
        cell, pos = arr(r.cell), arr(r.positions)
        z = [int(v) for v in r.atomic_numbers]
        try:
            frac = np.linalg.solve(cell.T, pos.T).T
            sg = sg_number(cell, frac, z)
        except Exception:
            continue
        els = sorted(set(z))
        if len(els) == 1:
            if len(z) == 1 and sg in (225, 229):
                key = (Element.from_Z(els[0]).symbol, "fcc" if sg == 225 else "bcc")
                pure[key] = min(pure.get(key, np.inf), r.formation_energy)
            continue
        n_bin += 1
        counts = tuple(sorted([z.count(v) for v in els]))
        cands = bucket.get((sg, len(z), counts))
        if not cands:
            continue
        n_bucket += 1
        st = Structure(cell, [Element.from_Z(v) for v in z], pos, coords_are_cartesian=True)
        for t in cands:
            maps = sm.get_all_anonymous_mappings(t["struct"], st)
            if not maps:
                continue
            for mp in maps:                         # template element -> entry element; one row per valid labelling
                a = mp[Element("Ag")].symbol if Element("Ag") in mp else str(mp.get("Ag"))
                b = [e.symbol for e in st.composition.elements if e.symbol != a][0]
                rows.append({"oqmd_name": r.names[0], "template": t["name"], "lattice": t["lattice"],
                             "el_plus": a, "el_minus": b, "nsites": len(z), "e_f": r.formation_energy,
                             **{k: t[k] for k in ("x", "pi1", "pi2", "pi3", "tri")}})
    out = pd.DataFrame(rows)
    # one row per (elements, template, labelling): lowest energy among duplicates
    out = out.sort_values("e_f").drop_duplicates(["template", "el_plus", "el_minus"]).reset_index(drop=True)
    out["e_pure_plus"] = [pure.get((a, l), np.nan) for a, l in zip(out.el_plus, out.lattice)]
    out["e_pure_minus"] = [pure.get((b, l), np.nan) for b, l in zip(out.el_minus, out.lattice)]
    out["e_mix"] = out.e_f - out.x * out.e_pure_plus - (1 - out.x) * out.e_pure_minus
    out["system"] = ["-".join(sorted([a, b])) for a, b in zip(out.el_plus, out.el_minus)]
    out.to_parquet(ROOT / "data/oqmd_lattice.parquet")
    ok = out.dropna(subset=["e_mix"])
    per = ok.groupby(["system", "lattice"]).template.nunique()
    info = {"n_templates": len(tpl), "n_entries_small": int(len(d)), "n_binary_small": n_bin,
            "n_binary_in_a_template_bucket": n_bucket, "n_rows": int(len(out)), "n_rows_with_pure": int(len(ok)),
            "n_systems": int(ok.system.nunique()), "n_pure_fcc": sum(k[1] == "fcc" for k in pure),
            "n_pure_bcc": sum(k[1] == "bcc" for k in pure),
            "templates_matched": ok.groupby(["lattice", "template"]).size().sort_values(ascending=False).head(40).to_dict().__repr__(),
            "structures_per_system_lattice": per.value_counts().sort_index().to_dict(),
            "seconds": round(time.time() - t0, 1)}
    (ROOT / "results/t2/oqmd_prep.json").write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    main()
