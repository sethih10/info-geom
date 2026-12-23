"""T0-i step 1: GEOM-Drugs molecule list -> heavy-atom skeletons, elements, automorphism counts, split.

Run:  python -I experiments/t0_geom_prep.py          (about 10 minutes on 8 processes, login node, no GPU)
Input:  data/geom_drugs/allconfs_counts.csv  (one row per molecule: SMILES, number of conformers).
        Source recorded in results/t0/geom_prep_stats.json. The file is parsed as CSV text; nothing in it is executed.
Output: data/geom_drugs_prep.pt (one record per kept molecule), results/t0/geom_prep_stats.json.

Per molecule:
  el      atomic numbers of the heavy atoms (Z != 1) of the largest fragment, in SMILES order
  edges   bonds among them (no bond orders, no charges)
  skel / lab   networkx weisfeiler_lehman_graph_hash (iterations=5, digest_size=16) without / with elements
  skel_x / lab_x   hash of an EXACT canonical form (BLISS canonical labelling) without / with elements
  aut_skel, aut_lab   EXACT sizes of the automorphism groups of the skeleton without / with elements (BLISS, through
                      igraph; group sizes come from the stabiliser chain, nothing is enumerated, so no cap is needed)
  orbit   aut_skel // aut_lab = number of distinct ways of placing the same elements on the skeleton
  mixed   the cheaper equivalent test: some orbit of Aut(skeleton) on the atoms (from the BLISS generators) holds two
          different elements.  mixed == (orbit > 1) is asserted for every molecule.
  split   by skeleton hash, sha256("0:" + skel) mod 10: 0..7 train, 8 val, 9 test (same rule as t0_qm9_prep.py)
"""
import csv, hashlib, json, pathlib, random, sys, time, warnings
from collections import Counter
from multiprocessing import Pool

warnings.filterwarnings("ignore")
import igraph as ig
import networkx as nx
import numpy as np
import torch
from networkx.algorithms.isomorphism import GraphMatcher
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "geom_drugs" / "allconfs_counts.csv"
SOURCE = dict(
    url="https://huggingface.co/datasets/raulsofia/geom_drugs/resolve/main/allconfs/allconfs_counts.csv",
    repo_commit="1adf960ee0bf106109d17f0fba162075328c9ef4",
    bytes=58920343, sha256="3f301749a32fe451ce1ff8d8b364a12eac96e2e6a3c0902a9c47cd6ce078d73f",
    downloaded_utc="2026-12-21T07:37Z",
    licence_stated_by_mirror="cc-by-4.0 (dataset card of the mirror)",
    licence_of_original="CC0 1.0 (Harvard Dataverse record doi:10.7910/DVN/JNGTDF, version 4.0, read through the Dataverse API)",
    note="Third-party mirror of GEOM-Drugs ('GEOM-Drugs (Mirror)'), SMILES and conformer counts only. The original record "
         "has no stand-alone molecule list: the smallest original file holding the drugs list is rdkit_folder.tar.gz "
         "(50,137,579,520 bytes). A second file of the mirror, 5confs/5confs_counts.csv (58,665,345 bytes), was also "
         "downloaded and is used only to check that both list the same SMILES.",
)
CHECK_CAP = 20000      # cap of the networkx enumeration used ONLY in the cross-check on a random sample
CHECK_N = 2000


def split_of(h):
    u = int(hashlib.sha256(("0:" + h).encode()).hexdigest(), 16) % 10
    return "train" if u < 8 else ("val" if u == 8 else "test")


def orbits_from_generators(n, gens):
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for g in gens:
        for i, j in enumerate(g):
            a, b = find(i), find(j)
            if a != b:
                parent[a] = b
    return [find(i) for i in range(n)]


def canon_key(g, colors):
    """Hash of an exact canonical form of the (coloured) graph."""
    lab = g.canonical_permutation(color=colors)              # igraph 1.0: lab[new] = old (checked empirically, see
    perm = [0] * g.vcount()                                  # relabelling_check in the main block)
    for nw, od in enumerate(lab):
        perm[od] = nw                                        # perm[old] = new
    edges = sorted(tuple(sorted((perm[a], perm[b]))) for a, b in g.get_edgelist())
    col = [0] * g.vcount()
    for old, new in enumerate(perm):
        col[new] = colors[old]
    return hashlib.sha256(repr((g.vcount(), col, edges)).encode()).hexdigest()[:32]


def one(args):
    idx, smi = args
    try:
        mol = Chem.MolFromSmiles(smi)
    except Exception:
        mol = None
    if mol is None:
        return dict(mol=idx, fail="parse")
    heavy_all = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    if not heavy_all:
        return dict(mol=idx, fail="no_heavy_atom")
    hs = set(heavy_all)
    H = nx.Graph()
    H.add_nodes_from(heavy_all)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if i in hs and j in hs:
            H.add_edge(i, j)
    comps = sorted(nx.connected_components(H), key=lambda c: (-len(c), min(c)))
    keep = sorted(comps[0])                                  # largest fragment, heavy atoms in SMILES order
    new = {i: k for k, i in enumerate(keep)}
    el = [mol.GetAtomWithIdx(i).GetAtomicNum() for i in keep]
    edges = sorted(tuple(sorted((new[i], new[j]))) for i, j in H.subgraph(keep).edges)
    n = len(keep)
    G = nx.Graph()
    for k in range(n):
        G.add_node(k, el=str(el[k]))
    G.add_edges_from(edges)
    g = ig.Graph(n=n, edges=edges)
    zero = [0] * n
    aut_s = int(g.count_automorphisms(color=zero))
    aut_l = int(g.count_automorphisms(color=el))
    orb = orbits_from_generators(n, g.automorphism_group(color=zero))
    per = {}
    for o, e in zip(orb, el):
        per.setdefault(o, set()).add(e)
    mixed = any(len(v) > 1 for v in per.values())
    return dict(mol=idx, el=el, edges=edges, n_frag=len(comps), n_frag_rdkit=len(Chem.GetMolFrags(mol)),
                skel=nx.weisfeiler_lehman_graph_hash(G, iterations=5, digest_size=16),
                lab=nx.weisfeiler_lehman_graph_hash(G, node_attr="el", iterations=5, digest_size=16),
                skel_x=canon_key(g, zero), lab_x=canon_key(g, el),
                aut_skel=aut_s, aut_lab=aut_l, n_vertex_orbits=len(set(orb)), mixed=mixed)


def nx_check(r):
    """Cross-check of the BLISS counts by direct enumeration (networkx VF2), capped."""
    G = nx.Graph()
    for k, e in enumerate(r["el"]):
        G.add_node(k, el=e)
    G.add_edges_from(r["edges"])
    out = []
    for nm in (None, lambda a, b: a["el"] == b["el"]):
        c = 0
        for _ in GraphMatcher(G, G, node_match=nm).isomorphisms_iter():
            c += 1
            if c > CHECK_CAP:
                break
        out.append(c)
    return out


def dist(x):
    v, c = np.unique(np.asarray(x), return_counts=True)
    return {int(a): int(b) for a, b in zip(v, c)}


if __name__ == "__main__":
    t0 = time.time()
    rows = []
    with open(SRC, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        for row in rd:
            rows.append(row[0])
    with open(SRC.parent / "5confs_counts.csv", newline="") as f:
        rd = csv.reader(f)
        next(rd)
        other = [row[0] for row in rd]
    print("rows", len(rows), "header", header, "distinct SMILES strings", len(set(rows)),
          "| same SMILES set as 5confs_counts.csv:", set(rows) == set(other), flush=True)
    with Pool(8) as pool:
        out = pool.map(one, list(enumerate(rows)), chunksize=1000)
    print("parsed in %.0f s" % (time.time() - t0), flush=True)
    fails = Counter(r["fail"] for r in out if "fail" in r)
    recs = [r for r in out if "fail" not in r]
    for r in recs:
        r["split"] = split_of(r["skel"])
        r["orbit"] = r["aut_skel"] // r["aut_lab"]
        assert r["aut_skel"] % r["aut_lab"] == 0
        assert r["mixed"] == (r["orbit"] > 1), r["mol"]
    # cross-check against direct enumeration on a random sample
    rng = random.Random(0)
    sample = rng.sample(recs, CHECK_N)
    with Pool(8) as pool:
        chk = pool.map(nx_check, sample, chunksize=20)
    capped = sum(1 for (a, b) in chk if a > CHECK_CAP)
    agree = sum(1 for r, (a, b) in zip(sample, chk) if a <= CHECK_CAP and a == r["aut_skel"] and b == r["aut_lab"])
    print("cross-check: sample", CHECK_N, "hit the enumeration cap", capped, "agree", agree, "of", CHECK_N - capped,
          "(%.0f s)" % (time.time() - t0), flush=True)
    # check of the exact canonical keys: (i) unchanged when the atoms are renumbered at random; (ii) two molecules with
    # the same Weisfeiler-Lehman skeleton hash but different exact keys are not isomorphic according to networkx
    relabel_bad = 0
    for r in rng.sample(recs, 3000):
        nn_ = len(r["el"])
        p = list(range(nn_))
        rng.shuffle(p)
        g = ig.Graph(n=nn_, edges=[(p[a], p[b]) for a, b in r["edges"]])
        el = [0] * nn_
        for o, k in enumerate(p):
            el[k] = r["el"][o]
        relabel_bad += (canon_key(g, [0] * nn_) != r["skel_x"]) + (canon_key(g, el) != r["lab_x"])
    by = {}
    for r in recs:
        by.setdefault(r["skel"], {}).setdefault(r["skel_x"], r)
    coll = [list(v.values()) for v in by.values() if len(v) > 1]
    coll_iso = 0
    for grp in coll:
        A, B = nx.Graph(), nx.Graph()
        A.add_nodes_from(range(len(grp[0]["el"]))); A.add_edges_from(grp[0]["edges"])
        B.add_nodes_from(range(len(grp[1]["el"]))); B.add_edges_from(grp[1]["edges"])
        coll_iso += bool(nx.is_isomorphic(A, B))
    print("canonical key: mismatches after random renumbering", relabel_bad, "of 6000 | WL hashes holding more than one "
          "exact skeleton:", len(coll), "of which the first two are isomorphic (networkx):", coll_iso, flush=True)
    torch.save(recs, ROOT / "data" / "geom_drugs_prep.pt")

    n = len(recs)
    nh = np.array([len(r["el"]) for r in recs])
    orbit_gt1 = np.array([r["orbit"] > 1 for r in recs])
    sym = np.array([r["aut_skel"] > 1 for r in recs])
    log2orb = np.array([float(np.log2(float(r["orbit"]))) for r in recs])
    els = Counter(e for r in recs for e in r["el"])
    q = np.percentile(nh, [0, 5, 25, 50, 75, 95, 100]).tolist()
    stats = dict(
        experiment="T0-i GEOM-Drugs preparation", source=SOURCE,
        rows_in_file=len(rows), distinct_smiles_strings=len(set(rows)),
        same_smiles_set_as_5confs_file=bool(set(rows) == set(other)),
        dropped=dict(fails), molecules=n,
        multi_fragment_heavy_graph=int(sum(r["n_frag"] > 1 for r in recs)),
        multi_fragment_rdkit=int(sum(r["n_frag_rdkit"] > 1 for r in recs)),
        skeletons_wl=len({r["skel"] for r in recs}), skeletons_exact=len({r["skel_x"] for r in recs}),
        unique_skeleton_element_pairs_wl=len({(r["skel"], r["lab"]) for r in recs}),
        unique_skeleton_element_pairs_exact=len({r["lab_x"] for r in recs}),
        split_molecules={s: int(sum(r["split"] == s for r in recs)) for s in ("train", "val", "test")},
        heavy_atoms=dict(mean=float(nh.mean()), sd=float(nh.std()), percentiles_0_5_25_50_75_95_100=q,
                         histogram=dist(nh)),
        element_counts={Chem.GetPeriodicTable().GetElementSymbol(int(z)): int(c) for z, c in sorted(els.items(), key=lambda t: -t[1])},
        molecules_per_element={Chem.GetPeriodicTable().GetElementSymbol(int(z)): int(sum(z in r["el"] for r in recs)) for z in sorted(els)},
        share_symmetric_skeleton=float(sym.mean()), n_symmetric_skeleton=int(sym.sum()),
        share_orbit_gt_1=float(orbit_gt1.mean()), n_orbit_gt_1=int(orbit_gt1.sum()),
        share_orbit_gt_1_among_symmetric_skeletons=float(orbit_gt1[sym].mean()),
        mean_log2_orbit=float(log2orb.mean()), mean_log2_orbit_given_orbit_gt_1=float(log2orb[orbit_gt1].mean()),
        orbit_size_histogram_top={str(k): int(v) for k, v in Counter(int(r["orbit"]) for r in recs).most_common(15)},
        max_aut_skeleton=str(max(r["aut_skel"] for r in recs)),
        n_aut_skeleton_above_100000=int(sum(r["aut_skel"] > 100000 for r in recs)),
        symmetry_method="Exact |Aut(skeleton)| and |Aut(skeleton with elements)| from BLISS (igraph %s count_automorphisms, "
                        "group size from the search tree, no enumeration, no cap). orbit = ratio. Equivalent test also run "
                        "for every molecule: vertex orbits of Aut(skeleton) from the BLISS generators (union-find); the "
                        "assignment breaks symmetry iff one orbit holds two different elements; it agreed with orbit > 1 "
                        "for every molecule (asserted)." % ig.__version__,
        canonical_key_check=dict(random_renumbering_mismatches=relabel_bad, of=6000,
                                 wl_skeleton_hashes_with_more_than_one_exact_skeleton=len(coll),
                                 of_which_isomorphic_by_networkx=coll_iso),
        cross_check_networkx=dict(sample=CHECK_N, enumeration_cap=CHECK_CAP, hit_cap=capped, compared=CHECK_N - capped,
                                  agree_both_counts=agree),
        seconds=time.time() - t0,
    )
    (ROOT / "results" / "t0" / "geom_prep_stats.json").write_text(json.dumps(stats, indent=1))
    for k, v in stats.items():
        if k not in ("source",):
            print(k, ":", v if k != "heavy_atoms" else {a: b for a, b in v.items() if a != "histogram"})
    print("heavy-atom histogram", stats["heavy_atoms"]["histogram"])
