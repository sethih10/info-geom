"""T0-g step 1: QM9 -> heavy-atom skeletons, element decorations, automorphism counts, split.
Run: python experiments/t0_qm9_prep.py      (about 5 minutes on 8 processes)
Output: data/qm9_prep.pt with one record per molecule and the skeleton-level split."""
import hashlib, pathlib, warnings
from multiprocessing import Pool
warnings.filterwarnings("ignore")
import networkx as nx
import numpy as np
import torch
from networkx.algorithms.isomorphism import GraphMatcher
from torch_geometric.datasets import QM9

ROOT = pathlib.Path(__file__).resolve().parents[1]


def one(args):
    z, edges = args
    heavy = [i for i, a in enumerate(z) if a != 1]
    new = {i: k for k, i in enumerate(heavy)}
    G = nx.Graph()
    for k, i in enumerate(heavy):
        G.add_node(k, el=str(z[i]))
    hcount = [0] * len(heavy)
    for i, j in edges:
        if i < j:
            if i in new and j in new:
                G.add_edge(new[i], new[j])
            elif i in new:
                hcount[new[i]] += 1
            elif j in new:
                hcount[new[j]] += 1
    aut_s = sum(1 for _ in GraphMatcher(G, G).isomorphisms_iter())
    aut_l = sum(1 for _ in GraphMatcher(G, G, node_match=lambda a, b: a["el"] == b["el"]).isomorphisms_iter())
    return dict(heavy=heavy, el=[z[i] for i in heavy], edges=sorted(tuple(sorted(e)) for e in G.edges),
                skel=nx.weisfeiler_lehman_graph_hash(G, iterations=5, digest_size=16),
                lab=nx.weisfeiler_lehman_graph_hash(G, node_attr="el", iterations=5, digest_size=16),
                aut_skel=aut_s, aut_lab=aut_l, connected=nx.is_connected(G) if len(G) else True, hcount=hcount)


if __name__ == "__main__":
    ds = QM9(str(ROOT / "data" / "qm9"))
    jobs = [(d.z.tolist(), d.edge_index.t().tolist()) for d in ds]
    with Pool(8) as pool:
        recs = pool.map(one, jobs, chunksize=500)
    skels = sorted({r["skel"] for r in recs})
    def split_of(h):  # deterministic 80/10/10 by skeleton hash, seed 0
        u = int(hashlib.sha256(("0:" + h).encode()).hexdigest(), 16) % 10
        return "train" if u < 8 else ("val" if u == 8 else "test")
    for i, r in enumerate(recs):
        r["mol"] = i
        r["split"] = split_of(r["skel"])
        r["orbit"] = r["aut_skel"] // r["aut_lab"]
    torch.save(recs, ROOT / "data" / "qm9_prep.pt")
    n = len(recs)
    orb = np.array([r["orbit"] for r in recs]); nh = np.array([len(r["el"]) for r in recs])
    print("molecules", n, "skeletons", len(skels), "connected", sum(r["connected"] for r in recs))
    print("split molecules", {s: sum(r["split"] == s for r in recs) for s in ("train", "val", "test")})
    print("unique (skeleton, elements)", len({(r["skel"], r["lab"]) for r in recs}))
    print("heavy atoms: ", dict(zip(*np.unique(nh, return_counts=True))))
    print("share with non-trivial skeleton symmetry (|Aut skeleton| > 1): %.4f" % np.mean([r["aut_skel"] > 1 for r in recs]))
    print("share with orbit size > 1: %.4f" % np.mean(orb > 1))
    print("orbit size distribution:", dict(zip(*[x.tolist() for x in np.unique(orb, return_counts=True)])))
    print("mean log2 orbit size (bits): %.4f" % np.mean(np.log2(orb)))
    els = np.concatenate([r["el"] for r in recs]); print("heavy element counts", dict(zip(*[x.tolist() for x in np.unique(els, return_counts=True)])))
