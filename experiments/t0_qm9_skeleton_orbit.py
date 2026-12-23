"""T0-g step 2b (EXTRA STAGE, decided after the first results were seen): orbit-level likelihood on the QM9 test split.

For every test molecule and each model selected in results/t0/qm9_skeleton.json (no retraining, no reselection):
    orbit bits = -log2( sum over the distinct images s' of the observed element assignment under the automorphisms
                        of the unlabelled skeleton of p(s') )
The symmetric models (indep, pair) give every member the same probability, so this must equal NLL - log2(orbit);
the autoregressive model is not symmetric, so its members are evaluated one by one in the dataset's atom order.

Run:  python experiments/t0_qm9_skeleton_orbit.py        (CPU, a few minutes on 4 threads; uses the GPU if one is visible)
Output: results/t0/qm9_skeleton_orbit.json and per-molecule values in results/t0/qm9_skeleton_orbit_permol.pt
"""
import importlib.util, json, math, os, pathlib, time

import networkx as nx
import numpy as np
import torch
from networkx.algorithms.isomorphism import GraphMatcher

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("t0_qm9_skeleton", ROOT / "experiments" / "t0_qm9_skeleton.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
LN2 = math.log(2.0)


def orbit_members(r):
    """Distinct images of the observed elements under the automorphisms of the unlabelled skeleton; the observed one first."""
    n = len(r["el"])
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(r["edges"])
    obs = tuple(r["el"])
    seen = {obs: None}
    for iso in GraphMatcher(G, G).isomorphisms_iter():
        img = [0] * n
        for i, j in iso.items():
            img[j] = r["el"][i]                      # the element of atom i is carried to atom g(i)
        seen.setdefault(tuple(img), None)
    return list(seen)


def main():
    t_start = time.time()
    main_json = json.loads((ROOT / "results" / "t0" / "qm9_skeleton.json").read_text())
    stored = torch.load(ROOT / "results" / "t0" / "qm9_skeleton_permol.pt", weights_only=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base.log("device", dev, "job", os.environ.get("SLURM_JOB_ID", "none"))
    recs, uniq, known = base.load_records()
    test = [r for r in uniq if r["split"] == "test"]
    assert [r["mol"] for r in test] == list(stored["mol"])
    orbit_stored = np.array([r["orbit"] for r in test])

    members = [orbit_members(r) for r in test]
    n_mem = np.array([len(m) for m in members])
    starts = np.concatenate([[0], np.cumsum(n_mem)[:-1]])
    group = torch.tensor(np.repeat(np.arange(len(test)), n_mem))
    base.log("test molecules", len(test), "orbit members in total", int(n_mem.sum()), "largest orbit", int(n_mem.max()),
             "enumerated orbit size differs from stored `orbit` for", int((n_mem != orbit_stored).sum()), "molecules")

    d = base.tensorise(test)
    dx = base.take(d, group)
    y = torch.zeros(len(group), base.N, dtype=torch.long)
    k = 0
    for mem in members:
        for s in mem:
            y[k, :len(s)] = torch.tensor([base.EL.index(e) for e in s])
            k += 1
    assert torch.equal(y[torch.tensor(starts)], d["y"])            # first member of each orbit is the observed assignment
    dx["y"] = y
    dx = base.to_dev(dx, dev)
    en64 = base.Enum(dev, torch.float64)

    g1, g2 = n_mem == 1, n_mem > 1
    res = dict(
        note="ADDITIONAL METRIC, decided after the first results (results/t0/qm9_skeleton.json) had been seen; not part of the "
             "pre-registered protocol. No retraining and no change of the selected settings. The test split is read a second time "
             "here, only to score the already selected models at the level of the whole orbit.",
        definition="orbit bits = -log2(sum of p over the distinct images of the observed assignment under the skeleton automorphisms)",
        eval_split="test", n_eval=len(test), n_orbit_eq_1=int(g1.sum()), n_orbit_gt_1=int(g2.sum()),
        n_orbit_members_total=int(n_mem.sum()), largest_orbit=int(n_mem.max()),
        n_molecules_where_enumerated_orbit_size_differs_from_stored=int((n_mem != orbit_stored).sum()),
        mean_log2_orbit=float(np.log2(n_mem).mean()), mean_log2_orbit_given_orbit_gt_1=float(np.log2(n_mem[g2]).mean()),
        mean_one_over_orbit_given_orbit_gt_1=float((1.0 / n_mem[g2]).mean()),
        device=str(dev), job_id=os.environ.get("SLURM_JOB_ID", "none"), models={},
    )
    permol = dict(mol=[r["mol"] for r in test], orbit_enumerated=n_mem, orbit_stored=orbit_stored)
    ckpt = ROOT / "results" / "t0" / "qm9_skeleton_ckpt"
    for kind in base.KINDS:
        sel = main_json["models"][kind]["selected"]
        rec = torch.load(ckpt / f"{kind}_lr{sel['lr']:g}_wd{sel['wd']:g}_ep{main_json['epochs']}.pt", weights_only=False)
        assert rec["best_epoch"] == sel["stopping_epoch"] and rec["best_val_bits"] == sel["val_bits"]
        net = base.Net(kind).to(dev)
        net.load_state_dict(rec["state"])
        t0 = time.time()
        bits_mem = base.eval_bits(net, dx, en64, bs=256 if dev.type == "cuda" else 64).cpu().numpy()     # one value per orbit member
        orbit_bits = -np.logaddexp.reduceat(-bits_mem * LN2, starts) / LN2
        obs_bits = bits_mem[starts]
        share = 2.0 ** (orbit_bits - obs_bits)                     # p(dataset's own member) / p(orbit)
        res["models"][kind] = dict(
            selected=sel,
            orbit_bits_per_molecule=base.by_orbit(orbit_bits, n_mem),
            observed_member_bits_per_molecule=base.by_orbit(obs_bits, n_mem),
            max_abs_diff_observed_member_bits_vs_first_run=float(np.abs(obs_bits - stored[kind]["bits"]).max()),
            max_abs_diff_orbit_bits_vs_nll_minus_log2_orbit=float(np.abs(orbit_bits - (obs_bits - np.log2(n_mem))).max()),
            share_of_orbit_mass_on_dataset_member_given_orbit_gt_1=base.mean_se(share[g2]),
            seconds=time.time() - t0,
        )
        permol[kind] = dict(orbit_bits=orbit_bits, observed_member_bits=obs_bits, share_on_dataset_member=share)
        base.log(kind, json.dumps(res["models"][kind]))
    for other in ("indep", "ar"):
        res[f"paired_orbit_bits_{other}_minus_pair"] = base.by_orbit(permol[other]["orbit_bits"] - permol["pair"]["orbit_bits"], n_mem)
        base.log(other, "minus pair", json.dumps(res[f"paired_orbit_bits_{other}_minus_pair"]))
    res["total_seconds"] = time.time() - t_start
    (ROOT / "results" / "t0" / "qm9_skeleton_orbit.json").write_text(json.dumps(res, indent=1))
    torch.save(permol, ROOT / "results" / "t0" / "qm9_skeleton_orbit_permol.pt")
    base.log("wrote results/t0/qm9_skeleton_orbit.json")


if __name__ == "__main__":
    main()
