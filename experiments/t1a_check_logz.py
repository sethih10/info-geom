"""T1-A, extra check of the exact normalisation of the pairwise model (b), added because the evaluation script reported a
difference of exactly 0.0 between its two routes to log Z. Shows that the routes are independent and that the check can fail.
For four three-site types of the final seed-0 model: (1) log Z by elimination (matrix product, as in training), by numpy
enumeration of all 704,969 states with scipy logsumexp, and by an exactly rounded sum (math.fsum); (2) the change of both
routes when one pair-table entry is raised by 1e-3; (3) negative control: the elimination with the last one-body table set
to zero must disagree with the enumeration. No test data is read.
Run (login node, CPU, under a minute):   python experiments/t1a_check_logz.py
Output: results/t1/A_check_logZ.json
"""
import json, math, os, sys
import numpy as np
import torch
from scipy.special import logsumexp as np_lse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t1a_lib as L

torch.set_num_threads(4)
Q = L.Q
task = L.Task(3)
ck = torch.load(L.OUT / "A_ckpt" / "b_seed0.pt", map_location="cpu")
b = L.build("b", task, ck["cfg"]); b.load_state_dict(ck["state"]); b.eval()


def energies(a1, a2, n):
    idx = np.indices((Q,) * n).reshape(n, -1)
    e = sum(a1[k][idx[k]] for k in range(n))
    for i, (k, l) in enumerate(b.pairs):
        if l < n:
            e = e + a2[i][idx[k], idx[l]]
    return e


rows = []
with torch.no_grad():
    for t in (1, 6, 10, 12):
        n = task.types[t]["n_sites"]
        th1, th2 = b.tables(torch.tensor([t]))
        elim = b._logZ(th1, th2, n).item()
        a1, a2 = th1[0].numpy().copy(), th2[0].numpy().copy()
        e = energies(a1, a2, n)
        enum = float(np_lse(e))
        m = float(e.max())
        fsum = m + math.log(math.fsum(np.exp(e - m).tolist()))
        ulp = float(np.spacing(enum))
        s = np.unravel_index(e.argmax(), (Q,) * n)
        th2p = th2.clone(); th2p[0, 0, s[0], s[1]] += 1e-3
        d_elim = b._logZ(th1, th2p, n).item() - elim
        d_enum = float(np_lse(energies(a1, th2p[0].numpy(), n))) - enum
        th1w = th1.clone(); th1w[0, n - 1] = 0
        rows.append(dict(type=t, sg=task.types[t]["sg"], group=task.types[t]["group"], n_states=Q ** n, logZ_elimination=elim, logZ_enumeration=enum,
                         logZ_exactly_rounded_sum=fsum, ulp=ulp, elimination_minus_enumeration_in_ulps=(elim - enum) / ulp,
                         elimination_minus_exact_sum_in_ulps=(elim - fsum) / ulp,
                         change_after_raising_one_pair_entry_by_0p001=dict(elimination=d_elim, enumeration=d_enum, difference=d_elim - d_enum),
                         negative_control_last_one_body_table_zeroed_in_elimination_only=b._logZ(th1w, th2, n).item() - enum))
        print(json.dumps(rows[-1]))
# the same for one four-site type of the secondary model, if it exists: elimination against the direct sum over 89^4 states
four = None
if (L.OUT / "A_ckpt" / "four_b_seed0.pt").exists():
    task4 = L.Task(4)
    ck = torch.load(L.OUT / "A_ckpt" / "four_b_seed0.pt", map_location="cpu")
    b4 = L.build("b", task4, ck["cfg"]); b4.load_state_dict(ck["state"]); b4.eval()

    def direct(th1, th2):
        tot = th1[0, 0].view(Q, 1, 1, 1) + th1[0, 1].view(1, Q, 1, 1) + th1[0, 2].view(1, 1, Q, 1) + th1[0, 3].view(1, 1, 1, Q)
        for i, (k, l) in enumerate(b4.pairs):
            shape = [1, 1, 1, 1]; shape[k] = Q; shape[l] = Q
            tot = tot + th2[0, i].view(shape)
        return tot

    with torch.no_grad():
        t = 56
        th1, th2 = b4.tables(torch.tensor([t]))
        elim = b4._logZ(th1, th2, 4).item()
        tot = direct(th1, th2)
        dsum = torch.logsumexp(tot.flatten(), 0).item()
        s = np.unravel_index(int(tot.argmax()), (Q,) * 4)
        th2p = th2.clone(); th2p[0, b4.pid[2, 3], s[2], s[3]] += 1e-3           # a table that the elimination sums out
        d_elim = b4._logZ(th1, th2p, 4).item() - elim
        d_dir = torch.logsumexp(direct(th1, th2p).flatten(), 0).item() - dsum
        th1w = th1.clone(); th1w[0, 3] = 0
        four = dict(type=t, group=task4.types[t]["group"], n_states=Q ** 4, logZ_elimination=elim, logZ_direct_sum=dsum,
                    ulp=float(np.spacing(dsum)), elimination_minus_direct_sum_in_ulps=(elim - dsum) / float(np.spacing(dsum)),
                    change_after_raising_one_pair_entry_by_0p001=dict(elimination=d_elim, direct_sum=d_dir, difference=d_elim - d_dir),
                    negative_control_last_one_body_table_zeroed_in_elimination_only=b4._logZ(th1w, th2, 4).item() - dsum)
        print(json.dumps(four))
json.dump(dict(what=__doc__.split("\n")[0], four_site_model_one_type=four, device="cpu (the evaluation job ran on the GPU; the tables come from a float32 network, so log Z differs "
               "between devices in about the eighth digit)", types=rows), open(L.OUT / "A_check_logZ.json", "w"), indent=1)
print("wrote", L.OUT / "A_check_logZ.json")
