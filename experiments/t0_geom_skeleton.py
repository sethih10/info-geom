"""T0-i step 2: GEOM-Drugs, predict the element of every heavy atom from the unlabelled bond skeleton.

Three output distributions on top of the same sparse GIN (5 layers, input = skeleton degree only):
  indep : per-atom categorical outputs                               p(s) = prod_i p_i(s_i)
  pair  : log p(s) = sum_i u_i(s_i) + sum_{bonds (i,j)} theta_ij(s_i,s_j) - log Z
          theta_ij = T(h_i,h_j) + T(h_j,h_i)^T, so theta_ij(a,b) = theta_ji(b,a) by construction; bonded pairs only.
          TRAINED by pseudo-likelihood (each atom given the observed elements of its bonded neighbours).
          EVALUATED by the exact likelihood: log Z by variable elimination (bucket elimination, min-fill order,
          float64, log space) on the molecular graph; one exact sample per molecule by the backward pass.
  ar    : one atom after another in the dataset's atom order (heavy atoms in SMILES order); the network sees the
          skeleton plus the elements of the atoms already placed (mask token elsewhere) and is read at the next atom.
          Training: K prefixes sampled per molecule per step (unbiased estimate of the chain-rule likelihood).
          Evaluation: every position of every molecule (exact chain rule).

Rules fixed before any model was trained:
  - duplicates merged on (skeleton hash, labelled hash); states = elements seen in training + one reserved state;
  - grid (learning rate, weight decay) in GRID, AdamW, cosine decay, fixed number of epochs, seed 0;
  - stopping epoch of a setting = epoch with the lowest EXACT bits per molecule on a fixed random subset of 5,000
    validation molecules; the setting of a model = lowest exact bits per molecule on the FULL validation split at
    its stopping epoch; the test split is evaluated once per model, after that choice.

Run:  python experiments/t0_geom_skeleton.py            (or: sbatch experiments/t0_geom_skeleton.sbatch)
  finished settings are cached in results/t0/geom_skeleton_ckpt/ and unfinished ones about once a minute; repeat the
  command to continue an interrupted run. --shard i/N lets N processes train different settings on the same GPU.
  --selftest : CPU check of the variable elimination against brute-force enumeration (no data, no training).
  --smoke    : small run for checking the code; evaluates on validation molecules, never touches the test split.
"""
import argparse, itertools, json, math, os, pathlib, sys, time
from multiprocessing import get_context

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
LN2 = math.log(2.0)
KINDS = ["indep", "pair", "ar"]
GRID = [(1e-3, 0.0), (1e-3, 1e-2), (3e-4, 0.0), (3e-4, 1e-2)]     # (learning rate, weight decay), as in the QM9 run
WMAX = 5                 # largest induced width evaluated exactly (tables of q^(WMAX+1) entries)
SYMBOL = {5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 14: "Si", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I", 83: "Bi"}
MAXDEG = {6: 4, 14: 4, 7: 3, 5: 3, 8: 2, 9: 1, 17: 1, 35: 1, 53: 1, 16: 6, 15: 5}      # simple valence rule


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ============================================================================ exact inference (numpy, CPU)
def elim_order(n, edges):
    """Greedy min-fill elimination order (ties: smaller degree, smaller index). Returns (order, induced width)."""
    adj = [set() for _ in range(n)]
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    alive, order, width = set(range(n)), [], 0
    while alive:
        best = None
        for v in alive:
            nb = list(adj[v])
            d = len(nb)
            fill = 0
            for a in range(d):
                for b in range(a + 1, d):
                    if nb[b] not in adj[nb[a]]:
                        fill += 1
            key = (fill, d, v)
            if best is None or key < best:
                best = key
        _, d, v = best
        width = max(width, d)
        nb = list(adj[v])
        for a in range(d):
            adj[nb[a]].discard(v)
            for b in range(a + 1, d):
                adj[nb[a]].add(nb[b])
                adj[nb[b]].add(nb[a])
        alive.discard(v)
        order.append(v)
    return order, width


def ve_forward(n, edges, order, u, th):
    """Bucket elimination in log space. u [n,q], th [E,q,q] with th[e,a,b] for edge (i,j)=edges[e], a = state of i.
    Returns log Z and the clique tables needed for exact backward sampling."""
    pos = [0] * n
    for k, v in enumerate(order):
        pos[v] = k
    q = u.shape[1]
    buckets = [[] for _ in range(n)]
    for v in range(n):
        buckets[v].append(((v,), u[v]))
    for e, (i, j) in enumerate(edges):
        buckets[i if pos[i] < pos[j] else j].append(((i, j), th[e]))
    logZ, steps = 0.0, []
    for v in order:
        fs = buckets[v]
        scope = sorted({x for s, _ in fs for x in s}, key=pos.__getitem__)      # v comes first
        k = len(scope)
        ax = {x: a for a, x in enumerate(scope)}
        tab = np.zeros((q,) * k)
        for s, arr in fs:
            if len(s) > 1:
                perm = sorted(range(len(s)), key=lambda a: ax[s[a]])
                arr = arr.transpose(perm)
                s = [s[a] for a in perm]
            shape = [1] * k
            for x in s:
                shape[ax[x]] = q
            tab = tab + arr.reshape(shape)
        m = tab.max(axis=0)
        msg = m + np.log(np.exp(tab - m).sum(axis=0))
        steps.append((scope, tab))
        if k == 1:
            logZ += float(msg)
        else:
            buckets[scope[1]].append((tuple(scope[1:]), msg))
    return logZ, steps


def ve_sample(n, steps, rng):
    """One exact sample from the pairwise model: reverse of the elimination order, each atom given its clique."""
    s = [0] * n
    for scope, tab in reversed(steps):
        lg = tab[(slice(None),) + tuple(s[x] for x in scope[1:])]
        p = np.exp(lg - lg.max())
        s[scope[0]] = int(rng.choice(len(p), p=p / p.sum()))
    return s


def energy(edges, u, th, s):
    e = sum(float(u[i, s[i]]) for i in range(len(s)))
    return e + sum(float(th[k, s[i], s[j]]) for k, (i, j) in enumerate(edges))


def brute_logZ(n, edges, u, th, chunk=1 << 20):
    """Direct enumeration of all q^n states (separate code path, used only for verification)."""
    q = u.shape[1]
    tot, parts = q ** n, []
    for a in range(0, tot, chunk):
        idx = np.arange(a, min(a + chunk, tot))
        S = np.stack([(idx // q ** (n - 1 - i)) % q for i in range(n)], 1)
        E = np.zeros(len(idx))
        for i in range(n):
            E += u[i, S[:, i]]
        for k, (i, j) in enumerate(edges):
            E += th[k, S[:, i], S[:, j]]
        m = E.max()
        parts.append(m + math.log(np.exp(E - m).sum()))
    parts = np.array(parts)
    return float(parts.max() + math.log(np.exp(parts - parts.max()).sum()))


def ve_task(t):
    """Worker: exact log-likelihood (nats) of the observed elements and, if seed is not None, one exact sample."""
    n, edges, order, u, th, y, seed = t
    u, th = u.astype(np.float64), th.astype(np.float64)
    logZ, steps = ve_forward(n, edges, order, u, th)
    smp = ve_sample(n, steps, np.random.default_rng([0, seed])) if seed is not None else None
    return energy(edges, u, th, y) - logZ, logZ, smp


def order_task(t):
    return elim_order(*t)


def selftest():
    rng = np.random.default_rng(0)
    cases = [
        ("path of 4 atoms", 4, [(0, 1), (1, 2), (2, 3)], 3),
        ("ring of 5 atoms", 5, [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)], 4),
        ("two fused 4-rings plus one substituent (7 atoms)", 7, [(0, 1), (1, 2), (2, 3), (0, 3), (2, 4), (4, 5), (3, 5), (0, 6)], 4),
        ("naphthalene skeleton (10 atoms, two fused 6-rings)", 10,
         [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5), (4, 6), (6, 7), (7, 8), (8, 9), (5, 9)], 3),
        ("tetrahedron K4 (width 3)", 4, list(itertools.combinations(range(4), 2)), 5),
        ("norbornane skeleton (7 atoms, bridged)", 7, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (0, 5), (0, 6), (3, 6)], 4),
        ("5-ring plus substituent, 13 states (6 atoms)", 6, [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4), (2, 5)], 13),
        ("two separate pieces (ring of 3 and a pair)", 5, [(0, 1), (1, 2), (0, 2), (3, 4)], 4),
    ]
    out = []
    for name, n, edges, q in cases:
        u = rng.normal(0, 2.0, (n, q))
        th = rng.normal(0, 2.0, (len(edges), q, q))
        order, width = elim_order(n, edges)
        lz, _ = ve_forward(n, edges, order, u, th)
        rev, _ = ve_forward(n, edges, list(range(n))[::-1], u, th)          # a second, arbitrary order
        bf = brute_logZ(n, edges, u, th)
        out.append(dict(case=name, atoms=n, bonds=len(edges), states=q, joint_states=q ** n, induced_width=width,
                        logZ_elimination=lz, logZ_brute_force=bf, abs_diff=abs(lz - bf), abs_diff_other_order=abs(rev - bf)))
        log(json.dumps(out[-1]))
    # sampler: empirical frequencies of exact samples against exact probabilities, on the fused-ring case with q = 2
    n, edges, q = 7, cases[2][2], 2
    u, th = rng.normal(0, 1.0, (n, q)), rng.normal(0, 1.0, (len(edges), q, q))
    order, _ = elim_order(n, edges)
    lz, steps = ve_forward(n, edges, order, u, th)
    S = np.array(list(itertools.product(range(q), repeat=n)))
    p = np.exp(np.array([energy(edges, u, th, s) for s in S]) - lz)
    N = 100000
    r2 = np.random.default_rng(1)
    code = np.array([int("".join(map(str, ve_sample(n, steps, r2))), q) for _ in range(N)])
    emp = np.bincount(code, minlength=q ** n) / N
    ref = np.bincount(r2.choice(q ** n, size=N, p=p / p.sum()), minlength=q ** n) / N
    smp = dict(case="two fused 4-rings plus substituent, 2 states, 128 joint states", samples=N, sum_p=float(p.sum()),
               total_variation_sampler_vs_exact=float(0.5 * np.abs(emp - p).sum()),
               total_variation_of_direct_draws_from_exact_same_n=float(0.5 * np.abs(ref - p).sum()))
    log(json.dumps(smp))
    return dict(logZ=out, sampler=smp, max_abs_diff=max(max(o["abs_diff"], o["abs_diff_other_order"]) for o in out))


# ============================================================================ data
def load_unique():
    import torch
    recs = torch.load(ROOT / "data" / "geom_drugs_prep.pt", weights_only=False)
    first = {}
    for r in recs:                        # merge duplicates: first record of each (skeleton, labelled) hash pair
        first.setdefault((r["skel"], r["lab"]), r)
    return len(recs), list(first.values())


class Split:
    """All molecules of one split as flat tensors on the device; batch() gathers any set of molecules."""

    def __init__(self, rs, state_of, Q, dev):
        import torch
        self.recs, self.M, self.dev = rs, len(rs), dev
        n = np.array([len(r["el"]) for r in rs], dtype=np.int64)
        ne = np.array([len(r["edges"]) for r in rs], dtype=np.int64)
        self.n_np, self.ne_np = n, ne
        self.noff_np = np.concatenate([[0], np.cumsum(n)])
        self.eoff_np = np.concatenate([[0], np.cumsum(ne)])
        y = np.concatenate([[state_of.get(e, Q - 1) for e in r["el"]] for r in rs]).astype(np.int64)
        self.y_np = y
        self.z_np = np.concatenate([r["el"] for r in rs]).astype(np.int64)
        E = np.concatenate([np.asarray(r["edges"], dtype=np.int64).reshape(-1, 2) for r in rs]).T        # local indices
        self.E_local = E
        deg = np.zeros(int(n.sum()), dtype=np.int64)
        glob = E + np.repeat(self.noff_np[:-1], ne)[None]
        np.add.at(deg, glob[0], 1)
        np.add.at(deg, glob[1], 1)
        self.deg_np = deg
        self.orbit = np.array([min(int(r["orbit"]), 2 ** 62) for r in rs], dtype=np.int64)
        t = lambda a: torch.as_tensor(a, device=dev)
        self.n, self.ne, self.noff, self.eoff = t(n), t(ne), t(self.noff_np[:-1]), t(self.eoff_np[:-1])
        self.Y, self.DEG, self.EL = t(y), t(deg), t(E)
        self.plans = None

    def batch(self, idx):
        import torch
        n, m = self.n[idx], self.ne[idx]
        B = idx.shape[0]
        ar = torch.arange(B, device=self.dev)
        bvec, ebvec = ar.repeat_interleave(n), ar.repeat_interleave(m)
        nstart, estart = torch.cumsum(n, 0) - n, torch.cumsum(m, 0) - m
        pos = torch.arange(bvec.shape[0], device=self.dev) - nstart[bvec]
        src = self.noff[idx][bvec] + pos
        esrc = self.eoff[idx][ebvec] + torch.arange(ebvec.shape[0], device=self.dev) - estart[ebvec]
        ei = self.EL[:, esrc] + nstart[ebvec][None]
        return dict(B=B, n=n, bvec=bvec, pos=pos, deg=self.DEG[src], y=self.Y[src], ei=ei, N=bvec.shape[0])

    def make_plans(self, pool):
        """Elimination order of every molecule of the split (needed only where the pairwise model is evaluated)."""
        if self.plans is None:
            edges = [[tuple(e) for e in r["edges"]] for r in self.recs]
            res = pool.map(order_task, [(int(self.n_np[m]), edges[m]) for m in range(self.M)], chunksize=256)
            self.plans = [(edges[m], res[m][0], res[m][1]) for m in range(self.M)]
        return self.plans


def valence_ok(z_states, split, z_of_state):
    """Share of molecules in which every atom respects the simple valence rule (skeleton degree against a per-element cap)."""
    cap = np.array([MAXDEG.get(z, 10 ** 6) for z in z_of_state], dtype=np.int64)
    bad = (split.deg_np > cap[z_states]).astype(np.int64)
    return np.add.reduceat(bad, split.noff_np[:-1]) == 0


# ============================================================================ model
def build_net(kind, Q, hid, layers=5):
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.kind, self.Q = kind, Q
            self.deg = nn.Embedding(16, hid)
            if kind == "ar":
                self.state = nn.Embedding(Q + 1, hid)        # Q states + mask token
            self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, hid)) for _ in range(layers)])
            self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(layers)])
            self.eps = nn.Parameter(torch.zeros(layers))
            self.head = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, Q))
            if kind == "pair":
                self.pair = nn.Sequential(nn.Linear(2 * hid, hid), nn.ReLU(), nn.Linear(hid, Q * Q))

        def encode(self, deg, ei, state=None):
            h = self.deg(deg.clamp(max=15))
            if state is not None:
                h = h + self.state(state)
            src, dst = torch.cat([ei[0], ei[1]]), torch.cat([ei[1], ei[0]])
            for l, (mlp, norm) in enumerate(zip(self.mlps, self.norms)):
                agg = torch.zeros_like(h).index_add_(0, dst, h[src])            # GIN: sum over bonded neighbours
                h = h + norm(mlp((1.0 + self.eps[l]) * h + agg))
            return h

        def unary(self, deg, ei, state=None):
            return self.head(self.encode(deg, ei, state))                       # [atoms, Q]

        def tables(self, deg, ei):
            """u [atoms,Q]; th [bonds,Q,Q], th[e,a,b] = theta_ij(a,b) for bond e = (i,j); theta_ij(a,b) = theta_ji(b,a)."""
            h = self.encode(deg, ei)
            hi, hj = h[ei[0]], h[ei[1]]
            T1 = self.pair(torch.cat([hi, hj], -1)).view(-1, Q, Q)
            T2 = self.pair(torch.cat([hj, hi], -1)).view(-1, Q, Q)
            return self.head(h), T1 + T2.transpose(1, 2)

    return Net()


def pl_logits(u, th, ei, y):
    """Conditional logits of every atom given the observed elements of its bonded neighbours."""
    Q = u.shape[1]
    i, j = ei
    ci = th.gather(2, y[j].view(-1, 1, 1).expand(-1, Q, 1)).squeeze(2)          # theta_ij(., s_j) -> atom i
    cj = th.gather(1, y[i].view(-1, 1, 1).expand(-1, 1, Q)).squeeze(1)          # theta_ij(s_i, .) -> atom j
    return u.index_add(0, i, ci).index_add(0, j, cj)


def per_mol(x, bvec, B):
    import torch
    return torch.zeros(B, dtype=x.dtype, device=x.device).index_add_(0, bvec, x)


def ar_rows(S, idx, t):
    """Batch with one row per (molecule idx[r], position t[r]); returns the batch, the masked state and the target atoms."""
    import torch
    b = S.batch(idx)
    tn = t[b["bvec"]]
    Q = int(S.Qmask)
    state = torch.where(b["pos"] < tn, b["y"], torch.full_like(b["y"], Q))
    tgt = (b["pos"] == tn).nonzero().squeeze(1)                                  # one atom per row, in row order
    return b, state, tgt


def train_loss(net, S, idx, K, gen):
    """Returns (loss in nats per heavy atom, sum of the per-molecule objective in nats)."""
    import torch
    import torch.nn.functional as F
    if net.kind == "ar":
        rows = idx.repeat_interleave(K)
        t = (torch.rand(rows.shape[0], device=idx.device, generator=gen) * S.n[rows]).long().clamp(max=S.n[rows] - 1)
        b, state, tgt = ar_rows(S, rows, t)
        lg = net.unary(b["deg"], b["ei"], state)[tgt]
        nll = F.cross_entropy(lg, b["y"][tgt], reduction="none") * (S.n[rows] / K)
        return nll.sum() / S.n[idx].sum(), nll.sum().detach()
    b = S.batch(idx)
    if net.kind == "indep":
        lg = net.unary(b["deg"], b["ei"])
    else:
        u, th = net.tables(b["deg"], b["ei"])
        lg = pl_logits(u, th, b["ei"], b["y"])
    nll = F.cross_entropy(lg, b["y"], reduction="none")
    return nll.sum() / b["N"], nll.sum().detach()


def evaluate(net, S, pool, sample=False, gen=None, node_cap=1_500_000):
    """Exact bits per molecule for every molecule of S (numpy float64). pair: also pseudo-likelihood bits, log Z and
    the number of molecules too wide for exact elimination. With sample=True: one sample per molecule (state indices)."""
    import torch
    import torch.nn.functional as F
    net.eval()
    dev = S.dev
    out = dict(bits=np.full(S.M, np.nan))
    samples = np.zeros(int(S.n_np.sum()), dtype=np.int64) if sample else None
    with torch.no_grad():
        if net.kind == "indep":
            for a in range(0, S.M, 8192):
                idx = torch.arange(a, min(a + 8192, S.M), device=dev)
                b = S.batch(idx)
                lg = net.unary(b["deg"], b["ei"]).double()
                nll = F.cross_entropy(lg, b["y"], reduction="none")
                out["bits"][a:a + 8192] = (per_mol(nll, b["bvec"], b["B"]) / LN2).cpu().numpy()
                if sample:
                    s = torch.multinomial(torch.softmax(lg, -1), 1, generator=gen).squeeze(1)
                    samples[S.noff_np[a]:S.noff_np[min(a + 8192, S.M)]] = s.cpu().numpy()
        elif net.kind == "pair":
            plans = S.make_plans(pool)
            out["pl_bits"], out["logZ"] = np.full(S.M, np.nan), np.full(S.M, np.nan)
            wide = [m for m in range(S.M) if plans[m][2] > WMAX]
            out["too_wide"] = wide
            for a in range(0, S.M, 4096):
                z = min(a + 4096, S.M)
                idx = torch.arange(a, z, device=dev)
                b = S.batch(idx)
                u, th = net.tables(b["deg"], b["ei"])
                nll = F.cross_entropy(pl_logits(u, th, b["ei"], b["y"]).double(), b["y"], reduction="none")
                out["pl_bits"][a:z] = (per_mol(nll, b["bvec"], b["B"]) / LN2).cpu().numpy()
                u, th = u.float().cpu().numpy(), th.float().cpu().numpy()
                n0, e0 = S.noff_np[a], S.eoff_np[a]
                tasks, mols = [], []
                for m in range(a, z):
                    if plans[m][2] > WMAX:
                        continue
                    ns, ne_, es, ee = S.noff_np[m] - n0, S.noff_np[m + 1] - n0, S.eoff_np[m] - e0, S.eoff_np[m + 1] - e0
                    tasks.append((int(S.n_np[m]), plans[m][0], plans[m][1], u[ns:ne_], th[es:ee],
                                  S.y_np[S.noff_np[m]:S.noff_np[m + 1]].tolist(), (S.recs[m]["mol"] if sample else None)))
                    mols.append(m)
                for m, (lp, lz, smp) in zip(mols, pool.map(ve_task, tasks, chunksize=32)):
                    out["bits"][m], out["logZ"][m] = -lp / LN2, lz
                    if sample:
                        samples[S.noff_np[m]:S.noff_np[m + 1]] = smp
        else:
            # every position of every molecule: molecule m contributes n_m rows; chunks of at most node_cap atoms
            a = 0
            sq = S.n_np ** 2
            while a < S.M:
                z, tot = a, 0
                while z < S.M and (z == a or tot + sq[z] <= node_cap):
                    tot += sq[z]
                    z += 1
                idx = torch.arange(a, z, device=dev)
                rep = S.n[idx]
                rowmol = torch.arange(z - a, device=dev).repeat_interleave(rep)
                t = torch.arange(rowmol.shape[0], device=dev) - (torch.cumsum(rep, 0) - rep)[rowmol]
                b, state, tgt = ar_rows(S, idx[rowmol], t)
                lg = net.unary(b["deg"], b["ei"], state)[tgt].double()
                nll = F.cross_entropy(lg, b["y"][tgt], reduction="none")
                out["bits"][a:z] = (per_mol(nll, rowmol, z - a) / LN2).cpu().numpy()
                a = z
            if sample:
                for a in range(0, S.M, 8192):
                    z = min(a + 8192, S.M)
                    b = S.batch(torch.arange(a, z, device=dev))
                    state = torch.full_like(b["y"], net.Q)
                    for t in range(int(b["n"].max())):
                        at = (b["pos"] == t).nonzero().squeeze(1)
                        p = torch.softmax(net.unary(b["deg"], b["ei"], state)[at].double(), -1)
                        state[at] = torch.multinomial(p, 1, generator=gen).squeeze(1)
                    samples[S.noff_np[a]:S.noff_np[z]] = state.cpu().numpy()
    if sample:
        out["sample"] = samples
    return out


def train_one(kind, lr, wd, a, tr, va_sub, va, dev, pool, Q, path, deadline=None):
    """Trains one setting. A partial checkpoint (path + '.part') is written about once a minute, so that a job that
    reaches its time limit (or `deadline`, seconds since the epoch) continues from the last saved epoch when the
    command is repeated. Returns the finished record, or None if it stopped at the deadline."""
    import torch
    import torch.nn as nn
    torch.manual_seed(0)
    np.random.seed(0)
    net = build_net(kind, Q, a.hid).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    steps = a.epochs * math.ceil(tr.M / a.bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    part = pathlib.Path(str(path) + ".part")
    job = os.environ.get("SLURM_JOB_ID", "none")
    st = dict(curve=[], best=float("inf"), best_ep=-1, best_state=None, epoch=0, train_seconds=0.0, eval_seconds=0.0, jobs=[])
    if part.exists():
        st = torch.load(part, weights_only=False)
        net.load_state_dict(st.pop("net")); opt.load_state_dict(st.pop("opt")); sched.load_state_dict(st.pop("sched"))
        log(f"{kind} lr={lr} wd={wd}: continuing after epoch {st['epoch']}")
    st["jobs"] = sorted(set(st["jobs"]) | {job})

    def save_part():
        torch.save(dict(st, net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict()), str(part) + ".tmp")
        os.replace(str(part) + ".tmp", part)

    last_save, ep_sec = time.time(), 0.0
    for ep in range(st["epoch"] + 1, a.epochs + 1):
        if deadline is not None and time.time() + 1.5 * ep_sec + 20 > deadline:
            save_part()
            log(f"{kind} lr={lr} wd={wd}: time budget reached after epoch {ep - 1}; repeat the command to continue")
            return None
        t0 = time.time()
        gen = torch.Generator(device=dev).manual_seed(1000 + ep)      # one generator per epoch: identical after a restart
        net.train()
        perm = torch.randperm(tr.M, device=dev, generator=gen)
        for i in range(0, tr.M, a.bs):
            loss, _ = train_loss(net, tr, perm[i:i + a.bs], a.ar_k, gen)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
        te = time.time()
        ev = evaluate(net, va_sub, pool)
        vb = float(np.nanmean(ev["bits"]))
        ep_sec = time.time() - t0
        st["eval_seconds"] += time.time() - te
        st["train_seconds"] += ep_sec
        c = dict(epoch=ep, val_subset_bits=vb, seconds=st["train_seconds"])
        if kind == "pair":
            c["val_subset_pl_bits"] = float(np.nanmean(ev["pl_bits"]))
        st["curve"].append(c)
        st["epoch"] = ep
        if vb < st["best"]:
            st["best"], st["best_ep"] = vb, ep
            st["best_state"] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == a.epochs:
            log(f"{kind} lr={lr} wd={wd} epoch {ep}/{a.epochs} val-subset {vb:.4f} bits/mol"
                + (f" (pseudo-likelihood {c['val_subset_pl_bits']:.4f})" if kind == "pair" else "")
                + f" best {st['best']:.4f} at {st['best_ep']}  {st['train_seconds']:.0f}s")
        if time.time() - last_save > 60 and ep < a.epochs:
            save_part()
            last_save = time.time()
    net.load_state_dict(st["best_state"])
    full = evaluate(net.to(dev), va, pool)
    rec = dict(kind=kind, lr=lr, wd=wd, epochs=a.epochs, batch_size=a.bs, hid=a.hid, ar_k=a.ar_k,
               best_val_subset_bits=st["best"], best_epoch=st["best_ep"], val_full_bits=float(np.nanmean(full["bits"])),
               val_full_pl_bits=float(np.nanmean(full["pl_bits"])) if kind == "pair" else None,
               train_seconds=st["train_seconds"], of_which_validation_seconds=st["eval_seconds"], curve=st["curve"],
               params=sum(p.numel() for p in net.parameters()), job_id=",".join(st["jobs"]), state=st["best_state"])
    log(f"{kind} lr={lr} wd={wd} done: stopping epoch {st['best_ep']}, FULL validation {rec['val_full_bits']:.4f} bits/mol, "
        f"{st['train_seconds']:.0f}s")
    torch.save(rec, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)
    part.unlink(missing_ok=True)
    return rec


# ============================================================================ reporting helpers
def mean_se(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return dict(mean=None, se=None, n=0)
    return dict(mean=float(x.mean()), se=float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None, n=int(len(x)))


def by_orbit(bits, S):
    """Bits per molecule (mean, standard error) and bits per heavy atom (total bits / total heavy atoms)."""
    out = {}
    for name, sel in (("all", np.ones(S.M, bool)), ("orbit_eq_1", S.orbit == 1), ("orbit_gt_1", S.orbit > 1)):
        ok = sel & ~np.isnan(bits)
        d = mean_se(bits[ok])
        d["bits_per_heavy_atom"] = float(bits[ok].sum() / S.n_np[ok].sum()) if ok.any() else None
        d["mean_heavy_atoms"] = float(S.n_np[ok].mean()) if ok.any() else None
        out[name] = d
    return out


def stats_by_orbit(x, orbit):
    x = np.asarray(x, dtype=np.float64)
    return dict(all=mean_se(x), orbit_eq_1=mean_se(x[orbit == 1]), orbit_gt_1=mean_se(x[orbit > 1]))


def orbit_members(n, edges, el):
    """All distinct images of the element assignment under the automorphism group of the skeleton (BLISS generators,
    closure by breadth-first search). The observed assignment comes first."""
    import igraph as ig
    gens = ig.Graph(n=n, edges=[tuple(e) for e in edges]).automorphism_group(color=[0] * n)
    start = tuple(el)
    seen, todo = {start: None}, [start]
    while todo:
        cur = todo.pop()
        for g in gens:
            t = [0] * n
            for i in range(n):
                t[g[i]] = cur[i]
            t = tuple(t)
            if t not in seen:
                seen[t] = None
                todo.append(t)
    return list(seen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--ar-k", type=int, default=8, help="prefixes sampled per molecule per training step (ar only)")
    ap.add_argument("--val-subset", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="check run: evaluates on validation molecules, never on test")
    ap.add_argument("--smoke-train", type=int, default=20000)
    ap.add_argument("--smoke-eval", type=int, default=2000)
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--force", action="store_true", help="allow overwriting an existing final json (re-evaluates test)")
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--final-only", action="store_true", help="stage 2 only; exits if a setting of the grid is not finished")
    ap.add_argument("--shard", default="0/1", help="i/N: train only the settings whose index in the grid is i modulo N "
                    "(several processes can then share one GPU); implies --train-only unless N = 1")
    ap.add_argument("--time-budget-min", type=float, default=0.0, help="stop cleanly this many minutes after the start (0 = no limit)")
    a = ap.parse_args()
    if a.selftest:
        res = selftest()
        (ROOT / "results" / "t0" / "geom_skeleton_selftest.json").write_text(json.dumps(res, indent=1))
        log("max |log Z difference|", res["max_abs_diff"])
        return

    pool = get_context("fork").Pool(a.workers)            # created before CUDA is initialised; workers use numpy only
    import torch
    tag = "geom_skeleton_smoke" if a.smoke else "geom_skeleton"
    out_json = ROOT / "results" / "t0" / f"{tag}.json"
    ckpt = ROOT / "results" / "t0" / f"{tag}_ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    if out_json.exists() and not a.force and not a.smoke:
        sys.exit(f"{out_json} exists: the test split was already evaluated. Use --force to redo it.")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", "job", os.environ.get("SLURM_JOB_ID", "none"))
    t_start = time.time()

    n_all, uniq = load_unique()
    split = {s: [r for r in uniq if r["split"] == s] for s in ("train", "val", "test")}
    if a.smoke:
        split["train"], split["val"], split["test"] = split["train"][:a.smoke_train], split["val"][:a.smoke_eval], []
    train_el = sorted({e for r in split["train"] for e in r["el"]})
    z_of_state = train_el + [0]                           # last state is reserved for elements never seen in training
    state_of = {z: k for k, z in enumerate(train_el)}
    Q = len(z_of_state)
    log("molecules", n_all, "unique (skeleton, elements)", len(uniq), {s: len(v) for s, v in split.items()},
        "states", [SYMBOL.get(z, str(z)) for z in train_el], "+ reserved; Q =", Q)
    tr = Split(split["train"], state_of, Q, dev)
    va = Split(split["val"], state_of, Q, dev)
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(len(split["val"]), size=min(a.val_subset, len(split["val"])), replace=False))
    va_sub = Split([split["val"][i] for i in sub], state_of, Q, dev)
    for S in (tr, va, va_sub):
        S.Qmask = Q
    log("data on device %.0fs; train atoms %d bonds %d" % (time.time() - t_start, tr.n_np.sum(), tr.ne_np.sum()))

    # ---- stage 1: grid, validation only
    kinds = [k for k in KINDS if k in a.kinds.split(",")]
    grid = GRID[:2] if a.smoke else GRID
    shard_i, shard_n = (int(x) for x in a.shard.split("/"))
    deadline = t_start + 60 * a.time_budget_min if a.time_budget_min else None
    runs, missing = {}, 0
    for k, (kind, (lr, wd)) in enumerate((kind, g) for kind in kinds for g in grid):
        path = ckpt / f"{kind}_lr{lr:g}_wd{wd:g}_ep{a.epochs}_h{a.hid}.pt"
        if path.exists():
            runs[(kind, lr, wd)] = torch.load(path, weights_only=False)
            if shard_n == 1:
                log(f"cached {path.name}: stopping epoch {runs[(kind, lr, wd)]['best_epoch']}, full validation {runs[(kind, lr, wd)]['val_full_bits']:.4f}")
            continue
        if a.final_only or k % shard_n != shard_i:
            missing += 1
            continue
        rec = train_one(kind, lr, wd, a, tr, va_sub, va, dev, pool, Q, path, deadline)
        if rec is None:
            return
        runs[(kind, lr, wd)] = rec
    if missing or a.train_only or shard_n > 1 or kinds != KINDS:
        log("stage 1 of this process finished;", missing, "settings not finished here")
        return

    # ---- stage 2: choose on validation, evaluate the evaluation split once per model
    ev_name = "val" if a.smoke else "test"
    ev = va if a.smoke else Split(split["test"], state_of, Q, dev)
    ev.Qmask = Q
    n_unseen_atoms = int((ev.y_np == Q - 1).sum())
    n_unseen_mols = int((np.add.reduceat((ev.y_np == Q - 1).astype(np.int64), ev.noff_np[:-1]) > 0).sum())
    counts = np.bincount(tr.y_np, minlength=Q).astype(np.float64)
    unigram = np.add.reduceat(-np.log2(np.maximum(counts, 1e-300) / counts.sum())[ev.y_np], ev.noff_np[:-1])
    dtab = np.zeros((16, Q))
    np.add.at(dtab, (np.minimum(tr.deg_np, 15), tr.y_np), 1.0)
    dtab = (dtab + 1e-3) / (dtab + 1e-3).sum(1, keepdims=True)                  # element frequency given skeleton degree
    by_degree = np.add.reduceat(-np.log2(dtab[np.minimum(ev.deg_np, 15), ev.y_np]), ev.noff_np[:-1])
    obs_val = valence_ok(ev.y_np, ev, z_of_state)
    res = dict(
        experiment="T0-i GEOM-Drugs elements from the unlabelled skeleton", eval_split=ev_name, smoke=a.smoke, seed=0,
        n_molecules_prepared=n_all, n_unique=len(uniq), n_train=tr.M, n_val=va.M, n_val_subset_for_stopping=va_sub.M, n_eval=ev.M,
        states=[SYMBOL.get(z, str(z)) for z in train_el] + ["reserved (unseen element)"], Q=Q,
        eval_atoms_with_unseen_element=n_unseen_atoms, eval_molecules_with_unseen_element=n_unseen_mols,
        n_eval_orbit_eq_1=int((ev.orbit == 1).sum()), n_eval_orbit_gt_1=int((ev.orbit > 1).sum()),
        mean_log2_orbit=float(np.log2(ev.orbit.astype(np.float64)).mean()),
        mean_heavy_atoms=float(ev.n_np.mean()), total_heavy_atoms=int(ev.n_np.sum()),
        uniform_bits_per_heavy_atom=dict(over_elements_seen_in_training=math.log2(Q - 1), over_model_states_including_reserved=math.log2(Q)),
        uniform_bits_per_molecule=float(math.log2(Q - 1) * ev.n_np.mean()),
        reference_train_element_frequency=by_orbit(unigram, ev),
        reference_train_element_frequency_given_degree=by_orbit(by_degree, ev),
        observed_valence_ok_share=float(obs_val.mean()),
        valence_rule="skeleton degree <= 4 (C, Si), 3 (N, B), 2 (O), 1 (F, Cl, Br, I), 6 (S), 5 (P); other states unconstrained",
        network=f"sparse GIN, 5 layers, hidden {a.hid}, residual + LayerNorm, input = skeleton degree embedding "
                "(ar: plus embedding of the element already placed or a mask token)",
        pair_scope="one-body tables and pair tables on bonded pairs only; trained by pseudo-likelihood; evaluated with exact "
                   f"log Z by variable elimination (min-fill order, float64), induced width at most {WMAX}",
        ar_training=f"{a.ar_k} prefixes sampled per molecule per step; evaluation over every position",
        grid=[dict(lr=lr, wd=wd) for lr, wd in grid], epochs=a.epochs, batch_size=a.bs,
        optimiser="AdamW, cosine learning-rate decay to 0, gradient-norm clip 5, loss in nats per heavy atom",
        selection="stopping epoch: lowest exact bits/molecule on the fixed validation subset; setting: lowest exact "
                  "bits/molecule on the full validation split at the stopping epoch; test evaluated once per model",
        models={}, job_ids=sorted({j for r in runs.values() for j in r["job_id"].split(",")} | {os.environ.get("SLURM_JOB_ID", "none")}),
    )
    gen = torch.Generator(device=dev).manual_seed(0)
    permol = dict(mol=np.array([r["mol"] for r in ev.recs]), orbit=ev.orbit, n_atoms=ev.n_np)
    nets = {}
    for kind in KINDS:
        cands = [runs[(kind, lr, wd)] for lr, wd in grid]
        sel = min(cands, key=lambda r: r["val_full_bits"])
        net = build_net(kind, Q, sel["hid"]).to(dev)
        net.load_state_dict(sel["state"])
        nets[kind] = net
        t0 = time.time()
        e = evaluate(net, ev, pool, sample=True, gen=gen)
        sv = valence_ok(e["sample"], ev, z_of_state)
        same = np.add.reduceat((e["sample"] != ev.y_np).astype(np.int64), ev.noff_np[:-1]) == 0
        m = dict(
            selected=dict(lr=sel["lr"], wd=sel["wd"], stopping_epoch=sel["best_epoch"], val_full_bits=sel["val_full_bits"],
                          val_subset_bits=sel["best_val_subset_bits"]),
            params=sel["params"], train_seconds_selected_setting=sel["train_seconds"],
            train_seconds_whole_grid=float(sum(r["train_seconds"] for r in cands)), eval_seconds=time.time() - t0,
            nll_bits=by_orbit(e["bits"], ev),
            sample_valence_ok_share=float(sv.mean()),
            sample_valence_ok_share_by_orbit=dict(orbit_eq_1=float(sv[ev.orbit == 1].mean()), orbit_gt_1=float(sv[ev.orbit > 1].mean())),
            sample_identical_to_observed_share=float(same.mean()),
            sample_reserved_state_atoms=int((e["sample"] == Q - 1).sum()),
            grid=[dict(lr=r["lr"], wd=r["wd"], stopping_epoch=r["best_epoch"], val_subset_bits=r["best_val_subset_bits"],
                       val_full_bits=r["val_full_bits"], val_full_pl_bits=r["val_full_pl_bits"],
                       train_seconds=r["train_seconds"], job_id=r["job_id"], curve=r["curve"]) for r in cands],
        )
        if kind == "pair":
            m["pseudo_likelihood_bits"] = by_orbit(e["pl_bits"], ev)
            m["too_wide_for_exact_evaluation"] = len(e["too_wide"])
            widths = np.array([p[2] for p in ev.plans])
            m["induced_width_histogram"] = {int(k): int(v) for k, v in zip(*np.unique(widths, return_counts=True))}
            m["sampling"] = "exact ancestral sampling through the elimination order"
            permol["pair_pl_bits"], permol["pair_logZ"] = e["pl_bits"], e["logZ"]
        res["models"][kind] = m
        permol[kind + "_bits"], permol[kind + "_sample"] = e["bits"], e["sample"]
        log(kind, json.dumps({k: v for k, v in m.items() if k != "grid"}))
    for other in ("indep", "ar"):
        res[f"paired_bits_{other}_minus_pair"] = by_orbit(permol[other + "_bits"] - permol["pair_bits"], ev)
    res["paired_bits_indep_minus_ar"] = by_orbit(permol["indep_bits"] - permol["ar_bits"], ev)

    # ---- orbit-level likelihood: probability of the molecule as an object = sum of p over the distinct images of the
    #      observed assignment under the automorphisms of the skeleton. Added after the QM9 results were seen (see note).
    CAP = 64
    cov, members, owner, first, mism = [], [], [], [], 0
    for m, r in enumerate(ev.recs):
        if r["orbit"] > CAP:
            continue
        orb = [tuple(r["el"])] if r["orbit"] == 1 else orbit_members(len(r["el"]), r["edges"], r["el"])
        mism += len(orb) != r["orbit"]
        first.append(len(members))
        for el in orb:
            members.append(dict(el=list(el), edges=r["edges"], orbit=r["orbit"], mol=r["mol"]))
            owner.append(len(cov))
        cov.append(m)
    cov, owner, first = np.array(cov), np.array(owner), np.array(first)
    S_orb = Split(members, state_of, Q, dev)
    S_orb.Qmask = Q
    orb_c, log2orb = ev.orbit[cov], np.log2(ev.orbit[cov].astype(np.float64))
    ol, plain = {}, {}
    for kind in KINDS:
        b = evaluate(nets[kind], S_orb, pool)["bits"]                 # one value per orbit member
        mn = np.full(len(cov), np.inf)
        np.minimum.at(mn, owner, b)
        acc = np.zeros(len(cov))
        np.add.at(acc, owner, 2.0 ** (-(b - mn[owner])))
        ol[kind], plain[kind] = mn - np.log2(acc), b[first]
    res["orbit_level"] = dict(
        note="This metric was added after the QM9 results were seen (request of the coordinator, 2026-12-21). It was added "
             "before any GEOM-Drugs model was trained beyond a one-epoch check and before the test split was evaluated.",
        definition="-log2( sum over the distinct images s' of the observed assignment under Aut(skeleton) of p(s') ), each "
                   "image evaluated explicitly by every model (ar: chain rule in the dataset's atom order for each image)",
        cap_distinct_members=CAP, n_eval=ev.M, n_covered=int(len(cov)), n_not_covered=int(ev.M - len(cov)),
        n_covered_orbit_eq_1=int((orb_c == 1).sum()), n_covered_orbit_gt_1=int((orb_c > 1).sum()),
        assignments_evaluated=len(members), enumerated_orbit_size_differs_from_stored=int(mism),
        mean_log2_orbit=stats_by_orbit(log2orb, orb_c),
        models={k: dict(orbit_level_bits=stats_by_orbit(ol[k], orb_c), plain_nll_bits_same_subset=stats_by_orbit(plain[k], orb_c),
                        plain_minus_orbit_level_bits=stats_by_orbit(plain[k] - ol[k], orb_c),
                        max_abs_diff_from_plain_minus_log2_orbit=float(np.abs(ol[k] - (plain[k] - log2orb)).max()),
                        max_abs_diff_plain_here_vs_main_evaluation=float(np.abs(plain[k] - permol[k + "_bits"][cov]).max()))
                for k in KINDS},
        paired_orbit_level_bits_indep_minus_pair=stats_by_orbit(ol["indep"] - ol["pair"], orb_c),
        paired_orbit_level_bits_ar_minus_pair=stats_by_orbit(ol["ar"] - ol["pair"], orb_c),
        paired_orbit_level_bits_indep_minus_ar=stats_by_orbit(ol["indep"] - ol["ar"], orb_c),
    )
    permol["orbit_level"] = dict(index_in_eval=cov, **{k + "_bits": ol[k] for k in KINDS})
    log("orbit level", json.dumps({k: v for k, v in res["orbit_level"].items() if k not in ("note", "definition")}))

    # ---- checks
    chk = dict(elimination_vs_brute_force_synthetic=selftest())
    with torch.no_grad():
        net = nets["pair"]
        small = [m for m in np.argsort(ev.n_np, kind="stable")[:400] if ev.n_np[m] <= (6 if Q <= 13 else 5)]
        ringed = [m for m in small if ev.ne_np[m] >= ev.n_np[m]]
        pick = (ringed[:4] + [m for m in small if m not in ringed][:4])[:8]
        rows = []
        for m in pick:
            b = ev.batch(torch.tensor([m], device=dev))
            u, th = net.tables(b["deg"], b["ei"])
            u, th = u.double().cpu().numpy(), th.double().cpu().numpy()
            edges = [tuple(x) for x in ev.recs[m]["edges"]]
            n = int(ev.n_np[m])
            order, width = elim_order(n, edges)
            lz, _ = ve_forward(n, edges, order, u, th)
            bf = brute_logZ(n, edges, u, th)
            rows.append(dict(mol=int(ev.recs[m]["mol"]), atoms=n, bonds=len(edges), rings=len(edges) - n + 1, joint_states=Q ** n,
                             induced_width=width, logZ_elimination=lz, logZ_brute_force=bf, abs_diff=abs(lz - bf)))
        chk["elimination_vs_brute_force_on_selected_pair_model"] = rows
        # renumbering the atoms at random must not change the probability under indep and pair (float64 networks)
        g = np.random.default_rng(0)
        diffs = {"indep": 0.0, "pair": 0.0}
        some = g.choice(ev.M, size=min(50, ev.M), replace=False)
        for kind in ("indep", "pair"):
            n64 = build_net(kind, Q, runs[(kind,) + grid[0]]["hid"]).to(dev).double()
            n64.load_state_dict(nets[kind].state_dict())
            n64.eval()
            for m in some:
                r = ev.recs[m]
                n = len(r["el"])
                y = ev.y_np[ev.noff_np[m]:ev.noff_np[m + 1]]
                vals = []
                for p in (np.arange(n), g.permutation(n)):
                    edges = [tuple(sorted((int(p[i]), int(p[j])))) for i, j in r["edges"]]
                    yy = np.zeros(n, dtype=np.int64)
                    yy[p] = y
                    ei = torch.tensor(edges, device=dev).T.reshape(2, -1)
                    deg = torch.zeros(n, dtype=torch.long, device=dev)
                    deg.index_add_(0, ei.reshape(-1), torch.ones(ei.numel(), dtype=torch.long, device=dev))
                    if kind == "indep":
                        lp = torch.log_softmax(n64.unary(deg, ei), -1)[torch.arange(n), torch.tensor(yy, device=dev)].sum().item()
                    else:
                        u, th = n64.tables(deg, ei)
                        u, th = u.cpu().numpy(), th.cpu().numpy()
                        order, width = elim_order(n, edges)
                        if width > WMAX:
                            continue
                        lp = energy(edges, u, th, yy.tolist()) - ve_forward(n, edges, order, u, th)[0]
                    vals.append(lp / LN2)
                if len(vals) == 2:
                    diffs[kind] = max(diffs[kind], abs(vals[0] - vals[1]))
        chk["max_abs_change_in_bits_under_random_atom_renumbering_50_molecules"] = diffs
    chk["below_uniform"] = {k: bool(res["models"][k]["nll_bits"]["all"]["bits_per_heavy_atom"] < math.log2(Q - 1)) for k in KINDS}
    res["checks"] = chk
    res["wall_seconds_this_job"] = time.time() - t_start
    log("checks", json.dumps({k: v for k, v in chk.items() if k != "elimination_vs_brute_force_synthetic"}))
    out_json.write_text(json.dumps(res, indent=1))
    torch.save(permol, ROOT / "results" / "t0" / f"{tag}_permol.pt")
    log("wrote", out_json)


if __name__ == "__main__":
    main()
