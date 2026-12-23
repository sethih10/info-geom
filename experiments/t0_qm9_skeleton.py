"""T0-g step 2: QM9, predict the elements (C, N, O, F) of the heavy atoms from the unlabelled bond skeleton.

Three output distributions on top of the same dense GIN (5 layers, hidden 128, input = skeleton degree only):
  indep : per-atom categorical outputs                               p(s) = prod_i p_i(s_i)
  pair  : log p(s) = sum_i u_i(s_i) + sum_{i<j} theta_ij(s_i,s_j) - log Z, Z summed EXACTLY over all 4^n states,
          ALL pairs i<j, theta_ij = T(h_i,h_j,d_ij) + T(h_j,h_i,d_ij)^T with d_ij the graph distance
  ar    : one atom after another in the dataset's heavy-atom order, teacher forcing over all prefixes

Run (one command):   python experiments/t0_qm9_skeleton.py          (or: sbatch experiments/t0_qm9_skeleton.sbatch)
  - trains the grid (lr x weight decay, best validation epoch) for each model; finished settings are cached in
    results/t0/qm9_skeleton_ckpt/ so an interrupted job continues where it stopped when the command is repeated;
  - then selects on validation, evaluates the test split ONCE per model, writes results/t0/qm9_skeleton.json
    (and per-molecule raw values in results/t0/qm9_skeleton_permol.pt). It refuses to evaluate test a second time
    unless --force is given.
  --smoke : tiny run for checking the code; never touches the test split (evaluates on validation molecules).
"""
import argparse, copy, itertools, json, math, os, pathlib, sys, time

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from networkx.algorithms.isomorphism import GraphMatcher

ROOT = pathlib.Path(__file__).resolve().parents[1]
N, Q = 9, 4            # at most 9 heavy atoms, 4 elements
NA, NB = 5, 4          # the 4^9 states are enumerated as 4^5 (atoms 0..4) times 4^4 (atoms 5..8)
EL = [6, 7, 8, 9]
MAXVAL = torch.tensor([4, 3, 2, 1])
LN2 = math.log(2.0)
KINDS = ["indep", "pair", "ar"]
GRID = [(1e-3, 0.0), (1e-3, 1e-2), (3e-4, 0.0), (3e-4, 1e-2)]   # (learning rate, weight decay), fixed before running


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- data
def load_records():
    recs = torch.load(ROOT / "data" / "qm9_prep.pt", weights_only=False)
    known = {(r["skel"], r["lab"]) for r in recs}
    first = {}
    for r in recs:                       # merge duplicates: keep the first record of each (skeleton, labelled) pair
        first.setdefault((r["skel"], r["lab"]), r)
    return recs, list(first.values()), known


def tensorise(rs):
    M = len(rs)
    A = torch.zeros(M, N, N)
    mask = torch.zeros(M, N, dtype=torch.bool)
    y = torch.zeros(M, N, dtype=torch.long)
    for m, r in enumerate(rs):
        n = len(r["el"])
        mask[m, :n] = True
        y[m, :n] = torch.tensor([EL.index(e) for e in r["el"]])
        for i, j in r["edges"]:
            A[m, i, j] = A[m, j, i] = 1.0
    D = torch.where(A > 0, 1.0, float("inf"))          # graph distances by Floyd-Warshall
    D[:, torch.arange(N), torch.arange(N)] = 0.0
    for k in range(N):
        D = torch.minimum(D, D[:, :, k:k + 1] + D[:, k:k + 1, :])
    pm = mask[:, :, None] & mask[:, None, :]
    dist = torch.where(pm & torch.isfinite(D), D, torch.tensor(float(N))).long()   # N = "padding / not connected"
    return dict(A=A, mask=mask, y=y, deg=A.sum(-1).long(), dist=dist, n=mask.sum(1),
                orbit=torch.tensor([r["orbit"] for r in rs]))


def to_dev(d, dev):
    return {k: v.to(dev) for k, v in d.items()}


def take(d, idx):
    return {k: v[idx] for k, v in d.items()}


# ----------------------------------------------------------------------------- model
class Net(nn.Module):
    """Dense GIN on the padded skeleton. Input: degree (and, for 'ar' only, the element already assigned or a mask token)."""

    def __init__(self, kind, hid=128, layers=5):
        super().__init__()
        self.kind = kind
        self.deg = nn.Embedding(8, hid)
        if kind == "ar":
            self.state = nn.Embedding(Q + 1, hid)       # 4 elements + mask token
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, hid)) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(layers)])
        self.eps = nn.Parameter(torch.zeros(layers))
        self.head = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, Q))
        if kind == "pair":
            self.demb = nn.Embedding(N + 1, 32)
            self.pair = nn.Sequential(nn.Linear(2 * hid + 32, hid), nn.ReLU(), nn.Linear(hid, Q * Q))

    def encode(self, deg, A, state=None):
        h = self.deg(deg)
        if self.kind == "ar":
            h = h + self.state(state)
        for l, (mlp, norm) in enumerate(zip(self.mlps, self.norms)):
            h = h + norm(mlp((1.0 + self.eps[l]) * h + A @ h))       # GIN update (sum over neighbours), residual
        return h

    def unary(self, deg, A, state=None):
        return self.head(self.encode(deg, A, state))                 # [B, N, Q]

    def tables(self, deg, A, dist, mask):
        """One-body tables u [B,N,Q] and pair tables theta [B,N,N,Q,Q] with theta_ij(a,b) = theta_ji(b,a)."""
        h = self.encode(deg, A)
        B = h.shape[0]
        u = self.head(h) * mask[..., None]
        hi = h[:, :, None, :].expand(B, N, N, -1)
        hj = h[:, None, :, :].expand(B, N, N, -1)
        T = self.pair(torch.cat([hi, hj, self.demb(dist)], -1)).view(B, N, N, Q, Q)
        th = T + T.permute(0, 2, 1, 4, 3)                            # T_ij(a,b) + T_ji(b,a)
        pm = mask[:, :, None] & mask[:, None, :] & ~torch.eye(N, dtype=torch.bool, device=h.device)
        return u, th * pm[..., None, None]


class Enum:
    """All 4^5 states of atoms 0..4 and all 4^4 states of atoms 5..8, as one-hot matrices."""

    def __init__(self, dev, dtype):
        def states(k):
            s = torch.arange(Q ** k)
            return torch.stack([(s // Q ** (k - 1 - i)) % Q for i in range(k)], 1)      # [4^k, k]
        self.SA, self.SB = states(NA).to(dev), states(NB).to(dev)
        self.XA = F.one_hot(self.SA, Q).reshape(Q ** NA, NA * Q).to(dtype)
        self.XB = F.one_hot(self.SB, Q).reshape(Q ** NB, NB * Q).to(dtype)
        # a state is allowed for a molecule with n atoms only if all padding atoms (index >= n) sit in state 0
        self.validA = torch.stack([(self.SA[:, min(n, NA):] == 0).all(1) for n in range(N + 1)])
        self.validB = torch.stack([(self.SB[:, max(n - NA, 0):] == 0).all(1) for n in range(N + 1)])


def energy_table(u, th, n, en):
    """E[b, sA, sB] = sum_i u_i(s_i) + sum_{i<j} theta_ij(s_i,s_j) for every joint state; -inf on padding states."""
    B = u.shape[0]
    a = NA * Q
    Th = th.permute(0, 1, 3, 2, 4).reshape(B, N * Q, N * Q)          # symmetric [(i,a),(j,b)] matrix, zero diagonal blocks
    uf = u.reshape(B, N * Q)
    EA = uf[:, :a] @ en.XA.T + 0.5 * ((en.XA @ Th[:, :a, :a]) * en.XA).sum(-1)
    EB = uf[:, a:] @ en.XB.T + 0.5 * ((en.XB @ Th[:, a:, a:]) * en.XB).sum(-1)
    EA = EA.masked_fill(~en.validA[n], float("-inf"))
    EB = EB.masked_fill(~en.validB[n], float("-inf"))
    cross = (en.XA @ Th[:, :a, a:]) @ en.XB.T                         # [B, 4^5, 4^4]
    return EA[:, :, None] + EB[:, None, :] + cross


def energy_of(u, th, y):
    B = u.shape[0]
    Y = F.one_hot(y, Q).reshape(B, N * Q).to(u.dtype)
    Th = th.permute(0, 1, 3, 2, 4).reshape(B, N * Q, N * Q)
    return (Y * u.reshape(B, N * Q)).sum(-1) + 0.5 * ((Y[:, None, :] @ Th).squeeze(1) * Y).sum(-1)


def ar_logits(net, b):
    """Teacher forcing: row t of the expanded batch shows the elements of atoms < t and a mask token elsewhere."""
    B = b["y"].shape[0]
    t = torch.arange(N, device=b["y"].device)
    assigned = (t[None, :] < t[:, None])[None] & b["mask"][:, None, :]          # [B, t, i]
    state = torch.where(assigned, b["y"][:, None, :].expand(B, N, N), torch.full_like(assigned, Q, dtype=torch.long))
    lg = net.unary(b["deg"].repeat_interleave(N, 0), b["A"].repeat_interleave(N, 0), state.reshape(B * N, N))
    return lg.view(B, N, N, Q)[:, t, t]                                          # prediction for atom t in row t


def nll_nats(net, b, en):
    """Negative log-likelihood of the observed elements, in nats, one value per molecule."""
    if net.kind == "pair":
        u, th = net.tables(b["deg"], b["A"], b["dist"], b["mask"])
        u, th = u.to(en.XA.dtype), th.to(en.XA.dtype)
        E = energy_table(u, th, b["n"], en)
        return torch.logsumexp(E.flatten(1), 1) - energy_of(u, th, b["y"])
    lg = net.unary(b["deg"], b["A"]) if net.kind == "indep" else ar_logits(net, b)
    lp = F.log_softmax(lg.double() if en.XA.dtype == torch.float64 else lg, -1)
    return -(lp.gather(-1, b["y"][..., None]).squeeze(-1) * b["mask"]).sum(1)


@torch.no_grad()
def eval_bits(net, d, en64, bs=256):
    net.eval()
    out = [nll_nats(net, take(d, slice(i, i + bs)), en64) for i in range(0, d["y"].shape[0], bs)]
    return torch.cat(out) / LN2            # bits per molecule, float64


@torch.no_grad()
def decode(net, d, en64, gen, bs=256):
    """Most probable assignment (exact for pair, per-atom for indep, greedy for ar) and ONE sample per molecule."""
    net.eval()
    best, samp = [], []
    for i in range(0, d["y"].shape[0], bs):
        b = take(d, slice(i, i + bs))
        B = b["y"].shape[0]
        if net.kind == "pair":
            u, th = net.tables(b["deg"], b["A"], b["dist"], b["mask"])
            E = energy_table(u.double(), th.double(), b["n"], en64).flatten(1)
            k = E.argmax(1)
            s = torch.multinomial(torch.softmax(E, 1), 1, generator=gen).squeeze(1)
            best.append(torch.cat([en64.SA[k // Q ** NB], en64.SB[k % Q ** NB]], 1))
            samp.append(torch.cat([en64.SA[s // Q ** NB], en64.SB[s % Q ** NB]], 1))
        elif net.kind == "indep":
            p = torch.softmax(net.unary(b["deg"], b["A"]).double(), -1)
            best.append(p.argmax(-1) * b["mask"])
            samp.append(torch.multinomial(p.view(B * N, Q), 1, generator=gen).view(B, N) * b["mask"])
        else:
            for greedy, dst in ((True, best), (False, samp)):
                state = torch.full((B, N), Q, dtype=torch.long, device=b["y"].device)
                for t in range(N):
                    p = torch.softmax(net.unary(b["deg"], b["A"], state)[:, t].double(), -1)
                    s = p.argmax(-1) if greedy else torch.multinomial(p, 1, generator=gen).squeeze(1)
                    state[:, t] = torch.where(b["mask"][:, t], s, torch.full_like(s, Q))
                dst.append(torch.where(b["mask"], state, torch.zeros_like(state)))
    return torch.cat(best), torch.cat(samp)


# ----------------------------------------------------------------------------- training of one setting
def train_one(kind, lr, wd, epochs, tr, va, dev, en32, en64, bs, path):
    torch.manual_seed(0)
    np.random.seed(0)
    net = Net(kind).to(dev)
    gen = torch.Generator(device=dev).manual_seed(0)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    M = tr["y"].shape[0]
    steps = epochs * math.ceil(M / bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    curve, best, best_ep, best_state = [], float("inf"), -1, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(M, device=dev, generator=gen)
        tot, cnt = 0.0, 0
        for i in range(0, M, bs):
            b = take(tr, perm[i:i + bs])
            nll = nll_nats(net, b, en32)
            loss = nll.sum() / b["mask"].sum()                       # nats per heavy atom
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += nll.sum().item()
            cnt += b["y"].shape[0]
        vb = eval_bits(net, va, en64).mean().item()
        curve.append(dict(epoch=ep, train_bits=tot / cnt / LN2, val_bits=vb, seconds=time.time() - t0))
        if vb < best:
            best, best_ep = vb, ep
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            log(f"{kind} lr={lr} wd={wd} epoch {ep}/{epochs} train {tot / cnt / LN2:.4f} val {vb:.4f} bits/mol "
                f"(best {best:.4f} at {best_ep}) {time.time() - t0:.0f}s")
    rec = dict(kind=kind, lr=lr, wd=wd, epochs=epochs, batch_size=bs, best_val_bits=best, best_epoch=best_ep,
               train_seconds=time.time() - t0, curve=curve, params=sum(p.numel() for p in net.parameters()),
               job_id=os.environ.get("SLURM_JOB_ID", "none"), state=best_state)
    torch.save(rec, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)                             # atomic: a killed job leaves no half-written file
    return rec


# ----------------------------------------------------------------------------- final evaluation helpers
def lab_hash(edges, els):
    G = nx.Graph()
    for k, e in enumerate(els):
        G.add_node(k, el=str(e))
    G.add_edges_from(edges)
    return nx.weisfeiler_lehman_graph_hash(G, node_attr="el", iterations=5, digest_size=16)


def mean_se(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return dict(mean=None, se=None, n=0)
    return dict(mean=float(x.mean()), se=float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None, n=int(len(x)))


def by_orbit(x, orbit):
    x = np.asarray(x, dtype=np.float64)
    return dict(all=mean_se(x), orbit_eq_1=mean_se(x[orbit == 1]), orbit_gt_1=mean_se(x[orbit > 1]))


def valence_ok(s, d):
    return ((d["deg"] <= MAXVAL.to(s.device)[s]) | ~d["mask"]).all(1)


def brute_force_sum(net, d, m, en64):
    """Sanity (i): sum of p over all 4^n states, with the states enumerated by a separate, direct code path."""
    b = take(d, slice(m, m + 1))
    u, th = net.tables(b["deg"], b["A"], b["dist"], b["mask"])
    u, th = u[0].double().cpu(), th[0].double().cpu()
    n = int(b["n"][0])
    logZ = torch.logsumexp(energy_table(u[None].to(en64.XA.device), th[None].to(en64.XA.device), b["n"], en64).flatten(1), 1)[0].cpu()
    S = torch.tensor(list(itertools.product(range(Q), repeat=n)))          # [4^n, n]
    E = torch.zeros(S.shape[0], dtype=torch.float64)
    for i in range(n):
        E += u[i, S[:, i]]
        for j in range(i + 1, n):
            E += th[i, j, S[:, i], S[:, j]]
    y = b["y"][0, :n].cpu()
    e_obs = sum(u[i, y[i]] for i in range(n)) + sum(th[i, j, y[i], y[j]] for i in range(n) for j in range(i + 1, n))
    e_fast = energy_of(u[None], th[None], b["y"].cpu())[0]
    return dict(n_atoms=n, n_states=int(S.shape[0]), sum_p=float(torch.exp(E - logZ).sum()),
                observed_energy_abs_diff_between_code_paths=float(abs(e_obs - e_fast)))


@torch.no_grad()
def marginals(net, b, en64):
    if net.kind == "indep":
        return torch.softmax(net.unary(b["deg"], b["A"]), -1)
    u, th = net.tables(b["deg"], b["A"], b["dist"], b["mask"])
    P = torch.softmax(energy_table(u, th, b["n"], en64).flatten(1), 1).view(-1, Q ** NA, Q ** NB)
    return torch.cat([(P.sum(2) @ en64.XA).view(-1, NA, Q), (P.sum(1) @ en64.XB).view(-1, NB, Q)], 1)


def symmetry_check(nets, d, rs, en64, n_mol=200):
    """Sanity (ii): atoms exchanged by a skeleton automorphism must get identical marginals (networks run in float64)."""
    out = {k: dict(max_abs_diff=0.0, n_molecules=0, n_atom_pairs=0) for k in nets}
    example = None
    nets64 = {k: copy.deepcopy(v).double().eval() for k, v in nets.items()}
    done = 0
    for m, r in enumerate(rs):
        if r["aut_skel"] <= 1 or len(r["el"]) < 2:
            continue
        G = nx.Graph()
        G.add_nodes_from(range(len(r["el"])))
        G.add_edges_from(r["edges"])
        pairs = set()
        for k, iso in enumerate(GraphMatcher(G, G).isomorphisms_iter()):
            pairs |= {(i, j) for i, j in iso.items() if i < j}
            if k >= 200:
                break
        if not pairs:
            continue
        b = take(d, slice(m, m + 1))
        b["A"] = b["A"].double()
        for k, net in nets64.items():
            mg = marginals(net, b, en64)[0]
            diff = max(float((mg[i] - mg[j]).abs().max()) for i, j in pairs)
            o = out[k]
            o["max_abs_diff"] = max(o["max_abs_diff"], diff)
            o["n_molecules"] += 1
            o["n_atom_pairs"] += len(pairs)
            if example is None or (example["mol"] == r["mol"] and k not in example["marginals"]):
                i, j = sorted(pairs)[0]
                if example is None:
                    example = dict(mol=r["mol"], elements=r["el"], edges=[list(e) for e in r["edges"]], atoms=[i, j], marginals={})
                example["marginals"][k] = dict(atom_i=mg[i].tolist(), atom_j=mg[j].tolist())
        done += 1
        if done >= n_mol:
            break
    return dict(per_model=out, example=example)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--smoke", action="store_true", help="tiny check run; evaluates on validation molecules, never on test")
    ap.add_argument("--smoke-train", type=int, default=4096)
    ap.add_argument("--smoke-eval", type=int, default=512)
    ap.add_argument("--force", action="store_true", help="allow overwriting an existing final json (re-evaluates test)")
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--time-budget-min", type=float, default=0.0,
                    help="stop cleanly before a setting that would not finish within this many minutes (0 = no limit); "
                         "repeat the command to continue")
    args = ap.parse_args()

    tag = "qm9_skeleton_smoke" if args.smoke else "qm9_skeleton"
    out_json = ROOT / "results" / "t0" / f"{tag}.json"
    ckpt = ROOT / "results" / "t0" / f"{tag}_ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    if out_json.exists() and not args.force and not args.smoke:
        sys.exit(f"{out_json} exists: the test split was already evaluated. Use --force to redo it.")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "", "job", os.environ.get("SLURM_JOB_ID", "none"))

    recs, uniq, known = load_records()
    split = {s: [r for r in uniq if r["split"] == s] for s in ("train", "val", "test")}
    if args.smoke:
        split["train"] = split["train"][:args.smoke_train]
        split["val"] = split["val"][:args.smoke_eval]
        split["test"] = []                                            # not available in smoke mode
    eval_name = "val" if args.smoke else "test"
    log("unique (skeleton, elements) pairs", len(uniq), {s: len(v) for s, v in split.items()})
    tr, va = to_dev(tensorise(split["train"]), dev), to_dev(tensorise(split["val"]), dev)
    en32, en64 = Enum(dev, torch.float32), Enum(dev, torch.float64)

    # ---- stage 1: grid, validation only
    grid = GRID[:2] if args.smoke else GRID
    runs, t_start, longest = {}, time.time(), 180.0
    for kind in KINDS:
        for lr, wd in grid:
            path = ckpt / f"{kind}_lr{lr:g}_wd{wd:g}_ep{args.epochs}.pt"
            if path.exists():
                rec = torch.load(path, weights_only=False)
                log(f"cached {path.name}: best val {rec['best_val_bits']:.4f} at epoch {rec['best_epoch']}")
            else:
                if args.time_budget_min and time.time() - t_start + 1.3 * longest > 60 * args.time_budget_min:
                    log("time budget reached before", path.name, "- repeat the command to continue")
                    return
                rec = train_one(kind, lr, wd, args.epochs, tr, va, dev, en32, en64, args.bs, path)
                longest = max(longest if len(runs) else 0.0, rec["train_seconds"])
            runs[(kind, lr, wd)] = rec
    if args.train_only:
        return

    # ---- stage 2: select on validation, evaluate the evaluation split once per model
    ev_recs = split[eval_name]
    ev = to_dev(tensorise(ev_recs), dev)
    orbit = np.array([r["orbit"] for r in ev_recs])
    n_atoms = np.array([len(r["el"]) for r in ev_recs])
    obs_hash_ok = float(np.mean([lab_hash(r["edges"], r["el"]) == r["lab"] for r in ev_recs]))
    el_counts = torch.bincount(tr["y"][tr["mask"]], minlength=Q).double()
    unigram = -(torch.log2(el_counts / el_counts.sum()).to(dev)[ev["y"]] * ev["mask"]).sum(1).cpu().numpy()
    res = dict(
        experiment="T0-g QM9 elements from the unlabelled skeleton", eval_split=eval_name, smoke=args.smoke, seed=0,
        n_unique=len(uniq), n_train=len(split["train"]), n_val=len(split["val"]), n_eval=len(ev_recs),
        n_eval_orbit_eq_1=int((orbit == 1).sum()), n_eval_orbit_gt_1=int((orbit > 1).sum()),
        mean_log2_orbit=float(np.log2(orbit).mean()),
        mean_log2_orbit_given_orbit_gt_1=float(np.log2(orbit[orbit > 1]).mean()),
        mean_heavy_atoms=float(n_atoms.mean()), uniform_bits_per_molecule=float(2.0 * n_atoms.mean()),
        train_frequency_baseline_bits=by_orbit(unigram, orbit),
        observed_valence_ok_share=float(valence_ok(ev["y"], ev).double().mean()),
        observed_hash_recomputed_equals_stored_share=obs_hash_ok,
        network="dense GIN, 5 layers, hidden 128, residual + LayerNorm, input = skeleton degree embedding "
                "(ar: plus embedding of assigned element or mask token)",
        pair_scope="all pairs i<j (at most 36), exact Z over 4^n states",
        grid=[dict(lr=lr, wd=wd) for lr, wd in grid], epochs=args.epochs, batch_size=args.bs,
        optimiser="AdamW, cosine learning-rate decay to 0 over the run, gradient-norm clip 5, loss = nats per heavy atom; "
                  "stopping epoch = best validation epoch",
        models={}, job_ids=sorted({r["job_id"] for r in runs.values()} | {os.environ.get("SLURM_JOB_ID", "none")}),
    )
    gen = torch.Generator(device=dev).manual_seed(0)
    nets, permol = {}, dict(mol=[r["mol"] for r in ev_recs], orbit=orbit, n_atoms=n_atoms)
    for kind in KINDS:
        cands = [runs[(kind, lr, wd)] for lr, wd in grid]
        sel = min(cands, key=lambda r: r["best_val_bits"])
        net = Net(kind).to(dev)
        net.load_state_dict(sel["state"])
        net.eval()
        nets[kind] = net
        t0 = time.time()
        bits = eval_bits(net, ev, en64).cpu().numpy()
        best, samp = decode(net, ev, en64, gen)
        val_ok = valence_ok(samp, ev).cpu().numpy()
        best_val_ok = valence_ok(best, ev).cpu().numpy()
        best_c, samp_c = best.cpu().numpy(), samp.cpu().numpy()
        recov, real, same = [], [], []
        for m, r in enumerate(ev_recs):
            n = len(r["el"])
            recov.append(lab_hash(r["edges"], [EL[a] for a in best_c[m, :n]]) == r["lab"])
            h = lab_hash(r["edges"], [EL[a] for a in samp_c[m, :n]])
            real.append((r["skel"], h) in known)
            same.append(h == r["lab"])
        recov, real, same = np.array(recov), np.array(real), np.array(same)
        res["models"][kind] = dict(
            selected=dict(lr=sel["lr"], wd=sel["wd"], stopping_epoch=sel["best_epoch"], val_bits=sel["best_val_bits"]),
            params=sel["params"],
            train_seconds_selected_setting=sel["train_seconds"],
            train_seconds_whole_grid=float(sum(r["train_seconds"] for r in cands)),
            eval_seconds=time.time() - t0,
            nll_bits_per_molecule=by_orbit(bits, orbit),
            recovery_up_to_symmetry=by_orbit(recov, orbit),
            sample_valence_ok_share=float(val_ok.mean()),
            sample_is_qm9_molecule_share=float(real.mean()),
            sample_equals_observed_up_to_symmetry_share=float(same.mean()),
            most_probable_valence_ok_share=float(best_val_ok.mean()),
            grid=[dict(lr=r["lr"], wd=r["wd"], best_val_bits=r["best_val_bits"], best_epoch=r["best_epoch"],
                       train_seconds=r["train_seconds"], job_id=r["job_id"],
                       val_curve=[c["val_bits"] for c in r["curve"]], train_curve=[c["train_bits"] for c in r["curve"]])
                  for r in cands],
        )
        permol[kind] = dict(bits=bits, recovered=recov, sample=samp_c, most_probable=best_c, sample_valence_ok=val_ok,
                            sample_is_qm9=real)
        log(kind, json.dumps({k: v for k, v in res["models"][kind].items() if k != "grid"}))
    # paired differences (positive = pair is better)
    for other in ("indep", "ar"):
        res[f"paired_bits_{other}_minus_pair"] = by_orbit(permol[other]["bits"] - permol["pair"]["bits"], orbit)
    # sanity checks
    with torch.no_grad():
        idx = [m for m in (0, len(ev_recs) // 3, 2 * len(ev_recs) // 3, len(ev_recs) - 1)]
        small = [m for m, r in enumerate(ev_recs) if len(r["el"]) <= 6][:2]
        res["sanity"] = dict(
            i_pair_probabilities_sum=[dict(mol=ev_recs[m]["mol"], **brute_force_sum(nets["pair"], ev, m, en64)) for m in idx + small],
            ii_symmetry=symmetry_check({k: nets[k] for k in ("indep", "pair")}, ev, ev_recs, en64),
            iii_below_uniform={k: bool(res["models"][k]["nll_bits_per_molecule"]["all"]["mean"] < res["uniform_bits_per_molecule"]) for k in KINDS},
        )
    log("sanity", json.dumps(res["sanity"]))
    out_json.write_text(json.dumps(res, indent=1))
    torch.save(permol, ROOT / "results" / "t0" / f"{tag}_permol.pt")
    log("wrote", out_json)


if __name__ == "__main__":
    main()
