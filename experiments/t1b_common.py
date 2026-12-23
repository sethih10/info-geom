"""T1-B, shared code: many-body approximation on a learned binary latent space (notes/PREREG.md, T1-B).
Not run directly. Used by experiments/t1b_run.py, t1b_final.py and t1b_e2e.py.

Model of the data, summed exactly over all 2^K codes b:
    p(s | type) = sum_b p(b | type) * prod_i p(s_i | b, type)
Stage 1: autoencoder (encoder -> K bits by a straight-through threshold; decoder independent per site).
Stage 2: p(b | type), encoder and decoder frozen: many-body (log-linear) of order 1, 2, 3, or a
         one-bit-after-another reference (MADE). Parameters come from a network reading the type.
Bits are coded {0,1} in the log-linear models: log p(b) = sum_i th_i b_i + sum_{i<j} th_ij b_i b_j + ... - log Z.
"""
import itertools, json, math, pathlib, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

ROOT = pathlib.Path(__file__).resolve().parents[1]
NEL, NMAX, MMAX = 89, 3, 6          # elements, max distinct sites in scope, max orbit size (3! = 6)
LN2 = math.log(2.0)


def orbit(elements, group):
    """All distinct assignments obtained by permuting elements among interchangeable sites."""
    out = {tuple(elements)}
    for g in set(group):
        idx = [i for i, x in enumerate(group) if x == g]
        new = set()
        for s in out:
            for perm in set(itertools.permutations([s[i] for i in idx])):
                s2 = list(s)
                for i, v in zip(idx, perm):
                    s2[i] = v
                new.add(tuple(s2))
        out = new
    return sorted(out)


class Task:
    """The common task restricted to types with at most three distinct sites. Type indices are local (0..nT-1)."""

    def __init__(self, device="cpu"):
        d = json.load(open(ROOT / "data" / "mp20_task.json"))
        self.elements = d["elements"]
        self.gtypes = d["types"]
        self.tids = [t for t, ty in enumerate(self.gtypes) if ty["n_sites"] <= NMAX]      # local -> global
        self.g2l = {t: i for i, t in enumerate(self.tids)}
        self.types = [self.gtypes[t] for t in self.tids]
        self.nT = len(self.types)
        mults = sorted({m for ty in d["types"] for m in ty["mult"]})
        self.mult_idx = {m: i + 1 for i, m in enumerate(mults)}
        self.n_mult = len(mults) + 1
        T_sg = torch.zeros(self.nT, dtype=torch.long); T_let = torch.zeros(self.nT, NMAX, dtype=torch.long)
        T_mul = torch.zeros_like(T_let); T_rank = torch.zeros_like(T_let); T_mask = torch.zeros(self.nT, NMAX)
        for i, ty in enumerate(self.types):
            T_sg[i] = ty["sg"]
            seen = {}
            for k in range(ty["n_sites"]):
                T_let[i, k] = ord(ty["letters"][k]) - 96
                T_mul[i, k] = self.mult_idx[ty["mult"][k]]
                T_rank[i, k] = seen.get(ty["group"][k], 0)            # position among its interchangeable sites
                seen[ty["group"][k]] = T_rank[i, k].item() + 1
                T_mask[i, k] = 1.0
        self.T_sg, self.T_let, self.T_mul, self.T_rank, self.T_mask = (x.to(device) for x in (T_sg, T_let, T_mul, T_rank, T_mask))
        self.T_n = torch.tensor([ty["n_sites"] for ty in self.types], device=device)
        self.split = {}
        for sp in ("train", "val", "test"):
            rs = [r for r in d["records"] if r["split"] == sp and r["type"] in self.g2l]
            N = len(rs)
            el = torch.zeros(N, NMAX, dtype=torch.long); mem = torch.zeros(N, MMAX, NMAX, dtype=torch.long)
            mm = torch.zeros(N, MMAX, dtype=torch.bool)
            for j, r in enumerate(rs):
                n = len(r["elements"]); el[j, :n] = torch.tensor(r["elements"])
                ob = orbit(r["elements"], self.gtypes[r["type"]]["group"])
                assert len(ob) == r["orbit_size"]
                for m, s in enumerate(ob):
                    mem[j, m, :n] = torch.tensor(s); mm[j, m] = True
            self.split[sp] = dict(
                ids=[r["id"] for r in rs], type=torch.tensor([self.g2l[r["type"]] for r in rs], device=device),
                el=el.to(device), mem=mem.to(device), mm=mm.to(device),
                novel=torch.tensor([r["novel"] for r in rs], device=device),
                orbit_size=torch.tensor([r["orbit_size"] for r in rs], device=device),
                n_sites=torch.tensor([len(r["elements"]) for r in rs], device=device),
                n_train=torch.tensor([self.gtypes[r["type"]]["n_train"] for r in rs], device=device))
        self.precision_types = [self.g2l[t] for t in d["precision_types"]]
        self.device = device


def mlp(sizes, p=0.0, last_act=False):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2 or last_act:
            layers.append(nn.SiLU())
            if p > 0:
                layers.append(nn.Dropout(p))
    return nn.Sequential(*layers)


class TypeEnc(nn.Module):
    """Structure type -> vector: embeddings of space group number, Wyckoff letter, multiplicity; sum over sites."""

    def __init__(self, task, d, p):
        super().__init__()
        self.sg = nn.Embedding(231, d); self.let = nn.Embedding(28, d); self.mul = nn.Embedding(task.n_mult, d)
        self.site = mlp([2 * d, d, d], p, last_act=True); self.out = mlp([2 * d, d, d], p, last_act=True)

    def forward(self, task, t):
        tok = torch.cat([self.let(task.T_let[t]), self.mul(task.T_mul[t])], -1)
        pooled = (self.site(tok) * task.T_mask[t].unsqueeze(-1)).sum(1)
        return self.out(torch.cat([self.sg(task.T_sg[t]), pooled], -1))


class Encoder(nn.Module):
    """(type, elements on its sites) -> K logits. Sum over sites: invariant under permuting interchangeable sites."""

    def __init__(self, task, K, d, width, p):
        super().__init__()
        self.el = nn.Embedding(NEL, d); self.sg = nn.Embedding(231, d); self.let = nn.Embedding(28, d); self.mul = nn.Embedding(task.n_mult, d)
        self.site = mlp([3 * d, width, width], p, last_act=True); self.out = mlp([width + d, width, K], p)

    def forward(self, task, t, el):
        tok = torch.cat([self.el(el), self.let(task.T_let[t]), self.mul(task.T_mul[t])], -1)
        pooled = (self.site(tok) * task.T_mask[t].unsqueeze(-1)).sum(1)
        return self.out(torch.cat([pooled, self.sg(task.T_sg[t])], -1))


class Decoder(nn.Module):
    """(K bits as +-1, type) -> log-probabilities over 89 elements for each site, independent given the bits."""

    def __init__(self, task, K, d, width, p):
        super().__init__()
        self.K = K
        self.te = TypeEnc(task, d, p)
        self.let = nn.Embedding(28, d); self.mul = nn.Embedding(task.n_mult, d); self.rank = nn.Embedding(NMAX, d)
        self.bits = nn.Linear(K, d)
        self.net = mlp([5 * d, width, width, NEL], p)

    def site_feat(self, task, t):                                  # (B, 3, 4d): depends on the type only
        ctx = self.te(task, t).unsqueeze(1).expand(-1, NMAX, -1)
        return torch.cat([ctx, self.let(task.T_let[t]), self.mul(task.T_mul[t]), self.rank(task.T_rank[t])], -1)

    def forward(self, task, t, pm):                                # pm: (B, K) in {-1, +1} -> (B, 3, 89)
        z = self.bits(pm).unsqueeze(1).expand(-1, NMAX, -1)
        return Fn.log_softmax(self.net(torch.cat([z, self.site_feat(task, t)], -1)), -1)

    def table(self, task, t, allpm):                               # one type t (int) -> (2^K, 3, 89)
        f = self.site_feat(task, torch.tensor([t], device=allpm.device))          # (1, 3, 4d)
        z = self.bits(allpm)                                                       # (2^K, d)
        x = torch.cat([z.unsqueeze(1).expand(-1, NMAX, -1), f.expand(z.shape[0], -1, -1)], -1)
        return Fn.log_softmax(self.net(x), -1)


def all_codes(K, device):
    """(2^K, K) bits in {0,1}; code index c has bit i = (c >> (K-1-i)) & 1 (bit 0 is the most significant)."""
    c = torch.arange(2 ** K, device=device)
    return ((c.unsqueeze(1) >> torch.arange(K - 1, -1, -1, device=device)) & 1).float()


def code_index(bits01):
    K = bits01.shape[1]
    w = 2 ** torch.arange(K - 1, -1, -1, device=bits01.device)
    return (bits01.long() * w).sum(1)


def feature_matrix(K, order, device, dtype=torch.float32):
    """Sufficient statistics of the order-`order` log-linear family on {0,1}^K: (2^K, P). Returns F, list of index tuples."""
    B = all_codes(K, device).to(dtype)
    cols, names = [B], [(i,) for i in range(K)]
    if order >= 2:
        ij = list(itertools.combinations(range(K), 2)); i, j = map(list, zip(*ij))
        cols.append(B[:, i] * B[:, j]); names += ij
    if order >= 3:
        ijk = list(itertools.combinations(range(K), 3)); i, j, k = map(list, zip(*ijk))
        cols.append(B[:, i] * B[:, j] * B[:, k]); names += ijk
    return torch.cat(cols, 1), names


class ManyBody(nn.Module):
    """p(b | type) log-linear of the given order; theta = network(type); exact log Z over 2^K codes."""

    def __init__(self, task, K, order, d, width, p):
        super().__init__()
        self.K, self.order = K, order
        self.te = TypeEnc(task, d, p)
        P = sum(math.comb(K, o) for o in range(1, order + 1))
        self.head = mlp([d, width, P], p)

    def theta(self, task, t):
        return self.head(self.te(task, t))

    def table(self, task, t, F):                                   # t: (U,) types -> (U, 2^K) log p(b | type)
        return Fn.log_softmax(self.theta(task, t).to(F.dtype) @ F.T, -1)


class ARBits(nn.Module):
    """Reference: one bit after another, p(b_k | b_<k, type), a masked network (MADE) conditioned on the type."""

    def __init__(self, task, K, d, width, p):
        super().__init__()
        self.K = K
        self.te = TypeEnc(task, d, p)
        deg = (torch.arange(width) % max(K - 1, 1)) + 1            # hidden unit of degree m sees bits 1..m
        din = torch.arange(1, K + 1)
        self.register_buffer("M1", (deg[:, None] >= din[None, :]).float())
        self.register_buffer("M2", (deg[:, None] >= deg[None, :]).float())
        self.register_buffer("M3", (din[:, None] > deg[None, :]).float())
        self.l1 = nn.Linear(K, width); self.l2 = nn.Linear(width, width); self.l3 = nn.Linear(width, K)
        self.c1 = nn.Linear(d, width); self.c2 = nn.Linear(d, width); self.c3 = nn.Linear(d, K)
        self.drop = nn.Dropout(p)

    def logp(self, g, b01):                                        # g: (B, d) type vectors, b01: (B, K) -> (B,)
        x = 2 * b01 - 1
        h = self.drop(Fn.silu(Fn.linear(x, self.l1.weight * self.M1, self.l1.bias) + self.c1(g)))
        h = self.drop(Fn.silu(Fn.linear(h, self.l2.weight * self.M2, self.l2.bias) + self.c2(g)))
        lg = Fn.linear(h, self.l3.weight * self.M3, self.l3.bias) + self.c3(g)
        return -Fn.binary_cross_entropy_with_logits(lg, b01, reduction="none").sum(-1)

    def table(self, task, t, B01, chunk=16):                       # (U,) -> (U, 2^K)
        g = self.te(task, t); out = []
        for a in range(0, len(t), chunk):
            gg = g[a:a + chunk]; U = gg.shape[0]
            lp = self.logp(gg.unsqueeze(1).expand(-1, B01.shape[0], -1).reshape(U * B01.shape[0], -1), B01.repeat(U, 1))
            out.append(lp.view(U, -1))
        return torch.cat(out)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


@torch.no_grad()
def encode(enc, task, sp):
    """Deterministic codes of a split: bits (N, K) in {0,1} and code indices."""
    enc.eval(); s = task.split[sp]
    b = (enc(task, s["type"], s["el"]) > 0).float()
    return b, code_index(b)


@torch.no_grad()
def orbit_loglik_cache(dec, task, sp, K, rec_chunk=128):
    """L[r, b] = log sum_{s' in orbit(s_r)} prod_i p(s'_i | b, type_r), for every record r of the split and every code b."""
    dec.eval(); s = task.split[sp]; dev = task.device
    allpm = 2 * all_codes(K, dev) - 1
    L = torch.empty(len(s["ids"]), 2 ** K, device=dev)
    for t in torch.unique(s["type"]).tolist():
        D = dec.table(task, t, allpm)                               # (2^K, 3, 89)
        rr = torch.nonzero(s["type"] == t).squeeze(1); n = task.types[t]["n_sites"]
        for a in range(0, len(rr), rec_chunk):
            r = rr[a:a + rec_chunk]; mem = s["mem"][r]              # (R, M, 3)
            acc = 0
            for i in range(n):
                acc = acc + D[:, i, :][:, mem[:, :, i]]             # (2^K, R, M)
            acc = acc.masked_fill(~s["mm"][r].unsqueeze(0), -float("inf"))
            L[r] = torch.logsumexp(acc, 2).T
    return L


@torch.no_grad()
def score_bits(L, logprior, chunk=512):
    """Orbit-level bits per compound: -log2 sum_b p(b | type_r) * L-term. logprior: (R, 2^K) or (2^K,)."""
    out = []
    for a in range(0, L.shape[0], chunk):
        lp = logprior if logprior.dim() == 1 else logprior[a:a + chunk]
        out.append(-torch.logsumexp(L[a:a + chunk].double() + lp.double(), 1) / LN2)
    return torch.cat(out)


def mean_se(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return dict(n=0, mean=None, se=None)
    return dict(n=int(len(x)), mean=float(x.mean()), se=float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None)


def fit_pooled(counts, F, lam, iters=300):
    """Exact maximum likelihood of a log-linear family on the 2^K table of code counts, with a ridge penalty:
    minimise  -sum_c (n_c / N) log p_theta(c) + (lam / 2) |theta|^2   (convex; L-BFGS, float64). Returns theta."""
    F = F.double(); q = (counts / counts.sum()).double(); m = q @ F
    th = torch.zeros(F.shape[1], dtype=torch.float64, device=F.device, requires_grad=True)
    opt = torch.optim.LBFGS([th], lr=1.0, max_iter=iters, tolerance_grad=1e-9, tolerance_change=1e-12, history_size=30, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.logsumexp(F @ th, 0) - m @ th + 0.5 * lam * (th ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return th.detach()


def pooled_logp(th, F):
    return Fn.log_softmax(F.double() @ th, 0)                       # (2^K,) log p(b)


def now():
    return time.time()
