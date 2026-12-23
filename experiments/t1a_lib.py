"""T1-A library (protocol: notes/PREREG.md, section "2026-12-22, T1", parts "Common task" and "T1-A").

Task p(elements | structure type) on data/mp20_task.json. Three models that share one design of the
type reader (embeddings of space group number, Wyckoff letter and multiplicity; a small
permutation-equivariant network over the sites):
  (a) IndepModel : one element distribution per site (no site-index feature);
  (b) PairModel  : log p = sum_k theta_k(s_k) + sum_{k<l} e_{s_k}^T M_kl e_{s_l} - log Z, exact log Z
                   by eliminating the last site with a matrix product (float64); no site-index feature;
                   M_lk = M_kl^T by construction, so interchangeable sites get identical tables;
  (c) ARModel    : one site after another, exact by the chain rule; own type reader with a site-order
                   feature; decoder either a causal transformer ("tf") or an MLP over the previous
                   sites ("mlp"); variants "canon" (canonical order), "canon_mask" (canonical order and
                   the order constraint s_k >= s_{k-1} inside a group of interchangeable sites enforced
                   by masking), "shuffle" (random orbit member in training, scored by the orbit sum).
Not a script: imported by t1a_grid.py, t1a_final.py, t1a_eval.py, t1a_four.py.
"""
import itertools, json, math, os, pathlib, time
import numpy as np
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = pathlib.Path(os.environ.get("T1A_OUT", ROOT / "results" / "t1"))     # T1A_OUT: only for dry runs of the code
Q = 89                      # number of elements (states per site)
LN2 = math.log(2.0)


# ----------------------------------------------------------------------------------------- data
def group_perms(group):
    """All permutations of the sites that only move sites inside a group of interchangeable sites."""
    n = len(group)
    out = [tuple(range(n))]
    for g in sorted(set(group)):
        idx = [i for i, x in enumerate(group) if x == g]
        new = []
        for base in out:
            for perm in itertools.permutations(idx):
                p = list(base)
                for i, j in zip(idx, perm):
                    p[i] = base[j]
                new.append(tuple(p))
        out = new
    return sorted(set(out))


def orbit(elements, group):
    """Distinct assignments obtained by permuting elements among interchangeable sites (sorted)."""
    return sorted({tuple(elements[j] for j in p) for p in group_perms(group)})


class Task:
    """Tensors of the common task restricted to types with at most `nmax` sites. Record order = task file order."""

    def __init__(self, nmax=3, device="cpu"):
        d = json.load(open(ROOT / "data" / "mp20_task.json"))
        self.nmax, self.device = nmax, device
        self.types, self.elements, self.precision_types = d["types"], d["elements"], d["precision_types"]
        T = len(self.types)
        sg = torch.zeros(T, dtype=torch.long); n = torch.zeros(T, dtype=torch.long)
        let = torch.zeros(T, 4, dtype=torch.long); mult = torch.zeros(T, 4, dtype=torch.long)
        mask = torch.zeros(T, 4, dtype=torch.bool)
        group = -1 - torch.arange(4).repeat(T, 1)                      # padded sites: unique negative labels
        for t, ty in enumerate(self.types):
            k = ty["n_sites"]
            sg[t], n[t] = ty["sg"], k
            let[t, :k] = torch.tensor([ord(c) - 97 for c in ty["letters"]])
            mult[t, :k] = torch.tensor(ty["mult"])
            group[t, :k] = torch.tensor(ty["group"])
            mask[t, :k] = True
        self.t_sg, self.t_n = sg.to(device), n.to(device)
        self.t_let, self.t_mult = let[:, :nmax].to(device), mult[:, :nmax].to(device)
        self.t_mask, self.t_group = mask[:, :nmax].to(device), group[:, :nmax].to(device)
        self.t_ntrain = torch.tensor([ty["n_train"] for ty in self.types])

        recs = [r for r in d["records"] if self.types[r["type"]]["n_sites"] <= nmax]
        self.recs = recs
        self.ids = [r["id"] for r in recs]
        N = len(recs)
        omax = max(r["orbit_size"] for r in recs)
        el = torch.zeros(N, nmax, dtype=torch.long); orb = torch.zeros(N, omax, nmax, dtype=torch.long)
        for i, r in enumerate(recs):
            k = len(r["elements"])
            members = orbit(r["elements"], self.types[r["type"]]["group"])
            assert members[0] == tuple(r["elements"]) and len(members) == r["orbit_size"]
            el[i, :k] = torch.tensor(r["elements"])
            orb[i, :len(members), :k] = torch.tensor(members)
        self.rec_type = torch.tensor([r["type"] for r in recs]).to(device)
        self.rec_el, self.orb = el.to(device), orb.to(device)
        self.orb_n = torch.tensor([r["orbit_size"] for r in recs]).to(device)
        self.rec_n = self.t_n[self.rec_type]
        self.novel = np.array([r["novel"] for r in recs])
        self.split = np.array([r["split"] for r in recs])
        self.idx = {s: torch.tensor(np.flatnonzero(self.split == s)).to(device) for s in ("train", "val", "test")}

    def feat(self, ti):
        return dict(sg=self.t_sg[ti], n=self.t_n[ti], let=self.t_let[ti], mult=self.t_mult[ti],
                    mask=self.t_mask[ti], group=self.t_group[ti])


# --------------------------------------------------------------------------------------- models
def mlp(i, h, o, p):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Dropout(p), nn.Linear(h, o))


class Trunk(nn.Module):
    """Reads a structure type. Permutation-equivariant over the sites (each layer sees the site, the mean and the
    maximum over all sites). With use_pos=False nothing depends on the position of a site in the list, so
    interchangeable sites (same letter and multiplicity) get identical features."""

    def __init__(self, w, depth, p, nmax, use_pos):
        super().__init__()
        self.sg, self.let, self.mult = nn.Embedding(231, w), nn.Embedding(26, w), nn.Embedding(64, w)
        self.logm, self.ns = nn.Linear(1, w), nn.Embedding(5, w)
        self.pos = nn.Embedding(nmax, w) if use_pos else None
        self.norms = nn.ModuleList([nn.LayerNorm(w) for _ in range(depth)])
        self.layers = nn.ModuleList([nn.Sequential(nn.Linear(3 * w, w), nn.GELU(), nn.Dropout(p), nn.Linear(w, w), nn.Dropout(p))
                                     for _ in range(depth)])
        self.out = nn.LayerNorm(w)
        self.drop = nn.Dropout(p)

    def forward(self, f):
        m = f["mask"][..., None]
        x = (self.sg(f["sg"])[:, None] + self.ns(f["n"])[:, None] + self.let(f["let"]) + self.mult(f["mult"].clamp(max=63))
             + self.logm(torch.log2(f["mult"].clamp(min=1).float())[..., None]))
        if self.pos is not None:
            x = x + self.pos.weight[None, :x.shape[1]]
        x = self.drop(x)
        cnt = m.sum(1, keepdim=True).clamp(min=1)
        for norm, layer in zip(self.norms, self.layers):
            y = norm(x)
            mean = (y * m).sum(1, keepdim=True) / cnt
            mx = y.masked_fill(~m, -1e9).max(1, keepdim=True).values
            x = x + layer(torch.cat([y, mean.expand_as(y), mx.expand_as(y)], -1))
        return self.out(x)


def _site_logp(logits, el, mask):
    lp = torch.log_softmax(logits.double(), -1).gather(-1, el[..., None]).squeeze(-1)
    return torch.where(mask, lp, torch.zeros_like(lp)).sum(1)


class IndepModel(nn.Module):
    kind = "a"

    def __init__(self, task, width, depth, dropout, **_):
        super().__init__()
        self.task = [task]                                        # in a list: not a sub-module
        self.trunk = Trunk(width, depth, dropout, task.nmax, use_pos=False)
        self.head = mlp(width, width, Q, dropout)

    def logp(self, ti, el):
        f = self.task[0].feat(ti)
        return _site_logp(self.head(self.trunk(f)), el, f["mask"])


class PairModel(nn.Module):
    kind = "b"

    def __init__(self, task, width, depth, dropout, d, **_):
        super().__init__()
        self.task = [task]
        self.nmax, self.d = task.nmax, d
        self.trunk = Trunk(width, depth, dropout, task.nmax, use_pos=False)
        self.one = mlp(width, width, Q, dropout)
        self.pair = mlp(2 * width, width, d * d, dropout)
        self.E = nn.Parameter(torch.randn(Q, d) / math.sqrt(d))    # shared element embeddings e_a
        self.pairs = list(itertools.combinations(range(self.nmax), 2))
        self.pid = {p: i for i, p in enumerate(self.pairs)}

    def tables(self, ut):
        """One-body tables th1[U, site, a] and pair tables th2[U, pair, a, b] (float64) for the types `ut`."""
        h = self.trunk(self.task[0].feat(ut))
        th1 = self.one(h).double()
        U = h.shape[0]
        if not self.pairs:
            return th1, th1.new_zeros(U, 0, Q, Q)
        k = [p[0] for p in self.pairs]; l = [p[1] for p in self.pairs]
        hk, hl = h[:, k], h[:, l]
        Fkl = self.pair(torch.cat([hk, hl], -1)).view(U, len(k), self.d, self.d)
        Flk = self.pair(torch.cat([hl, hk], -1)).view(U, len(k), self.d, self.d)
        M = Fkl + Flk.transpose(-1, -2)                           # M_lk = M_kl^T
        E = self.E.double()                                        # float64 here keeps the tables of interchangeable sites equal to rounding
        th2 = torch.matmul(torch.matmul(E, M.double()), E.t())
        return th1, th2

    def _logZ(self, th1, th2, n):
        """Exact log Z for types that all have n sites. The last site is summed out by a matrix product."""
        pid = self.pid
        if n == 1:
            return torch.logsumexp(th1[:, 0], -1)
        if n == 2:
            return torch.logsumexp((th1[:, 0, :, None] + th1[:, 1, None, :] + th2[:, pid[0, 1]]).flatten(1), -1)
        if n == 3:
            A = th2[:, pid[0, 2]] + th1[:, 2, None, :]               # [U, a, c]
            B = th2[:, pid[1, 2]]                                    # [U, b, c]
            ra, rb = A.max(-1, keepdim=True).values, B.max(-1, keepdim=True).values
            inner = torch.matmul(torch.exp(A - ra), torch.exp(B - rb).transpose(1, 2)).clamp(min=1e-300).log()
            inner = inner + ra + rb.transpose(1, 2)                  # log sum_c exp(.)  [U, a, b]
            tot = th1[:, 0, :, None] + th1[:, 1, None, :] + th2[:, pid[0, 1]] + inner
            return torch.logsumexp(tot.flatten(1), -1)
        if n == 4:
            out = []
            for s in range(0, th1.shape[0], 32):                     # a few types per step (89^3 numbers each)
                t1, t2 = th1[s:s + 32], th2[s:s + 32]
                U = t1.shape[0]
                A = t2[:, pid[0, 3]] + t1[:, 3, None, :]; B = t2[:, pid[1, 3]]; C = t2[:, pid[2, 3]]
                ra, rb, rc = (X.max(-1, keepdim=True).values for X in (A, B, C))
                X = (torch.exp(A - ra)[:, :, None, :] * torch.exp(B - rb)[:, None, :, :]).reshape(U, Q * Q, Q)
                inner = torch.matmul(X, torch.exp(C - rc).transpose(1, 2)).clamp(min=1e-300).log().view(U, Q, Q, Q)
                tot = (inner + ra[:, :, :, None] + rb[:, None, :, :] + rc[:, None, None, :, 0]
                       + t1[:, 0, :, None, None] + t1[:, 1, None, :, None] + t1[:, 2, None, None, :]
                       + t2[:, pid[0, 1], :, :, None] + t2[:, pid[0, 2], :, None, :] + t2[:, pid[1, 2], None, :, :])
                out.append(torch.logsumexp(tot.flatten(1), -1))
            return torch.cat(out)
        raise ValueError(n)

    def energy(self, th1, th2, inv, el, n_rec):
        e = th1.new_zeros(el.shape[0])
        for k in range(self.nmax):
            e = e + torch.where(n_rec > k, th1[inv, k, el[:, k]], e.new_zeros(()))
        for i, (k, l) in enumerate(self.pairs):
            e = e + torch.where(n_rec > l, th2[inv, i, el[:, k], el[:, l]], e.new_zeros(()))
        return e

    def logp(self, ti, el, return_logZ=False):
        ut, inv = torch.unique(ti, return_inverse=True)            # log Z once per distinct type
        th1, th2 = self.tables(ut)
        n_u = self.task[0].t_n[ut]
        logZ = th1.new_zeros(len(ut))
        for n in torch.unique(n_u).tolist():
            sel = (n_u == n).nonzero().squeeze(1)
            logZ = logZ.index_copy(0, sel, self._logZ(th1[sel], th2[sel], n))
        lp = self.energy(th1, th2, inv, el, n_u[inv]) - logZ[inv]
        return (lp, logZ[inv]) if return_logZ else lp


class TBlock(nn.Module):
    def __init__(self, w, p, heads=4):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(w), nn.LayerNorm(w)
        self.qkv, self.proj = nn.Linear(w, 3 * w), nn.Linear(w, w)
        self.ff = nn.Sequential(nn.Linear(w, 2 * w), nn.GELU(), nn.Dropout(p), nn.Linear(2 * w, w))
        self.drop = nn.Dropout(p)

    def forward(self, x, allow):                                   # allow[B, query, key]
        B, n, w = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, n, 3, self.h, w // self.h).permute(2, 0, 3, 1, 4)
        att = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(w // self.h)
        att = self.drop(torch.softmax(att.masked_fill(~allow[:, None], -1e9), -1))
        x = x + self.drop(self.proj(torch.matmul(att, v).transpose(1, 2).reshape(B, n, w)))
        return x + self.drop(self.ff(self.n2(x)))


class ARModel(nn.Module):
    kind = "c"

    def __init__(self, task, width, depth, dropout, net, dec_depth, variant, **_):
        super().__init__()
        self.task = [task]
        self.nmax, self.net, self.variant = task.nmax, net, variant
        w = width
        self.trunk = Trunk(w, depth, dropout, task.nmax, use_pos=True)
        self.el = nn.Embedding(Q + 1, w)                            # index Q = start token
        if net == "tf":
            self.inp = nn.Linear(w, w)
            self.blocks = nn.ModuleList([TBlock(w, dropout) for _ in range(dec_depth)])
            self.norm, self.out = nn.LayerNorm(w), nn.Linear(w, Q)
        else:
            layers, i = [], w + self.nmax + (self.nmax - 1) * 2 * w
            for _ in range(dec_depth):
                layers += [nn.Linear(i, w), nn.GELU(), nn.Dropout(dropout)]
                i = w
            self.dec = nn.Sequential(*layers, nn.Linear(w, Q))

    def logp(self, ti, el):
        f = self.task[0].feat(ti)
        h, mask = self.trunk(f), f["mask"]
        B, n = el.shape
        dev = el.device
        if self.net == "tf":
            prev = torch.cat([torch.full((B, 1), Q, device=dev), el[:, :-1]], 1)
            x = self.inp(h) + self.el(prev)
            allow = torch.tril(torch.ones(n, n, dtype=torch.bool, device=dev))[None] & mask[:, None, :]
            for blk in self.blocks:
                x = blk(x, allow)
            logits = self.out(self.norm(x))
        else:
            S = torch.cat([h[:, :n - 1], self.el(el[:, :n - 1])], -1)                     # previous sites and their elements
            tri = (torch.arange(n - 1, device=dev)[None, :] < torch.arange(n, device=dev)[:, None]).float()
            ctx = (S[:, None] * tri[None, :, :, None]).flatten(2)                         # site k sees slots j < k
            logits = self.dec(torch.cat([h, torch.eye(n, device=dev)[None].expand(B, n, n), ctx], -1))
        if self.variant == "canon_mask":
            g = f["group"]
            same = torch.zeros(B, n, dtype=torch.bool, device=dev)
            same[:, 1:] = g[:, 1:] == g[:, :-1]
            lower = torch.zeros(B, n, dtype=torch.long, device=dev)
            lower[:, 1:] = el[:, :-1]
            lower = torch.where(same, lower, torch.zeros_like(lower))
            logits = logits.masked_fill(torch.arange(Q, device=dev)[None, None] < lower[..., None], float("-inf"))
        return _site_logp(logits, el, mask)


def build(kind, task, cfg):
    return {"a": IndepModel, "b": PairModel, "c": ARModel}[kind](task, **cfg)


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------------- evaluation
@torch.no_grad()
def score(model, task, idx, chunk=2048):
    """Orbit-level bits  -log2 sum_{s' in orbit} p(s' | type)  and plain bits of the canonical member, per record."""
    model.eval()
    ob, pb = [], []
    for c in idx.split(chunk):
        mem, cnt = task.orb[c], task.orb_n[c]
        B, O, _ = mem.shape
        valid = torch.arange(O, device=mem.device)[None] < cnt[:, None]
        ti = task.rec_type[c][:, None].expand(B, O)[valid]
        lp = model.logp(ti, mem[valid])
        full = lp.new_full((B, O), float("-inf"))
        full[valid] = lp
        ob.append(-torch.logsumexp(full, 1) / LN2)
        pb.append(-full[:, 0] / LN2)
    return torch.cat(ob), torch.cat(pb)


@torch.no_grad()
def full_table(model, task, t, chunk=1 << 16):
    """log p (nats, float64) of all 89^n assignments of type t, as a tensor of shape [89]*n."""
    model.eval()
    n = task.types[t]["n_sites"]
    dev = task.rec_type.device
    ar = torch.arange(Q, device=dev)
    states = torch.cartesian_prod(*[ar] * n).view(-1, n)
    if n < task.nmax:
        states = torch.cat([states, states.new_zeros(states.shape[0], task.nmax - n)], 1)
    out = []
    for s in states.split(chunk):
        out.append(model.logp(torch.full((s.shape[0],), t, device=dev), s))
    return torch.cat(out).view(*[Q] * n)


# -------------------------------------------------------------------------------------- training
def train(model, task, cfg, seed, max_epochs=300, patience=30, lr_patience=10, batch=256, deadline=None, log=None, truncate_ok=False,
          resume=None):
    """AdamW (decoupled weight decay on every parameter), 100 warm-up steps, learning rate halved after every
    `lr_patience` epochs without a new best validation score, stop after `patience` such epochs. Validation score =
    mean orbit-level bits over all validation records of the task. Returns None if the deadline is hit
    (with truncate_ok: stops there, keeps the best weights so far and says so in `hit_deadline`; with a `resume`
    path: the state is saved there and the next call with the same path continues from it)."""
    dev = task.rec_type.device
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    tr, va = task.idx["train"], task.idx["val"]
    shuffle = getattr(model, "variant", "") == "shuffle"
    best, best_ep, best_state, bad, lr, step = float("inf"), -1, None, 0, cfg["lr"], 0
    vcurve, tcurve, t0, hit_deadline, start, before, parts = [], [], time.time(), False, 0, 0.0, 1
    if resume is not None and os.path.exists(resume):
        st = torch.load(resume, map_location=dev)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); gen.set_state(st["gen"])
        best, best_ep, best_state, bad, lr, step = st["best"], st["best_ep"], st["best_state"], st["bad"], st["lr"], st["step"]
        vcurve, tcurve, start, before, parts = st["vcurve"], st["tcurve"], st["epoch"] + 1, st["seconds"], st["parts"] + 1
        if log:
            log(f"   resumed after epoch {st['epoch']} (best {best:.3f}@{best_ep})")
    for ep in range(start, max_epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), device=dev, generator=gen)]
        tot, cnt = 0.0, 0
        for b in perm.split(batch):
            step += 1
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, step / 100)
            if shuffle:
                j = (torch.rand(len(b), device=dev, generator=gen) * task.orb_n[b]).long().clamp(max=task.orb.shape[1] - 1)
                el = task.orb[b, j]
            else:
                el = task.rec_el[b]
            loss = -model.logp(task.rec_type[b], el).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(b); cnt += len(b)
        val = score(model, task, va)[0].mean().item()
        vcurve.append(round(val, 4)); tcurve.append(round(tot / cnt / LN2, 4))
        if not math.isfinite(val):
            break
        if val < best - 1e-4:
            best, best_ep, bad = val, ep, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad % lr_patience == 0:
                lr *= 0.5
        if log and (ep % 20 == 0):
            log(f"   ep {ep:3d} train {tcurve[-1]:.3f} val {val:.3f} best {best:.3f}@{best_ep} lr {lr:.1e} {time.time() - t0:.0f}s")
        if bad >= patience:
            break
        if deadline is not None and time.time() > deadline and ep + 1 < max_epochs:
            if resume is not None:
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), best=best, best_ep=best_ep,
                                best_state=best_state, bad=bad, lr=lr, step=step, vcurve=vcurve, tcurve=tcurve, epoch=ep,
                                seconds=before + time.time() - t0, parts=parts), resume)
                return None
            if not truncate_ok:
                return None
            hit_deadline = True
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    if resume is not None and os.path.exists(resume):
        os.unlink(resume)
    return dict(best_val=best, best_epoch=best_ep, epochs_run=len(vcurve), stopped_early=bad >= patience, max_epochs=max_epochs,
                val_curve=vcurve, train_curve_plain_bits=tcurve, seconds=round(before + time.time() - t0, 1),
                final_lr=lr, params=n_params(model), hit_deadline=hit_deadline, parts=parts)


# ------------------------------------------------------------------------------------- the grids
# Stages 1, 2, 3 and 5 add settings; the same number for (b) and (c): 18 + 12 + 6 + 6 = 42; (a): 12 + 12 + 6 + 6 = 36.
# Stage 4 adds none: it reruns to convergence the settings that reached the cap of 300 epochs.
SPACE = dict(width=[128, 256, 512], depth=[1, 2, 3], dropout=[0.0, 0.1, 0.2, 0.3], wd=[1e-3, 1e-2, 1e-1, 0.5],
             lr=[3e-4, 1e-3, 2e-3])
# Stage 2 was added after stage 1 was read (validation only): in stage 1 the best settings of all three models sat at
# the smallest width and at high dropout, the edge of SPACE. SPACE2 moves the ranges of width, dropout, learning rate
# and of the element-embedding size d of (b) that way; it is the same for all three models.
SPACE2 = dict(width=[64, 128, 256], depth=[1, 2, 3], dropout=[0.2, 0.3, 0.4, 0.5], wd=[1e-3, 1e-2, 1e-1, 0.5],
              lr=[5e-4, 1e-3, 2e-3])
N_STAGE = {1: dict(a=12, b=18, c=18), 2: dict(a=12, b=12, c=12), 3: dict(a=6, b=6, c=6), 5: dict(a=6, b=6, c=6)}
N_TOTAL = {k: sum(N_STAGE[s][k] for s in N_STAGE) for k in "abc"}          # a 36, b 42, c 42
MAX_EPOCHS_GRID, MAX_EPOCHS_LONG = 300, 1500     # stage 4 reruns with the long cap every setting that reached the short one


def _latin(values, n, rng):
    v = (list(values) * (n // len(values) + 1))[:n]
    rng.shuffle(v)
    return v


def _sample(kind, stage, space, d_values):
    """Every value of every factor appears equally often (shuffled independently per factor)."""
    rng = np.random.RandomState(20261222 + ord(kind) + 1000 * (stage - 1))
    n = N_STAGE[stage][kind]
    cols = {k: _latin(v, n, rng) for k, v in space.items()}
    if kind == "b":
        cols["d"] = _latin(d_values, n, rng)
    if kind == "c":
        combos = [(v, net) for v in ("canon", "canon_mask", "shuffle") for net in ("tf", "mlp")]
        cc = _latin(combos, n, rng)
        cols["variant"], cols["net"] = [c[0] for c in cc], [c[1] for c in cc]
        cols["dec_depth"] = _latin([1, 2, 3], n, rng)
    return [dict(name=f"{kind}_s{stage}_{i:02d}", kind=kind, cfg={k: (v[i].item() if hasattr(v[i], "item") else v[i]) for k, v in cols.items()})
            for i in range(n)]


def stage1(kind):
    return _sample(kind, 1, SPACE, [16, 32, 64])


def stage2(kind):
    return _sample(kind, 2, SPACE2, [8, 16, 32])


def stage3(kind, best_cfg):
    """Stage 3: six one-factor moves away from the best setting of stages 1 and 2."""
    c = dict(best_cfg)
    moves = [("dropout", round(c["dropout"] + 0.1, 2)),
             ("dropout", round(c["dropout"] - 0.1, 2) if c["dropout"] >= 0.1 else round(c["dropout"] + 0.2, 2)),
             ("wd", c["wd"] * 5), ("wd", c["wd"] / 5), ("lr", c["lr"] / 2),
             ("width", c["width"] // 2 if c["width"] >= 128 else c["width"] * 2)]
    out = []
    for i, (k, v) in enumerate(moves):
        cfg = dict(c); cfg[k] = v
        out.append(dict(name=f"{kind}_s3_{i:02d}", kind=kind, cfg=cfg, moved=k))
    return out


def stage5(kind, best_cfg):
    """Stage 5 (added after stage 3 was read, validation only): six more moves from the best setting of stages 1 to 4.
    Reason: the best setting of (b) and of (c) was again a move to a smaller width, and the two canonical-order
    variants of (c) had not been tried in the region where (c) does best. (a), (b): dropout up and down, weight decay
    up and down, width halved, and one structural move (d of (b): 16 <-> 8; depth of (a)). (c): the same setting with
    each of the two other variants, width halved, dropout up, weight decay up, decoder depth changed."""
    c = dict(best_cfg)
    half = ("width", c["width"] // 2 if c["width"] >= 64 else c["width"] * 2)
    up = ("dropout", round(c["dropout"] + 0.1, 2))
    if kind == "c":
        others = [v for v in ("canon", "canon_mask", "shuffle") if v != c["variant"]]
        moves = [("variant", others[0]), ("variant", others[1]), half, up, ("wd", c["wd"] * 5),
                 ("dec_depth", c["dec_depth"] + 1 if c["dec_depth"] < 3 else c["dec_depth"] - 1)]
    else:
        moves = [up, ("dropout", round(c["dropout"] - 0.1, 2) if c["dropout"] >= 0.1 else round(c["dropout"] + 0.2, 2)),
                 ("wd", c["wd"] * 5), ("wd", c["wd"] / 5), half,
                 ("d", 8 if c["d"] > 8 else 16) if kind == "b" else ("depth", c["depth"] + 1 if c["depth"] < 3 else c["depth"] - 1)]
    out = []
    for i, (k, v) in enumerate(moves):
        cfg = dict(c); cfg[k] = v
        out.append(dict(name=f"{kind}_s5_{i:02d}", kind=kind, cfg=cfg, moved=k))
    return out


def load_grid(kind, need=None, stages=(1, 2, 3, 5)):
    rows = [json.load(open(p)) for p in sorted((OUT / "A_grid").glob(f"{kind}_s*.json"))]
    rows = [r for r in rows if r["stage"] in stages]
    if need is not None:
        assert len(rows) == need, f"grid for ({kind}) has {len(rows)} finished settings, expected {need}"
    return rows


def select(kind, need=None):
    """The setting with the lowest validation score among all settings of the model."""
    return min(load_grid(kind, need), key=lambda r: r["best_val"])


def select_base_for_stage3(kind):
    """Best setting of stages 1 and 2 as it stood when stage 3 was defined (the runs capped at 300 epochs)."""
    rows = load_grid(kind, N_STAGE[1][kind] + N_STAGE[2][kind], stages=(1, 2))
    return min(rows, key=lambda r: r.get("run_300", r)["best_val"])


def select_base_for_stage5(kind):
    """Best setting of stages 1 to 3 after stage 4 (all runs converged or at the cap of 1500 epochs)."""
    rows = load_grid(kind, sum(N_STAGE[i][kind] for i in (1, 2, 3)), stages=(1, 2, 3))
    assert all(r["stopped_early"] or r.get("max_epochs", 300) >= MAX_EPOCHS_LONG for r in rows), "stage 4 is not complete"
    return min(rows, key=lambda r: r["best_val"])
