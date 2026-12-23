"""T0-e step 2: independent vs pairwise vs one-site-after-another on MP-20 structure types
with three distinct sites. See notes/PREREG.md (T0-e) for the fixed protocol.
Run: python experiments/t0_mp20_pairwise.py        (seed 0, CPU)
"""
import collections, json, pathlib, sys, time
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(4)
D, LR, STEPS, EVERY = 16, 0.02, 600, 20
LN2 = float(np.log(2))

from pymatgen.core import Composition, Element  # noqa: E402

rows = [json.loads(l) for l in open(ROOT / "results" / "t0" / "mp20_sites.jsonl")]
ELEMENTS = sorted({e for r in rows for e in r["elements"]}, key=lambda s: Element(s).Z)
EID = {e: i for i, e in enumerate(ELEMENTS)}
V = len(ELEMENTS)


def build(variant):
    types = collections.defaultdict(list)
    for r in rows:
        if len(r["letters"]) == 3 and len(set(r["letters"])) == 3:
            types[(r["sg"], tuple(zip(r["letters"], r["mult"])))].append(r)
    types = {t: v for t, v in types.items() if len(v) >= 50}
    tkeys = sorted(types)
    data = {s: [] for s in ("train", "val", "test")}
    for ti, t in enumerate(tkeys):
        for r in types[t]:
            el = [EID[e] for e in r["elements"]]
            if variant == "V2":  # equal-multiplicity sites sorted by atomic number
                for m in set(r["mult"]):
                    pos = [k for k in range(3) if r["mult"][k] == m]
                    vals = sorted(el[k] for k in pos)
                    for k, v in zip(pos, vals):
                        el[k] = v
            data[r["split"]].append((ti, *el))
    out = {}
    train = set(data["train"])
    for s in data:
        uniq = sorted(set(data[s]))
        if s != "train":
            uniq = [x for x in uniq if x not in train]
        out[s] = torch.tensor(uniq, dtype=torch.long)
    return tkeys, out, [types[t][0]["mult"] for t in tkeys]


class Model(torch.nn.Module):
    def __init__(self, T, kind):
        super().__init__()
        self.kind, self.T = kind, T
        self.u = torch.nn.Parameter(torch.zeros(T, 3, V))                 # one-body tables
        self.e = torch.nn.Parameter(0.1 * torch.randn(V, D))              # element embeddings
        self.M = torch.nn.Parameter(0.1 * torch.randn(T, 3, D, D))        # pair matrices (12, 13, 23)
        if kind == "ar_mlp":
            self.mlp = torch.nn.Sequential(torch.nn.Linear(2 * D, 64), torch.nn.SiLU(), torch.nn.Linear(64, D))
            self.type_scale = torch.nn.Parameter(torch.ones(T, D))

    def pair_tables(self):
        return torch.einsum("ad,tpde,be->tpab", self.e, self.M, self.e)    # T x 3 x V x V

    def log_prob(self, x):
        t, a, b, c = x.T
        ls = torch.log_softmax
        if self.kind == "indep":
            return (ls(self.u[:, 0], -1)[t, a] + ls(self.u[:, 1], -1)[t, b] + ls(self.u[:, 2], -1)[t, c])
        P = self.pair_tables()
        if self.kind == "pair":   # exact normalisation over all V^3 states of every type
            E = (self.u[:, 0, :, None, None] + self.u[:, 1, None, :, None] + self.u[:, 2, None, None, :]
                 + P[:, 0, :, :, None] + P[:, 1, :, None, :] + P[:, 2, None, :, :])
            logZ = torch.logsumexp(E.reshape(self.T, -1), dim=1)
            return E[t, a, b, c] - logZ[t]
        l1 = ls(self.u[:, 0], -1)[t, a]
        l2 = ls(self.u[t, 1] + P[t, 0, a], -1).gather(1, b[:, None])[:, 0]
        logit3 = self.u[t, 2] + P[t, 1, a] + P[t, 2, b]
        if self.kind == "ar_mlp":
            h = self.mlp(torch.cat([self.e[a], self.e[b]], -1)) * self.type_scale[t]
            logit3 = logit3 + h @ self.e.T
        return l1 + l2 + ls(logit3, -1).gather(1, c[:, None])[:, 0]

    @torch.no_grad()
    def sample(self, t, n):
        """n samples of (a, b, c) for type t (exact; by enumeration for the pair model)."""
        tt = torch.full((V ** 3,), t)
        grid = torch.cartesian_prod(torch.arange(V), torch.arange(V), torch.arange(V))
        lp = self.log_prob(torch.cat([tt[:, None], grid], 1))
        return grid[torch.multinomial(torch.softmax(lp, 0), n, replacement=True)]


def fit(kind, T, data, wd):
    model = Model(T, kind)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best = (float("inf"), None, 0)
    for step in range(1, STEPS + 1):
        opt.zero_grad()
        nll = -model.log_prob(data["train"]).mean()
        reg = wd * sum((p ** 2).sum() for p in model.parameters())
        (nll + reg).backward()
        opt.step()
        if step % EVERY == 0:
            with torch.no_grad():
                v = float(-model.log_prob(data["val"]).mean()) / LN2
            if v < best[0]:
                best = (v, {k: p.clone() for k, p in model.state_dict().items()}, step)
    model.load_state_dict(best[1])
    return model, best[0], best[2]


def balanced(el_ids, mult):
    d = collections.Counter()
    for e, m in zip(el_ids, mult):
        d[ELEMENTS[e]] += m
    try:
        return len(Composition(d).oxi_state_guesses(max_sites=-1)) > 0
    except Exception:
        return False


results = {}
for variant in ("V1", "V2"):
    tkeys, data, mults = build(variant)
    T = len(tkeys)
    print(f"[{variant}] types {T}; unique compounds train {len(data['train'])}, novel val {len(data['val'])}, "
          f"novel test {len(data['test'])}", flush=True)
    res = dict(types=T, n_train=len(data["train"]), n_val=len(data["val"]), n_test=len(data["test"]), models={})
    for kind in ("indep", "pair", "ar_bilinear", "ar_mlp"):
        t0 = time.time()
        cands = [fit(kind, T, data, wd) + (wd,) for wd in (1e-4, 1e-3, 1e-2)]
        model, val, step, wd = min(cands, key=lambda c: c[1])
        with torch.no_grad():
            lp = model.log_prob(data["test"]) / LN2
        per_type = {str(tkeys[t]): float(-lp[data["test"][:, 0] == t].mean()) for t in range(T)
                    if (data["test"][:, 0] == t).any()}
        res["models"][kind] = dict(test_nll_bits=float(-lp.mean()), test_sem=float(lp.std() / len(lp) ** 0.5),
                                   val_nll_bits=val, weight_decay=wd, step=step, per_type=per_type)
        print(f"  {kind:12s} test {float(-lp.mean()):.3f} bits/compound (val {val:.3f}, wd {wd}, step {step}, "
              f"{time.time()-t0:.0f}s)", flush=True)
        # secondary: charge-balanceable share of 1,000 samples, types drawn as in the training data
        if kind in ("indep", "pair", "ar_mlp"):
            g = torch.Generator().manual_seed(0)
            tcount = torch.bincount(data["train"][:, 0], minlength=T).float()
            draws = torch.bincount(torch.multinomial(tcount, 1000, replacement=True, generator=g), minlength=T)
            ok = tot = 0
            for t in range(T):
                if draws[t] == 0:
                    continue
                for s in model.sample(t, int(draws[t])).tolist():
                    ok += balanced(s, mults[t]); tot += 1
            res["models"][kind]["charge_balanced_share"] = ok / tot
            print(f"    charge-balanceable samples {ok}/{tot}", flush=True)
    tr = data["train"]
    idx = torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))[:1000]
    res["data_charge_balanced_share"] = float(np.mean([balanced(x[1:], mults[x[0]]) for x in tr[idx].tolist()]))
    print(f"  data: charge-balanceable {res['data_charge_balanced_share']:.3f}", flush=True)
    results[variant] = res
    json.dump(results, open(ROOT / "results" / "t0" / "mp20_pairwise.json", "w"), indent=1)
