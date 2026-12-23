"""T2-1b: one model for many alloys, on OQMD fcc and bcc compounds (rules: notes/PREREG.md, T2-1b).

    python experiments/t2_oqmd.py

Needs data/oqmd_lattice.parquet (t2_oqmd_prep.py) and results/t2/oqmd_mace.npz (t2_oqmd_mace.py).
Writes results/t2/oqmd.json and results/t2/oqmd_predictions.parquet. CPU, about 15 minutes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pymatgen.core import Element
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
SEED = 0
FEATS = ["f1", "f2", "f3", "f4"]


def element_table(symbols):
    rows = {}
    for s in symbols:
        e = Element(s)
        r = e.metallic_radius or e.atomic_radius or e.atomic_radius_calculated
        rows[s] = [e.X if e.X is not None and np.isfinite(e.X) else np.nan, float(r) if r else np.nan,
                   e.group, e.row, e.mendeleev_no]
    t = pd.DataFrame(rows, index=["X", "r", "group", "row", "mendeleev"]).T.astype(float)
    miss = t.isna().astype(float).add_suffix("_missing")
    t = t.fillna(t.median())
    t = (t - t.mean()) / t.std()
    return pd.concat([t, miss.loc[:, miss.sum() > 0]], axis=1)


def load():
    d = pd.read_parquet(ROOT / "data/oqmd_lattice.parquet").dropna(subset=["e_mix"])
    amb = d[d.el_plus < d.el_minus].groupby("oqmd_name").template.nunique()
    d = d[~d.oqmd_name.isin(amb[amb > 1].index)].copy()
    d["y"] = 1000 * d.e_mix
    d["f1"], d["f2"], d["f3"] = -(1 - d.pi1), -(1 - d.pi2), -(1 - d.pi3)
    d["f4"] = d.tri - (2 * d.x - 1)
    d["bcc"] = (d.lattice == "bcc").astype(float)
    d["canon"] = d.el_plus < d.el_minus
    m = np.load(ROOT / "results/t2/oqmd_mace.npz")
    e = dict(zip(m["name"], m["energy"]))
    pure = {(el, lat): en for el, lat, en, k in zip(m["element"], m["lattice"], m["energy"], m["kind"]) if k == "pure"}
    # several one-atom entries can exist per element and lattice: use the one OQMD prefers (lowest formation energy)
    best = {}
    for el, lat, en, ef, k in zip(m["element"], m["lattice"], m["energy"], m["e_f"], m["kind"]):
        if k == "pure" and ((el, lat) not in best or ef < best[(el, lat)][0]):
            best[(el, lat)] = (ef, en)
    pure = {k: v[1] for k, v in best.items()}
    d["mace"] = 1000 * np.array([e.get(n, np.nan) - x * pure.get((a, l), np.nan) - (1 - x) * pure.get((b, l), np.nan)
                                 for n, x, a, b, l in zip(d.oqmd_name, d.x, d.el_plus, d.el_minus, d.lattice)])
    metal = {s: Element(s).is_metal for s in set(d.el_plus) | set(d.el_minus)}
    d["metals"] = [metal[a] and metal[b] for a, b in zip(d.el_plus, d.el_minus)]
    return d.reset_index(drop=True)


class Hyper(torch.nn.Module):
    """Reads two elements and the lattice; outputs three pair couplings (symmetric in the elements)
    and one triplet coefficient (antisymmetric)."""

    def __init__(self, n_desc, hidden=128, triplet=True):
        super().__init__()
        mk = lambda out: torch.nn.Sequential(torch.nn.Linear(2 * n_desc + 1, hidden), torch.nn.SiLU(),
                                             torch.nn.Linear(hidden, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, out))
        self.even, self.odd, self.triplet = mk(3), mk(1), triplet

    def params(self, da, db, lat):
        ab, ba = torch.cat([da, db, lat], 1), torch.cat([db, da, lat], 1)
        w = self.even(ab) + self.even(ba)
        t = self.odd(ab) - self.odd(ba) if self.triplet else torch.zeros(len(da), 1)
        return torch.cat([w, t], 1)

    def forward(self, da, db, lat, F):
        return (self.params(da, db, lat) * F).sum(1)


def tensors(d, E):
    f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    return (f(E.loc[d.el_plus].to_numpy()), f(E.loc[d.el_minus].to_numpy()), f(d[["bcc"]].to_numpy()),
            f(d[FEATS].to_numpy()), f(d.y.to_numpy()))


def train_hyper(d, E, wd, triplet=True, epochs=120, scale=100.0):
    torch.manual_seed(SEED)
    net = Hyper(E.shape[1], triplet=triplet)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    da, db, lat, F, y = tensors(d, E)
    n = len(y)
    g = torch.Generator().manual_seed(SEED)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 512):
            b = perm[i:i + 512]
            loss = torch.nn.functional.smooth_l1_loss(net(da[b], db[b], lat[b], F[b]), y[b] / scale)   # the network works in units of `scale` meV
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    net.scale = scale
    return net


def predict_hyper(net, d, E):
    da, db, lat, F, _ = tensors(d, E)
    with torch.no_grad():
        th = net.params(da, db, lat) * net.scale
    return (th * F).sum(1).numpy(), th.numpy()


def flat_matrix(d, E):
    return np.concatenate([E.loc[d.el_plus].to_numpy(), E.loc[d.el_minus].to_numpy(),
                           d[["x", "pi1", "pi2", "pi3", "tri", "bcc"]].to_numpy()], 1)


def mae_ci(err, systems, rng, paired=None, n_boot=2000):
    """MAE with a 95% interval by bootstrap over systems; if `paired` is given, the same for the difference."""
    df = pd.DataFrame({"s": systems, "a": np.abs(err)})
    if paired is not None:
        df["b"] = np.abs(paired)
    g = df.groupby("s").agg(["sum", "count"])
    sa, n = g[("a", "sum")].to_numpy(), g[("a", "count")].to_numpy()
    idx = rng.integers(0, len(n), size=(n_boot, len(n)))
    if paired is None:
        b = sa[idx].sum(1) / n[idx].sum(1)
        return {"mae": float(sa.sum() / n.sum()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}
    sb = g[("b", "sum")].to_numpy()
    b = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    return {"diff": float((sa.sum() - sb.sum()) / n.sum()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}


def few_shot(test, theta_h, lam, rng, ks=(1, 2, 3), draws=5):
    """Reveal k energies of a held-out system-lattice, predict the rest."""
    rows = []
    X, y, mace = test[FEATS].to_numpy(), test.y.to_numpy(), test.mace.to_numpy()
    for (s, lat), ix in test.groupby(["system", "lattice"]).indices.items():
        if len(ix) < 4:
            continue
        for k in ks:
            for _ in range(draws):
                known = rng.choice(ix, size=k, replace=False)
                rest = np.setdiff1d(ix, known)
                A, b, t0 = X[known], y[known], theta_h[known[0]]
                th = t0 + np.linalg.solve(A.T @ A + lam * np.eye(4), A.T @ (b - A @ t0))      # ridge towards the prior
                ce = np.linalg.lstsq(A[:, :3], b, rcond=None)[0]                              # pair fit alone, minimum norm
                rows.append({"system": s, "lattice": lat, "k": k,
                             "prior": np.abs(X[rest] @ th - y[rest]).mean(),
                             "alone": np.abs(X[rest][:, :3] @ ce - y[rest]).mean(),
                             "h0": np.abs(X[rest] @ t0 - y[rest]).mean(),
                             "mace": np.abs(mace[rest] - y[rest]).mean()})
    return pd.DataFrame(rows)


def how_pairwise(d):
    """Leave-one-structure-out error of a pair fit, with and without the triplet term, per system-lattice."""
    rows = []
    for (s, lat), g in d.groupby(["system", "lattice"]):
        if len(g) < 6:
            continue
        X, y = g[FEATS].to_numpy(), g.y.to_numpy()
        e2, e3 = [], []
        for i in range(len(y)):
            m = np.arange(len(y)) != i
            e2.append(X[i, :3] @ np.linalg.lstsq(X[m][:, :3], y[m], rcond=None)[0] - y[i])
            e3.append(X[i] @ np.linalg.lstsq(X[m], y[m], rcond=None)[0] - y[i])
        rows.append({"system": s, "lattice": lat, "n": len(y), "spread": float(np.abs(y).mean()),
                     "loo_pair": float(np.abs(e2).mean()), "loo_pair_triplet": float(np.abs(e3).mean()),
                     "metals": bool(g.metals.iloc[0])})
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED)
    d_all = load()
    E = element_table(sorted(set(d_all.el_plus) | set(d_all.el_minus)))
    systems = np.array(sorted(d_all.system.unique()))
    fold_of = dict(zip(systems, rng.permutation(len(systems)) % 5))
    d_all["fold"] = d_all.system.map(fold_of)
    canon = d_all[d_all.canon].reset_index(drop=True)
    print(len(canon), "structures,", len(systems), "systems,", int(canon.metals.sum()), "in metal pairs", flush=True)

    preds, fs, chosen = [], [], {}
    for k in range(5):
        tr, te = canon[canon.fold != k], canon[canon.fold == k].reset_index(drop=True)
        tr_sys = np.array(sorted(tr.system.unique()))
        val_sys = set(np.random.default_rng(SEED + k).choice(tr_sys, size=len(tr_sys) // 5, replace=False))
        tri, tva = tr[~tr.system.isin(val_sys)], tr[tr.system.isin(val_sys)].reset_index(drop=True)
        # H: weight decay by the inner split
        best = None
        for wd in (1e-4, 1e-2):
            net = train_hyper(tri, E, wd)
            p, th_val = predict_hyper(net, tva, E)
            m = float(np.abs(p - tva.y).mean())
            if best is None or m < best[0]:
                best = (m, wd, th_val)
        wd = best[1]
        # ridge strength of the few-shot correction, on the inner validation systems
        lam_scores = {lam: few_shot(tva, best[2], lam, np.random.default_rng(1), ks=(1, 2), draws=2).prior.mean()
                      for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0)}
        lam = min(lam_scores, key=lam_scores.get)
        net = train_hyper(tr, E, wd)
        ph, th = predict_hyper(net, te, E)
        p2, _ = predict_hyper(train_hyper(tr, E, wd, triplet=False), te, E)
        # Flat: both labellings of the training systems
        full_tr = d_all[d_all.fold != k]
        fi, fv = full_tr[~full_tr.system.isin(val_sys)], full_tr[full_tr.system.isin(val_sys) & full_tr.canon]
        bestf = None
        for lr in (0.05, 0.1):
            for it in (300, 1000):
                g = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=lr, max_iter=it, random_state=SEED)
                g.fit(flat_matrix(fi, E), fi.y)
                m = float(np.abs(g.predict(flat_matrix(fv, E)) - fv.y).mean())
                if bestf is None or m < bestf[0]:
                    bestf = (m, lr, it)
        g = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=bestf[1], max_iter=bestf[2], random_state=SEED)
        g.fit(flat_matrix(full_tr, E), full_tr.y)
        pf = g.predict(flat_matrix(te, E))
        chosen[k] = {"H_weight_decay": wd, "few_shot_ridge": lam, "flat_lr": bestf[1], "flat_iter": bestf[2],
                     "inner_mae_H": best[0], "inner_mae_flat": bestf[0]}
        out = te[["oqmd_name", "system", "lattice", "template", "el_plus", "el_minus", "x", "y", "mace", "metals", "fold"]].copy()
        out["H"], out["H2"], out["Flat"] = ph, p2, pf
        for j, nm in enumerate(("w1", "w2", "w3", "t")):
            out[nm] = th[:, j]
        preds.append(out)
        f = few_shot(te, th, lam, np.random.default_rng(100 + k))
        f["metals"] = f.system.map(dict(zip(te.system, te.metals)))
        fs.append(f)
        print(f"fold {k}: H {np.abs(ph - te.y).mean():.1f}  H2 {np.abs(p2 - te.y).mean():.1f}  Flat {np.abs(pf - te.y).mean():.1f}"
              f"  MACE {np.nanmean(np.abs(te.mace - te.y)):.1f}  zero {np.abs(te.y).mean():.1f}   {chosen[k]}", flush=True)
    P, F = pd.concat(preds, ignore_index=True), pd.concat(fs, ignore_index=True)
    P.to_parquet(ROOT / "results/t2/oqmd_predictions.parquet")

    def block(P, F):
        r = np.random.default_rng(SEED)
        ok = P.mace.notna()
        res = {"n_structures": int(len(P)), "n_systems": int(P.system.nunique()), "n_with_mace": int(ok.sum())}
        for m in ("H", "H2", "Flat"):
            res[m] = mae_ci(P[m] - P.y, P.system, r)
        res["Zero"] = mae_ci(-P.y, P.system, r)
        Pm = P[ok]
        res["MACE"] = mae_ci(Pm.mace - Pm.y, Pm.system, r)
        res["H_on_mace_subset"] = mae_ci(Pm.H - Pm.y, Pm.system, r)
        res["H_minus_Flat"] = mae_ci(P.H - P.y, P.system, r, paired=P.Flat - P.y)
        res["H_minus_H2"] = mae_ci(P.H - P.y, P.system, r, paired=P.H2 - P.y)
        res["H_minus_MACE"] = mae_ci(Pm.H - Pm.y, Pm.system, r, paired=Pm.mace - Pm.y)
        rel = res["H_minus_Flat"]["diff"] / res["Flat"]["mae"]
        ex = lambda c: c["lo"] > 0 or c["hi"] < 0
        res["verdict_structure"] = ("helps" if rel <= -0.05 and ex(res["H_minus_Flat"]) else
                                    "hurts" if rel >= 0.05 and ex(res["H_minus_Flat"]) else "tie")
        res["relative_H_vs_Flat"] = float(rel)
        res["beats_mace"] = bool(res["H_minus_MACE"]["hi"] < 0)
        fsr = {}
        Fk = F.dropna(subset=["mace"])
        for kk in (1, 2, 3):
            g = Fk[Fk.k == kk]
            gs = g.groupby("system")[["prior", "alone", "mace", "h0"]].mean()
            idx = r.integers(0, len(gs), size=(2000, len(gs)))
            v = gs.to_numpy()
            boot = v[idx].mean(1)
            ci = lambda a, b: [float(np.percentile(boot[:, a] - boot[:, b], q)) for q in (2.5, 97.5)]
            fsr[kk] = {**{c: float(gs[c].mean()) for c in gs.columns}, "n_systems": int(len(gs)),
                       "prior_minus_alone_ci": ci(0, 1), "prior_minus_mace_ci": ci(0, 2)}
        res["few_shot"] = fsr
        res["prior_helps"] = bool(all(fsr[kk]["prior_minus_alone_ci"][1] < 0 and fsr[kk]["prior_minus_mace_ci"][1] < 0 for kk in (1, 2)))
        return res

    hp = how_pairwise(canon)
    pw = lambda h: {"n_system_lattices": int(len(h)), "median_spread": float(h.spread.median()),
                    "median_loo_pair": float(h.loo_pair.median()), "median_loo_pair_triplet": float(h.loo_pair_triplet.median()),
                    "frac_triplet_better": float((h.loo_pair_triplet < h.loo_pair).mean())}
    out = {"all": block(P, F), "metals": block(P[P.metals], F[F.metals]), "chosen": chosen,
           "how_pairwise": {"all": pw(hp), "metals": pw(hp[hp.metals])}}
    (ROOT / "results/t2/oqmd.json").write_text(json.dumps(out, indent=1))
    for name in ("all", "metals"):
        b = out[name]
        print(name, {m: round(b[m]["mae"], 1) for m in ("Zero", "H2", "H", "Flat", "MACE", "H_on_mace_subset")},
              "| structure:", b["verdict_structure"], round(b["relative_H_vs_Flat"], 3), b["H_minus_Flat"],
              "| beats MACE:", b["beats_mace"], b["H_minus_MACE"])
        print("  few-shot", {k: {c: round(v[c], 1) for c in ("prior", "alone", "mace", "h0")} for k, v in b["few_shot"].items()},
              "prior helps:", b["prior_helps"])
    print(json.dumps(out["how_pairwise"]))


if __name__ == "__main__":
    main()
