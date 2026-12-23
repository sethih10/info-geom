"""T2-1a: "weight space" on the alloys (rules: notes/PREREG.md, section T2-1a and T3-0).

    python experiments/t2_hyper.py

Zoo: one symmetric pair model per cell (m-projection at T*), in energy units.
Hypernetwork: ridge regression from element descriptors to the zoo parameters, leave one alloy
system out. Writes results/t2/hyper.json. CPU, about a minute.
"""
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Element
from scipy.special import logsumexp
from scipy.stats import spearmanr, wilcoxon

from mbo import exact, symmetry

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("t2_probe", ROOT / "experiments" / "t2_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
KB, LN2 = probe.KB, np.log(2.0)
LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0)


def descriptors(a, b):
    """a, b: element symbols, a is the element with site variable +1."""
    A, B = Element(a), Element(b)
    ra, rb = float(A.metallic_radius), float(B.metallic_radius)
    anti = np.array([A.X - B.X, (ra - rb) / (0.5 * (ra + rb)), A.group - B.group], float)
    sym = np.array([abs(anti[0]), abs(anti[1]), abs(anti[2]), 0.5 * (A.group + B.group)], float)
    return anti, sym


def log_p(Phi, w, T):
    lq = -(Phi @ w) / (KB * T)
    return lq - logsumexp(lq)


def kl_to(P, lq):
    m = P > 0
    return float((P[m] * (np.log(P[m]) - lq[m])).sum() / LN2)


def ridge(X, y, lam):
    """X standardised by the caller; the first n_free columns (intercepts) are not penalised."""
    X, n_free = X
    pen = np.ones(X.shape[1])
    pen[:n_free] = 0.0
    return np.linalg.solve(X.T @ X + lam * np.diag(pen) + 1e-10 * np.eye(X.shape[1]), X.T @ y)


class Hyper:
    """Slopes shared per parameter class (h, nn, far); intercept per (lattice, orbit) for J; none for h."""

    def __init__(self, lam):
        self.lam = lam

    def fit(self, cells):
        self.mu, self.sd, self.coef, self.slots = {}, {}, {}, {}
        # field h
        X = np.array([c["anti"] for c in cells])
        self.sd["h"] = X.std(0) + 1e-12
        self.coef["h"] = ridge((X / self.sd["h"], 0), np.array([c["w"][0] for c in cells]), self.lam)
        for cls in ("nn", "far"):
            rows = [(c, j) for c in cells for j in range(len(c["cls"])) if c["cls"][j] == cls]
            slots = sorted({(c["lat"], j) for c, j in rows})
            D = np.array([c["sym"] for c, _ in rows])
            self.mu[cls], self.sd[cls] = D.mean(0), D.std(0) + 1e-12
            one = np.array([[float((c["lat"], j) == s) for s in slots] for c, j in rows])
            X = np.concatenate([one, (D - self.mu[cls]) / self.sd[cls]], axis=1)
            y = np.array([c["w"][1 + j] for c, j in rows])
            self.coef[cls], self.slots[cls] = ridge((X, len(slots)), y, self.lam), slots
        return self

    def predict(self, c):
        w = np.zeros(len(c["w"]))
        w[0] = (c["anti"] / self.sd["h"]) @ self.coef["h"]
        for j, cls in enumerate(c["cls"]):
            one = np.array([float((c["lat"], j) == s) for s in self.slots[cls]])
            x = np.concatenate([one, (c["sym"] - self.mu[cls]) / self.sd[cls]])
            w[1 + j] = x @ self.coef[cls]
        return w


def mean_model(train, c):
    w = np.zeros(len(c["w"]))
    same = [t for t in train if t["lat"] == c["lat"]]
    w[1:] = np.mean([t["w"][1:] for t in same], axis=0)
    return w


class HyperLatent:
    """H2: PCA (2 components) of the per-system zoo vectors, then ridge from descriptors to the latent."""

    def __init__(self, lam, systems_of):
        self.lam, self.systems_of = lam, systems_of

    def fit(self, cells):
        sysn = sorted({c["system"] for c in cells})
        V = np.array([np.concatenate([c["w"] for c in cells if c["system"] == s]) for s in sysn])
        self.m, self.s = V.mean(0), V.std(0) + 1e-12
        Z = (V - self.m) / self.s
        _, _, vt = np.linalg.svd(Z, full_matrices=False)
        self.vt = vt[:2]
        lat = Z @ self.vt.T
        D = np.array([self.desc(s, cells) for s in sysn])
        self.dm, self.ds = D.mean(0), D.std(0) + 1e-12
        X = np.concatenate([np.ones((len(sysn), 1)), (D - self.dm) / self.ds], axis=1)
        self.coef = np.stack([ridge((X, 1), lat[:, k], self.lam) for k in range(2)], axis=1)
        return self

    @staticmethod
    def desc(s, cells):
        c = next(c for c in cells if c["system"] == s)
        return np.concatenate([c["anti"], c["sym"]])

    def predict_system(self, cells_of_system):
        c = cells_of_system[0]
        x = np.concatenate([[1.0], (np.concatenate([c["anti"], c["sym"]]) - self.dm) / self.ds])
        v = (x @ self.coef) @ self.vt * self.s + self.m
        out, k = {}, 0
        for c in cells_of_system:
            out[c["key"]] = v[k:k + len(c["w"])]
            k += len(c["w"])
        return out


def score(c, w):
    lq = log_p(c["Phi"], w, c["T"])
    lq1000 = log_p(c["Phi"], w, 1000.0)
    e = c["Phi"] @ w
    e = e - e.mean() + c["e_f"].mean()          # the model has no constant term
    return {"kl": kl_to(c["P"], lq), "kl_1000K": kl_to(c["P1000"], lq1000),
            "rmse_meV_atom": float(np.sqrt(np.mean((e - c["e_f"]) ** 2)) / c["n"] * 1000)}


def score_energy(c, e_pred):
    lq = -e_pred / (KB * c["T"])
    lq = lq - logsumexp(lq)
    lq2 = -e_pred / (KB * 1000.0)
    lq2 = lq2 - logsumexp(lq2)
    return {"kl": kl_to(c["P"], lq), "kl_1000K": kl_to(c["P1000"], lq2),
            "rmse_meV_atom": float(np.sqrt(np.mean((e_pred - c["e_f"]) ** 2)) / c["n"] * 1000)}


def inner_lambda(train, make):
    """Ridge strength by leave-one-system-out inside the training systems (mean KL at T*)."""
    systems = sorted({c["system"] for c in train})
    best = None
    for lam in LAMBDAS:
        kls = []
        for s in systems:
            tr = [c for c in train if c["system"] != s]
            te = [c for c in train if c["system"] == s]
            kls += make(lam, tr, te)
        m = float(np.mean(kls))
        if best is None or m < best[0]:
            best = (m, lam)
    return best[1]


def main():
    A = np.load(ROOT / "data" / "ba10_cells.npz", allow_pickle=True)
    M = np.load(ROOT / "data" / "mace_cells8.npz", allow_pickle=True)
    keys = sorted({f.split("/")[0] for f in A.files})
    cells = []
    for key in keys:
        system, lat = key.split("_")
        a, b = [system[i:j] for i, j in zip([0] + [k for k in range(1, len(system)) if system[k].isupper()],
                                            [k for k in range(1, len(system)) if system[k].isupper()] + [len(system)])]
        perms, orbit, dist = A[key + "/perms"], A[key + "/orbit"], A[key + "/dist"]
        e_f = A[key + "/e_f"]
        e_f = e_f[orbit] if len(e_f) != len(orbit) else e_f
        e_m = M[key + "/e_f"]
        e_m = e_m[orbit] if len(e_m) != len(orbit) else e_m
        n = perms.shape[1]
        S = exact.all_states(n)
        o1, o2 = symmetry.subset_orbits(n, perms, 1), symmetry.subset_orbits(n, perms, 2)
        Phi = np.concatenate([exact.features(S, o1), exact.features(S, o2)], axis=1).astype(float)
        d = np.array([dist[o[0][0], o[0][1]] for o in o2])
        T = probe.t_star(e_f, n / 2)
        P = probe.boltzmann(e_f, T)
        theta, _ = probe.project(Phi, P)
        anti, sym = descriptors(a, b)
        cells.append({"key": key, "system": system, "lat": lat, "n": n, "T": T, "e_f": e_f, "e_mace": e_m,
                      "Phi": Phi, "P": P, "P1000": probe.boltzmann(e_f, 1000.0), "w": -KB * T * theta,
                      "cls": ["nn" if abs(x - d.min()) < 1e-6 else "far" for x in d],
                      "pair_distance": d.round(4).tolist(), "anti": anti, "sym": sym})
    systems = sorted({c["system"] for c in cells})

    def make_h(lam, tr, te):
        h = Hyper(lam).fit(tr)
        return [score(c, h.predict(c))["kl"] for c in te]

    def make_h2(lam, tr, te):
        h = HyperLatent(lam, None).fit(tr)
        w = h.predict_system(te)
        return [score(c, w[c["key"]])["kl"] for c in te]

    per_cell, chosen = {}, {}
    for s in systems:
        tr = [c for c in cells if c["system"] != s]
        te = [c for c in cells if c["system"] == s]
        lam, lam2 = inner_lambda(tr, make_h), inner_lambda(tr, make_h2)
        chosen[s] = {"H": lam, "H2": lam2}
        h, h2 = Hyper(lam).fit(tr), HyperLatent(lam2, None).fit(tr)
        w2 = h2.predict_system(te)
        for c in te:
            wh = h.predict(c)
            per_cell[c["key"]] = {
                "T_star": c["T"], "zoo_w_eV": c["w"].tolist(), "pair_class": c["cls"],
                "pair_distance": c["pair_distance"], "pred_w_eV": wh.tolist(),
                "H": score(c, wh), "H2": score(c, w2[c["key"]]), "M0": score(c, mean_model(tr, c)),
                "U": score(c, np.zeros(len(c["w"]))), "MACE": score_energy(c, c["e_mace"]),
                "oracle": score(c, c["w"])}

    methods = ("H", "H2", "M0", "U", "MACE", "oracle")
    arr = {m: {q: np.array([per_cell[k][m][q] for k in keys]) for q in ("kl", "kl_1000K", "rmse_meV_atom")}
           for m in methods}
    summary = {m: {q: {"median": float(np.median(v)), "mean": float(v.mean()),
                       "q25": float(np.percentile(v, 25)), "q75": float(np.percentile(v, 75))}
                   for q, v in arr[m].items()} for m in methods}
    frac = float(np.mean(arr["H"]["kl"] < arr["M0"]["kl"]))
    p = float(wilcoxon(arr["H"]["kl"], arr["M0"]["kl"]).pvalue)
    med_ok = bool(np.median(arr["H"]["kl"]) <= np.median(arr["MACE"]["kl"]))
    verdict = ("transfer works" if frac >= 0.7 and p < 0.01 and med_ok else
               "no transfer" if frac < 0.6 else "weak transfer")
    summary["rule"] = {
        "frac_H_lower_than_M0": frac, "wilcoxon_p": p, "median_H_le_median_MACE": med_ok, "verdict": verdict,
        "frac_H_lower_than_MACE": float(np.mean(arr["H"]["kl"] < arr["MACE"]["kl"])),
        "frac_M0_lower_than_MACE": float(np.mean(arr["M0"]["kl"] < arr["MACE"]["kl"])),
        "frac_H_lower_than_U": float(np.mean(arr["H"]["kl"] < arr["U"]["kl"])),
        "frac_MACE_lower_than_U": float(np.mean(arr["MACE"]["kl"] < arr["U"]["kl"])),
        "frac_H2_lower_than_H": float(np.mean(arr["H2"]["kl"] < arr["H"]["kl"])),
        "frac_H_lower_rmse_than_MACE": float(np.mean(arr["H"]["rmse_meV_atom"] < arr["MACE"]["rmse_meV_atom"]))}

    # latent readability: one vector per system
    V = np.array([np.concatenate([c["w"] for c in cells if c["system"] == s]) for s in systems])
    Z = (V - V.mean(0)) / (V.std(0) + 1e-12)
    u, sv, vt = np.linalg.svd(Z, full_matrices=False)
    var = (sv ** 2 / (sv ** 2).sum()).tolist()
    pcs = u[:, :2] * sv[:2]
    D = np.array([next(c for c in cells if c["system"] == s)["sym"] for s in systems])
    names = ["abs_dX", "abs_dr_rel", "abs_dgroup", "mean_group"]
    rho = {f"PC{k + 1}": {nm: float(spearmanr(pcs[:, k], D[:, j]).statistic) for j, nm in enumerate(names)}
           for k in range(2)}
    mx = max(abs(v) for d in rho.values() for v in d.values())
    latent = {"systems": systems, "variance_fraction": var[:4], "pc": pcs.tolist(), "spearman": rho,
              "max_abs_rho": mx, "readable": bool(mx >= 0.8),
              "descriptors": {nm: D[:, j].tolist() for j, nm in enumerate(names)},
              "pc1_loadings": vt[0].tolist()}
    out = {"cells": per_cell, "summary": summary, "ridge_strength": chosen, "latent": latent}
    (ROOT / "results" / "t2" / "hyper.json").write_text(json.dumps(out, indent=1))
    for m in methods:
        print(f"{m:7s} KL at T* median {summary[m]['kl']['median']:.3f}  mean {summary[m]['kl']['mean']:.3f}"
              f"   1000 K median {summary[m]['kl_1000K']['median']:.3f}"
              f"   rmse median {summary[m]['rmse_meV_atom']['median']:.1f} meV/atom")
    print(json.dumps(summary["rule"], indent=1))
    print("latent variance", np.round(var[:4], 3), "max |rho|", round(mx, 3), json.dumps(rho))


if __name__ == "__main__":
    main()
