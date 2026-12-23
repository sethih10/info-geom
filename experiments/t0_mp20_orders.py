"""T0-j: many-body approximation of the 4-axis table X[type, A, B, C] at each interaction
order. Protocol: notes/PREREG.md (T0-j). Run: python experiments/t0_mp20_orders.py"""
import collections, json, pathlib, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
rows = [json.loads(l) for l in open(ROOT / "results" / "t0" / "mp20_sites.jsonl")]
EL = sorted({e for r in rows for e in r["elements"]}); EID = {e: i for i, e in enumerate(EL)}; V = len(EL)
types = collections.defaultdict(list)
for r in rows:
    if len(r["letters"]) == 3 and len(set(r["letters"])) == 3:
        types[(r["sg"], tuple(zip(r["letters"], r["mult"])))].append(r)
tkeys = sorted(t for t, v in types.items() if len(v) >= 50); T = len(tkeys)
data = {s: set() for s in ("train", "val", "test")}
for ti, t in enumerate(tkeys):
    for r in types[t]:
        data[r["split"]].add((ti, *[EID[e] for e in r["elements"]]))
for s in ("val", "test"):
    data[s] -= data["train"]
chk = json.load(open(ROOT / "results" / "t0" / "mp20_indep_check.json"))
alpha, mix = chk["alpha"], chk["mix_with_pooled"]
counts = np.zeros((T, 3, V)); X = np.zeros((T, V, V, V))
for t, a, b, c in data["train"]:
    counts[t, 0, a] += 1; counts[t, 1, b] += 1; counts[t, 2, c] += 1; X[t, a, b, c] += 1
pt = X.sum(axis=(1, 2, 3)); pt /= pt.sum(); X /= X.sum()
glob = counts.sum(0, keepdims=True); glob /= glob.sum(2, keepdims=True)
m1 = (counts + alpha * (mix * glob * V + (1 - mix))) / (counts.sum(2, keepdims=True) + alpha * V)
X0 = pt[:, None, None, None] * m1[:, 0, :, None, None] * m1[:, 1, None, :, None] * m1[:, 2, None, None, :]

FAMILIES = {  # axes: 0 = type, 1 = A, 2 = B, 3 = C; each tuple is a set of axes whose marginal is matched
    "B: all two-body": [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
    "C: type with each site pair": [(0, 1, 2), (0, 1, 3), (0, 2, 3)],
    "D: all three-body": [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
}


def project(Q, sets, sweeps=150, tol=1e-9):
    R = np.full(Q.shape, 1.0 / Q.size)
    others = [tuple(i for i in range(4) if i not in S) for S in sets]
    targets = [Q.sum(axis=o, keepdims=True) for o in others]
    for it in range(sweeps):
        worst = 0.0
        for o, mp in zip(others, targets):
            mq = R.sum(axis=o, keepdims=True)
            worst = max(worst, float(np.abs(mp - mq).max()))
            R *= mp / mq
        if worst < tol:
            break
    return R, it + 1, worst


def nll(R, split):
    Rt = R.sum(axis=(1, 2, 3))
    v = [-np.log2(R[t, a, b, c] / Rt[t]) for t, a, b, c in data[split]]
    return float(np.mean(v)), float(np.std(v) / len(v) ** 0.5)


out = {"A: type with each site (independent)": dict(test_nll_bits=chk["test_bits"], note="closed form, from mp20_indep_check.json")}
for name, sets in FAMILIES.items():
    best = None
    for lam in (0.3, 0.5, 0.7, 0.9):
        t0 = time.time()
        R, its, worst = project((1 - lam) * X + lam * X0, sets)
        v = nll(R, "val")[0]
        print(f"{name} lam {lam}: val {v:.3f} bits, {its} sweeps, mismatch {worst:.1e}, {time.time()-t0:.0f}s", flush=True)
        if best is None or v < best[0]:
            best = (v, lam, nll(R, "test"), its)
    out[name] = dict(lam=best[1], val_bits=best[0], test_nll_bits=best[2][0], test_sem=best[2][1], sweeps=best[3],
                     n_marginal_cells=int(sum(np.prod([X.shape[i] for i in S]) for S in sets)))
    print(name, out[name], flush=True)
    json.dump(out, open(ROOT / "results" / "t0" / "mp20_orders.json", "w"), indent=1)
