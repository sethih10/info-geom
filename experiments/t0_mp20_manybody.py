"""T0-h: learning-free many-body approximation of the compound table as a generator.
Protocol: notes/PREREG.md (T0-h). Run: python experiments/t0_mp20_manybody.py"""
import collections, json, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
rows = [json.loads(l) for l in open(ROOT / "results" / "t0" / "mp20_sites.jsonl")]
EL = sorted({e for r in rows for e in r["elements"]}); EID = {e: i for i, e in enumerate(EL)}; V = len(EL)
types = collections.defaultdict(list)
for r in rows:
    if len(r["letters"]) == 3 and len(set(r["letters"])) == 3:
        types[(r["sg"], tuple(zip(r["letters"], r["mult"])))].append(r)
tkeys = sorted(t for t, v in types.items() if len(v) >= 50)
T = len(tkeys)
data = {s: set() for s in ("train", "val", "test")}
for ti, t in enumerate(tkeys):
    for r in types[t]:
        data[r["split"]].add((ti, *[EID[e] for e in r["elements"]]))
for s in ("val", "test"):
    data[s] -= data["train"]
chk = json.load(open(ROOT / "results" / "t0" / "mp20_indep_check.json"))
alpha, mix = chk["alpha"], chk["mix_with_pooled"]
counts = np.zeros((T, 3, V))
P = np.zeros((T, V, V, V))
for t, a, b, c in data["train"]:
    counts[t, 0, a] += 1; counts[t, 1, b] += 1; counts[t, 2, c] += 1; P[t, a, b, c] += 1
P /= P.sum(axis=(1, 2, 3), keepdims=True)
glob = counts.sum(0, keepdims=True); glob /= glob.sum(2, keepdims=True)
m1 = (counts + alpha * (mix * glob * V + (1 - mix))) / (counts.sum(2, keepdims=True) + alpha * V)
P1 = m1[:, 0, :, None, None] * m1[:, 1, None, :, None] * m1[:, 2, None, None, :]


def two_body(Q, sweeps=200, tol=1e-10):
    """Two-body projection of a positive 3-axis table by iterative proportional fitting."""
    R = np.full(Q.shape, 1.0 / Q.size)
    targets = [Q.sum(axis=ax, keepdims=True) for ax in (2, 1, 0)]
    for _ in range(sweeps):
        worst = 0.0
        for ax, mp in zip((2, 1, 0), targets):
            mq = R.sum(axis=ax, keepdims=True)
            worst = max(worst, float(np.abs(mp - mq).max()))
            R = R * (mp / mq)
        if worst < tol:
            break
    return R


def nll(model, split):
    return float(np.mean([-np.log2(model[t][a, b, c]) for t, a, b, c in data[split]]))


val = {}
for lam in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
    model = [two_body((1 - lam) * P[t] + lam * P1[t]) for t in range(T)]
    val[lam] = nll(model, "val")
    print("lam", lam, "val bits", round(val[lam], 3), flush=True)
lam = min(val, key=val.get)
model = [two_body((1 - lam) * P[t] + lam * P1[t]) for t in range(T)]
heldout = data["val"] | data["test"]
hits = {10: 0, 100: 0}
for t in range(T):
    p = model[t].copy()
    for tt, a, b, c in data["train"]:
        if tt == t:
            p[a, b, c] = -1
    top = np.argsort(p.ravel())[::-1][:100]
    isho = [(t, *np.unravel_index(j, (V, V, V))) in heldout for j in top]
    hits[10] += sum(isho[:10]); hits[100] += sum(isho)
test_bits = [-np.log2(model[t][a, b, c]) for t, a, b, c in data["test"]]
out = dict(lam=lam, val_bits=val, test_nll_bits=float(np.mean(test_bits)), test_sem=float(np.std(test_bits) / len(test_bits) ** 0.5),
           indep_test_bits=nll(list(P1), "test"), precision_at_10=hits[10] / (10 * T), precision_at_100=hits[100] / (100 * T),
           hits_at_10=hits[10], hits_at_100=hits[100], n_test=len(data["test"]))
print(out)
json.dump(out, open(ROOT / "results" / "t0" / "mp20_manybody.json", "w"), indent=1)
