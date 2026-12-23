"""Robustness check for T0-e: the independent-sites baseline in closed form (smoothed
counts, smoothing strength chosen on validation), so that it cannot be under-trained.
Run: python experiments/t0_mp20_indep_check.py"""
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
data = {s: set() for s in ("train", "val", "test")}
for ti, t in enumerate(tkeys):
    for r in types[t]:
        data[r["split"]].add((ti, *[EID[e] for e in r["elements"]]))
for s in ("val", "test"):
    data[s] -= data["train"]
counts = np.zeros((len(tkeys), 3, V))
for t, a, b, c in data["train"]:
    counts[t, 0, a] += 1; counts[t, 1, b] += 1; counts[t, 2, c] += 1
glob = counts.sum(axis=0, keepdims=True); glob = glob / glob.sum(axis=2, keepdims=True)  # per-site, pooled over types
def nll(split, alpha, mix):
    p = (counts + alpha * (mix * glob * V + (1 - mix))) / (counts.sum(2, keepdims=True) + alpha * V)
    return float(np.mean([-np.log2(p[t, 0, a] * p[t, 1, b] * p[t, 2, c]) for t, a, b, c in data[split]]))
grid = [(a, m) for a in (0.01, 0.03, 0.1, 0.3, 1.0) for m in (0.0, 0.5, 1.0)]
best = min(grid, key=lambda g: nll("val", *g))
out = dict(alpha=best[0], mix_with_pooled=best[1], val_bits=nll("val", *best), test_bits=nll("test", *best), n_test=len(data["test"]))
print(out)
json.dump(out, open(ROOT / "results" / "t0" / "mp20_indep_check.json", "w"), indent=1)
