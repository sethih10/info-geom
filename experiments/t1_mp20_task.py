"""T1 (shared by T1-A and T1-B): the common task file "elements on the distinct sites of a structure
type" for all MP-20 structures with at most four distinct sites. Protocol: notes/PREREG.md (T1).
Input : results/t0/mp20_sites.jsonl (made by experiments/t0_mp20_sites.py).
Output: data/mp20_task.json, results/t1/mp20_task_stats.json.
Run   : python experiments/t1_mp20_task.py        (seconds, CPU)
"""
import collections, itertools, json, pathlib
from pymatgen.core import Element
ROOT = pathlib.Path(__file__).resolve().parents[1]
NMAX, MIN_TRAIN_FOR_PRECISION = 4, 50
rows = [json.loads(l) for l in open(ROOT / "results" / "t0" / "mp20_sites.jsonl")]
rows = [r for r in rows if "error" not in r]
Z = {e: Element(e).Z for r in rows for e in r["elements"]}
ELEMENTS = sorted(Z, key=Z.get)                      # state index = rank by atomic number
EIDX = {e: i for i, e in enumerate(ELEMENTS)}

types, recs = {}, []
for r in rows:
    n = len(r["letters"])
    if n > NMAX:
        continue
    # canonical site order: Wyckoff letter, multiplicity, then atomic number (ties are interchangeable sites)
    sites = sorted(zip(r["letters"], r["mult"], (EIDX[e] for e in r["elements"])))
    key = (r["sg"], tuple((l, m) for l, m, _ in sites))
    t = types.setdefault(key, len(types))
    recs.append(dict(id=r["id"], split=r["split"], type=t, elements=[e for _, _, e in sites]))

type_list = [None] * len(types)
for (sg, sites), t in types.items():
    labels = {}
    group = [labels.setdefault(s, len(labels)) for s in sites]       # same number = interchangeable sites
    type_list[t] = dict(sg=sg, letters=[l for l, _ in sites], mult=[m for _, m in sites], group=group, n_sites=len(sites))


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


train_keys = {(r["type"], tuple(r["elements"])) for r in recs if r["split"] == "train"}
train_count = collections.Counter(r["type"] for r in recs if r["split"] == "train")
for r in recs:
    r["novel"] = (r["type"], tuple(r["elements"])) not in train_keys          # canonical tuple identifies the orbit
    r["orbit_size"] = len(orbit(r["elements"], type_list[r["type"]]["group"]))
for t, ty in enumerate(type_list):
    ty["n_train"] = train_count.get(t, 0)
precision_types = [t for t, ty in enumerate(type_list) if ty["n_sites"] <= 3 and ty["n_train"] >= MIN_TRAIN_FOR_PRECISION]
json.dump(dict(elements=ELEMENTS, types=type_list, records=recs, precision_types=precision_types,
               note="elements are indices into `elements` (sorted by atomic number), in canonical site order; "
                    "sites with the same `group` number are interchangeable; `novel` = orbit not in train for that type"),
          open(ROOT / "data" / "mp20_task.json", "w"))

st = dict(n_records=len(recs), n_types=len(type_list), n_elements=len(ELEMENTS), precision_types=len(precision_types), by_sites={})
for n in range(1, NMAX + 1):
    sub = [r for r in recs if type_list[r["type"]]["n_sites"] == n]
    te = [r for r in sub if r["split"] == "test"]
    st["by_sites"][n] = dict(train=sum(r["split"] == "train" for r in sub), val=sum(r["split"] == "val" for r in sub), test=len(te),
                             test_novel=sum(r["novel"] for r in te), test_in_unseen_type=sum(type_list[r["type"]]["n_train"] == 0 for r in te),
                             test_orbit_gt_1=sum(r["orbit_size"] > 1 for r in te),
                             types=len({r["type"] for r in sub}))
ho = {(r["type"], tuple(r["elements"])) for r in recs if r["split"] != "train" and r["novel"] and r["type"] in set(precision_types)}
st["precision_heldout_orbits"] = len(ho)
st["precision_types_train_structures"] = sum(type_list[t]["n_train"] for t in precision_types)
(ROOT / "results" / "t1").mkdir(exist_ok=True); (ROOT / "results" / "t1" / "logs").mkdir(exist_ok=True)
json.dump(st, open(ROOT / "results" / "t1" / "mp20_task_stats.json", "w"), indent=1)
print(json.dumps(st, indent=1))
