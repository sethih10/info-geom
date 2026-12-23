"""T1: paired comparison of route A (models on the sites) and route B (many-body model on latent bits).

Reads the per-compound scores written by the two routes, joins them on the compound id, and applies
the decision rules fixed in notes/PREREG.md (section T1) before either route was trained.

    python experiments/t1_compare.py

Writes results/t1/compare.json. No model is trained or evaluated here.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "t1"
THRESH = 0.2  # bits, fixed in PREREG.md


def stats(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))), "n": int(len(x))}


def verdict(d, se, pos, neg):
    """d = first minus second, in bits (lower bits = better model)."""
    if d >= THRESH and d - 2 * se > 0:
        return pos
    if d <= -THRESH and d + 2 * se < 0:
        return neg
    return "tie"


def main():
    a = np.load(R / "A_per_compound.npz", allow_pickle=True)
    b = np.load(R / "B_per_compound.npz", allow_pickle=True)
    ia = {str(k): i for i, k in enumerate(a["ids"])}
    ib = {str(k): i for i, k in enumerate(b["ids"])}
    common = [k for k in ib if k in ia]
    pa = np.array([ia[k] for k in common])
    pb = np.array([ib[k] for k in common])
    out = {"n_A": len(ia), "n_B": len(ib), "n_common": len(common), "threshold_bits": THRESH}

    # the two files must describe the same compounds in the same way
    for key in ("novel", "n_sites", "orbit_size"):
        same = bool((np.asarray(a[key])[pa] == np.asarray(b[key])[pb]).all())
        out[f"{key}_agree"] = same
        assert same, key

    novel = np.asarray(b["novel"])[pb].astype(bool)
    ns = np.asarray(b["n_sites"])[pb]
    orb = np.asarray(b["orbit_size"])[pb]
    prim = novel & (ns <= 3)
    out["n_primary"] = int(prim.sum())

    col = {
        "A_indep": a["bits_indep"][pa], "A_pair": a["bits_pair"][pa], "A_ar": a["bits_ar"][pa],
        "B_indep_bits": b["bits_indep_bits"][pb], "B_two_body": b["bits_two_body"][pb],
        "B_three_body": b["bits_three_body"][pb], "B_ar_bits": b["bits_ar_bits"][pb],
        "B_uniform_prior": b["bits_uniform_prior"][pb], "B_end_to_end": b["bits_end_to_end"][pb],
    }
    for k, v in col.items():
        assert np.isfinite(v[prim]).all(), k
    out["scores"] = {k: stats(v[prim]) for k, v in col.items()}

    def diff(x, y, mask=prim):
        return stats(col[x][mask] - col[y][mask])

    # T1-A: d = one-after-another minus pairwise (positive = pairwise better)
    dA = diff("A_ar", "A_pair")
    dA["verdict"] = verdict(dA["mean"], dA["se"], "pairwise wins", "one-after-another wins")
    out["T1A_ar_minus_pair"] = dA

    # route B's model was chosen on validation by the agent (stored in B_results.json)
    best = json.load(open(R / "B_results.json"))["selected"]["best_two_stage_many_body"]
    out["B_model"] = best
    D = diff(f"B_{best}", "A_pair")
    D["verdict"] = verdict(D["mean"], D["se"], "route A (pairwise on sites) wins", "route B (latent) wins")
    out["who_is_better_B_minus_A_pair"] = D

    out["other_paired"] = {
        "B_minus_A_ar": diff(f"B_{best}", "A_ar"),
        "B_minus_A_indep": diff(f"B_{best}", "A_indep"),
        "A_pair_minus_A_indep": diff("A_pair", "A_indep"),
        "A_ar_minus_A_indep": diff("A_ar", "A_indep"),
        "B_two_body_minus_A_pair": diff("B_two_body", "A_pair"),
        "B_three_minus_two_body": diff("B_three_body", "B_two_body"),
        "B_three_body_minus_uniform_prior": diff("B_three_body", "B_uniform_prior"),
        "B_end_to_end_minus_A_pair": diff("B_end_to_end", "A_pair"),
    }

    subsets = {"1 site": prim & (ns == 1), "2 sites": prim & (ns == 2), "3 sites": prim & (ns == 3),
               "orbit size 1": prim & (orb == 1), "orbit size above 1": prim & (orb > 1)}
    out["by_subset"] = {}
    for name, m in subsets.items():
        out["by_subset"][name] = {
            "n": int(m.sum()),
            "A_indep": float(col["A_indep"][m].mean()), "A_pair": float(col["A_pair"][m].mean()),
            "A_ar": float(col["A_ar"][m].mean()), "B": float(col[f"B_{best}"][m].mean()),
            "ar_minus_pair": diff("A_ar", "A_pair", m), "B_minus_A_pair": diff(f"B_{best}", "A_pair", m),
        }

    json.dump(out, open(R / "compare.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
