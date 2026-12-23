"""T0-f: use the fitted models as generators of new compounds on known structure types.
Protocol in notes/PREREG.md (T0-f). Run: python experiments/t0_mp20_generate.py"""
import json, pathlib
import numpy as np
import torch
ROOT = pathlib.Path(__file__).resolve().parents[1]
src = (ROOT / "experiments" / "t0_mp20_pairwise.py").read_text().split("\nresults = {}")[0]
exec(src)  # definitions only: build, Model, fit, ELEMENTS, V, LN2
prev = json.load(open(ROOT / "results" / "t0" / "mp20_pairwise.json"))["V1"]["models"]
tkeys, data, mults = build("V1")
T = len(tkeys)
heldout = torch.cat([data["val"], data["test"]])
grid = torch.cartesian_prod(torch.arange(V), torch.arange(V), torch.arange(V))
flat = lambda x: (x[:, 1] * V + x[:, 2]) * V + x[:, 3]
out = dict(models={}, examples={})
tw = torch.bincount(data["train"][:, 0], minlength=T).float(); tw /= tw.sum()
for kind in ("indep", "ar_mlp", "pair"):
    torch.manual_seed(0)
    model, val, step = fit(kind, T, data, prev[kind]["weight_decay"])
    with torch.no_grad():
        test_nll = float(-model.log_prob(data["test"]).mean()) / LN2
        hits = {10: 0, 100: 0}; mass_h = mass_tr = 0.0
        for t in range(T):
            lp = model.log_prob(torch.cat([torch.full((V ** 3, 1), t), grid], 1))
            p = torch.softmax(lp, 0)
            tr = flat(data["train"][data["train"][:, 0] == t]); ho = flat(heldout[heldout[:, 0] == t])
            mass_h += float(tw[t] * p[ho].sum()); mass_tr += float(tw[t] * p[tr].sum())
            is_ho = torch.zeros(V ** 3, dtype=torch.bool); is_ho[ho] = True
            lp2 = lp.clone(); lp2[tr] = -float("inf")
            top = torch.topk(lp2, 100).indices
            for k in hits:
                hits[k] += int(is_ho[top[:k]].sum())
            if kind == "pair" and tkeys[t] in [(225, (("a", 1), ("b", 1), ("c", 2))), (221, (("a", 1), ("b", 1), ("c", 3)))]:
                out["examples"][str(tkeys[t])] = [dict(elements=[ELEMENTS[i] for i in grid[j].tolist()], in_heldout=bool(is_ho[j]))
                                                  for j in top[:12].tolist()]
    out["models"][kind] = dict(test_nll_bits=test_nll, precision_at_10=hits[10] / (10 * T), precision_at_100=hits[100] / (100 * T),
                               hits_at_10=hits[10], hits_at_100=hits[100], mass_on_heldout=mass_h, mass_on_train=mass_tr)
    print(kind, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["models"][kind].items()}, flush=True)
out["n_types"] = T; out["n_heldout"] = len(heldout)
out["chance_precision"] = float(len(heldout) / (T * V ** 3))
json.dump(out, open(ROOT / "results" / "t0" / "mp20_generate.json", "w"), indent=1)
for k, ex in out["examples"].items():
    print(k, " ".join(("*" if e["in_heldout"] else "") + "-".join(e["elements"]) for e in ex))
print("held-out compounds", len(heldout), "chance precision", out["chance_precision"])
