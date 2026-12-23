"""T1-A, step 4: the one test evaluation of the final models, precision at 10 and 100, sanity checks.
Protocol: notes/PREREG.md (T1, "Common task" and "T1-A"). Reads results/t1/A_grid/*.json and results/t1/A_ckpt/*.
Run (GPU, about two minutes; called by experiments/t1a_final.sbatch):   python experiments/t1a_eval.py
Output: results/t1/A_results.json, results/t1/A_per_compound.npz.
"""
import json, math, os, sys, time
import numpy as np
import torch
from scipy.special import logsumexp as np_lse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t1a_lib as L

Q, LN2 = L.Q, L.LN2
dev = "cuda" if torch.cuda.is_available() else "cpu"
task = L.Task(nmax=3, device=dev)
NAMES = dict(a="independent sites", b="pairwise, exact Z", c="one site after another")
SEEDS = [s for s in (0, 1, 2) if all((L.OUT / "A_ckpt" / f"{k}_seed{s}.pt").exists() for k in "abc")]
assert 0 in SEEDS
t_start = time.time()


def load(kind, seed):
    ck = torch.load(L.OUT / "A_ckpt" / f"{kind}_seed{seed}.pt", map_location=dev)
    m = L.build(kind, task, ck["cfg"]).to(dev)
    m.load_state_dict(ck["state"])
    return m.eval()


def ms(x):
    x = np.asarray(x, dtype=np.float64)
    return dict(mean=float(x.mean()), se=float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None, n=int(len(x))) if len(x) else dict(mean=None, se=None, n=0)


# ------------------------------------------------------------------ grids and selection (validation only)
res = dict(protocol="notes/PREREG.md, 2026-12-22 T1 (Common task, T1-A)", models=NAMES, seeds=SEEDS, grid={}, selected={}, final={})
for k in "abc":
    rows = L.load_grid(k, L.N_TOTAL[k])
    res["grid"][k] = [dict(name=r["name"], stage=r["stage"], moved=r.get("moved"), cfg=r["cfg"], val_orbit_bits=r["best_val"],
                           best_epoch=r["best_epoch"], epochs_run=r["epochs_run"], stopped_early=r["stopped_early"],
                           params=r["params"], seconds=r["seconds"], job=r.get("job"), max_epochs=r.get("max_epochs", L.MAX_EPOCHS_GRID),
                           first_run_capped_at_300_epochs=None if "run_300" not in r else dict(
                               val_orbit_bits=r["run_300"]["best_val"], best_epoch=r["run_300"]["best_epoch"], job=r["run_300"].get("job")))
                      for r in rows]
    best = min(rows, key=lambda r: r["best_val"])
    res["selected"][k] = dict(name=best["name"], cfg=best["cfg"], val_orbit_bits_grid_run=best["best_val"], n_settings=len(rows),
                              n_settings_not_converged=sum(not r["stopped_early"] for r in rows))
    if k == "c":
        res["selected"][k]["best_val_by_variant"] = {v: min(r["best_val"] for r in rows if r["cfg"]["variant"] == v) for v in ("canon", "canon_mask", "shuffle")}
        res["selected"][k]["best_val_by_net"] = {v: min(r["best_val"] for r in rows if r["cfg"]["net"] == v) for v in ("tf", "mlp")}
    for s in SEEDS:
        f = json.load(open(L.OUT / "A_ckpt" / f"{k}_seed{s}.json"))
        res["final"].setdefault(k, {})[f"seed{s}"] = dict(val_orbit_bits=f["best_val"], best_epoch=f["best_epoch"], epochs_run=f["epochs_run"],
                                                         stopped_early=f["stopped_early"], final_lr=f["final_lr"], params=f["params"],
                                                         seconds=f["seconds"], val_curve=f["val_curve"],
                                                         train_curve_plain_bits=f["train_curve_plain_bits"], job=f.get("job"))
res["training"] = dict(optimizer="AdamW, decoupled weight decay on every parameter (value per setting in cfg['wd'])", batch=256,
                       warmup_steps=100, grad_clip=5.0,
                       max_epochs="300 in grid stages 1 to 3; every setting that reached 300 was rerun with 1500 (stage 4); 1500 for the final models",
                       lr_halved_after_epochs_without_best=10,
                       stop_after_epochs_without_best=30, validation_score="mean orbit-level bits, all validation records with at most three sites",
                       weights_used="epoch with the best validation score")

# ------------------------------------------------------------------------------ test, once per final model
te = task.idx["test"]
tei = te.cpu().numpy()
novel = task.novel[tei]
nsites = task.rec_n[te].cpu().numpy()
osize = task.orb_n[te].cpu().numpy()
unseen = (task.t_ntrain[task.rec_type[te].cpu()] == 0).numpy()
subsets = {"novel_le3 (primary)": novel, "all_test_le3": np.ones_like(novel),
           "novel_1site": novel & (nsites == 1), "novel_2sites": novel & (nsites == 2), "novel_3sites": novel & (nsites == 3),
           "novel_orbit_size_1": novel & (osize == 1), "novel_orbit_size_gt1": novel & (osize > 1),
           "novel_type_unseen_in_training": novel & unseen, "all_type_unseen_in_training": unseen}
bits, plain, models = {}, {}, {}
for k in "abc":
    for s in SEEDS:
        m = load(k, s)
        ob, pb = L.score(m, task, te)
        bits[k, s], plain[k, s] = ob.cpu().numpy(), pb.cpu().numpy()
        if s == 0:
            models[k] = m
res["test"] = {k: {f"seed{s}": {name: ms(bits[k, s][mask]) for name, mask in subsets.items()} for s in SEEDS} for k in "abc"}
res["test_primary_over_seeds"] = {k: dict(values=[float(bits[k, s][novel].mean()) for s in SEEDS],
                                          mean=float(np.mean([bits[k, s][novel].mean() for s in SEEDS])),
                                          sd=float(np.std([bits[k, s][novel].mean() for s in SEEDS], ddof=1)) if len(SEEDS) > 1 else None) for k in "abc"}
res["paired_differences_primary"] = {}
for s in SEEDS:
    res["paired_differences_primary"][f"seed{s}"] = {"c_minus_b": ms((bits["c", s] - bits["b", s])[novel]), "a_minus_b": ms((bits["a", s] - bits["b", s])[novel]),
                                                     "a_minus_c": ms((bits["a", s] - bits["c", s])[novel])}
res["paired_differences_by_subset_seed0"] = {name: {"c_minus_b": ms((bits["c", 0] - bits["b", 0])[mask]), "a_minus_b": ms((bits["a", 0] - bits["b", 0])[mask])}
                                             for name, mask in subsets.items()}
if len(SEEDS) > 1:
    avg = {k: np.mean([bits[k, s] for s in SEEDS], 0) for k in "abc"}
    res["paired_differences_primary"]["mean_of_seeds_per_compound"] = {"c_minus_b": ms((avg["c"] - avg["b"])[novel]), "a_minus_b": ms((avg["a"] - avg["b"])[novel])}
d = res["paired_differences_primary"]["seed0"]["c_minus_b"]
res["decision"] = dict(rule="d = score(c) - score(b), paired, novel test compounds with at most three sites, seed 0; pairwise wins if d >= 0.2 and d - 2se > 0; "
                            "one-after-another wins if d <= -0.2 and d + 2se < 0; otherwise tie",
                       d=d["mean"], se=d["se"],
                       outcome="pairwise wins" if d["mean"] >= 0.2 and d["mean"] - 2 * d["se"] > 0 else
                               "one-after-another wins" if d["mean"] <= -0.2 and d["mean"] + 2 * d["se"] < 0 else "tie")
np.savez(L.OUT / "A_per_compound.npz", ids=np.array([task.ids[i] for i in tei]), novel=novel, n_sites=nsites, orbit_size=osize,
         bits_indep=bits["a", 0], bits_pair=bits["b", 0], bits_ar=bits["c", 0],
         **{f"bits_{n}_seed{s}": bits[k, s] for k, n in (("a", "indep"), ("b", "pair"), ("c", "ar")) for s in SEEDS if s > 0})
print("test done", round(time.time() - t_start), "s", {k: res["test"][k]["seed0"]["novel_le3 (primary)"] for k in "abc"}, res["decision"], flush=True)

# ---------------------------------------------------------------------------------------- sanity checks
chk = {}
b = models["b"]


def find(n, pat):
    return next(t for t, ty in enumerate(task.types) if ty["n_sites"] == n and ty["group"] == pat)


check_types = [find(1, [0]), find(2, [0, 1]), find(2, [0, 0]), find(3, [0, 1, 2]), find(3, [0, 1, 1]), find(3, [0, 0, 1]), find(3, [0, 0, 0])]
rows = []
with torch.no_grad():
    for t in check_types:
        n = task.types[t]["n_sites"]
        ti = torch.tensor([t], device=dev)
        th1, th2 = b.tables(ti)
        elim = b._logZ(th1, th2, n).item()                                   # used in training: last site summed out by a matrix product
        a1, a2 = th1[0].cpu().numpy(), th2[0].cpu().numpy()
        idx = np.indices((Q,) * n).reshape(n, -1)                             # every assignment, one by one (numpy, float64)
        e = sum(a1[k][idx[k]] for k in range(n))
        for i, (k, l) in enumerate(b.pairs):
            if l < n:
                e = e + a2[i][idx[k], idx[l]]
        brute = float(np_lse(e))
        tab = L.full_table(b, task, t)
        rows.append(dict(type=t, sg=task.types[t]["sg"], group=task.types[t]["group"], n_states=Q ** n, logZ_elimination=elim, logZ_enumeration=brute,
                         abs_diff=abs(elim - brute), sum_of_probabilities=float(torch.exp(tab).sum().item())))
chk["b_logZ"] = dict(types=rows, max_abs_diff=max(r["abs_diff"] for r in rows))

# swap of interchangeable sites: all group permutations, whole tables of some types and random assignments of many types
with torch.no_grad():
    mx_tab = 0.0
    for t in check_types:
        g = task.types[t]["group"]
        tab = L.full_table(b, task, t)
        for p in L.group_perms(g):
            mx_tab = max(mx_tab, (tab - tab.permute(*p)).abs().max().item())
    sym_types = [t for t, ty in enumerate(task.types) if ty["n_sites"] <= 3 and len(set(ty["group"])) < ty["n_sites"]]
    gen = torch.Generator().manual_seed(0)
    mx_lp, mx_p, npairs = 0.0, 0.0, 0
    for t in sym_types:
        n, g = task.types[t]["n_sites"], task.types[t]["group"]
        s = torch.zeros(64, 3, dtype=torch.long)
        s[:, :n] = torch.randint(0, Q, (64, n), generator=gen)
        # half of the assignments from observed records of the type, so that probable assignments are tested too
        obs = [r["elements"] for r in task.recs if r["type"] == t][:32]
        for i, o in enumerate(obs):
            s[i, :n] = torch.tensor(o)
        ref = b.logp(torch.full((64,), t, device=dev), s.to(dev))
        for p in L.group_perms(g)[1:]:
            s2 = s.clone(); s2[:, :n] = s[:, list(p)]
            lp = b.logp(torch.full((64,), t, device=dev), s2.to(dev))
            mx_lp = max(mx_lp, (lp - ref).abs().max().item()); mx_p = max(mx_p, (lp.exp() - ref.exp()).abs().max().item()); npairs += 64
chk["b_swap_interchangeable_sites"] = dict(max_abs_diff_log_p_nats_whole_tables_of_check_types=mx_tab, n_types_with_interchangeable_sites=len(sym_types),
                                           n_pairs_of_assignments=npairs, max_abs_diff_log_p_nats=mx_lp, max_abs_diff_p=mx_p)
ident = {}
for split in ("val", "test"):
    ob, pb = L.score(b, task, task.idx[split])
    ident[split] = float((ob - (pb - torch.log2(task.orb_n[task.idx[split]].double()))).abs().max().item())
chk["b_score_identity_max_abs_diff_bits"] = ident
chk["orbit_bits_minus_plain_minus_log2_orbit_size_max_abs_bits_test"] = {
    k: float(np.abs(bits[k, 0] - (plain[k, 0] - np.log2(osize)))[np.isfinite(plain[k, 0])].max()) for k in "abc"}
chk["params"] = {k: L.n_params(models[k]) for k in "abc"}
print("checks (b) done", round(time.time() - t_start), "s", {k: v for k, v in chk.items() if k != "b_logZ"}, chk["b_logZ"]["max_abs_diff"], flush=True)

# ------------------------------------------------------------------- precision at 10 and 100, and sums to one
train_keys, held_keys = {}, {}
for r in task.recs:
    key = tuple(r["elements"])
    if r["split"] == "train":
        train_keys.setdefault(r["type"], set()).add(key)
    elif r["novel"]:
        held_keys.setdefault(r["type"], set()).add(key)


def flat(keys, n):
    return torch.tensor(sorted(sum(e * Q ** (n - 1 - i) for i, e in enumerate(k)) for k in keys), dtype=torch.long, device=dev)


@torch.no_grad()
def orbit_table(logp, group):
    """log of the orbit probability at every assignment, and the mask of canonical representatives."""
    n = logp.dim()
    perms = L.group_perms(group)
    sym = torch.logsumexp(torch.stack([logp.permute(*p) for p in perms]), 0)       # = |stabiliser| x orbit probability
    idx = torch.meshgrid(*[torch.arange(Q, device=logp.device)] * n, indexing="ij")
    stab = torch.zeros_like(sym)
    for p in perms:
        same = torch.ones_like(sym, dtype=torch.bool)
        for k in range(n):
            same &= idx[p[k]] == idx[k]
        stab += same
    canon = torch.ones_like(sym, dtype=torch.bool)
    for k in range(n - 1):
        if group[k] == group[k + 1]:
            canon &= idx[k] <= idx[k + 1]
    return sym - stab.log(), canon


prec = {k: dict(hits10=0, hits100=0, per_type=[]) for k in "abc"}
sums = {k: [] for k in "abc"}
chance_num, n_types = 0.0, 0
ptypes = task.precision_types
for t in ptypes + [x for x in check_types if x not in ptypes]:
    ty = task.types[t]
    n = ty["n_sites"]
    for k in "abc":
        tab = L.full_table(models[k], task, t)
        total = float(torch.exp(tab).sum().item())
        sums[k].append(dict(type=t, n_sites=n, sum=total))
        if t not in ptypes:
            continue
        otab, canon = orbit_table(tab, ty["group"])
        cand = canon.flatten().clone()
        cand[flat(train_keys.get(t, set()), n)] = False
        held = torch.zeros_like(cand); held[flat(held_keys.get(t, set()), n)] = True
        assert bool((held & ~cand).sum() == 0)
        sc = otab.flatten().masked_fill(~cand, float("-inf"))
        top = torch.topk(sc, 100).indices
        h10, h100 = int(held[top[:10]].sum()), int(held[top].sum())
        prec[k]["hits10"] += h10; prec[k]["hits100"] += h100
        prec[k]["per_type"].append(dict(type=t, sg=ty["sg"], letters=ty["letters"], n_train=ty["n_train"], candidates=int(cand.sum()),
                                        heldout_novel_orbits=int(held.sum()), hits10=h10, hits100=h100,
                                        sum_of_orbit_probabilities=float(torch.exp(otab.flatten()[canon.flatten()]).sum().item())))
        if k == "a":
            chance_num += float(held.sum()) / float(cand.sum()); n_types += 1
    print("precision type", t, {k: (prec[k]["hits10"], prec[k]["hits100"]) for k in "abc"}, round(time.time() - t_start), "s", flush=True)
res["precision"] = dict(definition="per type: all orbits (canonical representatives) not in training ranked by orbit probability; a hit is a novel validation or "
                                   "test orbit of that type; pooled over the types = hits / (number of types x k); seed-0 models",
                        n_types=n_types, heldout_novel_orbits=sum(p["heldout_novel_orbits"] for p in prec["a"]["per_type"]),
                        chance=chance_num / n_types,
                        **{k: dict(p_at_10=prec[k]["hits10"] / (10 * n_types), p_at_100=prec[k]["hits100"] / (100 * n_types),
                                   hits10=prec[k]["hits10"], hits100=prec[k]["hits100"], per_type=prec[k]["per_type"]) for k in "abc"})
chk["sum_of_probabilities_over_all_assignments"] = {k: dict(n_types=len(v), max_abs_dev_from_1=max(abs(x["sum"] - 1) for x in v), types=v) for k, v in sums.items()}
chk["sum_of_orbit_probabilities_over_canonical_representatives_max_abs_dev_from_1"] = {
    k: max(abs(p["sum_of_orbit_probabilities"] - 1) for p in prec[k]["per_type"]) for k in "abc"}
res["sanity_checks"] = chk
res["eval_job"] = os.environ.get("SLURM_JOB_ID")
res["eval_seconds"] = round(time.time() - t_start, 1)
json.dump(res, open(L.OUT / "A_results.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k in ("selected", "test_primary_over_seeds", "paired_differences_primary", "decision")}, indent=1))
print("precision", {k: (res["precision"][k]["p_at_10"], res["precision"][k]["p_at_100"]) for k in "abc"}, "chance", res["precision"]["chance"])
print("sums", {k: v["max_abs_dev_from_1"] for k, v in chk["sum_of_probabilities_over_all_assignments"].items()})
print("wrote", L.OUT / "A_results.json", round(time.time() - t_start), "s")
