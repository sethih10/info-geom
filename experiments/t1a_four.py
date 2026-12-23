"""T1-A, secondary: structures with four distinct sites (reported separately from the primary result).
Separate models trained from scratch on all structures with at most four sites, seed 0, with the settings selected
on the at-most-three-site grid (no new tuning). (b) is normalised exactly over 89^4 = 62,742,241 states per type by
summing out the fourth site with a matrix product (t1a_lib.PairModel._logZ, a few types per step).
Run (GPU):  sbatch experiments/t1a_four.sbatch     = three workers `python experiments/t1a_four.py --model a|b|c`
            followed by `python experiments/t1a_four.py --eval`; training continues from a saved state, so repeat the
            command until results/t1/A_results_4.json is written
Output: results/t1/A_ckpt/four_<model>_seed0.*, results/t1/A_results_4.json, results/t1/A_per_compound_4.npz.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import t1a_lib as L

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["a", "b", "c"])
ap.add_argument("--eval", action="store_true")
ap.add_argument("--minutes", type=float, default=10.0)
args = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
Q = L.Q
C = L.OUT / "A_ckpt"
task = L.Task(nmax=4, device=dev)

if args.model:
    k = args.model
    out = C / f"four_{k}_seed0"
    if out.with_suffix(".json").exists():
        sys.exit(0)
    sel = L.select(k, L.N_TOTAL[k])
    torch.manual_seed(0)
    model = L.build(k, task, sel["cfg"]).to(dev)
    r = L.train(model, task, sel["cfg"], 0, max_epochs=L.MAX_EPOCHS_LONG, deadline=time.time() + 60 * args.minutes,
                resume=out.with_suffix(".resume.pt"), log=lambda m: print(f"[four {k}] {m}", flush=True))
    if r is None:
        sys.exit(f"[four {k}] out of time: state saved, run the same command again")
    r.update(kind=k, seed=0, cfg=sel["cfg"], selected_from=sel["name"], job=os.environ.get("SLURM_JOB_ID"))
    torch.save(dict(state=model.state_dict(), cfg=sel["cfg"], kind=k, seed=0), out.with_suffix(".pt"))
    json.dump(r, open(out.with_suffix(".json"), "w"))
    print(f"[four {k}] val {r['best_val']:.4f} @ep {r['best_epoch']} of {r['epochs_run']} hit_deadline {r['hit_deadline']} params {r['params']}", flush=True)
    sys.exit(0)

# ---------------------------------------------------------------------------------------------- evaluation
t_start = time.time()


def ms(x):
    x = np.asarray(x, dtype=np.float64)
    return dict(mean=float(x.mean()), se=float(x.std(ddof=1) / math.sqrt(len(x))), n=int(len(x)))


models, res = {}, dict(what="secondary: separate models trained from scratch on structures with at most four sites, seed 0, settings selected on the "
                            "at-most-three-site grid without new tuning; early stopping on validation with at most four sites", final={})
for k in "abc":
    ck = torch.load(C / f"four_{k}_seed0.pt", map_location=dev)
    m = L.build(k, task, ck["cfg"]).to(dev); m.load_state_dict(ck["state"]); models[k] = m.eval()
    f = json.load(open(C / f"four_{k}_seed0.json"))
    res["final"][k] = {x: f[x] for x in ("cfg", "selected_from", "best_val", "best_epoch", "epochs_run", "stopped_early", "hit_deadline", "params",
                                         "seconds", "val_curve", "job")}
te = task.idx["test"]; tei = te.cpu().numpy()
novel, nsites, osize = task.novel[tei], task.rec_n[te].cpu().numpy(), task.orb_n[te].cpu().numpy()
bits, plain = {}, {}
for k in "abc":
    ob, pb = L.score(models[k], task, te, chunk=512)
    bits[k], plain[k] = ob.cpu().numpy(), pb.cpu().numpy()
subsets = {"novel_4sites": novel & (nsites == 4), "all_test_4sites": nsites == 4, "novel_le3": novel & (nsites <= 3), "novel_le4": novel,
           "novel_4sites_orbit_size_1": novel & (nsites == 4) & (osize == 1), "novel_4sites_orbit_size_gt1": novel & (nsites == 4) & (osize > 1)}
res["test"] = {k: {n: ms(bits[k][m]) for n, m in subsets.items()} for k in "abc"}
res["paired_differences"] = {n: {"c_minus_b": ms((bits["c"] - bits["b"])[m]), "a_minus_b": ms((bits["a"] - bits["b"])[m])} for n, m in subsets.items()}
np.savez(L.OUT / "A_per_compound_4.npz", ids=np.array([task.ids[i] for i in tei]), novel=novel, n_sites=nsites, orbit_size=osize,
         bits_indep=bits["a"], bits_pair=bits["b"], bits_ar=bits["c"])
print("test", json.dumps({k: res["test"][k] for k in "abc"}), json.dumps(res["paired_differences"]), flush=True)

# sanity: exact log Z over 89^4 by elimination against the direct sum over all states; score identity; (c) sums to one
b = models["b"]
chk = dict(b_logZ=[])
four = [t for t, ty in enumerate(task.types) if ty["n_sites"] == 4]
pick = [next(t for t in four if task.types[t]["group"] == g) for g in ([0, 1, 2, 3], [0, 0, 1, 1], [0, 1, 1, 1])]
with torch.no_grad():
    for t in pick:
        th1, th2 = b.tables(torch.tensor([t], device=dev))
        elim = b._logZ(th1, th2, 4).item()
        tot = th1[0, 0].view(Q, 1, 1, 1) + th1[0, 1].view(1, Q, 1, 1) + th1[0, 2].view(1, 1, Q, 1) + th1[0, 3].view(1, 1, 1, Q)
        for i, (k, l) in enumerate(b.pairs):
            shape = [1, 1, 1, 1]; shape[k] = Q; shape[l] = Q
            tot = tot + th2[0, i].view(shape)
        direct = torch.logsumexp(tot.flatten(), 0).item()                   # all 62,742,241 states at once
        s = torch.randint(0, Q, (256, 4), device=dev)
        ref = b.logp(torch.full((256,), t, device=dev), s)
        mx = 0.0
        for p in L.group_perms(task.types[t]["group"])[1:]:
            mx = max(mx, (b.logp(torch.full((256,), t, device=dev), s[:, list(p)]) - ref).abs().max().item())
        chk["b_logZ"].append(dict(type=t, group=task.types[t]["group"], logZ_elimination=elim, logZ_direct_sum=direct, abs_diff=abs(elim - direct),
                                  max_abs_diff_log_p_under_swaps=mx))
        del tot
    chk["b_score_identity_max_abs_diff_bits_test"] = float(np.abs(bits["b"] - (plain["b"] - np.log2(osize))).max())
    t = pick[1]
    tab = L.full_table(models["c"], task, t, chunk=1 << 18)
    chk["c_sum_of_probabilities_one_four_site_type"] = dict(type=t, group=task.types[t]["group"], n_states=Q ** 4, sum=float(torch.exp(tab).sum().item()))
res["sanity_checks"] = chk
res["eval_job"] = os.environ.get("SLURM_JOB_ID"); res["eval_seconds"] = round(time.time() - t_start, 1)
json.dump(res, open(L.OUT / "A_results_4.json", "w"), indent=1)
print(json.dumps(chk, indent=1)); print("wrote", L.OUT / "A_results_4.json")
