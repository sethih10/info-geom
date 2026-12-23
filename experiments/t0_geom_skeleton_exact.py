"""T0-i, optional item: the pairwise model (b) trained on the EXACT likelihood. Reported separately from the main run.

What it does. Starts from the pseudo-likelihood model selected by t0_geom_skeleton.py (same rule: lowest exact bits per
molecule on the full validation split) and continues training on -log p(s_obs) = -E(s_obs) + log Z with exact log Z.
The gradient of log Z with respect to the tables is the vector of exact one-body and pair marginals; these are computed
on the CPU by variable elimination with a backward pass (numpy, float64) and enter the network through the surrogate
    loss = [ -E(s_obs) + sum_i <mu_i, u_i> + sum_bonds <mu_ij, theta_ij> ] / heavy atoms,   mu held constant,
whose gradient equals the gradient of the exact negative log-likelihood.

Fixed before running: ONE setting (no grid): learning rate 3e-4, the weight decay of the selected pseudo-likelihood
setting, AdamW, cosine decay to 0 over --epochs, batch 256, seed 0. Stopping epoch = lowest exact bits per molecule on
the same fixed validation subset (epoch 0 = the pseudo-likelihood model itself is a candidate). Test evaluated once.

Run:  python experiments/t0_geom_skeleton_exact.py        (after the main run; resumable: a checkpoint is written every epoch)
  --selftest : marginals against brute-force enumeration on tiny graphs (CPU).
  --smoke    : small check run, validation only.
"""
import argparse, itertools, json, math, os, pathlib, sys, time
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import t0_geom_skeleton as G

ROOT, LN2, log = G.ROOT, G.LN2, G.log


def ve_marginals(n, edges, order, u, th):
    """Exact log Z, one-body marginals [n,q] and bond marginals [E,q,q] (same orientation as th) by bucket elimination
    followed by a backward pass over the cliques."""
    pos = [0] * n
    for k, v in enumerate(order):
        pos[v] = k
    q = u.shape[1]
    buckets = [[] for _ in range(n)]
    ebucket = [[] for _ in range(n)]
    for v in range(n):
        buckets[v].append(((v,), u[v]))
    for e, (i, j) in enumerate(edges):
        b = i if pos[i] < pos[j] else j
        buckets[b].append(((i, j), th[e]))
        ebucket[b].append(e)
    logZ, steps = 0.0, {}
    for v in order:
        fs = buckets[v]
        scope = sorted({x for s, _ in fs for x in s}, key=pos.__getitem__)
        k = len(scope)
        ax = {x: a for a, x in enumerate(scope)}
        tab = np.zeros((q,) * k)
        for s, arr in fs:
            if len(s) > 1:
                perm = sorted(range(len(s)), key=lambda a: ax[s[a]])
                arr = arr.transpose(perm)
                s = [s[a] for a in perm]
            shape = [1] * k
            for x in s:
                shape[ax[x]] = q
            tab = tab + arr.reshape(shape)
        m = tab.max(axis=0)
        msg = m + np.log(np.exp(tab - m).sum(axis=0))
        steps[v] = (scope, tab, msg)
        if k == 1:
            logZ += float(msg)
        else:
            buckets[scope[1]].append((tuple(scope[1:]), msg))
    mu1, mu2, P = np.zeros((n, q)), np.zeros((len(edges), q, q)), {}
    for v in reversed(order):
        scope, tab, msg = steps[v]
        k = len(scope)
        cond = np.exp(tab - msg)                              # p(v | rest of the clique); msg broadcasts over axis 0
        if k > 1:
            w = scope[1]
            sw = steps[w][0]
            rest = set(scope[1:])
            drop = tuple(a for a, x in enumerate(sw) if x not in rest)
            cond = cond * (P[w].sum(axis=drop) if drop else P[w])      # times p(rest); axis order is preserved
        P[v] = cond
        mu1[v] = cond.sum(axis=tuple(range(1, k))) if k > 1 else cond
        for e in ebucket[v]:
            i, j = edges[e]
            x = j if i == v else i
            a = scope.index(x)
            M = cond.sum(axis=tuple(b for b in range(1, k) if b != a)) if k > 2 else cond        # axes (v, x)
            mu2[e] = M if i == v else M.T
    return logZ, mu1, mu2


def marg_task(t):
    n, edges, order, u, th = t
    lz, m1, m2 = ve_marginals(n, edges, order, u.astype(np.float64), th.astype(np.float64))
    return lz, m1.astype(np.float32), m2.astype(np.float32)


def selftest():
    rng = np.random.default_rng(0)
    cases = [("ring of 5 atoms", 5, [(0, 1), (1, 2), (2, 3), (3, 4), (0, 4)], 4),
             ("two fused 4-rings plus one substituent (7 atoms)", 7, [(0, 1), (1, 2), (2, 3), (0, 3), (2, 4), (4, 5), (3, 5), (0, 6)], 4),
             ("tetrahedron K4 (width 3)", 4, list(itertools.combinations(range(4), 2)), 5),
             ("norbornane skeleton (7 atoms, bridged)", 7, [(1, 0), (1, 2), (2, 3), (4, 3), (4, 5), (0, 5), (0, 6), (6, 3)], 4),
             ("two separate pieces", 5, [(0, 1), (1, 2), (0, 2), (3, 4)], 4)]
    out = []
    for name, n, edges, q in cases:
        u, th = rng.normal(0, 1.5, (n, q)), rng.normal(0, 1.5, (len(edges), q, q))
        order, width = G.elim_order(n, edges)
        lz, m1, m2 = ve_marginals(n, edges, order, u, th)
        S = np.array(list(itertools.product(range(q), repeat=n)))
        E = sum(u[i, S[:, i]] for i in range(n)) + sum(th[k, S[:, i], S[:, j]] for k, (i, j) in enumerate(edges))
        p = np.exp(E - E.max())
        p /= p.sum()
        b1, b2 = np.zeros((n, q)), np.zeros((len(edges), q, q))
        for i in range(n):
            np.add.at(b1[i], S[:, i], p)
        for k, (i, j) in enumerate(edges):
            np.add.at(b2[k], (S[:, i], S[:, j]), p)
        out.append(dict(case=name, atoms=n, bonds=len(edges), states=q, induced_width=width,
                        max_abs_diff_one_body=float(np.abs(m1 - b1).max()), max_abs_diff_pair=float(np.abs(m2 - b2).max()),
                        logZ_abs_diff=abs(lz - G.brute_logZ(n, edges, u, th))))
        log(json.dumps(out[-1]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--main-epochs", type=int, default=40)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--val-subset", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-train", type=int, default=20000)
    ap.add_argument("--smoke-eval", type=int, default=2000)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--time-budget-min", type=float, default=0.0)
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    pool = get_context("fork").Pool(a.workers)
    import torch
    import torch.nn as nn
    tag = "geom_skeleton_exact_smoke" if a.smoke else "geom_skeleton_exact"
    out_json = ROOT / "results" / "t0" / f"{tag}.json"
    main_ckpt = ROOT / "results" / "t0" / ("geom_skeleton_smoke_ckpt" if a.smoke else "geom_skeleton_ckpt")
    state_path = ROOT / "results" / "t0" / f"{tag}_state.pt"
    if out_json.exists() and not a.force and not a.smoke:
        sys.exit(f"{out_json} exists: the test split was already evaluated. Use --force to redo it.")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    job = os.environ.get("SLURM_JOB_ID", "none")
    log("device", dev, "job", job)
    t_start = time.time()

    n_all, uniq = G.load_unique()
    split = {s: [r for r in uniq if r["split"] == s] for s in ("train", "val", "test")}
    if a.smoke:
        split["train"], split["val"], split["test"] = split["train"][:a.smoke_train], split["val"][:a.smoke_eval], []
    train_el = sorted({e for r in split["train"] for e in r["el"]})
    z_of_state, state_of = train_el + [0], {z: k for k, z in enumerate(train_el)}
    Q = len(z_of_state)
    tr, va = G.Split(split["train"], state_of, Q, dev), G.Split(split["val"], state_of, Q, dev)
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(len(split["val"]), size=min(a.val_subset, len(split["val"])), replace=False))
    va_sub = G.Split([split["val"][i] for i in sub], state_of, Q, dev)

    grid = G.GRID[:2] if a.smoke else G.GRID
    cands = [torch.load(main_ckpt / f"pair_lr{lr:g}_wd{wd:g}_ep{a.main_epochs}_h{a.hid}.pt", weights_only=False) for lr, wd in grid]
    sel = min(cands, key=lambda r: r["val_full_bits"])
    wd = sel["wd"]
    log(f"start from pseudo-likelihood model lr={sel['lr']} wd={wd} (full validation {sel['val_full_bits']:.4f} bits/mol); "
        f"exact-likelihood training: lr={a.lr} wd={wd} epochs={a.epochs}")
    net = G.build_net("pair", Q, a.hid).to(dev)
    net.load_state_dict(sel["state"])
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=wd)
    steps_total = a.epochs * math.ceil(tr.M / a.bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_total)
    plans = tr.make_plans(pool)
    log("elimination orders of the training molecules ready %.0fs" % (time.time() - t_start))

    if state_path.exists():
        st = torch.load(state_path, weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        curve, best, best_ep, best_state, done, train_sec, jobs = st["curve"], st["best"], st["best_ep"], st["best_state"], st["epoch"], st["train_sec"], st["jobs"]
        log(f"resumed after epoch {done}")
    else:
        ev0 = G.evaluate(net, va_sub, pool)
        best, best_ep = float(np.nanmean(ev0["bits"])), 0
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        curve, done, train_sec, jobs = [dict(epoch=0, val_subset_bits=best, val_subset_pl_bits=float(np.nanmean(ev0["pl_bits"])))], 0, 0.0, []
        log(f"epoch 0 (pseudo-likelihood model): val-subset {best:.4f} bits/mol")
    jobs = sorted(set(jobs) | {job})

    ep_sec = 0.0
    for ep in range(done + 1, a.epochs + 1):
        if a.time_budget_min and time.time() - t_start + 1.2 * max(ep_sec, 120.0) > 60 * a.time_budget_min:
            log("time budget reached before epoch", ep, "- repeat the command to continue")
            return
        t0 = time.time()
        net.train()
        perm = torch.randperm(tr.M, device=dev, generator=torch.Generator(device=dev).manual_seed(2000 + ep))
        tot, cnt = 0.0, 0
        for bi, i in enumerate(range(0, tr.M, a.bs)):
            idx = perm[i:i + a.bs]
            b = tr.batch(idx)
            u, th = net.tables(b["deg"], b["ei"])
            un, tn = u.detach().float().cpu().numpy(), th.detach().float().cpu().numpy()
            ms = idx.cpu().numpy()
            no, eo = np.concatenate([[0], np.cumsum(tr.n_np[ms])]), np.concatenate([[0], np.cumsum(tr.ne_np[ms])])
            tasks = [(int(tr.n_np[m]), plans[m][0], plans[m][1], un[no[k]:no[k + 1]], tn[eo[k]:eo[k + 1]]) for k, m in enumerate(ms)]
            res = pool.map(marg_task, tasks, chunksize=6)
            mu1 = torch.from_numpy(np.concatenate([r[1] for r in res])).to(dev)
            mu2 = torch.from_numpy(np.concatenate([r[2] for r in res])).to(dev)
            logZ = float(sum(r[0] for r in res))
            y = b["y"]
            e_obs = u.gather(1, y[:, None]).sum() + th[torch.arange(th.shape[0], device=dev), y[b["ei"][0]], y[b["ei"][1]]].sum()
            loss = (-e_obs + (mu1 * u).sum() + (mu2 * th).sum()) / b["N"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += logZ - e_obs.item()
            cnt += b["B"]
            if bi % 200 == 0:
                log(f"  epoch {ep} step {bi}/{math.ceil(tr.M / a.bs)} train exact {tot / cnt / LN2:.4f} bits/mol {time.time() - t0:.0f}s")
        ev = G.evaluate(net, va_sub, pool)
        vb = float(np.nanmean(ev["bits"]))
        ep_sec = time.time() - t0
        train_sec += ep_sec
        curve.append(dict(epoch=ep, train_exact_bits=tot / cnt / LN2, val_subset_bits=vb,
                          val_subset_pl_bits=float(np.nanmean(ev["pl_bits"])), seconds=train_sec))
        if vb < best:
            best, best_ep = vb, ep
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        log(f"epoch {ep}/{a.epochs} train exact {tot / cnt / LN2:.4f} val-subset {vb:.4f} bits/mol (best {best:.4f} at {best_ep}) {ep_sec:.0f}s")
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), curve=curve,
                        best=best, best_ep=best_ep, best_state=best_state, epoch=ep, train_sec=train_sec, jobs=jobs), str(state_path) + ".tmp")
        os.replace(str(state_path) + ".tmp", state_path)

    # ---- final: stopping epoch on validation, then the evaluation split once
    net.load_state_dict(best_state)
    full = G.evaluate(net, va, pool)
    ev = va if a.smoke else G.Split(split["test"], state_of, Q, dev)
    g2 = torch.Generator(device=dev).manual_seed(0)
    e = G.evaluate(net, ev, pool, sample=True, gen=g2)
    sv = G.valence_ok(e["sample"], ev, z_of_state)
    res = dict(
        experiment="T0-i optional: pairwise model (b) trained on the exact likelihood, initialised from the selected pseudo-likelihood model",
        eval_split="val" if a.smoke else "test", smoke=a.smoke, seed=0, n_train=tr.M, n_val=va.M, n_eval=ev.M, Q=Q,
        initialised_from=dict(lr=sel["lr"], wd=sel["wd"], stopping_epoch=sel["best_epoch"], val_full_bits=sel["val_full_bits"]),
        setting=dict(lr=a.lr, wd=wd, epochs=a.epochs, batch_size=a.bs, grid="none (single setting)"),
        stopping_epoch=best_ep, val_subset_bits=best, val_full_bits=float(np.nanmean(full["bits"])),
        val_full_pl_bits=float(np.nanmean(full["pl_bits"])),
        params=sum(p.numel() for p in net.parameters()), train_seconds=train_sec, curve=curve,
        nll_bits=G.by_orbit(e["bits"], ev), pseudo_likelihood_bits=G.by_orbit(e["pl_bits"], ev),
        too_wide_for_exact_evaluation=len(e["too_wide"]),
        orbit_level=dict(
            note="Added after the QM9 results were seen. This model is symmetric by construction, so the orbit-level bits are "
                 "computed here by the identity NLL - log2(orbit size) (verified by explicit evaluation for the pairwise "
                 "model of the main run), on the molecules with at most 64 distinct orbit members.",
            n_covered=int((ev.orbit <= 64).sum()),
            orbit_level_bits=G.stats_by_orbit((e["bits"] - np.log2(ev.orbit.astype(np.float64)))[ev.orbit <= 64], ev.orbit[ev.orbit <= 64])),
        sample_valence_ok_share=float(sv.mean()), observed_valence_ok_share=float(G.valence_ok(ev.y_np, ev, z_of_state).mean()),
        marginals_vs_brute_force=selftest(), job_ids=jobs,
    )
    out_json.write_text(json.dumps(res, indent=1))
    torch.save(dict(mol=np.array([r["mol"] for r in ev.recs]), bits=e["bits"], pl_bits=e["pl_bits"], sample=e["sample"]),
               ROOT / "results" / "t0" / f"{tag}_permol.pt")
    log(json.dumps({k: v for k, v in res.items() if k not in ("curve", "marginals_vs_brute_force")}))
    log("wrote", out_json)


if __name__ == "__main__":
    main()
