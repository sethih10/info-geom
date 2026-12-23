"""T1-B, secondary: the many-body code model and the decoder trained END TO END on the exact marginal likelihood
    p(s | type) = sum over all 2^K codes b of p(b | type) * prod_i p(s_i | b, type)
(no encoder, no autoencoder stage). This is NOT the two-stage design of the proposal; it is labelled so everywhere.
Order 2 is the protocol's secondary model; order 1 (independent bits) is an extra, run only for comparison.
Training loss: minus the log of the orbit probability (sum over the distinct permutations among interchangeable sites).
Settings are compared on validation (novel compounds); with --test the best setting of each order is scored once on test.

Run:  sbatch experiments/t1b_run.sbatch t1b_e2e --K 12 --orders 2 1 [--test]
Output: results/t1/B_e2e_runs/<tag>.json and .pt; with --test: results/t1/B_e2e.json, results/t1/B_e2e_per_compound.npz
"""
import argparse, copy, glob, json, math, sys, time
import numpy as np
import torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from t1b_common import *
from t1b_run import val_score
from t1b_final import subsets

OUT = ROOT / "results" / "t1"
SETTINGS = (dict(p=0.1, wd=1e-4), dict(p=0.3, wd=1e-4), dict(p=0.3, wd=1e-2),      # dropout, weight decay (decoder and code model alike)
            dict(p=0.0, wd=1e-4))    # added after settings 0 and 1 were seen on validation (more dropout was worse); setting 2 was then not run


def batch_loglik(dec, pri, task, s, idx, allpm, F, type_chunk):
    """log of the orbit probability for the records idx, yielded chunk by chunk over their types (to bound memory)."""
    ut, inv = torch.unique(s["type"][idx], return_inverse=True)
    for a in range(0, len(ut), type_chunk):
        u = ut[a:a + type_chunk]; sel = (inv >= a) & (inv < a + type_chunk); r = idx[sel]; iu = inv[sel] - a
        f = dec.site_feat(task, u); z = dec.bits(allpm)                                  # (U, 3, 4d), (2^K, d)
        x = torch.cat([z[None, :, None, :].expand(len(u), -1, NMAX, -1), f[:, None].expand(-1, z.shape[0], -1, -1)], -1)
        D = torch.log_softmax(dec.net(x), -1)                                            # (U, 2^K, 3, 89)
        mem = s["mem"][r]; acc = 0
        for i in range(NMAX):
            acc = acc + D[:, :, i, :][iu[:, None], :, mem[:, :, i]] * task.T_mask[s["type"][r], i][:, None, None]   # (R, M, 2^K)
        acc = acc.masked_fill(~s["mm"][r].unsqueeze(-1), -float("inf"))
        yield torch.logsumexp(torch.logsumexp(acc, 1) + pri.table(task, u, F)[iu], 1)


def run(task, K, order, st, seed, epochs, bs, type_chunk, log):
    dev = task.device; torch.manual_seed(seed); tr, va = task.split["train"], task.split["val"]
    dec = Decoder(task, K, 64, 256, st["p"]).to(dev); pri = ManyBody(task, K, order, 64, 256, st["p"]).to(dev)
    params = list(dec.parameters()) + list(pri.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=st["wd"])
    N = len(tr["ids"]); spe = math.ceil(N / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=spe * epochs, pct_start=0.05)
    allpm = 2 * all_codes(K, dev) - 1; F, _ = feature_matrix(K, order, dev); B01 = all_codes(K, dev)
    best = dict(score=float("inf")); curve = []; t0 = time.time()
    for ep in range(epochs):
        dec.train(); pri.train(); perm = torch.randperm(N, device=dev); tot = 0.0
        for a in range(0, N, bs):
            idx = perm[a:a + bs]; opt.zero_grad()
            for ll in batch_loglik(dec, pri, task, tr, idx, allpm, F, type_chunk):
                loss = -ll.sum() / len(idx); loss.backward(); tot += -ll.sum().item()
            opt.step(); sched.step()
        L = orbit_loglik_cache(dec, task, "val", K)
        sc, _, _ = val_score(pri, "mb", task, L, "val", F, B01, torch.float64); crit = sc[va["novel"]].mean().item()
        curve.append((ep, tot / N / LN2, crit))
        if crit < best["score"]:
            best = dict(score=crit, epoch=ep, val_all=sc.mean().item(), dec=copy.deepcopy(dec.state_dict()), pri=copy.deepcopy(pri.state_dict()))
        if ep % 10 == 0 or ep == epochs - 1:
            log(f"  ep {ep:3d} train {tot / N / LN2:.3f} bits  val novel {crit:.3f}  (best {best['score']:.3f} at {best['epoch']})  {time.time() - t0:.0f}s")
    dec.load_state_dict(best["dec"]); pri.load_state_dict(best["pri"])
    return dec, pri, dict(val_novel=best["score"], val_all=best["val_all"], best_epoch=best["epoch"], curve=curve,
                          n_params_decoder=n_params(dec), n_params_code_model=n_params(pri), seconds=time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--K", type=int, required=True); ap.add_argument("--orders", type=int, nargs="+", default=[2])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0]); ap.add_argument("--epochs", type=int, default=80); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--type-chunk", type=int, default=256); ap.add_argument("--settings", type=int, nargs="+", default=list(range(len(SETTINGS))))
    ap.add_argument("--budget-min", type=float, default=12.0); ap.add_argument("--test", action="store_true")
    a = ap.parse_args(); T0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"; log = lambda s: print(s, flush=True)
    (OUT / "B_e2e_runs").mkdir(exist_ok=True); task = Task(dev); last = 0.0; K = a.K
    for order in a.orders:
        for seed in a.seeds:
            for si in a.settings:
                st = SETTINGS[si]; tag = f"e2e_K{K}_order{order}_p{st['p']:g}_wd{st['wd']:g}_ep{a.epochs}_bs{a.bs}_seed{seed}"
                if (OUT / "B_e2e_runs" / (tag + ".json")).exists():
                    log(f"skip {tag}"); continue
                if (time.time() - T0 + 1.2 * last) / 60 > a.budget_min:
                    log(f"out of time before {tag}"); continue
                log(f"== {tag}"); t = time.time()
                dec, pri, r = run(task, K, order, st, seed, a.epochs, a.bs, a.type_chunk, log); last = time.time() - t
                r.update(tag=tag, K=K, order=order, setting=st, seed=seed, epochs=a.epochs, bs=a.bs)
                torch.save(dict(dec=dec.state_dict(), pri=pri.state_dict(), meta={k: v for k, v in r.items() if k != "curve"}), OUT / "B_e2e_runs" / (tag + ".pt"))
                json.dump(r, open(OUT / "B_e2e_runs" / (tag + ".json"), "w"), indent=1)
                log(f"   val novel {r['val_novel']:.4f} at epoch {r['best_epoch']} ({last:.0f}s); job elapsed {(time.time() - T0) / 60:.1f} min")
    if a.test:                                             # once: best validation setting of each order (seed 0), plus its other seeds if present
        runs = [json.load(open(f)) for f in sorted(glob.glob(str(OUT / "B_e2e_runs" / f"e2e_K{K}_*.json")))]
        s = task.split["test"]; R = dict(label="end to end on the exact marginal likelihood; NOT the two-stage design", K=K, validation_runs=[{k: v for k, v in r.items() if k != "curve"} for r in runs], orders={})
        arr = dict(ids=np.array(s["ids"]))
        for order in sorted({r["order"] for r in runs}):
            cand = [r for r in runs if r["order"] == order and r["seed"] == 0]; b0 = min(cand, key=lambda r: r["val_novel"]); R["orders"][order] = dict(selected=b0["tag"], seeds={})
            for r in [x for x in runs if x["order"] == order and x["setting"] == b0["setting"] and x["epochs"] == b0["epochs"] and x["bs"] == b0["bs"]]:
                ck = torch.load(OUT / "B_e2e_runs" / (r["tag"] + ".pt"), map_location=dev, weights_only=False)
                dec = Decoder(task, K, 64, 256, r["setting"]["p"]).to(dev); dec.load_state_dict(ck["dec"]); dec.eval()
                pri = ManyBody(task, K, order, 64, 256, r["setting"]["p"]).to(dev); pri.load_state_dict(ck["pri"]); pri.eval()
                F, _ = feature_matrix(K, order, dev); L = orbit_loglik_cache(dec, task, "test", K)
                sc, tab, _ = val_score(pri, "mb", task, L, "test", F, None, torch.float64)
                R["orders"][order]["seeds"][r["seed"]] = dict(tag=r["tag"], val_novel=r["val_novel"], best_epoch=r["best_epoch"], test=subsets(sc, s),
                                                              code_probabilities_sum_minus_1_max_abs=float((tab.double().exp().sum(1) - 1).abs().max()))
                log(f"order {order} seed {r['seed']}: test novel {R['orders'][order]['seeds'][r['seed']]['test']['novel']}  val novel {r['val_novel']:.4f}")
                if r["seed"] == 0:
                    arr["bits_end_to_end" if order == 2 else f"bits_end_to_end_order{order}"] = sc.cpu().numpy()
        json.dump(R, open(OUT / "B_e2e.json", "w"), indent=1); np.savez(OUT / "B_e2e_per_compound.npz", **arr); log("written B_e2e.json")
    log("done")
