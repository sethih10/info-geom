"""T1-B, training and validation (never touches the test split). Protocol: notes/PREREG.md, T1-B.
For each setting: stage 1 autoencoder -> frozen codes -> stage 2 code models (independent bits, two-body,
three-body, one-bit-after-another), the learning-free pooled versions, the uniform-prior reference; all scored
on validation by the exact orbit-level bits per compound. Restartable: a finished setting is skipped.

Run (GPU, <= 15 min per job):  sbatch experiments/t1b_run.sbatch <grid name>
     or                        python experiments/t1b_run.py --grid <grid name> [--budget-min 12]
Output: results/t1/B_runs/<tag>.json (validation numbers), results/t1/B_ckpt/<tag>.pt (all weights).

Sequence actually run on 2026-12-22 (one job at a time, partition gputest; T = the selected tag without its seed digit,
K12_w128_p0.1_e0.1_wd0.0001_ep150_d64_s2x0.1-0.0001_0.4-0.1_w2256_st2000_seed):
  job 4265826  sbatch experiments/t1b_run.sbatch t1b_run --grid g1
  job 4266073  sbatch experiments/t1b_run.sbatch t1b_run --grid g2 --budget-min 13
  job 4266703  sbatch experiments/t1b_run.sbatch t1b_run --grid g3 --budget-min 13
  job 4267511  sbatch experiments/t1b_multi.sbatch "t1b_run --grid g4 --budget-min 7" "t1b_e2e --K 12 --orders 2 --budget-min 7"
  job 4268555  sbatch experiments/t1b_multi.sbatch "t1b_run --grid g5 --budget-min 6.5" "t1b_e2e --K 12 --orders 2 --settings 1 --budget-min 7"
  job 4269870  sbatch experiments/t1b_multi.sbatch "t1b_e2e --K 12 --orders 2 --settings 3 --budget-min 7" \
                      "t1b_e2e --K 12 --orders 1 --settings 0 --budget-min 7 --test" "t1b_final --tags ${T}0 ${T}1 ${T}2 --e2e results/t1/B_e2e.json"
  then         /usr/bin/python3 experiments/t1b_stamp.py 4265826 4266073 4266703 4267511 4268555 4269870
"""
import argparse, copy, json, math, sys, time
import numpy as np
import torch
import torch.nn.functional as Fn
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from t1b_common import *

BASE = dict(K=12, d=64, width=256, p=0.1, eps=0.0, wd=1e-4, lr=2e-3, epochs=150, bs=256,       # stage 1
            d2=64, w2=256, s2=((0.1, 1e-4),), lr2=1e-3, steps2=2000, bs2=512, seed=0)           # stage 2: (dropout, weight decay) settings
S2 = ((0.1, 1e-4), (0.4, 0.1))
GRIDS = {
    "smoke": [dict(K=8, epochs=3, steps2=100)],
    "g1": [dict(K=K) for K in (8, 12, 16)],                                                    # job 1: defaults, the three K
    # job 2: one change at a time at K=12; from here on two stage-2 settings (dropout, weight decay) per code model
    "g2": [dict(K=12, s2=S2, **o) for o in (dict(eps=0.1), dict(eps=0.2), dict(eps=0.05), dict(eps=0.3), dict(p=0.3),
                                             dict(width=512), dict(epochs=40), dict(wd=1e-2))],
    # job 3: the bit-flip noise that helped at K=12, at the other K; and combined with the second-best changes
    "g3": [dict(s2=S2, **o) for o in (dict(K=16, eps=0.1), dict(K=8, eps=0.1), dict(K=16, eps=0.05), dict(K=8, eps=0.05),
                                      dict(K=12, eps=0.1, p=0.3), dict(K=12, eps=0.1, width=128), dict(K=12, eps=0.1, epochs=300))],
    # job 4: the narrower autoencoder that came first in job 3, at the other K and around it
    "g4": [dict(s2=S2, **o) for o in (dict(K=16, eps=0.1, width=128), dict(K=12, eps=0.1, width=64), dict(K=8, eps=0.1, width=128),
                                      dict(K=12, eps=0.15, width=128))],
    # job 5: seeds 1 and 2 of the setting that is first on validation after jobs 1-4 (the eps=0.15 setting of g4 did not fit in job 4 and is rerun first)
    "g5": [dict(s2=S2, K=12, eps=0.15, width=128)] + [dict(s2=S2, K=12, eps=0.1, width=128, seed=sd) for sd in (1, 2)],
}


def tag_of(c):
    s2 = "_".join(f"{p:g}-{w:g}" for p, w in c["s2"])
    return f"K{c['K']}_w{c['width']}_p{c['p']:g}_e{c['eps']:g}_wd{c['wd']:g}_ep{c['epochs']}_d{c['d']}_s2x{s2}_w2{c['w2']}_st{c['steps2']}_seed{c['seed']}"


def train_ae(task, c, log):
    dev = task.device; tr, va = task.split["train"], task.split["val"]
    enc = Encoder(task, c["K"], c["d"], c["width"], c["p"]).to(dev); dec = Decoder(task, c["K"], c["d"], c["width"], c["p"]).to(dev)
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.AdamW(params, lr=c["lr"], weight_decay=c["wd"])
    N = len(tr["ids"]); spe = math.ceil(N / c["bs"]); total = spe * c["epochs"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c["lr"], total_steps=total, pct_start=0.05)
    best, hist = (float("inf"), None, -1), []
    for ep in range(c["epochs"]):
        enc.train(); dec.train(); perm = torch.randperm(N, device=dev)
        for a in range(0, N, c["bs"]):
            i = perm[a:a + c["bs"]]; t, el = tr["type"][i], tr["el"][i]
            lg = enc(task, t, el)
            soft = torch.tanh(lg); hard = torch.where(lg > 0, 1.0, -1.0)
            pm = soft + (hard - soft).detach()                      # straight-through threshold
            if c["eps"] > 0:                                        # each bit flipped with probability eps (training only)
                pm = torch.where(torch.rand_like(pm) < c["eps"], -pm, pm)
            lp = dec(task, t, pm).gather(-1, el.unsqueeze(-1)).squeeze(-1)
            loss = -(lp * task.T_mask[t]).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        r = recon(enc, dec, task, "val")
        hist.append(r["bits"])
        if r["bits"] < best[0]:
            best = (r["bits"], (copy.deepcopy(enc.state_dict()), copy.deepcopy(dec.state_dict())), ep)
        if ep % 25 == 0 or ep == c["epochs"] - 1:
            log(f"  ae ep {ep:3d} train loss(last batch) {loss.item() / LN2:.3f} bits  val rec {r['bits']:.3f} bits  val all-sites-correct {r['acc']:.3f}")
    enc.load_state_dict(best[1][0]); dec.load_state_dict(best[1][1])
    return enc, dec, dict(best_epoch=best[2], val_rec_curve=hist)


@torch.no_grad()
def recon(enc, dec, task, sp):
    """Reconstruction through the deterministic code: bits per compound and share with every site decoded correctly."""
    enc.eval(); dec.eval(); s = task.split[sp]; t, el = s["type"], s["el"]
    pm = torch.where(enc(task, t, el) > 0, 1.0, -1.0)
    lp = dec(task, t, pm); m = task.T_mask[t]
    nll = -(lp.gather(-1, el.unsqueeze(-1)).squeeze(-1) * m).sum(1) / LN2
    ok = (((lp.argmax(-1) == el) | (m == 0)).all(1)).float()
    return dict(bits=nll.mean().item(), acc=ok.mean().item(), bits_novel=nll[s["novel"]].mean().item(), acc_novel=ok[s["novel"]].mean().item())


@torch.no_grad()
def val_score(model, kind, task, L, sp, F, B01, dtype=torch.float32):
    """Exact orbit-level bits for every record of a split, given the cache L of the frozen decoder."""
    model.eval(); s = task.split[sp]
    ut, inv = torch.unique(s["type"], return_inverse=True)
    tab = model.table(task, ut, F) if kind != "ar" else model.table(task, ut, B01)
    out = []
    for a in range(0, L.shape[0], 512):
        out.append(-torch.logsumexp(L[a:a + 512].to(dtype) + tab[inv[a:a + 512]].to(dtype), 1) / LN2)
    return torch.cat(out), tab, inv


def train_prior(kind, order, task, c, p2, wd2, btr, itr, bva, iva, Lval, F, B01, log, seed):
    """Stage 2: maximum likelihood of the training codes given the type. Model selection on the exact validation score."""
    dev = task.device; torch.manual_seed(1000 + seed)
    model = (ARBits(task, c["K"], c["d2"], c["w2"], p2) if kind == "ar" else ManyBody(task, c["K"], order, c["d2"], c["w2"], p2)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr2"], weight_decay=wd2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c["lr2"], total_steps=c["steps2"], pct_start=0.05)
    tr, va = task.split["train"], task.split["val"]; N = len(itr); nov = va["novel"]
    best = dict(score=float("inf")); curve = []
    for step in range(1, c["steps2"] + 1):
        model.train(); i = torch.randint(0, N, (c["bs2"],), device=dev); t = tr["type"][i]
        if kind == "ar":
            lp = model.logp(model.te(task, t), btr[i])
        else:
            ut, inv = torch.unique(t, return_inverse=True)
            lp = model.table(task, ut, F)[inv, itr[i]]
        loss = -lp.mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % 100 == 0 or step == c["steps2"]:
            sc, tab, inv = val_score(model, kind, task, Lval, "val", F, B01)
            crit = sc[nov].mean().item(); curve.append((step, crit))
            if crit < best["score"]:
                best = dict(score=crit, step=step, state=copy.deepcopy(model.state_dict()),
                            val_code_bits=(-tab[inv, iva].mean() / LN2).item(), train_loss_bits=loss.item() / LN2)
    model.load_state_dict(best["state"])
    sc, tab, inv = val_score(model, kind, task, Lval, "val", F, B01, torch.float64)
    res = dict(val_novel=sc[nov].mean().item(), val_all=sc.mean().item(), best_step=best["step"], val_code_bits=best["val_code_bits"],
               p2=p2, wd2=wd2, n_params=n_params(model), curve=curve, table_sum_err=float((tab.double().exp().sum(1) - 1).abs().max()))
    return model, res


LAMS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)


def pooled_fits(c, itr, iva, Lval, nov, dev, log):
    """Learning-free versions: log-linear family of order 1, 2, 3 on the pooled 2^K table of training codes (no type).
    Ridge strength chosen on a fixed 20% part of the training codes, then refitted on all training codes."""
    K = c["K"]; out = {}; thetas = {}
    g = torch.Generator().manual_seed(12345); perm = torch.randperm(len(itr), generator=g).to(dev)
    nh = len(itr) // 5; hold, fit = itr[perm[:nh]], itr[perm[nh:]]
    cnt = lambda ix: torch.bincount(ix, minlength=2 ** K).double()
    for order in (1, 2, 3):
        F, _ = feature_matrix(K, order, dev, torch.float64)
        cv = {}
        for lam in LAMS:
            th = fit_pooled(cnt(fit), F, lam)
            cv[lam] = (-pooled_logp(th, F)[hold].mean() / LN2).item()
        lam = min(cv, key=cv.get)
        th = fit_pooled(cnt(itr), F, lam); lp = pooled_logp(th, F)
        sc = score_bits(Lval, lp)
        out[order] = dict(lam=lam, inner_heldout_bits_per_code={f"{k:g}": v for k, v in cv.items()},
                          val_bits_per_code=(-lp[iva].mean() / LN2).item(), train_bits_per_code=(-lp[itr].mean() / LN2).item(),
                          val_novel=sc[nov].mean().item(), val_all=sc.mean().item(), n_params=int(F.shape[1]))
        thetas[order] = th.cpu()
        log(f"  pooled order {order}: lam {lam:g}  val code bits {out[order]['val_bits_per_code']:.3f}  val novel score {out[order]['val_novel']:.3f}")
    h1, h2, h3 = (out[o]["val_bits_per_code"] for o in (1, 2, 3))
    out["I1"] = dict(order1=h1, order2=h2, order3=h3, share_order2=(h1 - h2) / (h1 - h3) if h1 != h3 else None)
    return out, thetas


def run_one(task, c, log):
    dev = task.device; K = c["K"]; t0 = time.time()
    torch.manual_seed(c["seed"]); np.random.seed(c["seed"])
    enc, dec, ae_info = train_ae(task, c, log)
    res = dict(cfg=c, tag=tag_of(c), ae=dict(n_params_encoder=n_params(enc), n_params_decoder=n_params(dec), **ae_info,
                                            val=recon(enc, dec, task, "val"), train=recon(enc, dec, task, "train")))
    log(f"  ae done {time.time() - t0:.0f}s best epoch {ae_info['best_epoch']} val {res['ae']['val']} train {res['ae']['train']}")
    btr, itr = encode(enc, task, "train"); bva, iva = encode(enc, task, "val")
    res["codes"] = dict(distinct_train=int(torch.unique(itr).numel()), distinct_val=int(torch.unique(iva).numel()),
                        val_codes_seen_in_train=float(torch.isin(iva, itr).float().mean()),
                        bit_mean_train=btr.mean(0).tolist())
    t1 = time.time(); Lval = orbit_loglik_cache(dec, task, "val", K); nov = task.split["val"]["novel"]
    log(f"  cache {time.time() - t1:.1f}s; codes {res['codes']['distinct_train']} distinct train, {res['codes']['val_codes_seen_in_train']:.3f} of val codes seen in train")
    uni = score_bits(Lval, torch.full((2 ** K,), -K * LN2, device=dev))
    res["uniform_prior"] = dict(val_novel=uni[nov].mean().item(), val_all=uni.mean().item())
    # upper bound from the single encoded code under a perfect code model would be: rec bits (no code cost)
    B01 = all_codes(K, dev); F3, _ = feature_matrix(K, 3, dev)
    P1, P2 = K, K + math.comb(K, 2)
    Fs = {1: F3[:, :P1].contiguous(), 2: F3[:, :P2].contiguous(), 3: F3}
    models = {}; res["stage2"] = {}
    for name, kind, order in (("indep_bits", "mb", 1), ("two_body", "mb", 2), ("three_body", "mb", 3), ("ar_bits", "ar", 0)):
        t1 = time.time(); tried = []
        for p2, wd2 in c["s2"]:
            m, r = train_prior(kind, order, task, c, p2, wd2, btr, itr, bva, iva, Lval, Fs.get(order), B01, log, c["seed"])
            tried.append((r, m))
        r, m = min(tried, key=lambda x: x[0]["val_novel"])
        r["all_settings"] = [dict(p2=x[0]["p2"], wd2=x[0]["wd2"], val_novel=x[0]["val_novel"], best_step=x[0]["best_step"]) for x in tried]
        res["stage2"][name] = r; models[name] = m.state_dict()
        log(f"  {name:11s} val novel {r['val_novel']:.3f} all {r['val_all']:.3f} code bits {r['val_code_bits']:.3f} step {r['best_step']} ({time.time() - t1:.0f}s)")
    res["pooled"], thetas = pooled_fits(c, itr, iva, Lval, nov, dev, log)
    log(f"  uniform prior val novel {res['uniform_prior']['val_novel']:.3f}; I1 {res['pooled']['I1']}")
    res["seconds"] = time.time() - t0
    out = ROOT / "results" / "t1"
    torch.save(dict(cfg=c, enc=enc.state_dict(), dec=dec.state_dict(), priors=models, pooled=thetas), out / "B_ckpt" / (res["tag"] + ".pt"))
    json.dump(res, open(out / "B_runs" / (res["tag"] + ".json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--grid", required=True); ap.add_argument("--budget-min", type=float, default=12.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(); T0 = time.time()
    log = lambda s: print(s, flush=True)
    (ROOT / "results" / "t1" / "B_runs").mkdir(exist_ok=True); (ROOT / "results" / "t1" / "B_ckpt").mkdir(exist_ok=True)
    task = Task(a.device); log(f"device {a.device}; task loaded {time.time() - T0:.1f}s; grid {a.grid}")
    last = 0.0
    for over in GRIDS[a.grid]:
        c = dict(BASE, **over); c["s2"] = tuple(tuple(x) for x in c["s2"]); tag = tag_of(c)
        if (ROOT / "results" / "t1" / "B_runs" / (tag + ".json")).exists():
            log(f"skip {tag}"); continue
        if (time.time() - T0 + 1.3 * last) / 60 > a.budget_min:
            log(f"out of time before {tag}"); break
        log(f"== {tag}"); t = time.time(); run_one(task, c, log); last = time.time() - t
        log(f"   total {last:.0f}s; job elapsed {(time.time() - T0) / 60:.1f} min")
    log("done")
