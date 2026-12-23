"""T1-B, final evaluation of the selected setting. Protocol: notes/PREREG.md, T1-B. Run ONCE on the test split.
Loads the weights written by t1b_run.py (no training here), then:
  test scores of every code model (exact orbit-level bits per compound) with subsets and per-compound file,
  precision at 10 and 100 over the 41 precision types, interpretability I1 and I2, the pair couplings of the
  pooled two-body model, the sanity checks, and the table of all validation runs.

Run:  sbatch experiments/t1b_run.sbatch t1b_final --tags <seed-0 tag> [<seed-1 tag> <seed-2 tag>] [--e2e <file>]
      (add --dry to rehearse on the validation split; nothing is then written to results/t1/B_results.json)
Output: results/t1/B_results.json, results/t1/B_per_compound.npz
"""
import argparse, glob, itertools, json, math, pathlib, sys, time
import numpy as np
import torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from t1b_common import *
from t1b_run import recon, val_score

OUT = ROOT / "results" / "t1"
NAMES = (("indep_bits", "mb", 1), ("two_body", "mb", 2), ("three_body", "mb", 3), ("ar_bits", "ar", 0))


def load(task, tag):
    ck = torch.load(OUT / "B_ckpt" / (tag + ".pt"), map_location=task.device, weights_only=False); c = ck["cfg"]; dev = task.device
    enc = Encoder(task, c["K"], c["d"], c["width"], c["p"]).to(dev); enc.load_state_dict(ck["enc"]); enc.eval()
    dec = Decoder(task, c["K"], c["d"], c["width"], c["p"]).to(dev); dec.load_state_dict(ck["dec"]); dec.eval()
    run = json.load(open(OUT / "B_runs" / (tag + ".json")))
    pri = {}
    for name, kind, order in NAMES:
        p2 = run["stage2"][name]["p2"]
        m = (ARBits(task, c["K"], c["d2"], c["w2"], p2) if kind == "ar" else ManyBody(task, c["K"], order, c["d2"], c["w2"], p2)).to(dev)
        m.load_state_dict(ck["priors"][name]); m.eval(); pri[name] = m
    return c, enc, dec, pri, {o: th.to(dev) for o, th in ck["pooled"].items()}, run


def subsets(sc, s):
    sc = sc.cpu().numpy(); nov = s["novel"].cpu().numpy(); ns = s["n_sites"].cpu().numpy(); ob = s["orbit_size"].cpu().numpy(); ntr = s["n_train"].cpu().numpy()
    r = dict(novel=mean_se(sc[nov]), all=mean_se(sc))
    for n in (1, 2, 3):
        r[f"novel_sites{n}"] = mean_se(sc[nov & (ns == n)]); r[f"all_sites{n}"] = mean_se(sc[ns == n])
    r["novel_orbit1"] = mean_se(sc[nov & (ob == 1)]); r["novel_orbit_gt1"] = mean_se(sc[nov & (ob > 1)])
    r["novel_type_unseen"] = mean_se(sc[nov & (ntr == 0)]); r["novel_type_seen"] = mean_se(sc[nov & (ntr > 0)])
    return r


@torch.no_grad()
def joint_table(dec, task, t, logprior, allpm, chunk=2048):
    """p(s | type t) for ALL 89^n assignments, contracted exactly over the 2^K codes (float64)."""
    n = task.types[t]["n_sites"]; D = dec.table(task, t, allpm).double().exp(); pi = logprior.double().exp()
    if n == 1:
        return pi @ D[:, 0]
    if n == 2:
        return (pi[:, None] * D[:, 0]).T @ D[:, 1]
    P = torch.zeros(NEL * NEL, NEL, dtype=torch.float64, device=D.device)
    for a in range(0, D.shape[0], chunk):
        A = (pi[a:a + chunk, None, None] * D[a:a + chunk, 0, :, None] * D[a:a + chunk, 1, None, :]).reshape(-1, NEL * NEL)
        P += A.T @ D[a:a + chunk, 2]
    return P.view(NEL, NEL, NEL)


def orbit_table(P, group):
    """From p(s) on 89^n: orbit probability at every s, and the mask of canonical representatives (one per orbit)."""
    n = P.dim(); dev = P.device
    perms = [s for s in itertools.permutations(range(n)) if all(group[s[i]] == group[i] for i in range(n))]
    I = torch.meshgrid(*[torch.arange(NEL, device=dev)] * n, indexing="ij")
    Q = torch.zeros_like(P); stab = torch.zeros_like(P)
    for s in perms:
        Q += P.permute(*s)
        eq = torch.ones_like(P, dtype=torch.bool)
        for i in range(n):
            eq &= I[s[i]] == I[i]
        stab += eq
    canon = torch.ones_like(P, dtype=torch.bool)
    for i in range(n):
        for j in range(i + 1, n):
            if group[i] == group[j]:
                canon &= I[i] <= I[j]
    return Q / stab, canon


@torch.no_grad()
def precision(dec, task, table_of_type, allpm, heldout_splits=("val", "test")):
    """Precision at 10 and 100 pooled over the precision types; also checks on the way."""
    hits = {10: 0, 100: 0}; chance = []; per_type = []; n_held = 0; sum_err = 0.0; cross = 0.0
    for t in task.precision_types:
        ty = task.types[t]; n = ty["n_sites"]
        P = joint_table(dec, task, t, table_of_type(t), allpm)
        O, canon = orbit_table(P, ty["group"])
        sum_err = max(sum_err, abs(P.sum().item() - 1), abs(O[canon].sum().item() - 1))
        flat = lambda el: sum(int(e) * NEL ** (n - 1 - i) for i, e in enumerate(el))
        key = {sp: set() for sp in ("train", "val", "test")}
        for sp in key:
            s = task.split[sp]
            for r in torch.nonzero(s["type"] == t).squeeze(1).tolist():
                if sp == "train" or s["novel"][r]:
                    key[sp].add(flat(s["el"][r, :n].tolist()))
        held = set().union(*[key[sp] for sp in heldout_splits]); n_held += len(held)
        score = torch.where(canon, O, torch.full_like(O, -1.0)).reshape(-1).clone()
        assert all(canon.reshape(-1)[k] for k in key["train"] | held)
        score[torch.tensor(sorted(key["train"]), device=score.device)] = -1.0          # orbits seen in training are not candidates
        ncand = int((score >= 0).sum()); chance.append(len(held) / ncand)
        top = torch.topk(score, 100).indices.tolist()
        h10 = sum(k in held for k in top[:10]); h100 = sum(k in held for k in top)
        hits[10] += h10; hits[100] += h100
        per_type.append(dict(type=task.tids[t], sg=ty["sg"], letters=ty["letters"], mult=ty["mult"], n_train=ty["n_train"],
                             heldout=len(held), candidates=ncand, hits10=h10, hits100=h100))
    T = len(task.precision_types)
    return dict(p_at_10=hits[10] / (10 * T), p_at_100=hits[100] / (100 * T), hits10=hits[10], hits100=hits[100], n_types=T,
                chance=float(np.mean(chance)), heldout_orbits=n_held, max_abs_sum_minus_1=sum_err, per_type=per_type)


def descriptors(task, s):
    E = task.elements; ix = lambda syms: torch.tensor([E.index(x) for x in syms if x in E], device=task.device)
    Zof = {"Sc": 21, "Y": 39, "Hf": 72}
    tm = E[E.index("Sc"):E.index("Zn") + 1] + E[E.index("Y"):E.index("Cd") + 1] + E[E.index("Hf"):E.index("Hg") + 1]
    fblock = E[E.index("La"):E.index("Lu") + 1] + E[E.index("Ac"):]
    sets = {"contains O": ["O"], "contains a halogen (F, Cl, Br, I)": ["F", "Cl", "Br", "I"], "contains S, Se or Te": ["S", "Se", "Te"],
            "contains a transition metal (Sc-Zn, Y-Cd, Hf-Hg)": tm, "contains a lanthanide or actinide (La-Lu, Ac-Pu)": fblock,
            "contains an alkali or alkaline-earth metal": ["Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr", "Ba"], "contains H": ["H"]}
    el, m = s["el"], task.T_mask[s["type"]] > 0
    out = {}
    for name, syms in sets.items():
        out[name] = (torch.isin(el, ix(syms)) & m).any(1).long()
    nd = torch.tensor([len(set(el[r, :int(n)].tolist())) for r, n in enumerate(s["n_sites"].tolist())], device=task.device)
    out["more than two distinct elements"] = (nd > 2).long()
    sg = task.T_sg[s["type"]]
    out["crystal system (7 classes)"] = torch.bucketize(sg, torch.tensor([2, 15, 74, 142, 167, 194], device=task.device))   # 0 triclinic .. 6 cubic
    return out


def entropy_bits(counts):
    p = counts[counts > 0].double() / counts.sum(); return float(-(p * p.log2()).sum())


def nmi_table(bits, desc):
    """I(bit; descriptor) / H(bit), plug-in estimates in bits."""
    K = bits.shape[1]; names = list(desc); tab = np.zeros((K, len(names))); H = []
    for k in range(K):
        b = bits[:, k].long(); hb = entropy_bits(torch.bincount(b, minlength=2)); H.append(hb)
        for j, nm in enumerate(names):
            d = desc[nm]; nd = int(d.max()) + 1
            hd = entropy_bits(torch.bincount(d, minlength=nd)); hj = entropy_bits(torch.bincount(b * nd + d, minlength=2 * nd))
            tab[k, j] = (hb + hd - hj) / hb if hb > 0 else 0.0
    return names, tab, H


def logz_check(model, task, K, order, F, types):
    """log Z by the feature matrix (as used everywhere) against dense-tensor energies in numpy float64."""
    from scipy.special import logsumexp
    B = all_codes(K, "cpu").double().numpy(); err = 0.0
    with torch.no_grad():
        th = model.theta(task, torch.tensor(types, device=task.device)).double()
        lz_a = torch.logsumexp(th @ F.double().T, 1).cpu().numpy(); th = th.cpu().numpy()
    for u in range(len(types)):
        E = B @ th[u, :K]; pos = K
        if order >= 2:
            J = np.zeros((K, K))
            for i, j in itertools.combinations(range(K), 2):
                J[i, j] = th[u, pos]; pos += 1
            E += np.einsum("ci,ij,cj->c", B, J, B)
        if order >= 3:
            T3 = np.zeros((K, K, K))
            for i, j, k in itertools.combinations(range(K), 3):
                T3[i, j, k] = th[u, pos]; pos += 1
            E += np.einsum("ci,cj,ck,ijk->c", B, B, B, T3, optimize=True)
        err = max(err, abs(logsumexp(E) - lz_a[u]))
    return float(err)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", nargs="+", required=True); ap.add_argument("--dry", action="store_true")
    ap.add_argument("--e2e", default=None); ap.add_argument("--jobs", default=""); ap.add_argument("--gpu-min", default="")
    a = ap.parse_args(); T0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    SP = "val" if a.dry else "test"; log = lambda s: print(s, flush=True)
    task = Task(dev); s = task.split[SP]
    R = dict(protocol="notes/PREREG.md, T1-B", eval_split=SP, seeds={}, tags=a.tags)
    # ---- validation table of every run made (selection was done on these numbers only)
    runs = []
    for f in sorted(glob.glob(str(OUT / "B_runs" / "*.json"))):
        r = json.load(open(f)); c = r["cfg"]
        runs.append(dict(tag=r["tag"], K=c["K"], seed=c["seed"], cfg=c, ae_val=r["ae"]["val"], ae_train=r["ae"]["train"], ae_best_epoch=r["ae"]["best_epoch"],
                         n_params=dict(encoder=r["ae"]["n_params_encoder"], decoder=r["ae"]["n_params_decoder"], **{k: v["n_params"] for k, v in r["stage2"].items()}),
                         codes=r["codes"], val_novel=dict({k: v["val_novel"] for k, v in r["stage2"].items()},
                                                          **{f"pooled_order{o}": r["pooled"][str(o)]["val_novel"] for o in (1, 2, 3)}, uniform_prior=r["uniform_prior"]["val_novel"]),
                         val_all=dict({k: v["val_all"] for k, v in r["stage2"].items()}, uniform_prior=r["uniform_prior"]["val_all"]),
                         stage2_settings={k: v["all_settings"] for k, v in r["stage2"].items()}, I1=r["pooled"]["I1"],
                         pooled_lam={o: r["pooled"][str(o)]["lam"] for o in (1, 2, 3)}, seconds=r["seconds"]))
    R["validation_runs"] = runs
    per = {}
    for si, tag in enumerate(a.tags):
        c, enc, dec, pri, pooled, run = load(task, tag); K = c["K"]; seed = c["seed"]; main = si == 0
        allpm = 2 * all_codes(K, dev) - 1; B01 = all_codes(K, dev); F3, names3 = feature_matrix(K, 3, dev)
        P1, P2 = K, K + math.comb(K, 2); Fs = {1: F3[:, :P1].contiguous(), 2: F3[:, :P2].contiguous(), 3: F3}
        L = orbit_loglik_cache(dec, task, SP, K)
        S = dict(tag=tag, cfg=c, scores={}, recon=recon(enc, dec, task, SP))
        tabs = {}
        for name, kind, order in NAMES:
            sc, tab, inv = val_score(pri[name], kind, task, L, SP, Fs.get(order), B01, torch.float64)
            S["scores"][name] = subsets(sc, s); per[(seed, name)] = sc.cpu().numpy()
            S["scores"][name]["val_novel"] = run["stage2"][name]["val_novel"]
        for o in (1, 2, 3):
            sc = score_bits(L, pooled_logp(pooled[o], Fs[o])); S["scores"][f"pooled_order{o}"] = subsets(sc, s); per[(seed, f"pooled_order{o}")] = sc.cpu().numpy()
            S["scores"][f"pooled_order{o}"]["val_novel"] = run["pooled"][str(o)]["val_novel"]
        sc = score_bits(L, torch.full((2 ** K,), -K * LN2, device=dev)); S["scores"]["uniform_prior"] = subsets(sc, s); per[(seed, "uniform_prior")] = sc.cpu().numpy()
        S["scores"]["uniform_prior"]["val_novel"] = run["uniform_prior"]["val_novel"]
        best_mb = min(("two_body", "three_body"), key=lambda n: run["stage2"][n]["val_novel"]); S["best_two_stage_many_body_on_validation"] = best_mb
        for k, v in S["scores"].items():
            log(f"seed {seed} {k:15s} {SP} novel {v['novel']['mean']:.4f} +- {v['novel']['se']:.4f}  all {v['all']['mean']:.4f}  (val novel {v['val_novel']:.4f})")
        if main:
            R["selected"] = dict(tag=tag, K=K, cfg=c, best_two_stage_many_body=best_mb)
            # ---- precision
            t1 = time.time(); R["precision"] = {}
            for name, kind, order in NAMES:
                def tot(t, m=pri[name], kind=kind, order=order):
                    tt = torch.tensor([t], device=dev)
                    return (m.table(task, tt, Fs[order]) if kind != "ar" else m.table(task, tt, B01))[0]
                R["precision"][name] = precision(dec, task, tot, allpm, ("val",) if a.dry else ("val", "test"))
                log(f"precision {name}: @10 {R['precision'][name]['p_at_10']:.4f} @100 {R['precision'][name]['p_at_100']:.4f} chance {R['precision'][name]['chance']:.6f} "
                    f"heldout {R['precision'][name]['heldout_orbits']} sum err {R['precision'][name]['max_abs_sum_minus_1']:.2e} ({time.time() - t1:.0f}s)")
            R["precision"]["uniform_prior"] = precision(dec, task, lambda t: torch.full((2 ** K,), -K * LN2, device=dev), allpm, ("val",) if a.dry else ("val", "test"))
            R["precision"]["the_model"] = best_mb
            # ---- interpretability
            bits, idx = encode(enc, task, SP); btr, itr = encode(enc, task, "train"); bva, iva = encode(enc, task, "val")
            desc = descriptors(task, s); names, tab, H = nmi_table(bits, desc)
            best = tab.argmax(1); readable = int((tab.max(1) >= 0.3).sum())
            R["I1"] = run["pooled"]["I1"]
            R["I2"] = dict(split=SP, n_compounds=int(len(idx)), descriptors=names, nmi_table=tab.tolist(), bit_entropy_bits=H, max_nmi=tab.max(1).tolist(),
                           best_descriptor=[names[j] for j in best], readable_bits=readable, K=K, threshold=0.3,
                           distinct_codes=dict(train=int(torch.unique(itr).numel()), val=int(torch.unique(iva).numel()), eval=int(torch.unique(idx).numel()),
                                               all_splits=int(torch.unique(torch.cat([itr, iva, idx])).numel()), possible=2 ** K),
                           descriptor_prevalence={n: (float(desc[n].float().mean()) if "crystal" not in n else torch.bincount(desc[n], minlength=7).tolist()) for n in names})
            log(f"I1 {R['I1']}"); log(f"I2 readable {readable}/{K}; max nmi per bit {np.round(tab.max(1), 3).tolist()}; H {np.round(H, 3).tolist()}")
            th2 = pooled[2].cpu().numpy(); pairs = names3[K:P2]; order_ = np.argsort(-np.abs(th2[K:]))[:10]
            R["pooled_two_body_top10_pairs"] = [dict(bits=list(pairs[j]), theta_nats=float(th2[K + j]),
                                                     desc_i=names[best[pairs[j][0]]], nmi_i=float(tab[pairs[j][0]].max()),
                                                     desc_j=names[best[pairs[j][1]]], nmi_j=float(tab[pairs[j][1]].max())) for j in order_]
            R["pooled_two_body_note"] = "bits coded {0,1}; theta_ij is the conditional log odds ratio in nats (J_ij = theta_ij / 4 in the +-1 convention)"
            # ---- sanity checks
            chk = {}
            pt = [t for t in torch.unique(s["type"]).tolist()][:3]
            chk["logZ_max_abs_diff_feature_matrix_vs_dense_numpy"] = {n: logz_check(pri[n], task, K, o, Fs[o], pt) for n, k, o in NAMES if k == "mb"}
            ut = torch.unique(s["type"])
            with torch.no_grad():                                   # order one has a closed form: log Z = sum_i log(1 + exp(theta_i))
                th1 = pri["indep_bits"].theta(task, ut).double()
                chk["logZ_order1_max_abs_diff_vs_closed_form"] = float((torch.logsumexp(th1 @ Fs[1].double().T, 1) - torch.nn.functional.softplus(th1).sum(1)).abs().max())
                chk["code_probabilities_sum_minus_1_max_abs"] = {n: float((((pri[n].table(task, ut, Fs[o]) if k != "ar" else pri[n].table(task, ut, B01)).double().exp().sum(1)) - 1).abs().max()) for n, k, o in NAMES}
            chk["pooled_code_probabilities_sum_minus_1"] = {o: float(pooled_logp(pooled[o], Fs[o]).exp().sum() - 1) for o in (1, 2, 3)}
            two = [t for t in range(task.nT) if task.types[t]["n_sites"] == 2 and task.types[t]["n_train"] > 0][:4]
            with torch.no_grad():
                chk["p_s_given_type_sum_minus_1_two_site_types"] = {str(task.tids[t]): {n: float(joint_table(dec, task, t, (pri[n].table(task, torch.tensor([t], device=dev), Fs[o]) if k != "ar" else pri[n].table(task, torch.tensor([t], device=dev), B01))[0], allpm).sum() - 1) for n, k, o in NAMES} for t in two}
                # the contraction over all assignments must agree with the per-compound score for records of a precision type
                # (one type with all sites distinct, and every precision type with interchangeable sites that has records here: these test the orbit sum)
                tt = [task.precision_types[0]] + [t for t in task.precision_types if len(set(task.types[t]["group"])) < task.types[t]["n_sites"]]
                dmax = 0.0; nrec = 0; ngt1 = 0
                for t in tt:
                    tab_t = pri[best_mb].table(task, torch.tensor([t], device=dev), Fs[2 if best_mb == "two_body" else 3])[0]
                    O, canon = orbit_table(joint_table(dec, task, t, tab_t, allpm), task.types[t]["group"]); rr = torch.nonzero(s["type"] == t).squeeze(1)[:200]
                    if len(rr) == 0:
                        continue
                    el = s["el"][rr]; n = task.types[t]["n_sites"]; a_ = -torch.log2(O[tuple(el[:, i] for i in range(n))])
                    dmax = max(dmax, float((a_ - torch.tensor(per[(seed, best_mb)], device=dev)[rr]).abs().max())); nrec += len(rr); ngt1 += int((s["orbit_size"][rr] > 1).sum())
                chk["contraction_vs_per_compound_score_max_abs_diff_bits"] = dmax
                chk["contraction_vs_per_compound_score_records"] = dict(types=len(tt), records=nrec, records_with_orbit_above_1=ngt1)
            chk["precision_tables_max_abs_sum_minus_1"] = {n: R["precision"][n]["max_abs_sum_minus_1"] for n in R["precision"] if n != "the_model"}
            R["sanity"] = chk; log(f"sanity {json.dumps(chk)}")
            if not a.dry:
                arr = dict(ids=np.array(s["ids"]), novel=s["novel"].cpu().numpy(), n_sites=s["n_sites"].cpu().numpy(), orbit_size=s["orbit_size"].cpu().numpy(),
                           **{f"bits_{n}": per[(seed, n)] for n, _, _ in NAMES}, **{f"bits_pooled_order{o}": per[(seed, f"pooled_order{o}")] for o in (1, 2, 3)},
                           bits_uniform_prior=per[(seed, "uniform_prior")])
        R["seeds"][str(seed)] = S
        del L
    if len(a.tags) > 1:
        R["across_seeds_novel"] = {k: dict(values=[R["seeds"][sd]["scores"][k]["novel"]["mean"] for sd in R["seeds"]]) for k in R["seeds"][next(iter(R["seeds"]))]["scores"]}
        for k, v in R["across_seeds_novel"].items():
            v["mean"] = float(np.mean(v["values"])); v["sd"] = float(np.std(v["values"], ddof=1))
    if a.e2e and not pathlib.Path(a.e2e).exists():
        log(f"end-to-end file {a.e2e} not found; continuing without it"); a.e2e = None
    if a.e2e:
        e = json.load(open(a.e2e)); R["end_to_end"] = e
    R["job_ids"] = a.jobs; R["gpu_minutes"] = a.gpu_min; R["seconds_final"] = time.time() - T0
    if a.dry:
        json.dump(R, open(OUT / "B_dry_final.json", "w"), indent=1); log("dry run written to results/t1/B_dry_final.json")
    else:
        if a.e2e:                                          # per-compound bits of the end-to-end models (seed 0), same record order
            z = np.load(OUT / "B_e2e_per_compound.npz"); assert list(z["ids"]) == list(arr["ids"])
            arr.update({k: z[k] for k in z.files if k.startswith("bits_")})
        json.dump(R, open(OUT / "B_results.json", "w"), indent=1); np.savez(OUT / "B_per_compound.npz", **arr); log("written B_results.json, B_per_compound.npz")
