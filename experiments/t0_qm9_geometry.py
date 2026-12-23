"""T0-g, question Q2 (and the secondary part of Q1): on QM9, how well is the ELEMENT of every atom
(H, C, N, O, F) predicted from the 3D positions alone, and how many molecules have a non-trivial
3D point group?

Input to both predictors: positions of all atoms (hydrogens included). No atomic numbers, no bonds,
no molecular properties. Split: the skeleton split stored in data/qm9_prep.pt (key `split`).
Hyperparameters, stopping epoch and temperature are chosen on validation only; test is evaluated once
per predictor (the stages that touch test refuse to run a second time). Seed 0.

Stages (each writes one file under results/t0/qm9_geometry_parts/):
  python experiments/t0_qm9_geometry.py pointgroup            # CPU, about 1 minute
  python experiments/t0_qm9_geometry.py smoke                 # GPU, timing only (validation data only)
  python experiments/t0_qm9_geometry.py mlp                   # predictor 1: train 4 configs, pick on val, test once
  python experiments/t0_qm9_geometry.py gnn --cfg A --epochs E  # predictor 2: train one config, validation only
  python experiments/t0_qm9_geometry.py gnn --cfg B --epochs E
  python experiments/t0_qm9_geometry.py gnn_test              # pick config on val, test once
  python experiments/t0_qm9_geometry.py merge                 # -> results/t0/qm9_geometry.json
GPU stages are submitted with experiments/t0_qm9_geometry.sbatch (see that file).

Conventions: classes are ordered H, C, N, O, F. "bits per molecule" = sum over the atoms of a molecule
of -log2 p(true element), averaged over molecules; "heavy" restricts the sum to the atoms whose true
element is not H (the probabilities are still over all five classes). Confusion matrices have the true
element in rows and the predicted element in columns.
"""
import argparse, json, math, pathlib, sys, time, warnings
from collections import Counter

warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
PARTS = ROOT / "results" / "t0" / "qm9_geometry_parts"
CKPT = ROOT / "results" / "t0" / "qm9_geometry_ckpt"
OUT = ROOT / "results" / "t0" / "qm9_geometry.json"
ELEMENTS = ["H", "C", "N", "O", "F"]
ZS = [1, 6, 7, 8, 9]
LN2 = math.log(2.0)
SEED = 0
NMAX = 29

# ---- fixed choices (written before any run) -------------------------------------------------------
MLP_K = 16                      # sorted distances to the 16 nearest atoms
MLP_PAD = 10.0                  # angstrom; pad value and clip for the distances
MLP_RADII = [1.2, 1.5, 1.8, 2.2, 2.6, 3.0, 4.0, 5.0]   # optional: number of atoms within these radii
MLP_GRID = [dict(counts=c, width=w) for c in (False, True) for w in (256, 512)]
MLP_EPOCHS, MLP_BATCH, MLP_LR = 30, 4096, 1e-3
GNN_CFGS = {
    "A": dict(hidden=128, layers=6, nrbf=64, cutoff=5.0, batch=128, lr=5e-4),
    "B": dict(hidden=256, layers=6, nrbf=64, cutoff=5.0, batch=128, lr=3e-4),
}
GNN_WARMUP = 500                # optimiser steps of linear warm-up, then cosine decay to zero
TEMP_GRID = np.exp(np.linspace(-1.5, 1.5, 121))   # temperature candidates, fitted on validation


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ---- data -----------------------------------------------------------------------------------------
def load_data():
    """Dense tensors: pos (M, 29, 3), cls (M, 29) in 0..4 or -1 for padding, split (list of str)."""
    from torch_geometric.datasets import QM9
    ds = QM9(str(ROOT / "data" / "qm9"))
    d, sl = ds._data, ds.slices["pos"]
    M = len(ds)
    n = sl[1:] - sl[:-1]
    assert int(n.max()) == NMAX and int(n.sum()) == d.pos.shape[0]
    mol = torch.repeat_interleave(torch.arange(M), n)
    within = torch.arange(d.pos.shape[0]) - sl[:-1][mol]
    lut = torch.full((10,), -1, dtype=torch.long)
    for k, z in enumerate(ZS):
        lut[z] = k
    c = lut[d.z]
    assert int(c.min()) >= 0
    pos = torch.zeros(M, NMAX, 3)
    cls = torch.full((M, NMAX), -1, dtype=torch.long)
    pos[mol, within] = d.pos
    cls[mol, within] = c
    prep = torch.load(ROOT / "data" / "qm9_prep.pt", weights_only=False)
    assert len(prep) == M
    for i in (0, 1, 777, M // 2, M - 1):   # alignment check against the dataset index
        assert prep[i]["mol"] == i and prep[i]["el"] == [z for z in d.z[sl[i]:sl[i + 1]].tolist() if z != 1]
    split = np.array([r["split"] for r in prep])
    idx = {s: torch.from_numpy(np.where(split == s)[0]) for s in ("train", "val", "test")}
    return ds, pos, cls, idx


def metrics(logp, cls):
    """logp: (M, N, 5) natural-log probabilities; cls: (M, N) with -1 for padding. Returns (dict, aux)."""
    logp, cls = logp.double().cpu(), cls.cpu()
    mask = cls >= 0
    heavy = cls > 0
    nll = -logp.gather(-1, cls.clamp(min=0)[..., None]).squeeze(-1) / LN2
    nll = nll * mask
    pred = logp.argmax(-1)
    ok = (pred == cls) & mask
    b_all, b_heavy = nll.sum(1), (nll * heavy).sum(1)
    M = cls.shape[0]
    conf = torch.bincount((cls[mask] * 5 + pred[mask]), minlength=25).reshape(5, 5)

    def se(x):
        return float(x.std(unbiased=True) / math.sqrt(len(x)))

    m = dict(
        n_molecules=M, n_atoms=int(mask.sum()), n_heavy_atoms=int(heavy.sum()),
        acc_all_atoms=float(ok.sum() / mask.sum()),
        acc_heavy_atoms=float((ok & heavy).sum() / heavy.sum()),
        bits_per_mol_all=float(b_all.mean()), bits_per_mol_all_se=se(b_all),
        bits_per_mol_heavy=float(b_heavy.mean()), bits_per_mol_heavy_se=se(b_heavy),
        bits_per_mol_all_median=float(b_all.median()), bits_per_mol_all_max=float(b_all.max()),
        bits_per_atom_all=float(nll.sum() / mask.sum()), bits_per_heavy_atom=float((nll * heavy).sum() / heavy.sum()),
        share_mol_all_atoms_correct=float((ok.sum(1) == mask.sum(1)).double().mean()),
        share_mol_all_heavy_correct=float(((ok & heavy).sum(1) == heavy.sum(1)).double().mean()),
        confusion_HCNOF_true_rows_pred_cols=conf.tolist(),
        confusion_CNOF_true_rows_pred_cols=conf[1:, 1:].tolist(),
        heavy_atoms_predicted_as_H=int(conf[1:, 0].sum()), H_atoms_predicted_as_heavy=int(conf[0, 1:].sum()),
    )
    return m, dict(pred=pred, ok=ok, nll=nll, b_all=b_all)


def fit_temperature(logits, cls):
    """One scalar T > 0 minimising validation bits per molecule (all atoms); T = 1 is in the grid."""
    logits, cls = logits.double().cpu(), cls.cpu()
    mask = cls >= 0
    best = (float("inf"), 1.0)
    for T in TEMP_GRID:
        lp = F.log_softmax(logits / T, -1)
        b = (-(lp.gather(-1, cls.clamp(min=0)[..., None]).squeeze(-1)) * mask).sum() / LN2 / cls.shape[0]
        best = min(best, (float(b), float(T)))
    return best[1]


def reference(cls, idx):
    """Unconditional reference: elements drawn independently from the training frequencies."""
    tr, te = cls[idx["train"]], cls[idx["test"]]
    cnt = torch.bincount(tr[tr >= 0], minlength=5).double()
    p = cnt / cnt.sum()
    ph = cnt[1:] / cnt[1:].sum()                     # frequencies among heavy atoms only
    H = float(-(p * p.log2()).sum())
    Hh = float(-(ph * ph.log2()).sum())
    mask, heavy = te >= 0, te > 0
    lp5 = p.log2()[te.clamp(min=0)]
    lp4 = torch.cat([torch.zeros(1, dtype=torch.double), ph.log2()])[te.clamp(min=0)]
    b_all = -(lp5 * mask).sum(1)
    b_heavy5 = -(lp5 * heavy).sum(1)
    b_heavy4 = -(lp4 * heavy).sum(1)
    se = lambda x: float(x.std(unbiased=True) / math.sqrt(len(x)))
    ntr = (tr >= 0).sum(1).double()
    return dict(
        train_element_frequency=dict(zip(ELEMENTS, p.tolist())),
        train_element_frequency_among_heavy=dict(zip(ELEMENTS[1:], ph.tolist())),
        marginal_entropy_bits_per_atom=H, marginal_entropy_bits_per_heavy_atom_given_heavy=Hh,
        mean_atoms_per_train_molecule=float(ntr.mean()),
        mean_heavy_atoms_per_train_molecule=float((tr > 0).sum(1).double().mean()),
        mean_atoms_per_test_molecule=float(mask.sum(1).double().mean()),
        mean_heavy_atoms_per_test_molecule=float(heavy.sum(1).double().mean()),
        entropy_bits_per_mol_all=H * float(ntr.mean()),
        test_bits_per_mol_all=float(b_all.mean()), test_bits_per_mol_all_se=se(b_all),
        test_bits_per_mol_heavy_5class=float(b_heavy5.mean()), test_bits_per_mol_heavy_5class_se=se(b_heavy5),
        test_bits_per_mol_heavy_given_heavy=float(b_heavy4.mean()), test_bits_per_mol_heavy_given_heavy_se=se(b_heavy4),
        note=("test_bits_per_mol_all: test molecules scored with independent draws from the training "
              "frequencies of the five elements. heavy_5class: the same score summed over heavy atoms only. "
              "heavy_given_heavy: heavy atoms scored with the training frequencies among C, N, O, F "
              "(i.e. which atoms are hydrogen is taken as known)."),
    )


def confused_examples(ds, idx_test, cls_te, logp_te, aux, n_examples=12):
    """Describe the misclassified heavy atoms. The bond graph is used here for description only."""
    d, sp, se_ = ds._data, ds.slices["pos"], ds.slices["edge_index"]
    wrong = ((~aux["ok"]) & (cls_te > 0)).nonzero().tolist()
    env, recs = Counter(), []
    for m, a in wrong:
        g = int(idx_test[m])
        ei = d.edge_index[:, se_[g]:se_[g + 1]]
        z = d.z[sp[g]:sp[g + 1]]
        pos = d.pos[sp[g]:sp[g + 1]]
        nb = ei[1][ei[0] == a].tolist()
        nb_el = sorted(ELEMENTS[ZS.index(int(z[j]))] for j in nb)
        t, p = ELEMENTS[int(cls_te[m, a])], ELEMENTS[int(aux["pred"][m, a])]
        key = "true %s -> predicted %s | bonded to %s" % (t, p, ",".join(nb_el))
        env[key] += 1
        recs.append(dict(molecule=str(d.name[g]), dataset_index=g, atom=a, true=t, predicted=p,
                         p_true=float(logp_te[m, a, cls_te[m, a]].exp()), p_predicted=float(logp_te[m, a].max().exp()),
                         bonded_neighbours=nb_el,
                         bond_lengths_angstrom=[round(float((pos[j] - pos[a]).norm()), 3) for j in nb],
                         molecule_elements="".join("%s%d" % (e, c) for e, c in
                                                   sorted(Counter(ELEMENTS[ZS.index(int(q))] for q in z).items()))))
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(len(recs), min(n_examples, len(recs)), replace=False).tolist()) if recs else []
    return dict(n_misclassified_heavy_atoms=len(wrong),
                n_molecules_with_a_misclassified_heavy_atom=len({m for m, _ in wrong}),
                most_common_confused_environments=[dict(environment=k, count=v) for k, v in env.most_common(15)],
                random_examples=[recs[i] for i in pick])


# ---- predictor 1: sorted neighbour distances + MLP --------------------------------------------------
def mlp_features(pos, cls, counts, dev):
    out = []
    for s in range(0, pos.shape[0], 8192):
        p, c = pos[s:s + 8192].to(dev), cls[s:s + 8192].to(dev)
        mask = c >= 0
        dm = torch.cdist(p, p)
        bad = ~(mask[:, :, None] & mask[:, None, :]) | torch.eye(NMAX, dtype=torch.bool, device=dev)[None]
        dm = dm.masked_fill(bad, float("inf"))
        f = dm.sort(-1).values[..., :MLP_K].clamp(max=MLP_PAD)
        if counts:
            f = torch.cat([f, torch.stack([(dm < r).sum(-1).float() for r in MLP_RADII], -1)], -1)
        out.append(f)
    return torch.cat(out)


def make_mlp(nin, width):
    return nn.Sequential(nn.Linear(nin, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                         nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 5))


def stage_mlp(args):
    part = PARTS / "mlp.json"
    if part.exists() and not args.force:
        sys.exit("mlp part exists: test was already evaluated for predictor 1; refusing to run again")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds, pos, cls, idx = load_data()
    t0 = time.time()
    table, best = [], None
    for ci, cfg in enumerate(MLP_GRID):
        torch.manual_seed(SEED)
        gen = torch.Generator().manual_seed(SEED)
        feat = mlp_features(pos, cls, cfg["counts"], dev)           # (M, 29, F), positions only
        ftr, ctr = feat[idx["train"]], cls[idx["train"]].to(dev)
        X, Y = ftr[ctr >= 0], ctr[ctr >= 0]
        mu, sd = X.mean(0), X.std(0) + 1e-6
        net = make_mlp(X.shape[1], cfg["width"]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=MLP_LR, weight_decay=0.0)
        steps = MLP_EPOCHS * math.ceil(len(X) / MLP_BATCH)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=MLP_LR, total_steps=steps, pct_start=0.05)
        fva, cva = feat[idx["val"]], cls[idx["val"]]

        def predict(f):
            net.eval()
            with torch.no_grad():
                return torch.cat([net((f[s:s + 4096] - mu) / sd) for s in range(0, len(f), 4096)])

        hist, state, bv = [], None, float("inf")
        for ep in range(MLP_EPOCHS):
            net.train()
            perm = torch.randperm(len(X), generator=gen).to(dev)
            for s in range(0, len(X), MLP_BATCH):
                b = perm[s:s + MLP_BATCH]
                loss = F.cross_entropy(net((X[b] - mu) / sd), Y[b])
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            mv, _ = metrics(F.log_softmax(predict(fva), -1), cva)
            hist.append(mv["bits_per_mol_all"])
            if mv["bits_per_mol_all"] < bv:
                bv, state = mv["bits_per_mol_all"], {k: v.clone() for k, v in net.state_dict().items()}
                bm, bep = mv, ep + 1
        log("mlp cfg %d %s: best val bits/mol %.4f at epoch %d (acc heavy %.4f)  [%.0fs]"
            % (ci, cfg, bv, bep, bm["acc_heavy_atoms"], time.time() - t0))
        table.append(dict(cfg=cfg, best_epoch=bep, val_bits_per_mol_all=bv, val_bits_per_mol_heavy=bm["bits_per_mol_heavy"],
                          val_acc_heavy_atoms=bm["acc_heavy_atoms"], val_bits_per_mol_all_by_epoch=hist))
        if best is None or bv < best["bv"]:
            net.load_state_dict(state)
            best = dict(bv=bv, ci=ci, cfg=cfg, epoch=bep, val_logits=predict(fva).cpu(),
                        test_logits=None, net=net, mu=mu, sd=sd, feat_te=feat[idx["test"]])
        del feat, X, Y, ftr
    # selection is complete (validation only); now the single test evaluation of predictor 1
    T = fit_temperature(best["val_logits"], cls[idx["val"]])
    net, mu, sd = best["net"], best["mu"], best["sd"]
    net.eval()
    with torch.no_grad():
        lt = torch.cat([net((best["feat_te"][s:s + 4096] - mu) / sd) for s in range(0, len(best["feat_te"]), 4096)]).cpu()
    cte = cls[idx["test"]]
    m_cal, aux = metrics(F.log_softmax(lt.double() / T, -1), cte)
    m_raw, _ = metrics(F.log_softmax(lt.double(), -1), cte)
    v_cal, _ = metrics(F.log_softmax(best["val_logits"].double() / T, -1), cls[idx["val"]])
    res = dict(description="sorted distances to the %d nearest atoms (clipped/padded at %.0f A)%s, standardised; "
                           "MLP with 3 hidden layers" % (MLP_K, MLP_PAD, ", plus counts of atoms within radii %s"
                                                         % MLP_RADII if best["cfg"]["counts"] else ""),
               grid=table, selected=dict(cfg=best["cfg"], epoch=best["epoch"], temperature=T,
                                         epochs=MLP_EPOCHS, batch=MLP_BATCH, lr=MLP_LR, optimiser="AdamW, one-cycle"),
               val_selected_temperature_scaled=v_cal, test=m_cal, test_without_temperature=m_raw,
               confused=confused_examples(ds, idx["test"], cte, F.log_softmax(lt.double() / T, -1), aux),
               device=str(dev), seconds=time.time() - t0)
    PARTS.mkdir(parents=True, exist_ok=True)
    part.write_text(json.dumps(res, indent=1))
    log("mlp selected", best["cfg"], "T=%.3f" % T)
    log("mlp TEST: bits/mol all %.4f +- %.4f | heavy %.4f +- %.4f | acc all %.5f heavy %.5f | mol all-correct %.4f"
        % (m_cal["bits_per_mol_all"], m_cal["bits_per_mol_all_se"], m_cal["bits_per_mol_heavy"],
           m_cal["bits_per_mol_heavy_se"], m_cal["acc_all_atoms"], m_cal["acc_heavy_atoms"],
           m_cal["share_mol_all_atoms_correct"]))


# ---- predictor 2: rotation-invariant message passing on the radius graph ---------------------------
class DenseSchNet(nn.Module):
    """SchNet-style continuous-filter message passing, written for padded (dense) molecules.
    Node input: one learned constant vector, the same for every atom (no element information).
    Edges: all pairs closer than `cutoff`; the distance is expanded in Gaussian radial basis functions
    and multiplied by a cosine cut-off. Only distances enter, so the output is invariant under
    rotations, reflections, translations, and equivariant under permutations of the atoms."""

    def __init__(self, hidden, layers, nrbf, cutoff, **_):
        super().__init__()
        self.cutoff = cutoff
        self.register_buffer("mu", torch.linspace(0.0, cutoff, nrbf))
        self.gamma = 0.5 / (cutoff / (nrbf - 1)) ** 2
        self.h0 = nn.Parameter(torch.randn(hidden) * 0.5)
        self.filt = nn.ModuleList(nn.Sequential(nn.Linear(nrbf, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(layers))
        self.lin = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(layers))
        self.upd = nn.ModuleList(nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(layers))
        self.norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 5))

    def forward(self, pos, mask):
        B, N = mask.shape
        d = torch.cdist(pos, pos)
        adj = mask[:, :, None] & mask[:, None, :] & (d < self.cutoff) & ~torch.eye(N, dtype=torch.bool, device=pos.device)[None]
        C = 0.5 * (torch.cos(math.pi * d / self.cutoff) + 1.0) * adj
        rbf = torch.exp(-self.gamma * (d[..., None] - self.mu) ** 2)
        h = self.h0.expand(B, N, -1)
        for filt, lin, upd, norm in zip(self.filt, self.lin, self.upd, self.norm):
            W = filt(rbf) * C[..., None]
            m = torch.einsum("bijh,bjh->bih", W, lin(h))
            h = norm(h + upd(m))
        return self.head(h)


def gnn_predict(net, pos, cls, dev, bs=512):
    net.eval()
    out = torch.zeros(pos.shape[0], NMAX, 5)
    with torch.no_grad():
        for s in range(0, pos.shape[0], bs):
            p, c = pos[s:s + bs].to(dev), cls[s:s + bs].to(dev)
            out[s:s + bs] = net(p, c >= 0).float().cpu()
    return out


def train_gnn(cfg, epochs, pos, cls, idx, dev, budget, max_steps=None, tag=""):
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    net = DenseSchNet(**cfg).to(dev)
    ptr, ctr = pos[idx["train"]].to(dev), cls[idx["train"]].to(dev)
    ntr = (ctr >= 0).sum(1)
    pva, cva = pos[idx["val"]], cls[idx["val"]]
    spe = math.ceil(len(ptr) / cfg["batch"])
    total = epochs * spe
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=0.0)
    lr_at = lambda s: min(1.0, (s + 1) / GNN_WARMUP) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    t0, step, hist, bv, state, bep, stopped = time.time(), 0, [], float("inf"), None, 0, False
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(ptr), generator=gen).to(dev)
        tl, tn = 0.0, 0
        for s in range(0, len(ptr), cfg["batch"]):
            b = perm[s:s + cfg["batch"]]
            nm = int(ntr[b].max())
            p, c = ptr[b, :nm], ctr[b, :nm]
            logits = net(p, c >= 0)
            loss = F.cross_entropy(logits[c >= 0], c[c >= 0])
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step(); sched.step(); step += 1
            tl += float(loss.detach()) if step % 50 == 0 else 0.0; tn += step % 50 == 0
            if max_steps and step >= max_steps:
                break
        if max_steps and step >= max_steps:
            log("%s smoke: %d steps in %.1fs = %.2f ms/step; steps per epoch %d -> %.1f s/epoch"
                % (tag, step, time.time() - t0, 1e3 * (time.time() - t0) / step, spe, spe * (time.time() - t0) / step))
        mv, _ = metrics(F.log_softmax(gnn_predict(net, pva, cva, dev).double(), -1), cva)
        hist.append(dict(epoch=ep + 1, train_loss_nats_per_atom=tl / max(tn, 1), val_bits_per_mol_all=mv["bits_per_mol_all"],
                         val_bits_per_mol_heavy=mv["bits_per_mol_heavy"], val_acc_heavy_atoms=mv["acc_heavy_atoms"],
                         val_share_mol_all_atoms_correct=mv["share_mol_all_atoms_correct"], seconds=time.time() - t0))
        if mv["bits_per_mol_all"] < bv:
            bv, bep, bm = mv["bits_per_mol_all"], ep + 1, mv
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        log("%s ep %d/%d loss %.5f | val bits/mol %.4f (heavy %.4f) acc heavy %.5f mol-all-correct %.4f | best %.4f@%d | %.0fs"
            % (tag, ep + 1, epochs, tl / max(tn, 1), mv["bits_per_mol_all"], mv["bits_per_mol_heavy"], mv["acc_heavy_atoms"],
               mv["share_mol_all_atoms_correct"], bv, bep, time.time() - t0))
        if max_steps and step >= max_steps:
            break
        if time.time() - t0 > budget and ep + 1 < epochs:
            stopped = True
            log("%s time budget reached after epoch %d of %d: stopping (recorded as a deviation)" % (tag, ep + 1, epochs))
            break
    return dict(state=state, best_epoch=bep, best_val=bm, history=hist, stopped_early_by_time_budget=stopped,
                epochs_planned=epochs, epochs_run=len(hist), seconds=time.time() - t0,
                n_parameters=sum(p.numel() for p in net.parameters()))


def stage_smoke(args):
    dev = torch.device("cuda")
    log(torch.cuda.get_device_name(0))
    ds, pos, cls, idx = load_data()
    for name, cfg in GNN_CFGS.items():
        train_gnn(cfg, 1, pos, cls, idx, dev, budget=1e9, max_steps=300, tag="gnn-" + name)
    # exercise the MLP feature code path (no training, no test data)
    f = mlp_features(pos[idx["val"]][:2000], cls[idx["val"]][:2000], True, dev)
    log("mlp feature shape", tuple(f.shape), "first atom", [round(x, 2) for x in f[0, 0].tolist()])


def stage_gnn(args):
    dev = torch.device("cuda")
    cfg = GNN_CFGS[args.cfg]
    ds, pos, cls, idx = load_data()
    log("gnn cfg", args.cfg, cfg, "epochs", args.epochs, "budget", args.budget)
    r = train_gnn(cfg, args.epochs, pos, cls, idx, dev, budget=args.budget, tag="gnn-" + args.cfg)
    CKPT.mkdir(parents=True, exist_ok=True); PARTS.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=r.pop("state"), cfg=cfg), CKPT / ("gnn_%s.pt" % args.cfg))
    r.update(cfg_name=args.cfg, cfg=cfg, device=torch.cuda.get_device_name(0), warmup_steps=GNN_WARMUP,
             optimiser="AdamW, linear warm-up then cosine decay to zero, gradient-norm clip 10")
    (PARTS / ("gnn_%s.json" % args.cfg)).write_text(json.dumps(r, indent=1))
    log("gnn cfg %s done: best val bits/mol %.4f at epoch %d" % (args.cfg, r["best_val"]["bits_per_mol_all"], r["best_epoch"]))


def stage_gnn_test(args):
    part = PARTS / "gnn_test.json"
    if part.exists() and not args.force:
        sys.exit("gnn_test part exists: test was already evaluated for predictor 2; refusing to run again")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = {p.stem[4:]: json.loads(p.read_text()) for p in sorted(PARTS.glob("gnn_[A-Z].json"))}
    assert runs, "no trained configuration found"
    sel = min(runs, key=lambda k: runs[k]["best_val"]["bits_per_mol_all"])     # validation only
    log("validation bits/mol:", {k: v["best_val"]["bits_per_mol_all"] for k, v in runs.items()}, "-> selected", sel)
    ds, pos, cls, idx = load_data()
    ck = torch.load(CKPT / ("gnn_%s.pt" % sel), weights_only=False)
    net = DenseSchNet(**ck["cfg"]).to(dev)
    net.load_state_dict(ck["state"])
    cva, cte = cls[idx["val"]], cls[idx["test"]]
    lv = gnn_predict(net, pos[idx["val"]], cva, dev).double()
    T = fit_temperature(lv, cva)
    v_cal, _ = metrics(F.log_softmax(lv / T, -1), cva)
    lt = gnn_predict(net, pos[idx["test"]], cte, dev).double()       # the single test evaluation of predictor 2
    m_cal, aux = metrics(F.log_softmax(lt / T, -1), cte)
    m_raw, _ = metrics(F.log_softmax(lt, -1), cte)
    res = dict(description="SchNet-style message passing on the radius graph, positions only (constant node input)",
               configurations={k: dict(cfg=v["cfg"], best_epoch=v["best_epoch"], epochs_planned=v["epochs_planned"],
                                       epochs_run=v["epochs_run"], stopped_early_by_time_budget=v["stopped_early_by_time_budget"],
                                       n_parameters=v["n_parameters"], train_seconds=v["seconds"],
                                       val_bits_per_mol_all=v["best_val"]["bits_per_mol_all"],
                                       val_bits_per_mol_heavy=v["best_val"]["bits_per_mol_heavy"],
                                       val_acc_heavy_atoms=v["best_val"]["acc_heavy_atoms"],
                                       val_bits_per_mol_all_by_epoch=[h["val_bits_per_mol_all"] for h in v["history"]])
                               for k, v in runs.items()},
               selected=dict(cfg_name=sel, cfg=ck["cfg"], epoch=runs[sel]["best_epoch"], temperature=T,
                             optimiser=runs[sel]["optimiser"], warmup_steps=runs[sel]["warmup_steps"]),
               val_selected_temperature_scaled=v_cal, test=m_cal, test_without_temperature=m_raw,
               confused=confused_examples(ds, idx["test"], cte, F.log_softmax(lt / T, -1), aux), device=str(dev))
    part.write_text(json.dumps(res, indent=1))
    log("gnn selected %s T=%.3f" % (sel, T))
    log("gnn TEST: bits/mol all %.4f +- %.4f | heavy %.4f +- %.4f | acc all %.5f heavy %.5f | mol all-correct %.4f"
        % (m_cal["bits_per_mol_all"], m_cal["bits_per_mol_all_se"], m_cal["bits_per_mol_heavy"],
           m_cal["bits_per_mol_heavy_se"], m_cal["acc_all_atoms"], m_cal["acc_heavy_atoms"],
           m_cal["share_mol_all_atoms_correct"]))


# ---- secondary: 3D point groups -------------------------------------------------------------------
def stage_pointgroup(args):
    from pymatgen.core import Molecule
    from pymatgen.symmetry.analyzer import PointGroupAnalyzer
    from torch_geometric.datasets import QM9
    ds = QM9(str(ROOT / "data" / "qm9"))
    d, sl = ds._data, ds.slices["pos"]
    rng = np.random.default_rng(SEED)
    sample = np.sort(rng.choice(len(ds), args.n_pointgroup, replace=False))
    t0, groups, failed = time.time(), [], 0
    for k, i in enumerate(sample):
        a, b = int(sl[i]), int(sl[i + 1])
        try:
            groups.append(str(PointGroupAnalyzer(Molecule(d.z[a:b].tolist(), d.pos[a:b].numpy().astype(float))).sch_symbol))
        except Exception as e:  # counted, not hidden
            failed += 1; groups.append("FAILED")
        if (k + 1) % 2000 == 0:
            log("point groups %d/%d  %.0fs" % (k + 1, len(sample), time.time() - t0))
    cnt = Counter(groups)
    n_ok = len(groups) - failed
    res = dict(n_sampled=len(sample), n_failed=failed, sample="uniform without replacement from all %d molecules, numpy default_rng(0)" % len(ds),
               tool="pymatgen PointGroupAnalyzer, molecule with its elements, default tolerances (tolerance=0.3, eigen_tolerance=0.01, matrix_tolerance=0.1)",
               share_not_C1=(n_ok - cnt.get("C1", 0)) / n_ok,
               share_not_C1_se=math.sqrt((cnt.get("C1", 0) / n_ok) * (1 - cnt.get("C1", 0) / n_ok) / n_ok),
               counts=dict(cnt.most_common()), shares={k: v / len(groups) for k, v in cnt.most_common()},
               seconds=time.time() - t0)
    PARTS.mkdir(parents=True, exist_ok=True)
    (PARTS / "pointgroup.json").write_text(json.dumps(res, indent=1))
    log("point groups:", dict(cnt.most_common()), "share not C1 %.4f" % res["share_not_C1"])


# ---- merge ----------------------------------------------------------------------------------------
def stage_merge(args):
    import sklearn, torch_geometric, pymatgen.core
    ds, pos, cls, idx = load_data()
    rd = lambda n: json.loads((PARTS / n).read_text()) if (PARTS / n).exists() else None
    res = dict(
        experiment="T0-g Q2: QM9 elements from 3D positions alone (per-atom, independent outputs); secondary: 3D point groups",
        meta=dict(seed=SEED, classes=ELEMENTS, n_molecules=len(ds),
                  split={s: int(len(v)) for s, v in idx.items()}, split_source="data/qm9_prep.pt key 'split' (by skeleton)",
                  input="3D positions of all atoms (hydrogens included); no elements, no bonds, no molecular properties",
                  selection="hyperparameters, stopping epoch and temperature on validation only; test evaluated once per predictor",
                  primary_numbers="'test' = probabilities after temperature scaling (one scalar fitted on validation); "
                                  "'test_without_temperature' = the same model with temperature 1",
                  bits_per_mol="sum over the atoms of a molecule of -log2 p(true element), mean over test molecules, "
                               "se = standard error of that mean; 'heavy' sums over non-hydrogen atoms only",
                  versions=dict(torch=torch.__version__, torch_geometric=torch_geometric.__version__,
                                sklearn=sklearn.__version__, numpy=np.__version__, pymatgen=getattr(pymatgen.core, "__version__", "unknown"))),
        reference_unconditional=reference(cls, idx),
        predictor1_mlp=rd("mlp.json"), predictor2_gnn=rd("gnn_test.json"), point_group=rd("pointgroup.json"),
        notes=args.notes or [],
    )
    OUT.write_text(json.dumps(res, indent=1))
    log("wrote", OUT)
    ref = res["reference_unconditional"]
    log("reference: test bits/mol all %.3f | heavy (5-class) %.3f | heavy given heavy %.3f"
        % (ref["test_bits_per_mol_all"], ref["test_bits_per_mol_heavy_5class"], ref["test_bits_per_mol_heavy_given_heavy"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pointgroup", "smoke", "mlp", "gnn", "gnn_test", "merge"])
    ap.add_argument("--cfg", default="A", choices=sorted(GNN_CFGS))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--budget", type=float, default=630.0, help="seconds of training after which the gnn stage stops")
    ap.add_argument("--n_pointgroup", type=int, default=10000)
    ap.add_argument("--force", action="store_true", help="allow a second test evaluation (do not use)")
    ap.add_argument("--notes", nargs="*", help="free-text notes (deviations) stored in the json by merge")
    a = ap.parse_args()
    np.random.seed(SEED); torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    log("stage", a.stage, "| torch", torch.__version__, "| cuda", torch.cuda.is_available())
    dict(pointgroup=stage_pointgroup, smoke=stage_smoke, mlp=stage_mlp, gnn=stage_gnn, gnn_test=stage_gnn_test, merge=stage_merge)[a.stage](a)
