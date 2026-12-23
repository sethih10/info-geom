"""T0-l: T0-k repeated with the AUTHORS' OWN CODE (github.com/sleepymalc/Pseudo-Nonlinear,
commit 2b316b6a, cloned to third_party/Pseudo-Nonlinear). Protocol: notes/PREREG.md (T0-l).

Same data, table encoding, decoder and metrics as experiments/t0_qm9_husugiyama.py.
The calling sequence copies the authors' MNIST/main.ipynb:
  encode  : ld.LD(table, B=default_B(S, 2), n_iter=1000, lr=0.1)        -> theta (latent code)
  sample  : sklearn KernelDensity(gaussian, bandwidth).fit(codes).sample()
  decode  : N = ld.kNN(code, codes, k);  ld.BP(code, tables[N], mean eta[N], mean scale[N], ...)
Forced changes only: gpu=False (no CuPy here), neighbours passed as an array, prints silenced.

Run: python experiments/t0_qm9_husugiyama_authors.py --stage encode
     python experiments/t0_qm9_husugiyama_authors.py --stage generate --setting primary
(stages are separate so that each fits a 15-minute job; --smoke runs a five-sample timing test)
"""
import argparse, contextlib, io, json, os, pathlib, sys, time

os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments")); sys.path.insert(0, str(ROOT / "third_party" / "Pseudo-Nonlinear"))
import ld                                                    # authors' library
from utils import vectorize_tensor, reconstruct_tensor       # authors' helpers
from sklearn.neighbors import KernelDensity
from t0_qm9_husugiyama import table_of, decode, decode_many, score, N_TRAIN

S, ORDER_B, EPS = (9, 9, 5), 2, 1.0e-5
CACHE = ROOT / "results" / "t0" / "qm9_husugiyama_authors_encode.npz"
SETTINGS = {  # name: (bandwidth, k); bandwidth None = Scott factor times each coordinate's spread
    "primary": (0.05, 8), "k3": (0.05, 3), "k2": (0.05, 2), "as_t0k": (None, 5),
}
G = {}


def quiet(f, *a, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = f(*a, **kw)
    return out, buf.getvalue()


def enc_one(i):
    (hk, hn, scaleX, Q, theta), msg = quiet(ld.LD, G["X"][i], B=G["B"], verbose=False, n_iter=1000, lr=1e-1, gpu=False)
    return float(scaleX), theta, len(hk) - 1, "Not Converged" in msg, float(hk[-1])


def bp_one(i):
    th = G["sampled"][i]
    N = np.asarray(ld.kNN(th, G["theta"], k=G["k"]))
    avg_scale = np.mean(G["scale"][N])
    Pn = np.stack([(G["X"][j] + EPS) / G["scale"][j] for j in N])
    avg_eta = np.mean(np.stack([ld.get_eta(p, len(S), np) for p in Pn]), axis=0)
    (hk, hn, P, theta), msg = quiet(ld.BP, th, Pn, avg_eta, avg_scale, B=G["B"], verbose=False, n_iter=1000, lr=1e-1, gpu=False)
    return P, N, len(hk) - 1, "Not Converged" in msg


def load_tables():
    from torch_geometric.datasets import QM9
    rng = np.random.default_rng(0)
    ds = QM9(str(ROOT / "data" / "qm9"))
    prep = torch.load(ROOT / "data" / "qm9_prep.pt", weights_only=False)
    jobs = [(d.z.tolist(), d.edge_index.t().tolist(), d.edge_attr.argmax(1).tolist()) for d in ds]
    with Pool(G["procs"]) as pool:
        tables = pool.map(table_of, jobs, chunksize=500)
        ok = [i for i, t in enumerate(tables) if t is not None]
        all_smiles = pool.map(decode, [tables[i] for i in ok], chunksize=500)
    reference = sorted({s for s in all_smiles if s is not None})
    train_ids = [i for i in ok if prep[i]["split"] == "train"]
    pick = rng.choice(train_ids, size=N_TRAIN, replace=False)       # same draw as T0-k
    X = np.stack([tables[i] for i in pick]).astype(np.float64)
    return X, reference


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["encode", "generate"], required=True)
    ap.add_argument("--setting", choices=list(SETTINGS), default="primary")
    ap.add_argument("--n-gen", type=int, default=10000)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    G["procs"] = a.procs; G["B"] = ld.default_B(S, ORDER_B, np)
    t0 = time.time()

    if a.stage == "encode":
        X, reference = load_tables()
        if a.smoke:
            X = X[:5]
        G["X"] = X
        with Pool(a.procs) as pool:
            res = pool.map(enc_one, range(len(X)), chunksize=8)
        scale = np.array([r[0] for r in res]); theta = np.stack([r[1] for r in res])
        iters = np.array([r[2] for r in res]); notconv = np.array([r[3] for r in res]); klfin = np.array([r[4] for r in res])
        print(f"encoded {len(X)} tables in {time.time()-t0:.0f}s; basis size {len(G['B'])}; iterations median {np.median(iters):.0f} "
              f"max {iters.max()}; not converged {notconv.mean():.4f}; final KL median {np.median(klfin):.2e}", flush=True)
        if not a.smoke:
            np.savez_compressed(CACHE, X=X.astype(np.float32), scale=scale, theta=theta, iters=iters, notconv=notconv, klfin=klfin,
                                reference=np.array(reference, dtype=object), seconds=time.time() - t0)
        sys.exit(0)

    z = np.load(CACHE, allow_pickle=True)
    X, scale, theta = z["X"].astype(np.float64), z["scale"], z["theta"]
    reference = set(z["reference"].tolist())
    train_smiles_list = decode_many(X); train_smiles = {s for s in train_smiles_list if s is not None}
    bw, k = SETTINGS[a.setting]
    n_gen = 5 if a.smoke else a.n_gen
    reduced = vectorize_tensor(theta, G["B"])
    np.random.seed(42)                                               # the authors' seed
    if bw is not None:
        kde = KernelDensity(kernel="gaussian", bandwidth=bw).fit(reduced)
        sampled_reduced = kde.sample(n_samples=n_gen, random_state=42)
    else:                                                            # T0-k's rule, in the authors' coordinates
        r = np.random.default_rng(1)
        scott = len(reduced) ** (-1.0 / (reduced.shape[1] + 4))
        sampled_reduced = reduced[r.integers(0, len(reduced), n_gen)] + r.standard_normal((n_gen, reduced.shape[1])) * (scott * reduced.std(axis=0))[None]
    G.update(X=X, scale=scale, theta=theta, k=k, sampled=reconstruct_tensor(sampled_reduced, (n_gen, *S), G["B"]))
    with Pool(a.procs) as pool:
        res = pool.map(bp_one, range(n_gen), chunksize=4)
    secs = time.time() - t0
    tables = np.stack([r[0] for r in res]); nb = np.stack([r[1] for r in res])
    iters = np.array([r[2] for r in res]); notconv = np.array([r[3] for r in res])
    print(f"{a.setting}: {n_gen} samples in {secs:.0f}s ({secs*a.procs/n_gen:.1f} CPU-s each); BP iterations median "
          f"{np.median(iters):.0f} max {iters.max()}; not converged {notconv.mean():.3f}", flush=True)
    if a.smoke:
        sys.exit(0)
    sm = decode_many(tables)
    nb_sm = [{train_smiles_list[j] for j in row} for row in nb]
    # how far did the backward projection travel? distance to the plain average of the neighbours
    avgP = np.stack([np.mean([(X[j] + EPS) / scale[j] for j in row], axis=0) * np.mean(scale[row]) for row in nb])
    avg_sm = decode_many(avgP)
    out = dict(experiment="T0-l authors' code", commit="2b316b6afe950cb47047cacb0b28a8c81d3da37e", setting=a.setting,
               bandwidth=("Scott x spread" if bw is None else bw), k=k, eps=EPS, basis_order=ORDER_B, basis_size=int(len(G["B"])),
               n_train=int(len(X)), n_gen=n_gen, seconds=secs, procs=a.procs,
               encode=dict(iterations_median=float(np.median(z["iters"])), not_converged_share=float(z["notconv"].mean()),
                           final_kl_median=float(np.median(z["klfin"])), seconds=float(z["seconds"])),
               bp=dict(iterations_median=float(np.median(iters)), iterations_max=int(iters.max()), not_converged_share=float(notconv.mean())),
               result=score(sm, reference, train_smiles, nb_sm),
               neighbour_average_decoded=score(avg_sm, reference, train_smiles, nb_sm),
               same_molecule_as_neighbour_average=float(np.mean([x == y for x, y in zip(sm, avg_sm)])),
               mean_abs_diff_from_neighbour_average=float(np.abs(tables - avgP).mean()),
               latent_codes_shared_by_different_molecules=None,
               examples_valid=[s for s in sm if s is not None][:10],
               examples_valid_novel=[s for s in sm if s is not None and s not in reference][:10])
    json.dump(out, open(ROOT / "results" / "t0" / f"qm9_husugiyama_authors_{a.setting}.json", "w"), indent=1)
    print(json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in out["result"].items()}))
    print("neighbour average:", json.dumps({kk: round(v, 4) for kk, v in out["neighbour_average_decoded"].items()}))
    print("same molecule as neighbour average:", round(out["same_molecule_as_neighbour_average"], 4))
