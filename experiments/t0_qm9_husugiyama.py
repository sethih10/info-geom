"""T0-k: the generation method of Hu and Sugiyama (arXiv:2410.00718) tried on QM9 molecules.

REIMPLEMENTED FROM THE PAPER'S DESCRIPTION; the authors' code was not used, so agreement
with their implementation is not verified. Protocol: notes/PREREG.md (T0-k).

One molecule = one positive table T[i, j, c] (9 x 9 x 5), normalised to a distribution:
  off the diagonal, channel c = bond order between heavy atoms i and j (0 none, 1, 2, 3);
  on the diagonal, channel c = element of atom i (C, N, O, F) or 4 = "no atom" (padding).
Encoding : two-body projection Q of the table (same three pairwise marginals, by iterative
           proportional fitting); latent code = the two-body theta coordinates of Q.
Sampling : kernel density model on the latent codes (a random training code plus Gaussian
           noise, bandwidth = Scott's factor times the spread of each coordinate).
Decoding : "mixed coordinates": the table whose pairwise marginals are those of the sampled
           code and whose three-body theta coordinates are the average over the k nearest
           training codes. Then the largest channel per entry gives a molecular graph.
Run: python experiments/t0_qm9_husugiyama.py      (CPU, a few minutes, seed 0)
"""
import json
import pathlib
import time
from multiprocessing import Pool

import numpy as np
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = pathlib.Path(__file__).resolve().parents[1]
N_TRAIN, N_GEN, EPS, NMAX, NC = 10000, 10000, 1e-2, 9, 5
ELS = [6, 7, 8, 9]
BT = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
ORDER = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}


def table_of(args):
    """QM9 record -> one-hot table in canonical heavy-atom order (None if RDKit rejects it)."""
    z, edges, btypes = args
    rw = Chem.RWMol()
    for a in z:
        rw.AddAtom(Chem.Atom(int(a)))
    for (i, j), b in zip(edges, btypes):
        if i < j:
            rw.AddBond(int(i), int(j), BT[b])
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
        Chem.Kekulize(mol, clearAromaticFlags=True)
        heavy = Chem.RemoveHs(mol, sanitize=False)
        rank = list(Chem.CanonicalRankAtoms(heavy, breakTies=True))
    except Exception:
        return None
    n = heavy.GetNumAtoms()
    T = np.zeros((NMAX, NMAX, NC), dtype=np.float32)
    T[:, :, 0] = 1.0
    for i in range(NMAX):
        T[i, i, :] = 0.0
        T[i, i, 4] = 1.0
    for a in heavy.GetAtoms():
        r = rank[a.GetIdx()]
        T[r, r, :] = 0.0
        T[r, r, ELS.index(a.GetAtomicNum())] = 1.0
    for b in heavy.GetBonds():
        i, j = rank[b.GetBeginAtomIdx()], rank[b.GetEndAtomIdx()]
        o = ORDER[b.GetBondType()]
        T[i, j, :] = 0.0; T[j, i, :] = 0.0
        T[i, j, o] = 1.0; T[j, i, o] = 1.0
    return T


def decode(T):
    """Table -> canonical SMILES, or None if not a valid, connected molecule."""
    diag = T[np.arange(NMAX), np.arange(NMAX), :].argmax(axis=1)
    atoms = [i for i in range(NMAX) if diag[i] < 4]
    if not atoms:
        return None
    rw = Chem.RWMol()
    idx = {}
    for i in atoms:
        idx[i] = rw.AddAtom(Chem.Atom(ELS[diag[i]]))
    for a, i in enumerate(atoms):
        for j in atoms[a + 1:]:
            o = int((T[i, j, :4] + T[j, i, :4]).argmax())
            if o > 0:
                rw.AddBond(idx[i], idx[j], BT[o - 1])
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    if len(Chem.GetMolFrags(mol)) != 1:
        return None
    return Chem.MolToSmiles(mol)


def decode_many(tables):
    return [decode(t) for t in tables]


def normalise(T):
    P = T.astype(np.float64) + EPS
    return P / P.sum(axis=(1, 2, 3), keepdims=True)


def ipf_pairs(target, start, sweeps=300, tol=1e-12):
    """Rescale `start` until its three pairwise marginals equal those of `target` (batched)."""
    R = start / start.sum(axis=(1, 2, 3), keepdims=True)
    margs = [target.sum(axis=ax, keepdims=True) for ax in (3, 2, 1)]
    for _ in range(sweeps):
        worst = 0.0
        for ax, mp in zip((3, 2, 1), margs):
            mq = R.sum(axis=ax, keepdims=True)
            worst = max(worst, float(np.abs(mp - mq).max()))
            R = R * (mp / mq)
        if worst < tol:
            break
    return R, worst


def theta_low(Q):
    """Two-body theta coordinates (reference index 0 in every axis): 148 numbers per table."""
    L = np.log(Q)
    o = L[:, :1, :1, :1]
    a = L[:, 1:, :1, :1] - o; b = L[:, :1, 1:, :1] - o; g = L[:, :1, :1, 1:] - o
    A = L[:, 1:, 1:, :1] - L[:, 1:, :1, :1] - L[:, :1, 1:, :1] + o
    B = L[:, 1:, :1, 1:] - L[:, 1:, :1, :1] - L[:, :1, :1, 1:] + o
    C = L[:, :1, 1:, 1:] - L[:, :1, 1:, :1] - L[:, :1, :1, 1:] + o
    n = Q.shape[0]
    return np.concatenate([x.reshape(n, -1) for x in (a, b, g, A, B, C)], axis=1)


def from_theta_low(W):
    """Inverse of theta_low: the two-body distribution with these coordinates."""
    n = W.shape[0]
    L = np.zeros((n, NMAX, NMAX, NC))
    sizes = [8, 8, 4, 64, 32, 32]
    parts = np.split(W, np.cumsum(sizes)[:-1], axis=1)
    L[:, 1:, :, :] += parts[0].reshape(n, 8, 1, 1)
    L[:, :, 1:, :] += parts[1].reshape(n, 1, 8, 1)
    L[:, :, :, 1:] += parts[2].reshape(n, 1, 1, 4)
    L[:, 1:, 1:, :] += parts[3].reshape(n, 8, 8, 1)
    L[:, 1:, :, 1:] += parts[4].reshape(n, 8, 1, 4)
    L[:, :, 1:, 1:] += parts[5].reshape(n, 1, 8, 4)
    L -= L.max(axis=(1, 2, 3), keepdims=True)
    Q = np.exp(L)
    return Q / Q.sum(axis=(1, 2, 3), keepdims=True)


def theta_high(P):
    """Three-body theta coordinates: third-order mixed difference of log P (8 x 8 x 4)."""
    L = np.log(P)
    return (L[:, 1:, 1:, 1:] - L[:, 1:, 1:, :1] - L[:, 1:, :1, 1:] - L[:, :1, 1:, 1:]
            + L[:, 1:, :1, :1] + L[:, :1, 1:, :1] + L[:, :1, :1, 1:] - L[:, :1, :1, :1])


def backward(W_new, lat, TH, k):
    """Mixed-coordinate decoding: pairwise marginals from the code, three-body theta from the
    k nearest training codes. Returns the tables and the neighbour indices."""
    d2 = (W_new ** 2).sum(1)[:, None] - 2 * W_new @ lat.T + (lat ** 2).sum(1)[None, :]
    nb = np.argsort(d2, axis=1)[:, :k]
    H = np.zeros((len(W_new), NMAX, NMAX, NC))
    H[:, 1:, 1:, 1:] = TH[nb].mean(axis=1)
    H -= H.max(axis=(1, 2, 3), keepdims=True)
    R, worst = ipf_pairs(from_theta_low(W_new), np.exp(H))
    return R, nb, worst


def score(smiles, reference, train_smiles=None, nb_smiles=None):
    valid = [s for s in smiles if s is not None]
    uniq = set(valid)
    out = dict(n=len(smiles), valid=len(valid) / len(smiles),
               unique_of_valid=len(uniq) / max(len(valid), 1),
               novel_of_unique=sum(s not in reference for s in uniq) / max(len(uniq), 1),
               valid_unique_novel=sum(s not in reference for s in uniq) / len(smiles))
    if train_smiles is not None:
        out["copy_of_training_molecule"] = sum(s in train_smiles for s in valid) / len(smiles)
    if nb_smiles is not None:
        out["copy_of_a_neighbour"] = sum(s is not None and s in nb for s, nb in zip(smiles, nb_smiles)) / len(smiles)
    return out


if __name__ == "__main__":
    from torch_geometric.datasets import QM9
    t0 = time.time()
    rng = np.random.default_rng(0)
    ds = QM9(str(ROOT / "data" / "qm9"))
    prep = torch.load(ROOT / "data" / "qm9_prep.pt", weights_only=False)
    jobs = [(d.z.tolist(), d.edge_index.t().tolist(), d.edge_attr.argmax(1).tolist()) for d in ds]
    with Pool(8) as pool:
        tables = pool.map(table_of, jobs, chunksize=500)
        ok = [i for i, t in enumerate(tables) if t is not None]
        all_smiles = pool.map(decode, [tables[i] for i in ok], chunksize=500)
    reference = {s for s in all_smiles if s is not None}
    print(f"QM9 molecules {len(tables)}, tables built {len(ok)}, decoded back to a valid molecule "
          f"{sum(s is not None for s in all_smiles)}, distinct reference SMILES {len(reference)}  ({time.time()-t0:.0f}s)", flush=True)

    train_ids = [i for i in ok if prep[i]["split"] == "train"]
    pick = rng.choice(train_ids, size=N_TRAIN, replace=False)
    X = np.stack([tables[i] for i in pick])
    P = normalise(X)
    train_smiles_list = decode_many(X)
    train_smiles = {s for s in train_smiles_list if s is not None}

    Q, mism = ipf_pairs(P, np.ones_like(P))
    lat = theta_low(Q)
    TH = theta_high(P)
    print(f"two-body projection: worst pairwise-marginal mismatch {mism:.1e}; latent dimension {lat.shape[1]}", flush=True)

    out = dict(params=dict(N_TRAIN=N_TRAIN, N_GEN=N_GEN, EPS=EPS, seed=0), runs={}, sanity={}, reference={})
    out["sanity"]["pairwise_marginal_mismatch"] = mism
    out["sanity"]["tables_built"] = len(ok)
    out["sanity"]["qm9_decoded_valid_share"] = sum(s is not None for s in all_smiles) / len(tables)

    # sanity 1: mixed coordinates are exact. A training table decoded from its own code and its
    # own three-body coordinates must come back unchanged.
    sub = np.arange(1000)
    H = np.zeros_like(P[sub]); H[:, 1:, 1:, 1:] = TH[sub]; H -= H.max(axis=(1, 2, 3), keepdims=True)
    R0, _ = ipf_pairs(from_theta_low(lat[sub]), np.exp(H))
    out["sanity"]["own_code_own_threebody_max_abs_error"] = float(np.abs(R0 - P[sub]).max())
    out["sanity"]["own_code_own_threebody_same_molecule"] = float(np.mean([a == b for a, b in zip(decode_many(R0), [train_smiles_list[i] for i in sub])]))
    # sanity 2: is the two-body code injective? Distance from each training code to the nearest
    # code of a DIFFERENT training molecule.
    d2 = (lat ** 2).sum(1)[:, None] - 2 * lat @ lat.T + (lat ** 2).sum(1)[None, :]
    same = np.array(train_smiles_list, dtype=object)[:, None] == np.array(train_smiles_list, dtype=object)[None, :]
    d2[same] = np.inf
    nearest_other = np.sqrt(np.maximum(d2.min(axis=1), 0))
    out["sanity"]["share_with_identical_code_of_another_molecule"] = float(np.mean(nearest_other < 1e-6))
    out["sanity"]["median_distance_to_nearest_other_code"] = float(np.median(nearest_other))
    # sanity 3: decode a training code with its k nearest training codes (itself included)
    R1, _, _ = backward(lat[sub], lat, TH, 1)
    out["sanity"]["k1_same_molecule"] = float(np.mean([a == b for a, b in zip(decode_many(R1), [train_smiles_list[i] for i in sub])]))
    R5, _, _ = backward(lat[sub], lat, TH, 5)
    out["sanity"]["k5_same_molecule"] = float(np.mean([a == b for a, b in zip(decode_many(R5), [train_smiles_list[i] for i in sub])]))
    out["sanity"]["k5_valid"] = float(np.mean([a is not None for a in decode_many(R5)]))
    print("sanity", out["sanity"], flush=True)

    # references under the same decoder
    out["reference"]["training tables decoded"] = score(train_smiles_list, set())
    i1, i2 = rng.integers(0, N_TRAIN, N_GEN), rng.integers(0, N_TRAIN, N_GEN)
    w = rng.random(N_GEN)[:, None, None, None]
    out["reference"]["mixing two training tables"] = score(decode_many(w * P[i1] + (1 - w) * P[i2]), reference, train_smiles)
    scott_x = N_TRAIN ** (-1.0 / (P[0].size + 4))
    noise = rng.standard_normal((N_GEN,) + P.shape[1:]) * (scott_x * P.std(axis=0))[None]
    out["reference"]["kernel density in data space"] = score(decode_many(P[rng.integers(0, N_TRAIN, N_GEN)] + noise), reference, train_smiles)
    for k_, v in out["reference"].items():
        print(k_, {a: round(b, 4) for a, b in v.items()}, flush=True)

    # the method: kernel density sampling in the latent space, backward projection
    scott = N_TRAIN ** (-1.0 / (lat.shape[1] + 4))
    sd = lat.std(axis=0)
    examples = []
    for scale, k in [(1.0, 5), (0.3, 5), (0.1, 5), (0.3, 1), (0.3, 20), (0.0, 5)]:
        r = np.random.default_rng(1)
        base = r.integers(0, N_TRAIN, N_GEN)
        Wn = lat[base] + r.standard_normal((N_GEN, lat.shape[1])) * (scale * scott * sd)[None]
        R, nb, worst = backward(Wn, lat, TH, k)
        sm = decode_many(R)
        nb_sm = [{train_smiles_list[j] for j in row} for row in nb]
        name = f"bandwidth {scale} x Scott, k = {k}"
        out["runs"][name] = dict(score(sm, reference, train_smiles, nb_sm), ipf_mismatch=worst, scott_factor=scott)
        print(name, {a: round(b, 4) for a, b in out["runs"][name].items()}, flush=True)
        if (scale, k) == (1.0, 5):
            examples = [s for s in sm if s is not None and s not in reference][:10]
            out["examples_valid_novel_primary"] = examples
            out["examples_valid_primary"] = [s for s in sm if s is not None][:10]
    out["seconds"] = time.time() - t0
    json.dump(out, open(ROOT / "results" / "t0" / "qm9_husugiyama.json", "w"), indent=1)
    print("examples", examples, "seconds", round(out["seconds"]))
