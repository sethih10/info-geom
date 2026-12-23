# CLAUDE.md: Symmetric many-body models for order on crystals

This file briefs you, Claude, on a research project. Read all of it before you act.
The researcher will guide you: you propose, build, run and report; they decide direction.

- Sections 1 to 3: what the project is, who you work with, the rules.
- Sections 4 to 5: the concept and the two applications.
- Sections 6 to 8: what to build, in order, with tests.
- Sections 9 to 14: how to report, open decisions, prior art, pitfalls, reference code, glossary.

---

## 1. The project in six lines

1. **Problem.** Some predictions about a crystal break its symmetry: which spins point up, which element sits on which sublattice. Every symmetry-related answer is equally valid.
2. **Consequence.** A correct predictor outputs a *distribution* that is symmetric as a whole, while each *sample* breaks the symmetry.
3. **Model.** A network reads the crystal `C` and outputs the parameters `θ` of a low-order ("many-body") log-linear model over the discrete states of the sites.
4. **Guarantee.** Parameters are tied across symmetry-equivalent sites and pairs, so the distribution is exactly symmetric. For small cells it is normalised exactly, so the likelihood is exact.
5. **Finding.** The same machinery measures how much of an observed order is pairwise, and how much needs higher-order interactions.
6. **Origin.** The model family is "many-body approximation" from Prof. Mahito Sugiyama's group (NII Tokyo). The intended outcome is a collaboration with him and a paper for NeurIPS or ICLR.

---

## 2. Who you are working with

- A researcher in AI for Science and geometric deep learning, strong in probability and geometry, **not from computer science**.
- Explain engineering terms the first time you use them. Prefer symmetry-and-probability language.
- Give a figure or diagram with every result. Use colour consistently: one colour, one meaning, across all figures.
- Quote the governing equation and explain every symbol.
- Write in plain, measured British English. Lead with the result. Use short bullets.
- Target venues, from the researcher's notes (confirm dates before planning around them): NeurIPS 2027 (about May 2027), ICLR 2028 (about late September 2027).

---

## 3. Working rules

These come from the researcher and are not optional.

1. **Verify before claiming.** Say "not found after N searches", never "nobody has done this".
2. **Label every factual claim** in reports and notes:
   - `checked`: read on the primary page or code, or computed and reproducible.
   - `agent-reported`: reported by a search agent, not re-read.
   - `open`: not yet tested by anyone.
   Everything marked `checked` in this file was checked in the planning conversation, not by you. Re-verify it before it supports a claim in a paper.
3. **Keep one path.** Do not change the recommendation from one turn to the next. If evidence justifies a change, state the evidence, propose the change, and wait.
4. **Fix thresholds before running.** Write the decision rule in `notes/PREREG.md` before an experiment; do not edit it afterwards.
5. **Never tune on test data.** Report negative results as plainly as positive ones.
6. **Reproducibility.** Fixed seeds, pinned package versions, one command per experiment, raw results saved untouched in `results/`.
7. **Ask before**: downloads above 1 GB, bulk scraping of any website, paid or shared compute, anything that sends a message or publishes, anything hard to undo.
8. **Never invent** a citation, a number or a dataset statistic. If you cannot open a source, say so.
9. **Novelty language.** The model class is not new (section 11). Claim only the combination and the findings.

---

## 4. The concept

### 4.1 A table is a joint distribution

A non-negative table with `n` axes, scaled to sum to one, is a joint distribution over `n` discrete variables. Here the variables are the **sites**, and the value of variable `i` is the **state** of site `i` (a spin direction, or an element).

### 4.2 The many-body family

Keep interactions among at most `ℓ` variables. The two-body case:

$$\log p_\theta(s_1,\dots,s_n) = \sum_i \theta_i(s_i) + \sum_{i<j}\theta_{ij}(s_i,s_j) - \log Z(\theta)$$

- `s_i`: state of site `i`, one of `q` values.
- `θ_i`: one-body table, the preference of site `i`.
- `θ_ij`: pair table, the interaction of sites `i` and `j`.
- `Z(θ)`: normalising constant, a sum over all `q^n` joint states.

One-body means independent sites. Two-body is the Ising or Potts form. Adding terms on three sites gives the three-body family, and so on. Call the `ℓ`-body family `M_ℓ`.

### 4.3 Approximation is projection

The `ℓ`-body approximation of a distribution `P` is

$$P^{(\ell)} = \arg\min_{Q \in M_\ell} \mathrm{KL}(P \,\|\, Q).$$

- It is unique, and the problem is convex in `θ`.
- Equivalent statement: `P^(ℓ)` is the most random distribution that has the same marginals as `P` on every set of at most `ℓ` sites.
- It can be computed by iterative proportional fitting (section 13) or by gradient descent on `θ`.

### 4.4 Information by interaction order

$$\mathrm{KL}\big(P \,\|\, P^{(1)}\big) = \sum_{k=2}^{n} \mathrm{KL}\big(P^{(k)} \,\|\, P^{(k-1)}\big), \qquad P^{(n)} = P.$$

The left side is all the dependence among the sites. Term `k` on the right is the part that needs exactly `k`-body interactions (Amari 2001; Schneidman et al. 2003).

### 4.5 Symmetry

A group `G` acts on configurations: `g` permutes sites and transforms states. Write `g·s` for the result.

- **Requirement:** `p(g·s | C) = p(s | C)` for every `g` in `G`.
- **Tying rule** that enforces it:

$$\theta_{g(i)\,g(j)}(g\cdot s_i,\; g\cdot s_j) = \theta_{ij}(s_i, s_j) \quad \text{for every } g \in G,$$

  and likewise for one-body terms. `g(i)` is the site that `g` sends `i` to.
- The rule is linear in `θ`, so the tied family `M_ℓ^G` is still flat and projection onto it is still convex (derived in planning; `checked` by argument).
- **Lemma (projection keeps symmetry).** If `g·P = P` for all `g` in `G`, then `g·P^(ℓ) = P^(ℓ)`. Reason: relabelling changes neither the KL divergence nor the family `M_ℓ`, and the minimiser is unique. Numerical check in planning: invariance to `4e-17` on a four-site example; a non-symmetric control deviated by `0.12` (`checked`, computed). Whether this lemma is already in the statistics literature is `open`.
- **The state set must be closed under `G`.** If states are spin directions, every operation must map the set of allowed directions onto itself. Otherwise `g·s` is undefined.

### 4.6 The conditional model and its training

- `θ = f_φ(C)`: a graph network with weights `φ` reads the crystal and outputs the tables. If its outputs are invariant functions of each site's and each pair's environment, the tying rule holds by construction.
- **Target for one crystal:** the uniform distribution `U(O)` over the orbit `O` of the observed configuration `s_obs` under `G` (all domains).
- **Loss.** Because `p_θ` is exactly symmetric, every member of the orbit has the same probability, so

$$\mathrm{KL}\big(U(O)\,\|\,p_\theta\big) = -\log p_\theta(s_{\text{obs}} \mid C) - \log |O|.$$

  Train on `-log p_θ(s_obs | C)`. Report the excess over `log|O|`, which is zero for a perfect model.
- A perfectly ordered target pushes `θ` to infinity. Use weight decay or a temperature, and report it.

### 4.7 Three consequences to keep in mind

1. **A single pattern is trivial.** One observed configuration is a point mass, which is already a product distribution. The many-body structure appears only at the level of the orbit, or of a set of configurations.
2. **Time reversal removes odd orders for two-state spins.** If flipping every spin is a symmetry, no one-body or three-body term survives for `q = 2`. The first correction beyond pairs is four-body (derived in planning; verify numerically in M0).
3. **Soft charge neutrality is pairwise.** With `c(a)` the charge of element `a` and `m_k` the multiplicity of site `k`:

$$\lambda\Big(\sum_k m_k\, c(a_k)\Big)^2 = \lambda\sum_k m_k^2 c(a_k)^2 + 2\lambda\sum_{k<l} m_k m_l\, c(a_k)\, c(a_l).$$

   So a pair model can express it and a product of independent sites cannot (derived in planning; holds when each element has one charge state).

---

## 5. Two applications of one model

### 5.1 Magnetic order on a known crystal (lead application)

- **Given:** crystal structure and magnetic cell. **Predicted:** a spin state per magnetic site.
- **Data:** MAGNDATA, the database of experimentally determined magnetic structures. Homepage states more than 2,000 structures (`checked`); about 2,350 by late 2025 (`agent-reported`). A 2016 description reports about half collinear and about 95% with a single propagation vector (`agent-reported`).
- **Why it leads:** the symmetry-breaking story is central, site-by-site observed orders exist, and exact likelihood is feasible for small cells.
- **Size limit for exact normalisation:** `q^n` up to about `10^7`: 23 sites with two states (`2^23 = 8,388,608`), 9 sites with six (`6^9 = 10,077,696`) (`checked`, arithmetic). Start well below this on a CPU.

### 5.2 Elements on known sites (second application)

- **Given:** a structure type with its distinct sites (Wyckoff orbits), no elements. **Predicted:** which element sits on each distinct site.
- **Exactness:** about 90 elements per site gives `90^3 = 729,000` joint states for three distinct sites and `90^4 = 65,610,000` for four (`checked`, arithmetic). Exact for up to three; pseudo-likelihood or short candidate lists beyond.
- **Symmetry:** two labellings can describe the same crystal. In rock salt, swapping the two sublattices gives the same crystal. Both must get the same probability. This is the same requirement as for magnetic domains (standard crystallography; not re-checked).
- **Link between the applications:** choosing elements on a lattice is the same mathematics as choosing spins. Rock salt is an "antiferromagnet" of Na and Cl.

### 5.3 Inside a full crystal generator (later; do not start without instruction)

A diffusion or flow model produces the cell and the positions; the pair model replaces independent per-site outputs for the elements. Training by pseudo-likelihood or by exact likelihood over candidate lists; sampling by Gibbs steps. This is where the largest audience is and also the most competition.

---

## 6. Milestones

Do them in order unless the researcher reorders them. Each ends with a report (section 9).

### M0. Core library and toy tests (CPU, hours)

Build:

- `projection`: `ℓ`-body projection of a small dense distribution, by iterative proportional fitting and by gradient descent, cross-checked against each other.
- `decompose`: the terms of section 4.4.
- `symmetry`: apply a group element to a configuration and to a distribution; build an orbit; build the tied family.
- `exact`: exact `log Z`, exact likelihood and exact sampling for small `q^n`, in chunks.

Acceptance tests (values computed in planning, `checked`):

| Case | Sites × states | Target distribution | Total (bits) | Order 2 | Order 3 | Order 4 |
|---|---|---|---|---|---|---|
| Antiferromagnetic pair | 2 × 2 | up-down, down-up, half each | 1.000 | 1.000 | | |
| Néel order on a square | 4 × 2 | the two alternating patterns | 3.000 | 3.000 | 0 | 0 |
| 120° order on a triangle | 3 × 3 | the six arrangements with all three different | log2(27/6) = 2.170 | 2.170 | 0 | |
| Parity rule | 3 × 2 | the four states with an even number of ups | 1.000 | 0 | 1.000 | |
| MgCl2 on three sites | 3 × 2 | the three states with one Mg and two Cl | log2(9/4) = 1.170 | 1.170 | 0 | |
| Rock salt | 2 × 2 | Na-Cl and Cl-Na, half each | 1.000 | 1.000 | | |
| ABO3 charge rule | 2 × 3 | A in {1+,2+,3+}, B in {5+,4+,3+}, charges sum to 6 | log2(3) = 1.585 | 1.585 | | |

Further checks:

- Best independent model for MgCl2 gives neutral samples with probability `4/9` (`checked`).
- Lemma of section 4.5: for a random symmetric target on four sites, the two-body projection is symmetric to better than `1e-12`.
- Consequence 2 of section 4.7: for a flip-symmetric target with `q = 2`, order-3 information is zero.
- Note: targets with zero cells converge slowly (the planning run reached 1.168 for MgCl2 after 800 sweeps). Use a tolerance of 0.01 bits or more sweeps.

### M1. Synthetic benchmark with a hidden rule (CPU or one GPU, days)

Purpose: show the full pipeline recovers known orders before touching real data.

- Generate many small periodic lattices (chain, square, triangular, honeycomb, kagome; up to 16 sites) with site "types".
- Hidden rule: couplings `J_ij = h(type_i, type_j, distance_ij)` for a fixed random function `h` the model never sees.
- Ground truth: exact ground state by enumeration; keep instances whose ground state is unique up to symmetry (report how many are not).
- Train `f_φ` on structures only. Test on held-out lattices and held-out type combinations.
- Report: recovery rate up to symmetry, excess negative log-likelihood, and the same for the baselines of section 7.

### M2. Real data without a network (CPU, days)

This is the experiment that decides the design. Write `notes/PREREG.md` first.

1. Obtain MAGNDATA structure files. Find the permitted route for bulk access; if unclear, ask the researcher. Do not scrape aggressively.
2. Parse each entry. Record: number of magnetic sites `n` in the magnetic cell, commensurate or not, collinear or not.
3. Subset S1: commensurate, collinear, `n ≤ 20`. Map each spin to ±1 along the common axis.
4. Group acting on the magnetic cell: the symmetry operations of the same cell with moments removed (these include the extra translations of the parent lattice), each as a permutation of the magnetic sites, together with the global spin flip. (Default convention D1, section 10.)
5. Orbit `O` of the observed pattern; target `P = U(O)`.
6. Project onto the two-body and four-body families. Record the share of `KL(P ‖ P^(1))` captured at each order.
7. Report: how many entries fall in S1, the distribution of `n` and of `|O|`, a histogram of the two-body share, and the entries that lose most.

Suggested decision rule (the researcher fixes the numbers before the run):

| Outcome | Reading | Next step |
|---|---|---|
| Two-body keeps at least 95% for at least 70% of S1 | The simple model suffices | Go to M3 with pair terms only |
| An identifiable class loses much at two-body order | Higher orders matter there | Add higher-order terms or a mixture over `θ`; the class is a result in itself |
| S1 is under 30% of the database, or the mapping to ±1 distorts most entries | The discrete formulation is too narrow | Stop and discuss: candidate lists, or continuous spins |

### M3. The model on magnetic data (one GPU, weeks)

- Network: start with an invariant message-passing network on the periodic crystal graph. For two-state spins under convention D1 only invariant pair couplings `J_ij(C)` are needed, so full equivariant features are not required at first.
- Output: `log p(s | C) = Σ_{i<j} J_ij s_i s_j − log Z`, with exact `Z`.
- Splits: by chemical system or by structure type, never at random, to avoid leakage between near-identical compounds. Use cross-validation because the data are small.
- Pre-training options (`open`): the M1 synthetic data; computed magnetic structures (Zhou et al. release more than 5,000, `checked` abstract).
- Report the metrics and baselines of section 7.

### M4. Elements on known sites (one GPU, weeks)

- Data: a public structure database grouped by structure type (decision D8).
- Variables: the distinct sites of the type. States: elements (optionally element with charge state).
- Target: uniform over all labellings that give the same crystal as the observed one.
- Pair tables through element embeddings: `θ_kl(a, b) = e_a^T M_kl e_b`, with `e_a` a learned vector for element `a` and `M_kl` a small matrix from the network for the pair of sites.
- First do the no-network analysis as in M2: how much of the dependence between sites is pairwise, per structure type.
- Then train and compare with the baselines of section 7.

### M5. Support for the write-up

Figures, tables, a methods section draft, and a list of every claim with its label and source.

---

## 7. Benchmarks, baselines and metrics

| Benchmark | Data | Metrics | Baselines |
|---|---|---|---|
| B0 toy cases | Section 6, M0 table | Agreement with the table | None |
| B1 hidden rule | Synthetic lattices | Recovery up to symmetry; excess NLL (bits) | Independent sites; uniform nearest-neighbour antiferromagnet; uniform ferromagnet |
| B2 magnetic analysis | MAGNDATA subset S1 | Share of dependence at each order | None |
| B3 magnetic prediction | MAGNDATA subset S1 | Recovery up to symmetry (top-1, top-k); excess NLL (bits); calibration | Independent sites; the two uniform-coupling rules; published reference points below |
| B4 elements on sites | Structure database by type | Exact held-out likelihood; top-k recovery; share of charge-neutral samples | Independent sites; a per-site substitution model in the manner of Hautier et al.; a one-site-after-another model |

Published reference points for B3. Do not reproduce them; cite them, and re-read the sources first:

- Symmetry enumeration: candidate lists contain the experimental order for 77% (Nomoto et al.), 78% (Li et al.) and 90% (Zhou et al.) of benchmarked entries; first-principles ranking then recovers it in 76 to 83% of cases (`checked`, abstracts).
- MIT magnetic structure network (arXiv:2605.16230): deterministic predictor trained on 2,348 structures (`checked`); no generative output.

Definitions:

- **Recovery up to symmetry:** the most probable configuration lies in the orbit of the observed one.
- **Excess NLL:** `-log2 p_θ(s_obs | C) - log2 |O|`, in bits; zero is perfect.

---

## 8. Repository layout and stack

```
.
├── CLAUDE.md            this file
├── README.md            how to install and run, kept current
├── pyproject.toml       pinned dependencies
├── src/mbo/             library: projection, decompose, symmetry, exact, model, data
├── tests/               M0 acceptance tests and unit tests
├── experiments/         one script and one config per experiment
├── results/             raw outputs, tables, figures (never edited by hand)
└── notes/
    ├── LOG.md           dated decisions and what was run
    ├── PREREG.md        thresholds fixed before each experiment
    └── CLAIMS.md        every claim, its label, its source
```

Suggested stack (confirm each tool does what is needed before relying on it): Python 3.11 or later, NumPy, PyTorch, pymatgen for reading structures including magnetic ones, spglib for symmetry operations, matplotlib for figures, pytest for tests.

---

## 9. Report format after each milestone

1. **Result first**, in one or two sentences, with its number.
2. **What was run**: command, commit, seed, data version.
3. **One table and one figure.**
4. **What it means** for the design, in symmetry-and-probability terms.
5. **Claims with labels** (`checked`, `agent-reported`, `open`).
6. **What failed or surprised.**
7. **Next step**: one recommendation, and what would change it.

Keep it to one page. Put details in `notes/`.

---

## 10. Decisions for the researcher

Take the default and say so, unless the decision blocks you or the default looks wrong.

| # | Decision | Default |
|---|---|---|
| D1 | How symmetry acts on spins: spatial operations only permute sites and time reversal flips all spins (no spin-orbit coupling), or spins also rotate with the lattice (magnetic space group) | The first, on the collinear subset |
| D2 | Allowed directions for non-collinear orders | Postpone until M2 is read |
| D3 | Normalise over all `q^n` states, or over a list of symmetry-enumerated candidates (about 9 to 51 per material in the literature) | All states, small cells first |
| D4 | Keep the convex projection as an explicit step and train the network to predict projected parameters, or train end to end by likelihood | End to end; raise with Prof. Sugiyama |
| D5 | Which application leads | Magnetic order, then elements on known sites |
| D6 | Data access: MAGNDATA in bulk; API keys for structure databases | Ask before downloading |
| D7 | Compute budget | CPU for M0 to M2; ask before using a GPU |
| D8 | Database for M4 | A standard public benchmark set first; confirm its size and licence |
| D9 | A flow or diffusion model over `θ`, giving a mixture of many-body models | Only if M2 shows pair terms are not enough |

---

## 11. Prior art and the status of claims

Not new, and to be cited openly:

- **Networks that output Potts models** in protein design: TERMinator (arXiv:2204.13048), PottsMPNN, the Potts layer in Chroma's code (`checked`). The model class is also a neural conditional random field, for example GMNN (arXiv:1905.06214, `checked` abstract).
- **Symmetry breaking with equivariant conditional distributions:** Lawrence et al., ICLR 2025 (arXiv:2503.21985), including an experiment on a toy Ising lattice (`checked` abstract and poster). Also Xie and Smidt (arXiv:2402.02681) and Hendriks et al. (arXiv:2509.03340) (`checked` abstracts).
- **Many-body approximation and its use as a latent space:** Ghalamkari, Sugiyama and Kawahara, NeurIPS 2023 (arXiv:2209.15338); Hu and Sugiyama, ICLR 2026 (arXiv:2410.00718) (`checked`). Three of the four ICLR reviewers of the latter criticised its need for an ordering of features, and two named permutation-invariant data and graphs as out of reach (`checked`, review page). This project answers that criticism for crystals.
- **Log-linear models in materials:** Hautier et al. 2011 (substitution at a single site) and Fischer et al. 2006 (a truncated cumulant expansion over structure types) (`checked` abstracts and excerpts). Cluster expansion, fitted per system to computed energies (`agent-reported`).
- **Structured outputs in crystal generators:** OxiGen (arXiv:2610.08296) enforces charge neutrality by exact inference, a single global constraint (`checked` abstract). Current generators otherwise output each site separately or one site after another (`agent-reported`).
- **Magnetic order:** the MIT network above; GMMag (arXiv:2610.37222) generates crystals with signed collinear moments from computed labels (`checked` abstract).
- **A caveat for interpretation:** pair interactions inferred from observed order are not unique (Wolverton, Zunger and Schönfeld, arXiv:cond-mat/9610154, `checked` abstract). Present `θ` as a model of the distribution, not as physical exchange couplings.

Not found by the searches (all `agent-reported`, bounded searches in December 2026):

- A generative or probabilistic model of experimentally observed magnetic orders on a known crystal (49 queries).
- A crystal, alloy, framework or molecule generator whose output is an explicit pairwise distribution over sites (about 85 queries).
- An interaction-order analysis of a magnetic-structure database.

Still unsearched (`open`): symmetry-tied log-linear models and graphical models with symmetry in the statistics literature; flows or diffusion over the parameters of interacting exponential families; learned Ising models outside proteins. If the researcher asks you to search, report with the labels above.

---

## 12. Known pitfalls

- **Periodic images.** In a periodic cell, two sites interact through every image within the cutoff. The coupling between sites `i` and `j` of the magnetic cell is the sum over those images.
- **The magnetic cell is larger than the crystal cell** when the propagation vector is not zero. The translations lost in the enlargement belong to `G` and generate extra domains.
- **Infinite parameters.** Perfectly ordered targets drive `θ` to infinity; regularise and report how.
- **Leakage.** Near-identical compounds in training and test inflate every metric. Split by chemical system or structure type.
- **Degenerate ground states** in the synthetic benchmark are not symmetry copies. Count and report them separately.
- **Elements with several charge states** break the single-charge form of section 4.7; then the state must include the charge.
- **Averages are not configurations.** Databases of disordered materials record average occupancies, not site-by-site configurations (`agent-reported`). Use ordered structures only.
- **Memory.** Enumerating `q^n` states with their energies needs chunking well before the limits of section 5.

---

## 13. Reference code

The projection used for the M0 table. Replace it with a tested implementation; keep it as a cross-check.

```python
import itertools
import numpy as np

def project(P, order, sweeps=800):
    """l-body projection of a dense distribution P by iterative proportional fitting."""
    n = P.ndim
    Q = np.full(P.shape, 1.0 / P.size)
    subsets = list(itertools.combinations(range(n), order))
    for _ in range(sweeps):
        for S in subsets:
            other = tuple(i for i in range(n) if i not in S)
            mp = P.sum(axis=other, keepdims=True)
            mq = Q.sum(axis=other, keepdims=True)
            Q = Q * np.divide(mp, mq, out=np.zeros_like(mp), where=mq > 0)
    return Q

def kl_bits(P, Q):
    m = P > 0
    return float(np.sum(P[m] * np.log2(P[m] / Q[m])))

def decompose(P):
    """Total dependence and its share at each interaction order, in bits."""
    n = P.ndim
    proj = {k: project(P, k) for k in range(1, n + 1)}
    total = kl_bits(P, proj[1])
    by_order = {k: kl_bits(proj[k], proj[k - 1]) for k in range(2, n + 1)}
    return total, by_order
```

---

## 14. Glossary

- **Site:** an atomic position in the cell; here, one variable.
- **State:** the value a site takes: a spin direction or an element.
- **Configuration:** one state for every site.
- **Orbit:** all configurations obtained from one by applying every symmetry operation. For a magnet these are its domains.
- **Many-body (ℓ-body) family:** distributions whose log-probability is a sum of terms each involving at most `ℓ` sites.
- **Projection:** the closest member of a family to a given distribution, in KL divergence.
- **Tying:** forcing symmetry-related sites and pairs to share the same table.
- **Exact likelihood:** the probability of the data computed with the true normalising constant, by summing over every configuration.
- **Pseudo-likelihood:** an approximation that conditions each site on all the others, used when the exact sum is too large.
- **Baseline:** a simpler method that the new one must beat.
- **Leakage:** test examples that are too similar to training examples, which makes results look better than they are.

---

## 15. State of the work (added by Claude on 2026-12-23, at the researcher's request for a handoff)

This brief is unchanged above this line. For what has been done, what is waiting for a decision
and how the researcher wants the work reported, read `notes/HANDOFF.md` before acting.
