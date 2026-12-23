# PREREG: decision rules fixed before each run

Entries are appended, never edited after the run they govern.

## 2026-12-21, trial run T0 (feasibility), written before any code was run

Scope: a feasibility trial, not milestones M1 to M3. Nothing here decides the design.

### T0-a. M0 acceptance table (CLAUDE.md section 6)
- Pass: every entry of the seven-row table reproduced within 0.01 bits, by two independent
  methods (iterative proportional fitting; gradient method on the dual).
- Pass: MgCl2 best independent model gives neutral samples with probability 4/9 (within 1e-9).
- Pass: lemma of section 4.5, random symmetric target on four sites, projection symmetric
  to better than 1e-12 (gradient method tolerance permitting; report the number reached).
- Pass: flip-symmetric target with q = 2 has order-3 information below 1e-6 bits.

### T0-b. Controls on the interaction-order measure (not in the brief; added by Claude)
Question: is "share of dependence captured at two-body order" informative for a target that
is uniform on the orbit of one +/-1 pattern, or is it fixed by the size of the orbit?
Predictions written before running:
- P1. For ANY pattern s on n sites, the pair {s, -s} is the exact ground-state set of the
  pairwise model J_ij = s_i s_j (Mattis model). So if the orbit is {s, -s}, the two-body
  share is 100% whatever the crystal. Expected: 100% of random patterns.
- P2. If the cut polytope is 3-neighbourly (recalled from Deza and Laurent; status `open`
  until re-read), any set of up to three patterns with their flips is the exact ground-state
  set of some pairwise model. Expected: 100% for 1, 2, 3 patterns; below 100% from 4 on.
- Reading: if P1 and P2 hold, the two-body share of M2 is decided by the orbit size
  (number of domains in the chosen cell) for all entries with at most 6 orbit members, and
  the M2 decision rule "two-body keeps 95% for 70% of S1" can be met without any physics.

### T0-c. MAGNDATA probe
- At most 60 entries, one request every 3 seconds, generic client name, no bulk download.
- Entry identifiers chosen before looking at any file: the first 30 entries of class 0
  (0.1 to 0.30) and the first 30 of class 1 (1.1 to 1.30).
- Purpose: does the file route work, does the parser work, what fraction falls in S1,
  what is the distribution of orbit sizes. These 60 entries are logged so the researcher
  can exclude them from M2 proper if wished.
- The probe does NOT evaluate the M2 decision rule; the researcher has not fixed its numbers.

## 2026-12-21, addition T0-d, written after T0-b finished and before the probe analysis was run
(Seen so far from the probe: a dry run of the parser on entries 0.1 to 0.10 only.)
Exploratory, no thresholds, reported whatever they show:
- Null model per entry: 200 random +/-1 patterns on the same cell with the same number of
  up spins as the observed one (seed 0); fraction whose orbit is exactly pairwise. Compares
  observed orders with possible orders on the same cell.
- Baselines of section 7 on the probe's S1: uniform nearest-neighbour antiferromagnet
  (coupling on all magnetic pairs within 5% of the shortest magnetic distance) and uniform
  ferromagnet. "Recovered" = the baseline's ground-state set equals the observed orbit;
  "contained" = the observed orbit is among the baseline's ground states.
- Fewest nearest shells of tied pair couplings for which the observed orbit is the exact
  ground-state set.

## 2026-12-21, addition T0-e (researcher asked mid-run to explore the generation route)
Written before any model was fitted. Seen so far: counts of structure types in MP-20 only.
Question: on a standard generation benchmark, do the elements on the distinct sites of a
structure type depend on each other in a way a pairwise model captures and independent
per-site outputs miss? No network reads the structure here; each structure type has its
own parameters (the analogue of "M2 without a network" for milestone M4).
- Data: MP-20 (CDVAE split files, 45,229 structures). Structure type = (space group,
  Wyckoff letters with multiplicities) from spglib at symprec 0.1. Subset: types with
  exactly three distinct sites, all Wyckoff letters different, at least 50 structures.
- Two labellings, both reported: V1 letters as spglib gives them; V2 sites of equal
  multiplicity sorted by atomic number (removes every possible relabelling ambiguity, and
  some real site information).
- Models, same one-body terms and same 16-dimensional element embeddings:
  independent sites; pairwise with exact normalisation over 89^3 states; one site after
  another with bilinear terms; one site after another with a small network for site three.
- Split: the benchmark's own train/val/test. Validation picks weight decay from
  {1e-4, 1e-3, 1e-2} and the stopping step. Test is evaluated once per model.
- Metric: negative log-likelihood in bits per compound on test compounds whose
  (type, elements) is not in train. Secondary: share of 1,000 samples per model that admit
  a charge-balanced assignment of common oxidation states (pymatgen), against the data.
- Prediction: pairwise beats independent under both labellings. No prediction for the
  pairwise versus one-after-another comparison. No threshold; nothing is tuned on test.

## 2026-12-21, addition T0-f (researcher asked: can the technique generate materials?)
Written before running. The T0-e models are refitted for V1 with the weight decay already
selected on validation (models were not saved; a refit differs slightly in its random start,
so its test likelihood is reported again). Nothing is tuned. This looks at the held-out
compounds a second time, for a new metric only.
- For each structure type, rank every element assignment (89^3) that is NOT in train by model
  probability. Precision at k = share of the top k that are real held-out compounds (novel
  validation or test compounds of MP-20). k = 10 and 100 per type, pooled over the 32 types.
- Also: total probability a model puts on held-out compounds and on training compounds.
- Held-out MP-20 is only part of what exists, so precision is a lower bound.
- Prediction: pairwise above independent. No threshold.

## 2026-12-21, addition T0-g: QM9 (researcher: "do measurement than argument"; GPUs allowed)
Written before any QM9 quantity was computed (seen: the size of the dataset only).
In report T0 I called QM9 a poor fit on three arguments. They are now tested.
Data: QM9 as distributed by PyTorch Geometric (130,831 molecules, pre-processed version).
Skeleton = graph of the heavy atoms (C, N, O, F) with bonds but without bond orders or
elements; it plays the role of the structure type. Split: by skeleton, 80/10/10, seed 0, so
no test skeleton is seen in training. Duplicates with the same skeleton and the same elements
are merged.

Q1. Symmetry to break. For each molecule: |Aut(skeleton)|, |Aut(skeleton with elements)|,
    orbit size = their ratio = number of equivalent ways to place the same elements.
    My earlier argument predicts: orbit size 1 for the large majority.
    Secondary: share of molecules whose 3D point group is not trivial.
Q2. Elements given geometry. A per-atom predictor sees only 3D positions (all atoms, hydrogens
    included, no elements). Metric: held-out negative log-likelihood in bits per molecule and
    share of molecules with every atom right. This likelihood is an upper bound on what any
    joint model could gain over independent outputs, given geometry.
    My earlier argument predicts: below 1 bit per molecule.
Q3. Elements given the skeleton only (the like-for-like analogue of the MP-20 pilot, now with a
    network reading the structure). Same graph network for all models:
    (a) independent per-atom outputs; (b) pairwise model, parameters from the network, tied by
    construction, exact normalisation over 4^n states (n <= 9); (c) one atom after another.
    Metrics on test skeletons: bits per molecule; the same split by orbit size 1 versus above
    1; recovery up to symmetry (most probable assignment lies in the orbit of the observed
    one); share of one sample per test molecule that respects valence (skeleton degree at most
    4, 3, 2, 1 for C, N, O, F) and that is a real QM9 molecule.
    Prediction: (b) beats (a), most where the orbit size is above 1, because an equivariant
    independent model must give symmetric atoms identical marginals. No threshold.
Hyperparameters are chosen on validation skeletons only; test is evaluated once per model.

## 2026-12-21, addition T0-h: learning-free many-body approximation as a materials generator
Written before running. Question from the researcher: can we generate materials "like the
pseudo-nonlinear data augmentation paper" (Hu and Sugiyama), i.e. with projections only and
no trained network?
- Object: for each of the 32 MP-20 structure types of T0-e (labelling V1), the 89x89x89 table
  of training compounds, normalised to a distribution P.
- Generator: the two-body projection of the smoothed table (1-lam) P + lam P1, where P1 is the
  closed-form independent model of the baseline check. Computed by iterative proportional
  fitting, no gradient training, no embeddings. lam from {0.05, 0.1, 0.2, 0.3, 0.5, 0.7}
  chosen on validation.
- Metrics, as in T0-e and T0-f: test bits per compound; precision at 10 and 100 among unseen
  assignments.
- Prediction: better than independent, worse than the embedding model (no sharing of
  information between chemically similar elements).

## 2026-12-21, addition T0-i: GEOM-Drugs (researcher: "then do it with it")
Written before any GEOM-Drugs file was fetched or read.
Scope: the skeleton measurements of T0-g (Q1 and Q3) at drug scale. Not a 3D generation
benchmark entry, and not Q2 (elements from geometry), which needs the conformer files.
Data: the GEOM-Drugs molecule list (about 300,000 molecules) from the smallest permitted
source; a download above 1 GB is not started without asking the researcher. Skeleton = heavy
atoms and bonds, no bond orders, no charges, no elements. States = every heavy element seen in
training. Duplicates with the same skeleton and elements are merged. Split by skeleton hash,
80/10/10, seed 0.
Q1. Share of molecules whose element assignment breaks a symmetry of the skeleton (orbit size
    above 1). Automorphism counts may be capped; report the cap.
Q3. Same graph network for all models:
    (a) independent per-atom outputs;
    (b) pairwise, pair tables on bonded pairs only, parameters from the network and tied by
        construction. Exact enumeration is impossible here, so: trained by pseudo-likelihood
        (each atom given its bonded neighbours), and evaluated by the EXACT likelihood, with
        the normalising constant computed by variable elimination on the molecular graph.
        If training on the exact likelihood is feasible in the time available, report it too.
    (c) one atom after another, exact likelihood by the chain rule.
    Metrics on test: bits per molecule and per heavy atom; the same for orbit size 1 and above
    1; share of one sample per test molecule that respects a simple valence rule, with the
    data's own share under the same rule for reference.
    Prediction: (b) beats (a). No prediction for (b) against (c): with pair terms on bonds
    only, (b) is a weaker model than the all-pairs version used on QM9.
Hyperparameters on validation only; test evaluated once per model.

## 2026-12-21, additions T0-j and T0-k (researcher: "we can try if his theoretical framework is good?")
Written before running either.

T0-j. Many-body approximation by interaction order, on materials.
- Object: the 4-axis table X[type, A, B, C] of MP-20 training compounds (32 types of T0-e,
  labelling V1; 89 elements per site), normalised to a distribution.
- Families, each fitted by iterative proportional fitting on the smoothed table
  (1-lam) X + lam X0, X0 = closed-form independent model, lam from {0.3, 0.5, 0.7, 0.9} on
  validation: (A) type-site pairs only {tA, tB, tC} (the independent baseline);
  (B) all two-body terms {tA, tB, tC, AB, AC, BC}; (C) {tAB, tAC, tBC} (as T0-h);
  (D) all three-body terms {tAB, tAC, tBC, ABC}.
- Metric: held-out bits per compound of p(A, B, C | type), as in T0-e.
- Prediction: C and D beat A. B is uncertain: element-pair terms shared across structure
  types assume that "site A" means the same thing in every type, which it does not.

T0-k. The generation method of Hu and Sugiyama (arXiv:2410.00718) on molecules.
- Data: 10,000 random QM9 training molecules (seed 0); each molecule as a positive table
  T[i, j, c] over heavy atoms i, j (at most 9, canonical order) and channel c (bond type off
  the diagonal, element on the diagonal), normalised.
- Method as in the paper and its public code: projection onto the two-body family as the
  latent code; kernel density sampling of latents; backward projection with k nearest
  neighbours; decoding by the largest channel per entry. 10,000 generated molecules.
- Metrics: valid (parses, valences respected, connected), unique, novel against all of QM9.
  References under the same decoding: the data themselves; mixing two training tables in data
  space; a kernel density model in data space.
- Prediction (mine): validity well below the references used in the literature (above 90%),
  because the method needs an atom ordering and returns continuous tables. No threshold.

## 2026-12-22, addition T0-l: the authors' own code for T0-k (researcher: "which permission, run it?")
Written before the authors' repository was cloned or read.
- Purpose: T0-k was a reimplementation from the paper. Repeat it with the public code of Hu
  and Sugiyama (github.com/sleepymalc/Pseudo-Nonlinear), to see whether the low validity is a
  property of the method or of my reimplementation.
- The code is read before anything in it is run. Only its projection, sampling and backward
  projection routines are used; no install script, no notebook run blindly. Commit hash
  recorded. Changes forced by the data shape or the environment are listed in LOG.md.
- Data, table encoding, decoding rule, metrics, seed and sample counts: exactly those of T0-k
  (10,000 training tables of 9 x 9 x 5, 10,000 generated, valid / unique / novel).
- Settings: the authors' defaults for bandwidth and number of neighbours as found in their
  code for their own experiments, as the primary result. If their defaults differ from
  T0-k's (Scott bandwidth, k = 5), both are reported.
- If their code cannot handle a 3-mode table of this shape, or the run does not fit in the
  available time, that is reported as such and T0-k stands as it is.
- Decision rule: "the reimplementation is faithful" if validity at the primary setting is
  within a factor of 2 of T0-k at the matching setting. "The reimplementation undersold the
  method" if the authors' code reaches validity above 50% at any of its default settings.
- Prediction (mine): the same qualitative result, validity far below 50%, because the cause
  found in T0-k (71% of molecules share a two-body code) does not depend on the code.

### T0-l, settings fixed after reading the authors' code and before running any of it (2026-12-22)
Commit read: 2b316b6afe950cb47047cacb0b28a8c81d3da37e (files `ld.py`, `utils.py`, notebooks).
- Functions used unmodified: `ld.default_B`, `ld.LD`, `ld.get_eta`, `ld.kNN`, `ld.BP`,
  `utils.vectorize_tensor`, `utils.reconstruct_tensor`; scikit-learn `KernelDensity` as in
  their notebooks. The calling sequence copies their `MNIST/main.ipynb`.
- Primary setting = the values of their main MNIST notebook: bandwidth 0.05, k = 8,
  eps = 1e-5, 1000 iterations, learning rate 0.1, nearest neighbours by their default (KL).
  Basis: two-body, `default_B((9, 9, 5), 2)`, as in T0-k (their notebooks use order 1, 2 or 5
  depending on the data set).
- Secondary settings: k = 3 and k = 2 (their speech and tabular notebooks), bandwidth 0.05;
  and T0-k's primary setting through their code (noise = Scott factor times the spread of
  each coordinate, k = 5), for the "faithful reimplementation" comparison.
- Forced changes: `gpu=False` (CuPy is not installed here); the neighbours' tables are passed
  as one array instead of a list (their CPU path reads `.shape`); their printed messages are
  silenced. No line of their files is edited.
- Sample counts: 10,000 training tables as in T0-k. Generated: 10,000 per setting if the run
  time allows, otherwise fewer; the number is fixed from a timing test on five samples,
  before any validity number is seen.
- Observation from reading `ld.BP` (`checked`, lines 541 to 659): the update moves every
  coordinate towards the average eta of the neighbours, and the argument `B` enters only the
  unused 'mse' stopping test. Its fixed point is therefore the plain average of the
  neighbours' tables; the sampled code only sets the starting point, and the stopping rule
  decides how far the result travels. This differs from the mixed-coordinate decoder I built
  for T0-k from the paper's text. Reported whatever the outcome.

## 2026-12-22, T1: two routes on one task (researcher: "go for the both and let's check who is right or better")
Written before any model of T1 was trained. Seen so far: the counts printed by
`experiments/t1_mp20_task.py` (records, types, orbit sizes), nothing else.

### Common task (both routes)
- Predict the elements on the distinct sites of a structure type: p(elements | type).
  A type = space group number plus, for each distinct site (Wyckoff orbit), its letter and
  multiplicity. No geometry (no cell, no positions) is given to any model.
- Data: `data/mp20_task.json`: every MP-20 structure with at most four distinct sites
  (29,446 of 45,229 = 65.1%; 1,749 types; 89 elements). MP-20's own train/val/test split.
- Primary scope: at most three distinct sites (4,031 test structures, 4,005 of them not in
  training), where all 89^n assignments are summed exactly. Four-site structures: secondary,
  only if exact normalisation fits the time; reported separately if run.
- Symmetry handled: sites of a type with the same letter and multiplicity are interchangeable.
  The target is the orbit of the observed assignment under their permutations.
  NOT handled: equivalent settings of the same crystal (origin shifts, such as the two
  sublattices of rock salt). Stated as a limitation; it applies to every model alike.
- Score (lower is better): orbit-level bits per compound,
      -log2 sum_{s' in orbit(s)} p(s' | type),
  on test compounds whose orbit is not in training ("novel"). Also reported: all test; by
  number of sites; orbit size 1 against above 1; types unseen in training.
- Second score: precision at 10 and at 100. For each of the 41 types with at most three sites
  and at least 50 training structures: rank all orbit-distinct assignments not in training by
  orbit probability; precision = share of the top k that are novel validation or test
  compounds of that type; pooled over the 41 types. Held-out MP-20 is incomplete, so this is
  a lower bound.
- Hyperparameters on validation only. Test evaluated once per final model. Seed 0 for the
  main run; the final setting of each model is rerun with seeds 1 and 2 if time allows, and
  the spread reported.
- Every route writes its per-compound test scores (same order as the task file) to
  `results/t1/`, so that paired differences between routes are computed by Claude, not by
  the agents.

### T1-A: pairwise on the sites, against a properly tuned one-after-another model
One network reads the type (embeddings of space group, letter, multiplicity; a small
permutation-equivariant network over the sites) and is shared by all types. Three heads:
 (a) independent sites;
 (b) pairwise: one-body and pair tables through shared element embeddings,
     theta_kl(a, b) = e_a^T M_kl e_b, exact log Z over 89^n, trained on the exact likelihood.
     Interchangeable sites get identical tables by construction;
 (c) one site after another (autoregressive), exact by the chain rule. Two variants, the
     better on validation is "the" baseline: sites in canonical order (interchangeable sites
     sorted by atomic number, so the whole orbit probability sits on one member), or
     interchangeable sites in random order during training, scored by the sum over the orbit.
Tuning budget: the same number of settings for (b) and (c), at least 12 each, covering width,
depth, dropout, weight decay and learning rate; (c) may also vary its conditioning network.
(c) must be run to convergence (validation no longer improving), and this is to be shown.

Decision rule. d = score(c) - score(b), paired over novel test compounds with at most three
sites, se its standard error.
- "Pairwise wins" if d >= +0.2 bits and d - 2 se > 0.
- "One-after-another wins" if d <= -0.2 bits and d + 2 se < 0.
- Otherwise "tie": accuracy is then not a claim the paper can make.
Prediction (mine): a tie, |d| < 0.3 bits. The pilot's lead of 0.54 bits came with separate
parameters per type and a lightly tuned baseline.

### T1-B: many-body approximation on a learned latent space (the researcher's proposal)
Stage 1, autoencoder. Encoder: (type, elements) -> K binary latent variables. Decoder:
(latent bits, type) -> one element distribution per site, independent given the bits. The
decoder may use the canonical order of interchangeable sites. K from {8, 12, 16}, chosen on
validation by the final score.
Stage 2, model of the codes, p(bits | type), parameters from a network reading the type,
exact log Z over 2^K: (i) independent bits; (ii) two-body; (iii) two- and three-body;
(iv) reference: one bit after another (autoregressive), as the flexible alternative.
Also the learning-free version: (i) to (iii) fitted to the pooled table of training codes,
without the type, by exact projection.
Model: p(s | type) = sum over all 2^K codes of p(bits | type) * prod_i p(s_i | bits, type),
summed exactly, so the score above is exact for this route too.
Secondary, if time allows: the two-body version trained end to end on this exact marginal
likelihood (not the researcher's two-stage design; labelled as such).
Interpretability, fixed now so that it cannot be chosen afterwards:
- I1: held-out bits per code (validation codes) at orders one, two and three, pooled table;
  share of the gain from order one to order three that order two already gives.
- I2: for each latent bit, the largest normalised mutual information (mutual information
  divided by the entropy of the bit) with a fixed list of plain descriptors of the compound:
  contains O; contains a halogen; contains S, Se or Te; contains a transition metal; contains
  a lanthanide or actinide; contains an alkali or alkaline-earth metal; contains H; number of
  distinct elements above two; crystal system (seven classes). A bit is called "readable" if
  that value is at least 0.3. Reported: number of readable bits out of K, on test compounds.
- Predictions (mine): route B scores worse than route A's pairwise model (the decoder is
  independent given a short code); two-body captures most of the structure of the codes;
  fewer than half of the bits are readable.

### Who is better
- Route A's model is (b). Route B's model is the best two-stage model among (ii) and (iii),
  chosen on validation. D = score(B) - score(A), paired, novel test compounds, at most three
  sites. Same thresholds: |D| >= 0.2 bits and two standard errors. Precision at 10 is
  reported beside it and does not decide.
- Both are also compared with the tuned one-after-another model on the sites, (c).
- Whatever the outcome, route B's readability figures (I1, I2) are reported as they are.

## 2026-12-23, T2-0: disorder probe (researcher: "Go for it"; and "can we apply this [Ghalamkari et al. 2023] in our case?")
Written before any energy was read or computed. Seen so far: the BA10-18 column layout, structure
counts and names (no energies); two of three literature reports (no result of ours); the full
text of Ghalamkari, Sugiyama and Kawahara (NeurIPS 2023), attached by the researcher.

### Data and target
- Energies: BA10-18 (Nyshadham et al.; ColabFit DS_lifzo8zpa76m_0, Hugging Face copy at revision
  1219da54; CC-BY-4.0): DFT (PBE) total energies of every unrelaxed decoration of fcc, bcc and
  hcp cells with up to 8 atoms for ten binary alloys (AgCu, AlFe, AlMg, AlNi, AlTi, CoNi, CuFe,
  CuNi, FeV, NbNi). 30 system-lattices.
- Cells: 8 sites. fcc and bcc: 2x2x2 primitive supercell; hcp: 2x2x1 of the two-atom cell. Every
  one of the 2^8 = 256 decorations is matched to a data set structure (species-aware structure
  matching after reduction to the primitive cell). A system-lattice is dropped if any decoration
  has no match or two inequivalent decorations match the same entry; drops are reported.
- Group G: space-group operations of the undecorated supercell, as site permutations (includes
  the supercell translations). No exchange of the two elements.
- Formation energy of decoration s: E_f(s) = E(s) - n_A(s) e_A - n_B(s) e_B, with e_X the energy
  per atom of pure X on the same lattice in the data set.
- Target: P_T(s) = exp(-E_f(s) / k_B T) / Z over all 256 decorations.
- Temperature: primary T* per system-lattice, defined by entropy H(P_T*) = n/2 = 4 bits (found by
  bisection). Secondary: T = 1000 K. No other temperature is reported as a result.

### Part D: how much of the dependence is pairwise (DFT)
- P^(l), l = 1..4: projection onto the symmetric l-body family (features: G-orbit sums of
  products of up to l site variables in +-1 coding), by convex minimisation in float64; checked
  against `mbo.projection.project_ipf` on three system-lattices (agreement 1e-4 bits).
- D1 = KL(P || P^(1)) in bits; share_l = 1 - KL(P || P^(l)) / D1. Also: share of the model with
  one-body terms plus the nearest-neighbour pair orbit only.
- System-lattices with D1 < 0.05 bits are counted as "no dependence" and left out of the shares.
- Outcome A, "pair terms suffice": share_2 >= 0.95 in at least 70% of system-lattices (the
  brief's M2 numbers). Outcome B otherwise; then report whether share_4 >= 0.95 in at least 70%
  and which systems lose most. Outcome C, "one coupling is enough" (a thin finding): the
  nearest-neighbour-only share >= 0.95 in at least 70%. "No finding": the interquartile range of
  share_2 across system-lattices is below 0.02.
- My predictions: median share_2 between 0.85 and 0.97; outcome A fails; share_4 >= 0.95 in at
  least 70%; outcome C fails.

### Part C: filling in missing arrangements (Algorithm 1 of Ghalamkari et al., "LBTC")
- Per system-lattice, at T*: hide half of the G-orbits of decorations (whole orbits; 10 seeded
  random masks; the two pure crystals are always kept). Unnormalised Boltzmann weights
  w(s) = exp(-E_f(s) / k_B T*) are known on the rest.
- (L) LBTC with the symmetric two-body family: alternate "keep observed weights, fill hidden ones
  from the model" and "project onto the family", until the relative change is below 1e-5.
- (S) least-squares cluster expansion with the same features: regress E_f of the observed orbit
  representatives (one row per orbit), predict the hidden ones, w = exp(-E/kT*).
- Primary score: KL(P_true || P_hat) in bits, where P_hat is the normalised table with observed
  weights exact and hidden weights predicted. Secondary: root-mean-square energy error on hidden
  orbits (meV per atom, E_hat = -k_B T* log w_hat for L); whether the lowest hidden orbit is
  identified. Also with the three-body family (secondary).
- Rule on the primary score, paired over (system-lattice, mask): "LBTC better" if it is lower in
  at least 60% of pairs and the Wilcoxon signed-rank test gives p < 0.01; "least squares better"
  for the reverse; otherwise tie.
- My predictions: LBTC better on the primary score; least squares better on energy error. Note
  written beforehand: the primary score is the quantity LBTC optimises on the observed entries,
  so a win there is partly by construction; the energy error favours least squares in the same way.

### Part M: the pretrained energy model as a stand-in for DFT
- MACE-MPA-0 medium (file sha256 75428afe...), float64, static energies at the data set's own
  geometries, no relaxation.
- Teacher check on all data set structures: formation energy per atom, MACE against DFT.
  "Adequate" if pooled mean absolute error <= 15 meV/atom, Spearman >= 0.9 within at least 80% of
  system-lattices, and the sign of the lowest formation energy agrees in at least 80%.
- Same shares as part D from MACE energies on the same 8-site cells (does MACE reproduce the
  DFT share_2 to within 0.05 in at least 80% of system-lattices?), and on 16-site cells for fcc
  (conventional 2x2x1) and bcc (conventional 2x2x2), 20 system-lattices, geometry by the data
  set's rule (lattice parameter linear in composition between the pure-element values).
- My prediction: Spearman passes, mean absolute error fails for several systems.

### What decides the direction
- Continue to a comparison against competitors (T2-1, rules to be written then) if part D gives
  outcome A or B with a spread across systems (not "no finding") and the matching works.
- Drop the direction if fewer than 20 of 30 system-lattices survive the matching, or part D gives
  "no finding".
- Part M decides only whether MACE may be used to make more data; it does not decide the direction.

## 2026-12-23, T2-1a and T3-0 (researcher: "first try on your alloy things and then see if many body can be used on lattice theory problem")
Context: the researcher pointed to arXiv:2607.07127 (a network that maps the couplings of a lattice
field theory to the weights of a sampler, through a latent space). Written before either
experiment was coded or run. Data already on disk only; CPU only; no download.

### T2-1a: "weight space" on the alloys (one model for all alloys, leave one alloy system out)
- Zoo: for each of the 30 cells of T2-0, the symmetric pair model fitted to the exact thermal
  distribution at T* (m-projection), in energy units: `w = -k_B T* theta` = (h, J_1, J_2[, J_3]).
  h: field on each site (sign flips when the two elements are exchanged); J_o: coupling of pair orbit o.
- Hypernetwork H: ridge regression from descriptors of the two elements to `w`, one set of slopes
  per parameter class (h; nearest-neighbour J; further J), an intercept per lattice and orbit for
  the J's, no intercept for h (exchange symmetry). Descriptors from pymatgen 2026.10.24:
  for J: |dX| (Pauling electronegativity), |dr|/mean r (metallic radius), |d group|, mean group;
  for h: the signed differences dX, dr/mean r, d group. Ridge strength from
  {0.01, 0.1, 1, 10, 100} by leave-one-system-out inside the training systems (criterion: mean
  KL at T*), never on the held-out system.
- Protocol: leave one alloy system out (its three lattices together), 10 folds, 30 test cells.
- Score: KL(P_true || P_pred) in bits at the cell's T*, P_pred(s) = exp(-E_w(s)/k_B T*)/Z.
  Secondary: the same at 1000 K; energy error (meV/atom, 256 arrangements).
- Compared with: M0, the mean J of the training alloys on that lattice and h = 0 (no descriptors);
  U, no interaction (KL = 4 bits by construction of T*); MACE-MPA-0 (from T2-0, no training on
  this data); the oracle, the cell's own pair fit (lower bound, not a competitor).
  Secondary: H2, the same regression through a two-dimensional latent (PCA of the zoo of the
  training systems). The non-linear joint-embedding training of the paper is not attempted: ten
  alloys cannot support it; H2 is its linear analogue.
- Rule:
  - "transfer works": H has lower KL than M0 in >= 70% of the 30 cells, Wilcoxon p < 0.01, and
    median KL(H) <= median KL(MACE).
  - "no transfer": H lower than M0 in fewer than 60% of cells.
  - otherwise "weak transfer".
- Latent readability: one vector per alloy system (all its zoo parameters, standardised), PCA
  over the 10 systems. Report variance in PC1 and PC2. "Readable" if |Spearman rho| >= 0.8 between
  PC1 or PC2 and one of |dX|, |dr|/mean r, |d group|, mean group (8 tests, n = 10).
- My predictions: weak or no transfer (H better than M0 in 50 to 65%); median KL(H) above 1 bit;
  MACE better than H in the median; PC1 above 60% of variance; not readable (max |rho| about 0.6).

### T3-0: many-body approximation on a lattice theory (exact, small lattices)
- Theories. (i) 2D Ising, `p(s) ∝ exp(K Σ_<xy> s_x s_y)`, periodic L x L, L = 4 and 6,
  K = 0.10, 0.15, ..., 0.80 and K_c = ln(1 + sqrt 2)/2 = 0.4407. (ii) phi^4 on a periodic square
  lattice, `S = Σ_x [ (1/2) Σ_mu (phi_{x+mu} - phi_x)^2 + (1/2) m^2 phi_x^2 + lambda phi_x^4 ]`,
  `p ∝ exp(-S)`, field restricted to five levels {-2, -1, 0, 1, 2}, lambda = 1,
  m^2 = -6, -5.5, ..., 0. (The paper's own convention and lattice sizes are not reproduced; its
  fields are continuous on 6^2 to 11^2 sites, which exact enumeration cannot reach.)
- Part A, sanity (must pass, else the code is wrong): the symmetric pair projection of the theory
  itself has KL < 1e-8 bits and returns the couplings of the action to 1e-6, at every coupling
  (Ising 4 x 4; phi^4 on 3 x 3).
- Part B, the measurement: one coarse-graining step (sum out one checkerboard sublattice exactly),
  then `share_2 = 1 - KL(P || P^(2)) / KL(P || P^(1))` of the remaining sites, with parameters tied
  by the lattice symmetry; for Ising also order 4 (odd orders vanish by spin-flip symmetry).
  Cases: Ising L = 4 (8 sites left), Ising L = 6 (18 sites left), phi^4 L = 4 (8 sites left).
  - "pairs suffice after coarse-graining": share_2 >= 0.95 at every coupling, all three cases.
  - "higher-order terms matter": share_2 < 0.95 at some coupling in at least one case.
  - Report the coupling where share_2 is lowest, and whether for Ising L = 6 it lies within 0.1
    of K_c.
- Part C, descriptive (textbook physics, no rule): Fisher information of the pair family along K
  (the variance of Σ s_x s_y) for Ising L = 4, 6, and where it peaks. This is the exact
  counterpart of the paper's "metric ridge at the phase transition".
- My predictions: A passes; B: pairs suffice everywhere, lowest share_2 about 0.97 at K between
  0.4 and 0.6; Ising order 4 gives share exactly 1; Fisher information peaks near K = 0.4.
- Whatever B gives, the statement "the lattice theory is itself a member of the pair family, so
  the method applies but adds nothing to sampling it" is an argument from the form of the action
  and is tested only by part A.

## 2026-12-23, T2-1b: one model for many alloys (researcher: "complete your test")
Written while the matching script was running and before any energy of this data set was
looked at (only counts of entries were seen).
- Change of data source, stated here: AFLOW (aflow.org, aflowlib.duke.edu) and oqmd.org did not
  answer from the cluster (time-outs). Used instead: the ColabFit copy of OQMD on Hugging Face,
  `colabfit/JARVIS_OQMD_no_CFID`, revision 625886d1cb, 0.36 GB, 811,368 entries with DFT-PBE
  formation energies. The card gives the licence as "unknown"; another mirror of OQMD on Hugging
  Face states CC-BY-4.0; the OQMD site itself could not be opened. To be settled before any
  redistribution; no OQMD-derived file goes into the git repository.
- Data: OQMD compounds of two elements with at most 4 atoms that are decorations of the fcc or
  bcc lattice (matched to the 54 derivative structures of BA10-18). Target: mixing energy
  `E_mix = E_f(structure) - x E_f(pure A on that lattice) - (1 - x) E_f(pure B on that lattice)`,
  meV/atom; x: fraction of A. Structures are relaxed in OQMD (unlike BA10-18).
- Split: 5 folds by alloy system (seed 0); every structure of a system is in one fold.
- Models, all trained on the training systems only, hyper-parameters by an inner split by
  system, never on the test fold:
  - H (the hypernetwork): a small network reads the two elements and the lattice and outputs the
    lattice model: three pair couplings w_1..w_3 (symmetric in the two elements) and one triplet
    coefficient t (antisymmetric). Prediction: `E_mix = -Σ_s w_s (1 - π_s) + t (τ - (2x - 1))`,
    π_s: pair correlation of shell s, τ: correlation of the compact triangle. Trained on energies.
  - H2: H with pair couplings only (t = 0).
  - Flat: gradient boosting from the same element descriptors and the same structure numbers
    (x, π_1..3, τ, lattice) straight to E_mix. No lattice-model structure.
  - MACE-MPA-0, no training, on the same structures.
  - Zero: E_mix = 0.
  Element descriptors (pymatgen): electronegativity, metallic or atomic radius, group, row,
  Mendeleev number.
- Score: mean absolute error on held-out systems, meV/atom; 95% interval by bootstrap over systems.
- Rules:
  - "the lattice-model structure helps": error of H at least 5% below Flat, interval of the
    paired difference excludes 0. "hurts": at least 5% above, interval excludes 0. Else "tie".
  - "beats the pretrained energy model": error of H below MACE, interval excludes 0.
  - Few-shot: for a held-out system-lattice with at least 4 structures, reveal k = 1, 2, 3
    energies (5 random draws), predict the rest. H corrected by ridge towards its own prediction
    (strength from the inner split) against a pair fit on the k energies alone (minimum norm) and
    against MACE (no correction). "The prior helps" if the corrected H beats both at k = 1 and
    k = 2, intervals excluding 0.
  - Secondary, "how pairwise": per system-lattice with at least 6 structures, leave-one-structure-out
    error of a three-coupling pair fit, with and without the triplet term.
- Stop rule: if fewer than 200 alloy systems have at least 3 matched structures with both pure
  references, the test is not run and the shortage is reported.
- My predictions: H against Flat: tie. H error 40 to 70 meV/atom; MACE lower than H. The triplet
  term lowers the error of H2 by more than 10%. Few-shot: the prior helps at k = 1 only.
- Added before any energy was analysed (counts only seen: 3,488 systems, 30,416 structures, about
  9 per system; stop rule not triggered): (i) a structure matched to two different templates is
  dropped as ambiguous; (ii) Flat is trained on both labellings of every structure (which element
  is called A), H is symmetric by construction; (iii) every score is also reported on the subset
  where both elements are metals (pymatgen `is_metal`), because rare-gas and non-metal pairs on
  an fcc or bcc lattice are artificial and may dominate the mean; the rules above are applied to
  the full set, the metal subset is secondary; (iv) losses are absolute errors, to match the score.
