# CLAIMS: every claim, its label, its source

Labels: `checked` = computed here and reproducible, or read by Claude on the primary page;
`agent-reported` = reported by a search agent on 2026-12-21, not re-read by Claude;
`open` = not tested.

## Computed in trial run T0 (all `checked`, scripts in `experiments/`)
1. The M0 table is reproduced: worst error 2.9e-9 bits (dual gradient method), 3.2e-5 bits
   (iterative proportional fitting, 5,000 sweeps). 22 of 22 tests pass.
2. Lemma of section 4.5 holds numerically (asymmetry below 1e-12 on a four-site ring; a
   non-symmetric control is above 1e-3). Order-3 information of a flip-symmetric two-state
   target is below 1e-6 bits.
3. Tied and untied projections of a symmetric target agree (entropy difference below 1e-6 bits).
4. Random targets of 1, 2 or 3 patterns with their flips were an exact pairwise ground-state
   set in 1,800 of 1,800 trials (n = 6, 8, 10). From 4 patterns the fraction drops (to 38.5%
   at 8 patterns on 6 sites). Adding four-body terms made every trial exact.
5. Of all non-ferromagnetic orders on a 4x4 square torus (432 orbits), 4 are exactly pairwise;
   the median two-body share is 51%. Ring of 12: 24 of 121. Ring of 8: 6 of 17.
6. MAGNDATA probe, 60 entries (0.1 to 0.30, 1.1 to 1.30): 56 parse as ordered structures,
   37 are collinear, 33 fall in S1. Orbit sizes: 24 entries with 2, 8 with 4, 1 with 8.
7. 32 of the 33 S1 entries are exactly pairwise. All 32 have at most two patterns up to the
   flip. The one entry with four (CrN, 1.28) is the exception: two-body share 92.3%, exact
   with four-body terms.
8. Random patterns on the same cells (200 each, same number of up spins) are exactly pairwise
   in 100% of cases for 2 to 4 sites, 40% for 5 to 8 sites, 36% for 9 to 20 sites.
9. Uniform nearest-neighbour antiferromagnet: ground-state set equals the observed orbit for
   6 of 33; contains it for 22 of 33. Uniform ferromagnet: 0 of 33.
10. Fewest neighbour shells of tied pair couplings that single out the observed orbit:
    1 shell for 4 entries, 2 for 15, 3 for 4, 4 for 5, 5 for 2, 6 for 2.
11. MP-20: 45,229 structures, 4,280 structure types by (space group, Wyckoff letters and
    multiplicities); 15,247 structures have exactly three distinct sites. Pilot subset: 32
    types, 9,087 structures, 1,871 held-out compounds not in train.
12. MP-20 held-out negative log-likelihood, bits per compound (standard error about 0.07):
    independent 15.27 (closed form) / 15.47 (trained); one after another 13.68; one after
    another with a network 13.61; pairwise with exact normalisation 13.07. Sorted labelling
    V2: 15.35, 13.60, 13.56, 12.83. Pairwise beats independent in 31 of 32 types (30 in V2).
13. Share of 1,000 samples that can be charge-balanced: data 24.7%, independent 17.2%, one
    after another with a network 20.5%, pairwise 25.4%.

## Literature (`agent-reported` unless stated; about 100 searches by three agents)
14. The lemma (max-entropy under G-invariant constraints is G-invariant) and the log-orbit
    term are in Koloydenko, Bernoulli 14(2), 2008, arXiv:math/0406173, Theorem 5 and
    Proposition 5. Orbit tying of exponential-family parameters: Bui, Huynh, Riedel, UAI 2013,
    arXiv:1207.4814. So the lemma's status in CLAUDE.md 4.5 changes from `open` to published.
15. Any distribution on at most 3 configurations is a limit of pairwise models: Kahle 2010,
    arXiv:0809.0786, Theorem 13. Claim 4 above agrees with this (and extends it to three
    flip pairs for field-free models, which is `checked` numerically only).
16. arXiv:2605.16230 (MSN) predicts propagation vectors and site Fourier components from the
    crystal, trained on 2,348 MAGNDATA structures; point predictions, no distribution.
17. The 77%, 78% and 90% figures of Nomoto, Li and Zhou are candidate-coverage rates.
18. Hu and Sugiyama (arXiv:2410.00718) state in Remark 4.2 that their model "is not naturally
    equipped to model invariances under index permutations". The reviewer comments could not
    be opened, so the reviewer claim in CLAUDE.md section 11 is NOT re-verified.
19. Lawrence et al. (arXiv:2503.21985): in the Ising experiment the couplings are the input
    and the network outputs per-site probabilities; it never outputs couplings.
20. OxiGen (arXiv:2610.08296): exact charge neutrality at sampling time on top of factorised
    per-site outputs; neutrality 39.08% to 100%.
21. Xie, Zhong, Barroso-Luque, Ouyang, Ceder 2022 (arXiv:2210.01165) already use a squared
    net-charge penalty in cluster-expansion Monte Carlo (the device of section 4.7(3)).
22. Hautier et al. 2011: the pairs are (old ion, new ion) at the same position, not pairs of
    sites.
23. MAGNDATA today: 2,536 entries, 2,363 commensurate. Bulk download needs an account.
24. Not found: a probabilistic or generative model of experimentally observed magnetic orders
    (4 searches in this run, 49 in planning); a network from structure to couplings to ground
    state across materials (6 searches); a pairwise, exactly normalised element head in a
    crystal generator (35 searches); symmetry or graph work from Sugiyama's group (3 searches).

## Open
25. Whether the pairwise gain of claim 12 survives against a real multi-step diffusion or flow
    generator, whose repeated factorised steps can also build correlations.
26. The size of S1 in the whole of MAGNDATA after removing duplicates. The probe is not a
    random sample.
27. That CrN's order is tied to a lattice distortion (recalled by Claude, not re-read).
28. That element identity in QM9 is nearly fixed by geometry (argued, not measured).

## Second part of the trial, 2026-12-21
Labels as above. "checked (agent script)" = computed by a subagent's script on this cluster;
Claude read the result file and the numbers match the agent's report, but did not review the
script line by line.

### MP-20 as a generator, and Sugiyama's many-body approximation (all `checked`)
29. Among the 10 most probable unseen assignments per structure type, the share that are real
    held-out MP-20 compounds: independent 17.2%, pairwise without training (two-body projection
    of the compound table) 27.2%, one-after-another with a network 34.7%, pairwise with learned
    embeddings 45.6%. Top 100: 11.2%, 15.3%, 18.7%, 23.5%. Chance 0.016%. Held-out MP-20 is
    only part of what exists, so these are lower bounds.
30. Many-body approximation of the 4-axis table (type, A, B, C), held-out bits per compound:
    type-site terms only 15.27; all two-body 14.36; type with each site pair 14.42; all
    three-body 15.23. All-two-body fits 32,307 marginal cells, the next family 760,416.

### QM9 (T0-g)
31. `checked`: 59.3% of QM9 molecules have a heavy-atom skeleton with a non-trivial
    automorphism; in 37.9% the element assignment breaks it (orbit size above 1; 33.1% have
    orbit size 2). 2,126 distinct skeletons; 73,977 distinct skeleton-and-element pairs.
32. `checked (agent script)`: from 3D positions alone, a per-atom message-passing predictor
    costs 0.0057 +/- 0.0019 bits per molecule on held-out QM9 (27.46 without geometry); every
    heavy atom is right in 99.89% of molecules. Hence a joint model can gain at most about
    0.006 bits per molecule over independent outputs when geometry is given.
33. `checked (agent script)`: 15.1% of 10,000 sampled QM9 molecules have a 3D point group
    other than C1.
34. `checked (agent script)`: elements from the skeleton alone, 6,642 molecules on unseen
    skeletons, bits per molecule for the whole orbit: independent 7.33, pairwise with exact
    normalisation 6.15, one-after-another 5.75. Paired differences: independent minus
    pairwise 1.18 +/- 0.02; one-after-another minus pairwise -0.40 +/- 0.02, the same with
    and without symmetry breaking.
35. `checked (agent script)`: scored on the dataset's own atom ordering instead of the orbit,
    one-after-another leads pairwise by 0.72 bits; on symmetry-breaking molecules it puts
    85.4% of its orbit probability on the dataset's member (a symmetric model: 47.1%). So
    0.32 bits of its apparent lead came from the labelling convention.
36. `checked (agent script)`: one sample per test skeleton is a real QM9 molecule in 54.3%
    (independent), 78.7% (pairwise), 82.6% (one-after-another) of cases.
37. `checked (agent script)`: the pairwise model's probabilities over all 4^n states sum to
    one within 4e-15; automorphism-related atoms get identical marginals within 1.2e-15.

### Hu and Sugiyama's generation method on QM9 (T0-k; reimplementation, not their code)
38. `checked`: with the molecule encoded as a 9x9x5 table, 71.1% of 10,000 training molecules
    have exactly the same two-body code as a different training molecule.
39. `checked`: validity of 10,000 generated molecules: 0.12% at the standard (Scott)
    bandwidth with 5 neighbours; best explored setting (bandwidth divided by 10) 28.9% valid,
    11.2% valid, unique and novel. Kernel density in data space: 72.3% and 20.9%. Decoding the
    training tables: 99.9% valid.
40. `checked`: decoding is exact: a training table decoded from its own code and its own
    three-body coordinates returns the same molecule in 1,000 of 1,000 cases (error 1e-11).
41. `open`: whether the authors' own code, another table encoding, or their own bandwidth
    and neighbour settings would do better.

### Literature for this part (`agent-reported`)
42. QM9 generation is saturated: SemlaFlow reports 99.7% molecule stability against 98.7% for
    the data (MiDi's data row); two papers state the saturation in words.
43. Every molecule and crystal generator read factorises atom types per atom; no pairwise,
    CRF or Potts head over atom types was found (3 searches).
44. Closest prior work on symmetry between automorphic atoms: Morris, Cuenca Grau, Horrocks,
    "Orbit-Equivariant GNNs" (ICLR 2024), deterministic output; Lawrence et al.
    (arXiv:2503.21985) apply sampled canonicalisation to DiGress on QM9.
45. No use of Sugiyama's many-body or Legendre line for molecules or materials was found
    (5 searches).
46. MP-20 compositional validity: data about 90.5%; per-atom data-space generators about 83
    to 87%; latent and language-model generators 90 to 92%.

### GEOM-Drugs (T0-i)
47. `checked (agent script)`: of 314,222 GEOM-Drugs molecules, 88.7% have a heavy-atom skeleton
    with a non-trivial automorphism, and in 28.4% the element assignment breaks it (orbit size
    2: 23.9%; 3 to 4: 4.1%; 5 and above: 0.5%). Exact counts, no cap.
48. `checked (agent script)`: elements from the skeleton alone, 29,667 molecules on unseen
    skeletons, bits per molecule for the whole orbit: independent 10.00; pairwise on bonds,
    trained by pseudo-likelihood, exact evaluation 8.73; the same fine-tuned on the exact
    likelihood 7.88; one-after-another 4.51.
49. `checked (agent script)`: paired differences in bits per molecule: independent minus
    pairwise 1.27 +/- 0.02; one-after-another minus pairwise -4.22 +/- 0.03 (orbit level;
    -4.53 on the dataset's own atom ordering).
50. `checked (agent script)`: the pairwise gain over independent atoms is smaller where symmetry
    is broken (0.88 +/- 0.04 bits) than where it is not (1.42 +/- 0.03).
51. `checked (agent script)`: the normalising constant from variable elimination agrees with
    brute force within 7e-15 on test graphs; every test molecule has induced width at most 4.
52. `open`: whether pair terms between all atom pairs (as on QM9), or a converged
    exact-likelihood training, would close the gap to the one-after-another model on
    GEOM-Drugs. On QM9, where all pairs were used, the gap was 0.40 bits.
53. `open`: how any of these models compares with a published multi-step generator (diffusion
    or flow) on its own benchmark metrics. Not run.

### Hu and Sugiyama's generator with the authors' own code (T0-l, 2026-12-22)
54. `checked`: with the authors' code (commit 2b316b6a) on the 10,000 QM9 tables of T0-k,
    5,000 generated molecules per setting: width 0.05, k = 8 (their MNIST setting) 3.5% valid,
    0.9% valid, unique and novel; k = 3: 35.6% and 9.0%; k = 2: 5.5% and 1.8%; Scott width,
    k = 5: 12.2% and 2.5%. Reference under the same decoder: kernel density on the tables
    themselves 72.3% and 20.9%.
55. `checked`: claim 39's figure of 0.12% came from a decoder that differs from the authors'
    (factor 100 at the matching setting). Claim 39 describes my reimplementation only.
56. `checked` (read in `ld.py`, lines 541 to 659): the authors' backward projection updates
    every coordinate towards the neighbours' average eta; its fixed point is the plain average
    of the neighbours' tables. Measured: its output decodes to the same result as that
    average in 92.5% (k = 8), 97.8% (k = 3), 54.5% (k = 2) of samples (both-invalid counted
    as the same).
57. `checked`: in the authors' experiments (their notebooks) the method is applied per class,
    for data augmentation of a classifier; the autoencoder is a baseline, not part of the
    method.
58. `open`: why validity is so much higher at k = 3 than at k = 2 or k = 8; whether another
    table encoding of a molecule would suit the method better.

### Literature, 2026-12-22: many-body physics, Lado group, latent-space variants
All `agent-reported` in the weaker sense: 18 web searches by Claude, search summaries only,
no page opened. Re-read before any of it supports a claim.
59. Lado group (Aalto), Hamiltonian learning: supervised networks map measured spectra
    (tunnelling spectroscopy, transport) to the parameters of a spin Hamiltonian, trained on
    simulated many-body data: arXiv:2412.07666, 2510.18613, 2504.20711, 2601.19371,
    2606.29281, 2604.02959.
60. Lado group, generative: conditional adversarial networks that return dynamical spectra
    for a Hamiltonian (Koch and Lado, arXiv:2201.12127); thesis "Engineering quantum matter
    with generative machine learning" (Aalto, 2024). Tensor networks (quantics tensor cross
    interpolation) for very large moire systems: arXiv:2409.18898, 2503.04373, 2512.18397.
61. Not found in that group's work: a log-linear / many-body-approximation model, or a model
    of the distribution of site states on a crystal (3 searches).
62. Physics names for the same mathematics: inverse Ising problem (a graph network that
    returns Ising couplings from data: GNisi, arXiv:2109.04257); quantum analogue = learning a
    k-local Hamiltonian from the local marginals of its Gibbs state by maximum entropy
    (Anshu et al., arXiv:2004.07266; arXiv:2407.11473); cluster variation method for lattices.
63. Not found: Sugiyama's Legendre decomposition or many-body approximation applied to wave
    functions or quantum chemistry (1 search); a network predicting exchange couplings from
    crystal structure across materials (1 search; single-material work exists, e.g.
    arXiv:2606.11685 on CrI3).
64. Pairwise (Boltzmann machine) priors over binary latent codes of an autoencoder exist:
    DVAE (arXiv:1609.02200), DVAE++ (1802.04920), DVAE# (1805.07445). Penalising total
    correlation of latents: beta-TCVAE (1802.04942). Order-by-order information measures with
    networks: "Neural Information Decomposition" (Entropy 23(1):79).
65. Sugiyama's group, closest to a generator: Enouen and Sugiyama, hierarchical log-linear
    model with a decomposition of the KL error by interaction, generator for tabular data
    (MAHGenTa, arXiv:2410.11964, TMLR 2026). It works on the data columns, not on latents.
66. Discrete latent codes for crystals exist: VQCrystal (arXiv:2409.06191), Composable
    Crystals (2605.14769). Not found: a log-linear model with interaction-order decomposition
    over the codes of a crystal or molecule autoencoder (2 searches).

## 2026-12-22, T1: two routes on one task (MP-20, elements on the sites of a structure type)
Scores are orbit-level held-out bits per compound on 4,005 test compounds not in training, at
most three sites, seed 0, mean +- standard error. `checked` = recomputed by Claude from the
per-compound files (`experiments/t1_compare.py`); `agent-reported` = from the agent's script and
json, not re-derived.
67. Scores: independent sites 13.73 +- 0.07; pairwise on sites with exact Z 12.03 +- 0.07;
    one site after another, tuned, 11.88 +- 0.06 (`checked`). Over three seeds: 13.73, 12.02,
    11.92 (`checked`).
68. One-after-another minus pairwise, paired: -0.146 +- 0.037 (seed 0), -0.101, -0.065 (seeds 1,
    2), -0.104 +- 0.029 on the seed mean (`checked`). Pre-registered outcome: tie.
69. In models trained on all structures with at most four sites (same settings, no retuning,
    seed 0) the sign is opposite: +0.108 +- 0.034 on the same 4,005 compounds, +0.047 +- 0.078 on
    1,918 four-site compounds (`checked`). The order of the two models is not stable at the
    0.1-bit level.
70. Top-10 proposals that are real unseen compounds, 41 types: independent 15.4% (63/410),
    pairwise 52.0% (213/410), one-after-another 46.3% (190/410); top-100: 13.2%, 31.0%, 29.2%;
    chance 0.4% (`agent-reported`; no standard errors, seed 0 only).
71. Tuning: 42 settings each for pairwise and one-after-another, 36 for independent, all stopped
    on the no-improvement rule (120 grid files counted, `checked`; convergence `agent-reported`).
    Selected models: pairwise 107,305 parameters, one-after-another 362,713 (`agent-reported`).
72. The pilot's pairwise advantage over a one-after-another model (claim on 32 three-site types,
    13.07 against 13.61 bits) does not survive proper tuning of the latter on the full task
    (`checked`, from 67 and 68).
73. Route B, 12 binary latent bits, two-stage: independent bits 12.93 +- 0.06; two-body 12.78;
    three-body 12.75; one-after-another over bits 12.75; uniform over codes 12.93 (`checked`).
    Three-body minus two-body -0.036 +- 0.007; three-body minus uniform -0.178 +- 0.013
    (`checked`).
74. Route B minus route A pairwise, paired: +0.723 +- 0.040 bits; minus one-after-another:
    +0.869 +- 0.035; minus independent sites: -0.985 +- 0.040 (`checked`). Pre-registered
    outcome: route A wins. The gap is larger where the orbit has more than one member
    (+0.91 +- 0.10 against +0.67 +- 0.04) (`checked`).
75. Route B trained end to end on the exact marginal likelihood: 13.08 +- 0.07, worse than
    two-stage by 0.33 +- 0.04 (`checked` means; one seed, three settings, `agent-reported`).
76. Codes: order two gives 0.886 of the held-out gain from order one to order three; 0.65 without
    bit-flip noise, rising to 0.98 at noise 0.3 (`agent-reported`).
77. Readability: 0 of 12 bits reach normalised mutual information 0.3 with any of nine chemical
    descriptors; largest value 0.110 (`checked` from the json; the table itself is
    `agent-reported`). Top-10 proposals of route B: 31.5% (129/410) (`agent-reported`).
78. Scope of 73 to 77: one design only (binary bits, K in {8, 12, 16}, per-site decoder, no
    geometry, 22 autoencoder settings). Continuous latents, a diffusion model's latents, and a
    training signal that rewards readable bits were not tested (`open`).

## 2026-12-23, literature for the disorder direction (three agents; pages opened unless stated)
All `agent-reported` (read by agents, not re-read by Claude). Re-read before citing.
79. Generators that output disorder give per-site occupancies only: Dis-GEN (arXiv:2507.18275),
    DMFlow (2602.04734), EP-Flow (2610.01315). DMFlow's pair features are products of per-site
    weights, i.e. sites independent. No joint distribution or short-range order.
80. Motivation in print: Leeman et al., PRX Energy 3, 011002 (2024): about two thirds of an
    autonomous lab's claimed successes are likely known disordered versions of predicted ordered
    compounds. Jakob et al., Adv. Mater. 2026 (10.1002/adma.202514226): a classifier predicts
    80 to 84% of GNoME entries disordered.
81. Same objective as ours, one alloy at a time: Kristensen, Bilionis, Zabaras, Phys. Rev. B 87,
    174112 (2013) fit a cluster expansion to the Boltzmann distribution by relative entropy.
82. Pairs against triplets, energy metric: arXiv:2603.21207 reports pair models at R^2 0.948 to
    0.989 across 10 fcc high-entropy alloys. Variance decomposition of the energy by cluster:
    Barroso-Luque and Ceder, arXiv:2301.02309.
83. Pretrained potentials and mixing energies: arXiv:2406.17499 finds MACE, CHGNet, M3GNet
    generally miss the small energy differences that set mixing, across 21 binaries.
84. Samplers for one given alloy model, including small-to-large cells: SEGAL (2107.05109),
    arXiv:2603.14695 (CuAu 4x4x4 out-painted to 4x4x8), MetaDNS (2605.21722). Size transfer for
    an alloy is therefore not a new claim on its own.
85. Wyckoff generators: CrystalFormer (2403.15734) is autoregressive in a fixed site order with
    no invariance to equivalent descriptions; WyFormer (2503.02407) says its invariance is not
    strictly enforced; SymmCD (2502.03638) and WyckoffDiff (2502.06485) use discrete diffusion.
    Szymanski et al. (2501.02144): data-driven ion exchange beats generative models on stable
    novel output.
86. Not found: one network emitting symmetry-tied pairwise parameters for many lattices or
    element pairs, exactly normalised (9 + 6 + 2 searches); a KL decomposition of alloy
    configurational distributions by interaction order, or Sugiyama's line applied to alloys
    (4 searches); a model trained on measured occupancies as marginals of a joint distribution
    (3 searches).
87. Data: BA10-18 (10.60732/941b9553), CC-BY-4.0 (`checked` by Claude on the landing page and the
    Hugging Face card). Crystallography Open Database: 535,110 entries, public domain, 168,910
    with partial occupancy (arXiv:2610.11246). AFLOW binary alloy library: counts and licence
    not verified.
88. Experimental ordering temperatures: Cu3Au 663 K, CuAu 670 K (cond-mat/9710225); CuZn about
    750 K (1510.01543); FeCo about 1000 K (1309.4232).

## 2026-12-23, T2-0: disorder probe on BA10-18 (DFT), 30 alloy cells of 8 sites
`checked` = computed by Claude, reproducible with the commands in `LOG.md`.
89. Ghalamkari, Sugiyama, Kawahara (NeurIPS 2023), full text read: convex fit by natural
    gradient; interactions chosen from prior knowledge (their Table 2); completion by the
    em-algorithm (Algorithm 1) beats four low-rank methods on one traffic data set (Table 1);
    stated limits: non-negative tensors only, completion tested on traffic data only (`checked`).
90. All 256 decorations of each 8-site cell matched to a DFT entry for 30 of 30 system-lattices;
    16 symmetry orbits per fcc or bcc cell, 22 per hcp cell (`checked`).
91. At the temperature where the entropy is half its maximum (110 K to 4,806 K, median 550 K),
    pair terms carry a median 99.1% of the dependence between sites (quartiles 94.6%, 99.8%);
    at least 95% in 21 of 30 cells (`checked`).
92. The cells that lose are bcc: 4 of 10 bcc cells reach 95%, against 8 of 10 fcc and 9 of 10
    hcp; lowest is CoNi on bcc, 20%. Terms on up to three sites reach 95% in 29 of 30 cells, up
    to four in 30 of 30 (`checked`).
93. One nearest-neighbour coupling is not enough: it reaches 95% in 9 of 30 cells (`checked`).
94. At a fixed 1000 K the pair share is at least 95% in 20 of 30 cells (`checked`).
95. Completion (hide half of the orbits, 10 masks, 300 runs, pair features): Sugiyama's
    algorithm and least squares tie on the error of the distribution (medians 0.21 and 0.25
    bits; LBTC lower in 51%); least squares is better on energy (18 against 25 meV/atom; LBTC
    lower in 28%); each finds the lowest hidden arrangement in about 75% (`checked`).
96. MACE-MPA-0 against DFT formation energies, 15,890 mixed structures: mean absolute error
    35.9 meV/atom; rank correlation at least 0.9 in 16 of 30 system-lattices; same lowest
    structure in 10 of 30; pair share within 0.05 of the DFT value in 20 of 29 cells. Worst
    where Fe is involved (100 to 133 meV/atom) (`checked`).
97. In 16-site cells with MACE energies (20 cells; describes the energy model, see 96): pair
    share median 97.0%, at least 95% in 11 of 20; four-site terms reach 95% in 20 of 20
    (`checked`).
98. Limits of 91 to 95: 8 sites give only two pair orbits and 16 (or 22) distinct arrangements
    per cell; unrelaxed structures; ten alloy systems; the temperature is defined by entropy,
    not by experiment (`checked` as statements of scope).

## 2026-12-23, T2-1a (one model for all alloys) and T3-0 (lattice theory)
99. arXiv:2607.07127 (Göbel et al., "JEPAWG", NeurIPS 2026): a network maps the two couplings of
    2D phi^4 theory to the 19,689 weights of a flow sampler through a 16-dimensional latent,
    trained on 361 separately trained flows; the latent has intrinsic dimension 2.01 ± 0.06 and a
    metric ridge along the critical line. No alloys, crystals or discrete variables in the parts
    read (`agent-reported`: abstract and methods verbatim, results sections as a summary).
100. With 10 alloy systems, a model that predicts the pair model of an unseen alloy from element
    descriptors does not transfer: 9.6 bits median distance from the true distribution, against
    10.6 for the average model, 4.0 for no interaction and 1.1 for MACE-MPA-0 (`checked`).
101. The same through a two-dimensional latent of the fitted models is no better (9.7 bits;
    better than the direct model in 57% of cells) (`checked`).
102. The first latent axis of the 10 fitted alloy models carries 58% of the variance and has rank
    correlation 0.71 with the electronegativity difference of the two elements; n = 10, eight
    correlations tried, so this is suggestive only (`checked`).
103. The pair projection of a 4 x 4 Ising model returns its coupling to 5e-8 at five couplings
    (`checked`). A lattice theory with nearest-neighbour action is a member of the pair family
    (argument from the form of the action; the first sentence is its only test).
104. For phi^4 on 3 x 3 sites with five field levels, the pair projection recovers the
    distribution (KL below 1e-10 bits) but not the individual couplings, because levels that are
    almost never visited leave them undetermined in floating point (`checked`).
105. After summing out one checkerboard sublattice exactly, pair terms carry at least 99.91% of
    the dependence among the remaining sites of the 2D Ising model (4 x 4 and 6 x 6, K from 0.1 to
    0.8), and four-site terms carry the rest exactly. The part beyond pairs is largest at
    K = 0.35, near the critical coupling 0.4407 (`checked`; small lattices).
106. Same for the five-level phi^4 theory on 4 x 4: at least 99.27% (`checked`).
107. Fisher information of the Ising pair family along K peaks at 0.36 (4 x 4) and 0.39 (6 x 6)
    (`checked`; this is the specific heat, textbook physics).
108. Exact normalisation limits the method to about 10^7 joint states: 23 two-state sites, or 10
    five-level sites. The 6 x 6 continuous lattices of claim 99 are out of reach without
    sampling or pseudo-likelihood (`checked`, arithmetic).
109. Not found after 2 searches: many-body approximation or Legendre decomposition applied to a
    lattice field theory, or a decomposition of a coarse-grained lattice distribution by
    interaction order. Neighbouring work: arXiv:2107.06898, 1710.05787, 2511.09859
    (`agent-reported`, result pages only).

## 2026-12-23, exploration: where else could the method be applied (one agent, seed 731946, 29 searches, 20 pages)
All `agent-reported`. "page read" = the agent opened the primary page; "snippet" = search result only.
110. Candidate 1, snapshots of the doped Fermi-Hubbard model from a quantum-gas microscope. Data:
     Harvard Dataverse 10.7910/DVN/1CSVBV (Chiu et al., Science 2019, arXiv:1810.03584); files,
     size and licence not verified (page did not render). Closest work: correlator convolutional
     networks, arXiv:2011.03474 (page read): a classifier between two theories that singles out
     fourth-order correlators, not a decomposition of one distribution. A maximum-entropy or
     inverse-Ising fit of such snapshots: not found after 3 searches.
111. Candidate 2, artificial spin ice. Data: Zenodo 10.5281/zenodo.8250892 (Saccone et al., Nat.
     Commun. 14, 5674, 2023): position and orientation of every nanomagnet over time at several
     temperatures, 6.5 MB, CC BY 4.0 (page read). An inverse-Ising fit with a test of terms beyond
     pairs on measured spin-ice states: not found after 3 searches. Related: arXiv:2012.10970,
     2407.11165, 2609.14056, 2507.17726 (snippets).
112. Candidate 3, short-range order in multi-element alloys. Sheriff, Cao, Freitas,
     arXiv:2405.08628 (page read) measure order by a KL divergence of local motifs and argue that
     pair (Warren-Cowley) parameters are incomplete, without a decomposition by order; their data
     are on request only. Open substitute: Mendeley 10.17632/vt44jzp87k.1 (NbMoTa kinetic Monte
     Carlo snapshots, CC BY 4.0; size not stated). Goff et al., arXiv:2102.10010 (page read).
113. Rejected by the agent: Rydberg snapshots (no public raw data found), cluster selection by
     information geometry (occupied: arXiv:1609.07175, 1110.5416, 1607.02038), learning lattice
     models from simulation (crowded), proton order, zeolites, defects, adsorbates (pairwise or no
     site-resolved public data), neutron spectra (not site configurations).
114. The agent's own odds for a top-venue finding: 15 to 20% (candidate 1), 10 to 15% (2), 10% (3).

## 2026-12-23, T2-1b: one model for many alloys (OQMD copy; 3,488 systems, 30,114 fcc and bcc compounds)
115. On unseen alloy systems, a network that outputs a lattice model (three pair couplings and one
     triplet term) predicts mixing energies with 133 meV/atom error [124, 143]; gradient boosting
     on the same inputs without the lattice model 95 [86, 106]; MACE-MPA-0 without training on
     these data 101 [91, 113]; predicting zero 469 (`checked`).
116. The lattice-model structure therefore hurts by 39% (paired difference +37 [35, 39]), and
     the network does not beat MACE (+31 [26, 36]); for metal pairs 124 against 92 and 76 (`checked`).
117. With one to three known energies of the new system, the network as a prior (131 to 133)
     beats a pair fit on those energies alone (313 to 391) and loses to MACE (101 to 103) (`checked`).
118. A pair model fitted to each system-lattice separately misses a left-out compound by a median
     136 meV/atom (109 with a triplet term) where mixing energies are typically 248: relaxed
     ordered compounds across the periodic table are not well described by three pair couplings
     (`checked`; 2,421 system-lattices with at least 6 structures of at most 4 atoms).
119. Scope of 115 to 118: relaxed structures, a handful of prototypes per system, energies not
     distributions; the licence of the OQMD copy used is stated as "unknown" on its card
     (`checked` on the card; OQMD's own page could not be opened).
