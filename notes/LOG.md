# LOG: dated decisions and what was run

## 2026-12-21, trial run T0 (feasibility and novelty)

Asked by the researcher: "do a trial run and see if this project is feasible and novel for a
top-tier conference"; then, mid-run, "also explore the generation route (as with QM9), or are
magnetic materials best?". Work lives in `info-geom/`. No git repository yet, so no commit hash.

Environment: Roihu login node (aarch64, CPU only, at most 8 processes for one minute, else 4
threads). `source env.sh`. Python 3.12.14, NumPy 2.5.2, SciPy 1.18.1, PyTorch 2.13.0,
pymatgen 2026.10.24, spglib 2.8.0. No GPU was used. Seeds: 0 everywhere.

| Step | Command | Output |
|---|---|---|
| M0 tests | `python -m pytest -q` | 22 passed |
| M0 table | `python experiments/t0_m0_table.py` | `results/t0/m0_table.json`, `fig_m0_orders.png` |
| Controls | `python experiments/t0_controls.py` (5 min) | `controls.json`, `fig_controls.png` |
| MAGNDATA fetch | `experiments/t0_fetch_probe.sh` (60 files, 3 s apart, 252 kB) | `data/magndata_probe/` |
| MAGNDATA probe | `python -I experiments/t0_magndata_probe.py` | `magndata_probe.json` |
| MP-20 fetch | three CSV files from the CDVAE repository, 58 MB | `data/mp_20/` |
| MP-20 sites | `python -I experiments/t0_mp20_sites.py` (1 min) | `mp20_sites.jsonl` |
| MP-20 pilot | `python experiments/t0_mp20_pairwise.py` (12 min) | `mp20_pairwise.json` |
| Baseline check | `python experiments/t0_mp20_indep_check.py` | `mp20_indep_check.json` |
| Figures | `python experiments/t0_figures.py` | `fig_*.png` |

Defaults taken: D1 (spatial operations permute sites, time reversal flips all spins), D3 (all
states), D7 (CPU only).

Deviations and things that went wrong:
- The first probe run was stopped by me: the null model repeated a slow de-duplication 200
  times per entry. Rewritten to do it once; same test, same seed. No results from the stopped
  run were used.
- The MP-20 pilot and the null model, baselines and shell count on the probe were not in the
  first PREREG entry. Each was added to PREREG.md before it was run (T0-d, T0-e).
- The closed-form independent baseline was added after the pilot, because the trained
  independent model stopped at the edge of its grid (lowest weight decay, last step). It made
  the baseline stronger (15.27 instead of 15.47 bits), which is the number to quote.
- M1 (synthetic benchmark) and M3 (network on magnetic data) were not run.

Data pitfalls found:
- `www.cryst.ehu.es` fails its certificate check; `www.cryst.ehu.eus` works.
- Bulk MAGNDATA access needs a registered Bilbao Crystallographic Server account, academic
  institutions only (`agent-reported`). The researcher must register; Claude cannot.
- pymatgen cannot read disordered magnetic structures (2 of 60 raised an error; 2 more parsed
  as disordered).
- Entries 1.4 and 1.5 (YBa2Cu3O6+d) list only the magnetic atoms. The group "with moments
  removed" is then computed from an incomplete crystal and is too large. M2 proper needs the
  parent structure for such entries, or must exclude them.
- Exact-enumeration steps on cells with 16 to 20 sites need de-duplicated feature rows.

Open proposal to the researcher (not acted on): see `notes/REPORT_T0.md`, section 7.

## 2026-12-21, second part of the trial (generation route, QM9, Sugiyama's framework, GEOM-Drugs)

Instructions from the researcher during the session, in their words:
- "also explore if we can do just on material generation like what people do in qm9 etc or
  magnetic materials are the best?"
- "do measurement than argument"; "we have gpus, you can use test, interactive based on the
  needs"; "you can launch more agents to complete the work faster".
- On QM9 being saturated: "then do it with it" (GEOM-Drugs).
- "but we can try if his theoretical framework is good?" (Sugiyama's).
Standing change to decision D7: GPU jobs on `gputest` and `gpuinteractive` are allowed.

| Step | Who | Command | Output |
|---|---|---|---|
| T0-f generation test, MP-20 | Claude | `python experiments/t0_mp20_generate.py` | `mp20_generate.json` |
| T0-h many-body generator, MP-20 | Claude | `python experiments/t0_mp20_manybody.py` | `mp20_manybody.json` |
| T0-j interaction orders, MP-20 | Claude | `python experiments/t0_mp20_orders.py` | `mp20_orders.json` |
| T0-g Q1 skeleton symmetry, QM9 | Claude | `python experiments/t0_qm9_prep.py` | `data/qm9_prep.pt` |
| T0-g Q2 elements from geometry | agent | `sbatch experiments/t0_qm9_geometry.sbatch <stage>` | `qm9_geometry.json` |
| T0-g Q3 skeleton models | agent | `sbatch experiments/t0_qm9_skeleton.sbatch` | `qm9_skeleton.json` |
| Orbit-level score (added after Q3) | agent | `python experiments/t0_qm9_skeleton_orbit.py` | `qm9_skeleton_orbit.json` |
| T0-k Hu-Sugiyama generator, QM9 | Claude | `python experiments/t0_qm9_husugiyama.py` | `qm9_husugiyama.json` |
| T0-i GEOM-Drugs | agent | `experiments/t0_geom_*.py`, `.sbatch` | `geom_prep_stats.json`, `geom_skeleton.json` |
| Figures | Claude | `python experiments/t0_figures_generation.py`, `t0_figures_qm9.py` | `fig_*.png` |

GPU use (gputest): QM9 geometry 17.8 minutes, QM9 skeleton 21.1 minutes (agent-reported);
GEOM-Drugs: see its entry below when finished. Two `gpuinteractive` submissions never started
(estimated wait about 6 hours) and were cancelled by the agent that made them.

Downloads: QM9 pre-processed by PyTorch Geometric (684 MB on disk); GEOM-Drugs molecule list
from a Hugging Face mirror (two CSV files of 59 MB, SMILES only; the original record's
smallest file with the list is 50 GB and was not downloaded). RDKit 2026.09.3 was added to the
environment.

Deviations and things that went wrong:
- Auto mode refused to launch the agent that would have cloned and run the authors' code for
  T0-k (stated reason: "Undermining Oversight"). Not retried. T0-k was run by Claude in the
  main session as a reimplementation from the paper's description; agreement with the
  authors' implementation is NOT verified.
- T0-k, first run (smoothing constant 1e-3) is discarded: its sanity check compared a molecule
  with its nearest neighbour in code space and assumed that neighbour was itself, which is
  false because codes collide. The check was replaced by three explicit ones and the constant
  raised to 1e-2 so that the projections converge to 1e-11. The discarded file is kept as
  `qm9_husugiyama_run1_eps1e-3_discarded.json`. Bandwidths other than the standard rule, and
  k other than 5, are exploratory.
- T0-k represents bonds after kekulisation (four channels) instead of an aromatic channel.
- T0-g Q2 used one temperature parameter fitted on validation (not in the protocol); both
  versions are in the json.
- T0-g Q3: 58 records share a hash with a record of different orbit, split or size (hash
  collisions); the first record was kept. The valence check is uninformative (ceiling 99.3%).
- The orbit-level score was defined after the first Q3 results were seen (it is the excess
  measure of CLAUDE.md section 4.6). It evaluates the test split a second time; no model or
  setting was changed.
- T0-j and T0-h: the selected smoothing weight sat at the edge of its grid for families C and D.
- Predictions of mine that failed: "QM9 has almost no symmetry to break" (38% of molecules
  break a skeleton symmetry); "the pairwise gain is largest where symmetry is broken" (it is
  1.18 bits in both groups); "all-two-body sharing across structure types is doubtful" (it was
  the best order).

### GEOM-Drugs (T0-i), added at the close of the trial
One command per step (after `source env.sh`):
- `python experiments/t0_geom_prep.py` -> `data/geom_drugs_prep.pt`, `results/t0/geom_prep_stats.json` (89 s, CPU)
- `sbatch experiments/t0_geom_skeleton.sbatch` -> `results/t0/geom_skeleton.json` (Slurm jobs 4214408, 4214675, 4214895, 4215412, 4215699, 4216006 on `gputest`)
- `python experiments/t0_geom_skeleton_exact.py` (job 4216295) -> `results/t0/geom_skeleton_exact.json`
- `python experiments/t0_figures_geom.py` -> `fig_geom_drugs.png`, `fig_summary.png`
GPU time: 64.8 minutes in total on `gputest` (`agent-reported`). Seed 0. The scripts were written
and run by a subagent; Claude read the result files and checked the reported table against them.

Data: `allconfs_counts.csv` from the Hugging Face mirror `raulsofia/geom_drugs` (58.9 MB, SMILES
and conformer counts only; the mirror states CC-BY-4.0, the original Dataverse record CC0).
314,222 molecules. `igraph==1.0.0` was added to the environment for exact automorphism counts.

Deviations and things that went wrong:
- The mirror was used, not the original record; the molecule list was not compared with the
  original (the smallest original file that holds it is 50 GB).
- The one-after-another model had not converged after 40 epochs (validation still falling), so
  its 4.52 bits is an upper bound on what it can reach. The gap to the pairwise model is
  therefore understated, not overstated.
- Training the pairwise model on the exact likelihood was only a fine-tune of 8 epochs from the
  pseudo-likelihood solution, one setting, no grid; validation was still falling at epoch 8.
- The stopping epoch was chosen on a fixed subset of 5,000 validation molecules; the setting on
  the full validation split.
- The orbit-level score was added to this experiment after the QM9 results were seen, before
  any GEOM-Drugs model was trained beyond a one-epoch check. One test molecule has more than 64
  orbit members and is left out of that score (29,667 of 29,668 covered).
- Skeletons were hashed with a Weisfeiler-Lehman hash: 227,443 hashes for 227,476 exact
  skeletons (33 collisions). The split is by hash, so collisions cannot leak across splits.
- A queued job on `gpuinteractive` showed an expected wait of about two days and was cancelled;
  everything ran in 15-minute `gputest` jobs.
- The valence check is uninformative here too (the data pass in 99.8% of cases, every model
  above 99.7%).
- Prediction that failed: none was made for pairwise against one-after-another. The size of the
  gap (4.2 bits) is far larger than on QM9 (0.4 bits).
- Not run: elements from 3D geometry on GEOM-Drugs (needs the 50 GB conformer file; a download
  of that size needs the researcher's consent).

## 2026-12-22, T0-l: Hu and Sugiyama's generator on QM9 with the authors' own code
Requested by the researcher ("which permission, run it?"). On 2026-12-21 the auto-mode
classifier had refused a sub-agent that would have cloned and run this code; today it was
done in the main session after the request.
- Code: `git clone https://github.com/sleepymalc/Pseudo-Nonlinear` into
  `third_party/Pseudo-Nonlinear/`, commit 2b316b6afe950cb47047cacb0b28a8c81d3da37e (65 MB,
  mostly figures). `ld.py`, `utils.py` and the notebooks' code cells were read before anything
  ran. No notebook was executed, no file of theirs edited, nothing installed.
- Commands (after `source env.sh`):
  `sbatch experiments/t0_qm9_husugiyama_authors.sbatch encode` (job 4258557, 36 s)
  `sbatch experiments/t0_qm9_husugiyama_authors.sbatch generate <setting> 5000` for
  `primary`, `k3`, `k2`, `as_t0k` (jobs 4258600, 4258601, 4258712, 4258767)
  `python experiments/t0_figures_husugiyama_authors.py`
  Results: `results/t0/qm9_husugiyama_authors_<setting>.json`, `fig_husugiyama_authors.png`.
- Compute: 9.8 minutes of wall time on one `gputest` node, 64 CPU cores; the GPU itself was
  not used (their code falls back to NumPy without CuPy; the CPU partitions are x86).
- Seeds: training draw as T0-k (seed 0); kernel density sampling with the authors' seed 42.
Deviations:
- 5,000 generated molecules per setting, not 10,000. Fixed from a five-sample timing test
  (7 CPU-seconds each, an overestimate: the real cost was 1.0 to 2.3) before any result.
- "T0-k's setting through their code" is approximate: the Scott rule was applied in the
  authors' theta coordinates, which are a different parametrisation of the same family.
- k = 7 (their CIFAR notebook) was not run.
Outcome against the rule written beforehand: at the matching setting the authors' code gives
12.2% valid against 0.12% for T0-k, a factor of 100, so the reimplementation was NOT faithful.
No authors' setting passed 50% valid, so "undersold the method" in the pre-registered sense
does not apply. My prediction (far below 50%) held for every setting; the size of the gap
between the two implementations I did not predict.
Unexplained: validity is 5.5% at k = 2, 35.6% at k = 3, 3.5% at k = 8. With k = 2 the plain
average of the two neighbours decodes to a valid molecule in 46.6% of cases, but their
iteration stops early (median 139 steps) and its output differs from that average in about
half the cases. Odd against even k (ties in the per-entry vote) is my guess, `open`.

## 2026-12-22, T1: two routes on one task (researcher: "go for the both and let's check who is right or better")
- Decision rules written first: `notes/PREREG.md`, section T1 (common task, T1-A, T1-B, who is
  better).
- `python experiments/t1_mp20_task.py` -> `data/mp20_task.json`,
  `results/t1/mp20_task_stats.json`. 29,446 MP-20 structures with at most four distinct sites,
  1,749 types, 89 elements; at most three sites: train 11,975, val 4,071, test 4,031
  (4,005 not in training); 41 types for the precision score.
- Two subagents started in parallel, one per route, each limited to one 15-minute `gputest`
  job at a time and about 150 GPU-minutes. Their scripts: `experiments/t1a_*`,
  `experiments/t1b_*`; results in `results/t1/`. Paired comparisons between the routes are
  computed by Claude from the per-compound files, not by the agents.
- Literature searches of the same day (18 searches, summaries only): claims 59 to 66.

## 2026-12-22, T1 results
Commands (in order):
- Route A: `sbatch experiments/t1a_grid.sbatch` (stages 1 to 5), `sbatch experiments/t1a_final.sbatch`,
  `sbatch experiments/t1a_four.sbatch`, `python experiments/t1a_check_logz.py`.
  Jobs 4266101, 4267086, 4268223, 4269281, 4270377, 4271361; 47.55 GPU-minutes on `gputest`.
- Route B: job sequence in the docstring of `experiments/t1b_run.py`; final evaluation
  `experiments/t1b_final.py`, end-to-end `experiments/t1b_e2e.py`.
  Jobs 4265826, 4266073, 4266703, 4267511, 4268555, 4269870; 56.35 GPU-minutes on `gputest`.
- Comparison and figure, by Claude: `python experiments/t1_compare.py` -> `results/t1/compare.json`;
  `python experiments/t1_figures.py` -> `results/t1/fig_t1.png`.
- New colour in `src/mbo/style.py`: LATENT `#a3195b` (crimson) = models on learned latent bits.
  Checked against the five existing colours in normal vision and three kinds of colour blindness
  (OKLab distance x100 at least 20 in every case).

Outcome against the rules written beforehand (novel test compounds, at most three sites, n = 4,005):
- T1-A: d = one-after-another minus pairwise = -0.146 +- 0.037 bits (seed 0). |d| < 0.2: TIE.
  My prediction (tie, |d| < 0.3) held.
- Who is better: D = route B (three-body on 12 latent bits) minus route A pairwise
  = +0.723 +- 0.040 bits. D >= 0.2 and D - 2se > 0: ROUTE A WINS. My prediction held.
- Route B against the tuned one-after-another model: +0.869 +- 0.035 bits (B worse).
- I1: order two gives 0.886 of the order-one-to-three gain in the codes. Prediction held, but the
  share depends on the bit-flip noise used in training (0.65 without noise).
- I2: 0 of 12 latent bits readable (largest normalised mutual information 0.110, bar 0.3).
  Prediction (fewer than half) held.

Deviations from PREREG, as reported by the agents and not corrected afterwards:
- A: tuning was staged (42 settings each for pairwise and one-after-another, 36 independent; the
  rule asked for at least 12); a third one-after-another variant (masked canonical order) added;
  selection on all validation records, not novel-only; the evaluation script was dry-run once on
  throwaway two-epoch models, which read the test split (no choice used it).
- B: 22 autoencoder settings on seed 0 (fewer than route A's 42 per model); bit-flip noise added
  as a regulariser and tuned on validation; learning-free fits are ridge-penalised; I2 on all
  4,031 test compounds; the third end-to-end setting was replaced after two were seen on
  validation; the agent read the head of one route-A log to check the scale of the scores.
- Both: test scores sit about 0.2 to 0.35 bits above validation scores for every model.
- Not handled, as stated beforehand: equivalent settings of one crystal (origin shifts).

## 2026-12-23, T2-0: disorder probe (researcher: "Go for it and win for sure this time")
Told the researcher a win cannot be promised; rules fixed first in `notes/PREREG.md`, section T2-0.
- Literature first: three agents, 24 + 24 + 28 searches, primary pages opened (claims 79 to 88).
- Researcher attached Ghalamkari, Sugiyama, Kawahara (NeurIPS 2023), full text read. OpenReview
  itself refused automated access (browser check); not worked around. Its Algorithm 1
  (completion) added to the probe as part C before any energy was read.
- Installed `mace-torch==0.3.17` (with ase 3.30.0, e3nn 0.4.4) into `env/`; weights
  `data/mace/mace-mpa-0-medium.model` (79 MB, sha256 75428afe...). Data: BA10-18 from its Hugging
  Face copy (revision 1219da54, CC-BY-4.0, 8 MB) into `data/ba10/`; the ColabFit site's own
  download asks for a human check and was not used.
- Commands:
  `python experiments/t2_ba10_prep.py` -> `data/ba10_cells.npz`, `results/t2/ba10_prep.json` (85 s)
  `python experiments/t2_probe.py` -> `results/t2/probe_dft8.json` (parts D and C, CPU, 8 min)
  `sbatch experiments/t2_mace.sbatch dataset` (job 4311172, 8.1 min) and `... cells16`
  (job 4311173, 6.9 min): 15 GPU-minutes on `gputest`
  `python experiments/t2_mace.py --stage post` -> `results/t2/mace_teacher.json`, `data/mace_cells8.npz`
  `python experiments/t2_probe.py --cells data/mace_cells8.npz --tag mace8 --no-c`
  `python experiments/t2_probe.py --cells data/mace_cells16.npz --tag mace16 --no-c`
  `python experiments/t2_figures.py` -> `results/t2/fig_t2_probe.png`
- Checks: all 30 system-lattices matched (each decoration orbit to exactly one data set entry,
  no entry used twice); energies constant on orbits (spread 0.0 eV); Newton against IPF on three
  cells agrees to 1e-14 bits; self-test on made-up energies recovers known shares (1.000 for a
  pair model; 0.825 then 1.000 with a triplet term) and LBTC recovers hidden entries of a pair model.
- Outcome against the rules:
  part D: share_2 >= 0.95 in 21 of 30 cells (70%, exactly the threshold): outcome A, "pair terms
  suffice"; not "no finding" (interquartile range 0.052); outcome C fails (30%).
  part C: tie (LBTC lower in 51% of 300 pairs; needs 60%). Least squares better on energy error.
  part M: MACE not adequate (35.9 meV/atom against 15; Spearman >= 0.9 in 53% against 80%).
  Direction rule: continue to T2-1.
- My predictions: median share_2 in 0.85 to 0.97: FAILED (0.991); "outcome A fails": FAILED;
  share_4 >= 0.95 in 70%: held (100%); outcome C fails: held; "LBTC better on the primary score":
  FAILED (tie); least squares better on energy: held; "Spearman passes, error fails": half right
  (both fail).
- Deviations:
  1. The data set stores each pure crystal once (duplicates across systems removed), so pure
     references are looked up by element across systems. Same energies as intended.
  2. LBTC loop capped at 5,000 iterations (the rule said "until the change is below 1e-5"); 60 of
     300 order-two runs and 75 of 300 order-three runs stopped at the cap. Restricted to converged
     runs the verdict is the same (LBTC lower in 44%, p = 0.25).
  3. First run of part D lost precision at 1000 K (underflow in log Q); the solver was made
     robust and the probe re-run. Primary numbers (T*) changed by less than 1e-9; the first file
     is kept as `probe_dft8_v1_underflow_at_1000K.json`. At 1000 K the order-three and order-four
     fits still fail to converge for a few strongly ordering cells (parameters go to infinity),
     so only share_2 is reported at 1000 K.
  4. The 16-site cells use MACE energies; since MACE failed the teacher check they describe the
     energy model, not the alloys.
  5. Hidden-entry start value for LBTC is the mean observed weight (the paper uses random values).
- Added after the write-up (exploratory, no rule set beforehand): `results/t2/explore_mace_kl.json`,
  the KL divergence from the DFT Boltzmann distribution to the MACE one at T*, per cell. Median
  1.11 bits; larger than the loss of independent sites in 8 of 30 cells. Note that the loss of
  independent sites is close to 4 bits by construction of T* (entropy fixed at 4 of 8 bits).
- Data for a possible T2-1 (two searches, result pages only, not read on primary pages): AFLOW
  reports more than 650 binary systems in its 2012 alloy library and 1,738 in 2023; an archived
  copy of its disclaimer allows download "at no charge only for scientific use". Bulk access is
  an "ask before" item and has not been started.

## 2026-12-23, T2-1a and T3-0 (researcher: "first try on your alloy things and then see if many body can be used on lattice theory problem")
Trigger: the researcher asked whether arXiv:2607.07127 (hypernetwork from couplings to sampler
weights, with an interpretable latent space) can be used here. Rules in `notes/PREREG.md`, section
"T2-1a and T3-0", written before coding. CPU only, data already on disk.
- Commands:
  `python experiments/t2_hyper.py`   -> `results/t2/hyper.json` (1 min)
  `python experiments/t3_lattice.py` -> `results/t3/lattice.json`, `results/t3/lattice.log` (6 min)
  `python experiments/t3_figures.py` -> `results/t2/fig_t2_hyper.png`, `results/t3/fig_t3_lattice.png`
- T2-1a outcome against the rule: **no transfer**. The cross-alloy model H beats the average
  model M0 in 57% of 30 cells (needs 70%; p = 0.26); median distance from the true distribution
  9.6 bits (M0 10.6; no interaction 4.0; MACE 1.1; the cell's own pair fit 0.03). H is worse than
  "no interaction" in 63% of cells and worse than MACE in 83%. Latent of the zoo: first axis 58% of
  variance; strongest rank correlation 0.71 (with the electronegativity difference), below the
  bar of 0.8: not readable by the rule.
- T3-0 outcome against the rule:
  part A: Ising 4 x 4 passes (KL below 4e-15 bits, couplings to 5e-8). phi^4 on 3 x 3: the
  distribution is recovered (KL below 1e-10 bits) but the individual couplings are not (errors of
  order 1): with lambda = 1 the outer levels +-2 are almost never visited (probability 3e-4 to
  3e-10 per site), so the five-level basis is redundant on the states that occur. By the rule
  as written, part A fails for phi^4 on couplings and passes on the distribution.
  part B: **pairs suffice after coarse-graining**. Ising: share_2 at least 0.9991 at every
  coupling (lowest at K = 0.35 for both lattice sizes, within 0.1 of K_c = 0.4407); order four
  reaches 1.000000 as the algebra requires. phi^4 (4 x 4, five levels): share_2 at least 0.9927
  (lowest at m^2 = 0, where the total dependence is only 0.016 bits).
  part C: Fisher information per site peaks at K = 0.36 (4 x 4) and 0.39 (6 x 6).
- My predictions. T2-1a: weak or no transfer, held; median KL above 1 bit, held; MACE better,
  held; PC1 above 60%, FAILED (58%); not readable, held. T3-0: A passes, HALF (phi^4 couplings);
  pairs suffice, held; lowest share_2 about 0.97 between K = 0.4 and 0.6, FAILED (0.999 at 0.35);
  order four exact, held; Fisher peak near 0.4, held.
- Deviations and repairs:
  1. T3: the first solver (the one of T2) diverged on the phi^4 features (monomials phi^2..phi^8,
     badly scaled). Replaced, before any part B number was used, by a Newton solver on unit-spread
     features with a trust radius, absolute damping and a convergence flag; site functions are
     orthonormal polynomials on the five levels instead of monomials (same family). Two earlier
     runs with wrong (non-converged) numbers were stopped and overwritten; all 45 rows of the
     final run report converged fits.
  2. T3: fits are warm-started along the coupling grid (does not change a convex optimum).
  3. T3 part A: added, after seeing the phi^4 coupling mismatch, the largest log-probability
     error on the states holding 1 - 1e-9 of the mass (6e-5 to 0.036) and the probability of the
     outer levels. These are explanations, not part of the rule.
  4. T2-1a: the oracle's energy error (18.8 meV/atom) is not a least-squares error; it comes
     from a fit of the distribution at T*, which weights low-energy arrangements.
- Literature (4 searches, result pages only, `agent-reported` level): information geometry of
  decimation exists (arXiv:2107.06898, KL between original and decimated Ising; arXiv:1710.05787,
  Fisher metric under coarse-graining); learning the action of a field theory from samples
  exists (arXiv:2511.09859). Not found after 2 searches: Sugiyama's many-body approximation or
  Legendre decomposition applied to a lattice field theory; a decomposition of a coarse-grained
  lattice distribution by interaction order.
- Repository: the researcher asked for a git repository at github.com/sethih10/info-geom so that
  another session can continue, commits under their name. See `notes/HANDOFF.md`.

## 2026-12-23, T2-1b: one model for many alloys, and an exploration agent (researcher: "so where shall we apply? and complete your test. While launch another agent to explore more give it a random seed")
- I read "complete your test" as the yes to the pending question (many-alloy test on a larger DFT
  set). AFLOW (aflow.org, aflowlib.duke.edu) and oqmd.org timed out from the cluster; used the
  ColabFit copy of OQMD on Hugging Face instead (`colabfit/JARVIS_OQMD_no_CFID`, revision
  625886d1cb, 0.36 GB, sha256 9c14b0e1... and 91f785a3...), in `data/oqmd_jarvis/`. Licence on the
  card: "unknown". No OQMD-derived per-structure file is committed to git.
- Rules: `notes/PREREG.md`, section T2-1b, written before any energy was analysed.
- Commands:
  `python experiments/t2_oqmd_prep.py`  -> `data/oqmd_lattice.parquet`, `results/t2/oqmd_prep.json` (5 min)
  `sbatch experiments/t2_oqmd_mace.sbatch` (resumable; run again until it prints "done") -> `results/t2/oqmd_mace.npz`
  `python experiments/t2_oqmd.py`       -> `results/t2/oqmd.json`, `results/t2/oqmd.log` (12 min, CPU)
  `python experiments/t3_figures.py`    -> `results/t2/fig_t2_oqmd.png`
- Data found: 3,488 two-element systems, 30,114 structures (about 9 per system: L1_0, L1_2,
  D0_22-type and one more on fcc; B2 and D0_3 on bcc), 19,702 of them in metal pairs.
- Outcome against the rules (error on unseen systems, meV/atom, 95% interval over systems):
  plain regressor 95 [86, 106]; MACE 101 [91, 113]; network that outputs the lattice model
  133 [124, 143]; the same with pairs only 201; predict zero 469.
  - "the lattice-model structure **hurts**": +39% against the plain regressor, difference
    +37 [35, 39].
  - "beats the pretrained energy model": **no**, +31 [26, 36]. Metal pairs: 124 against 76 (MACE)
    and 92 (plain).
  - Few-shot: with 1, 2, 3 revealed energies the corrected network (133, 131, 132) beats a pair
    fit alone (313, 371, 391) but not MACE (102, 101, 103): "the prior helps" is **not** met.
  - Secondary: a pair fit per system-lattice (at least 6 structures, leave one out) is off by a
    median 136 meV/atom, 109 with the triplet term, for a typical mixing energy of 248. The limit
    is the lattice-model family on relaxed compounds, not the network that predicts it.
- My predictions: tie with the plain regressor, FAILED (hurts); error 40 to 70, FAILED (133);
  MACE lower, held; triplet term lowers the pair-only error by more than 10%, held (34%);
  prior helps at k = 1 only, FAILED (at no k).
- Deviations and repairs:
  1. Data source changed from AFLOW to a copy of OQMD (above). OQMD structures are relaxed and
     only the common prototypes exist per system, so this is a test on ordered compounds, not on
     enumerated arrangements as in BA10-18.
  2. First run of `t2_oqmd.py` had a unit bug in my network (predictions multiplied by 100;
     errors near 38,000). Fixed and re-run; the faulty log is kept as `oqmd_v0_unit_bug.log`. The
     plain regressor and MACE numbers were identical in both runs.
  3. GPU: job 4320324 hit the 15-minute limit before saving (lost); the script was made
     resumable; job 4321247 did 27,150 structures, the rest ran on CPU (174 s); job 4321248
     cancelled by me. About 30 GPU-minutes.
  4. Pure-element references: one-atom fcc and bcc entries of OQMD; 89 elements each.
- Exploration agent (seed 731946; 29 searches, 20 pages): claims 110 to 114. Its first two
  candidates have open data. I downloaded the spin-ice set (Zenodo 10.5281/zenodo.8250892,
  6.5 MB, CC BY 4.0, sha256 1f165c40...) into `data/spinice/` and looked at its format only:
  7 temperatures (250 K to 310 K), 92 to 100 frames each, about 1,000 magnets per frame with
  position, moment direction and axis (+-45 degrees). No correlation was computed; no rule is
  written yet.
