# Handoff: where the project stands and how to continue

Last updated: 2026-12-23. Keep this file current: update it in the same commit as any new result.

## If you are a new session: start here

1. `source env.sh && python -m pytest -q` should print "22 passed".
2. Nothing is running: no Slurm job, no background process. Everything is committed and pushed.
3. The last message to the researcher ended with the question "Shall I write the rules and run
   the spin-ice test on the data already on disk?" It has not been answered. Ask again or wait;
   do not start it unasked.
4. If the answer is yes, the first steps are, in this order: (a) append the rules to
   `notes/PREREG.md` before computing any correlation; (b) register the magnet positions of
   `data/spinice/unz/<T>K/coordinates_NNN.dat` to a lattice (columns: x, y, moment x, moment y,
   axis angle of +45 or -45 degrees; positions jitter between frames; the lattice in that paper
   may not be plain square ice, so read the paper, Nat. Commun. 14, 5674 (2023), first);
   (c) reuse `experiments/t3_lattice.py::project_safe` for the fits.

## What is on disk but not in git (under `data/`, on Roihu only)

| Folder | What | Source and licence |
|---|---|---|
| `mp_20`, `qm9`, `geom_drugs` | benchmark sets of T0 and T1 | see `notes/LOG.md`, 2026-12-21 |
| `magndata` probe (60 files) | magnetic structures | Bilbao server; bulk needs the researcher's account |
| `ba10/`, `ba10_cells.npz` | BA10-18 alloy DFT energies | Hugging Face `colabfit/BA10-18`, CC-BY-4.0 |
| `mace/` | MACE-MPA-0 medium weights (79 MB) | see `notes/LOG.md`, 2026-12-23 |
| `oqmd_jarvis/`, `oqmd_lattice.parquet` | copy of OQMD, and its fcc and bcc compounds | Hugging Face `colabfit/JARVIS_OQMD_no_CFID`; licence "unknown": do not redistribute |
| `spinice/` | measured spin-ice states | Zenodo 10.5281/zenodo.8250892, CC BY 4.0 |

## Read in this order

1. `CLAUDE.md`: the researcher's brief. Its working rules (section 3) are binding.
2. This file.
3. The reports, newest first: `notes/REPORT_T2_1b.md`, `notes/REPORT_T2_1a_T3_0.md`, `REPORT_T2_0.md`, `REPORT_T1.md`,
   `REPORT_T0b.md`, `REPORT_T0.md`. One page each.
4. `notes/LOG.md` (what was run, in order, with deviations), `notes/PREREG.md` (rules written
   before each experiment; append only), `notes/CLAIMS.md` (every claim with its label, 1 to 119).

## How the researcher wants the work done

Beyond the brief. The quoted words are the researcher's.

- **Short, plain answers.** "I can't even understand what you are doing, can you tell it briefly
  and very concisely." Say what was tested, what came out, what you suggest. No internal labels
  (T1, part D) without a plain-words gloss. Detail goes in `notes/`.
- **Measure, do not argue.** "do measurement than argument". If a claim can be tested in
  reasonable time with data on disk, run it.
- **Compute.** "we have gpus, you can use test, interactive based on the needs" and "you can
  launch more agents to complete the work faster": GPU jobs on the `gputest` and
  `gpuinteractive` partitions and parallel sub-agents are allowed without asking each time.
  Anything else in the brief's "ask before" list still needs a question (downloads above 1 GB,
  bulk scraping, other shared compute, publishing).
- **Git.** Commit as the researcher (the configured git identity, GitHub user `sethih10`), with
  no Claude author or co-author line. Push new progress to
  `https://github.com/sethih10/info-geom` (branch `main`) as it is made.
- A win cannot be promised and was not; negative results are reported as plainly as positive.

## The question, and the answer so far

Question: is "a network outputs a symmetric pairwise (Ising/Potts) distribution over the sites of
a crystal, exactly normalised" feasible, and novel enough for NeurIPS or ICLR?

- Feasible: yes. The library and its 22 tests work (`python -m pytest -q`).
- Novel enough as it stands: not yet. No experiment so far gives a clear win over a strong
  competitor.

| Step | What was tested | Outcome |
|---|---|---|
| T0 | Magnetic order (60 MAGNDATA files); elements on sites of MP-20; molecules (QM9, GEOM-Drugs); Hu and Sugiyama's own code on QM9 | Pairwise beats independent outputs everywhere; beats a one-site-after-another model only on a small MP-20 pilot; loses on molecules |
| T1 | Pairwise on sites against the researcher's idea (autoencoder with a many-body model on latent bits), one MP-20 task | Pairwise wins by 0.72 bits; ties with a tuned one-after-another model; 0 of 12 latent bits readable |
| T2-0 | Disorder: thermal distribution of two elements on 8-site alloy cells with exact DFT energies (BA10-18) | Pairs carry a median 99% of the dependence, at least 95% in 21 of 30 cells (bar met exactly); Sugiyama's completion algorithm ties with least squares; MACE cannot replace DFT |
| T2-1a | One model for all alloys (the hypernetwork idea of arXiv:2607.07127), leave one alloy out | No transfer with 10 alloys: worse than assuming no interaction |
| T2-1b | The same idea on 3,488 alloy systems (copy of OQMD), against a plain regressor and MACE | Negative: 133 meV/atom against 95 (plain) and 101 (MACE); the lattice model is the bottleneck |
| T3-0 | Many-body method on a lattice theory (Ising, discretised phi^4), exact | Applies trivially (the action is a pair model); after coarse-graining still at least 99.3% pairwise; nothing new |

## Open decision (waiting for the researcher)

Every use of the method as a predictor has now lost or tied. Recommendation given on 2026-12-23:
use it as a measuring instrument on measured data where the interactions are unknown. Candidates
from an exploration agent (claims 110 to 114):

1. Artificial spin ice, Zenodo 10.5281/zenodo.8250892 (CC BY 4.0), already in `data/spinice/`:
   7 temperatures, about 100 frames each, about 1,000 magnets per frame. Only the file format has
   been looked at. Needed before any analysis: a section in `notes/PREREG.md` (windows of at most
   23 magnets, held-out likelihood, a noise floor from shuffled data, frames are correlated in
   time), and registration of magnet positions to the lattice.
2. Quantum-gas-microscope snapshots of the Hubbard model, Harvard Dataverse 10.7910/DVN/1CSVBV:
   files and terms not yet verified.
3. Short-range order in multi-element alloys (Mendeley 10.17632/vt44jzp87k.1).

Wait for the researcher's choice before starting one of these.

Other items still open from earlier: milestones M1 and M3 of the brief were never run; bulk
MAGNDATA needs a Bilbao Crystallographic Server account that only the researcher can register
(use `www.cryst.ehu.eus`; the `.es` host fails TLS); decision D5 (which application leads) was
never formally changed from "magnetic order".

## What is not worth repeating

- MACE-MPA-0 as a source of training energies for alloys (36 meV/atom error; fails the check).
- Sugiyama's completion algorithm against least squares on these cells (tie).
- A latent space over 10 alloys, or any cross-alloy model on BA10-18 alone (too few systems).
- A network that outputs pair couplings as an energy predictor across alloys (T2-1b: loses to a
  plain regressor and to MACE on 3,488 systems).
- Reaching aflow.org or oqmd.org from Roihu (time-outs); Hugging Face and Zenodo work.
- The many-body method on a lattice theory whose action is known to be pairwise.

## Running things

- Cluster: Roihu (CSC). Login and GPU nodes are aarch64. Slurm account `project_2001912`.
  `gputest`: 15 minutes (a job that does not save before the limit loses everything; make long
  loops resumable), `--gres=gpu:gh200:1 --ntasks=1`; about two jobs may be queued at once.
- Environment: `source env.sh` in every shell. Install as in `README.md` (`env/` is not in the
  repository). Home quota is nearly full: `pip install --no-cache-dir`, keep files under /scratch.
- Long runs: `nohup python -u script.py > log 2>&1 &`. Output piped through `grep` or `tail` is
  buffered and looks like a hang. A foreground command is cut off after 10 minutes.
- Data are not in the repository. `notes/LOG.md` records the source, version and checksum of
  each download; `README.md` lists what is missing. The per-experiment scripts in `experiments/`
  each run with one command (docstring at the top of each file).
- Figures: `src/mbo/style.py` fixes one colour per meaning (blue pairwise, orange beyond pairs,
  aqua data, grey reference, violet one-after-another, crimson latent). Use it for every figure.

## Solver notes (cost time once already)

- `experiments/t2_probe.py::project` is adequate for two-state alloy cells. It diverges on badly
  scaled features; use `experiments/t3_lattice.py::project_safe` (unit-spread features, trust
  radius, convergence flag) for anything else, and check the flag.
- Near-deterministic targets push parameters to infinity: higher-order fits at low temperature
  may not converge. Report the pair share only in that regime.
- A pair share above the share of a larger family means a fit did not converge (the families are
  nested). Treat it as a bug, not a result.
