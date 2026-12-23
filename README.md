# mbo: symmetric many-body models for order on crystals

Brief: `CLAUDE.md`. Reports: `notes/REPORT_T0.md` (magnetic order), `notes/REPORT_T0b.md` (generation, molecules, closing verdict), `notes/REPORT_T1.md` (pairwise on sites against a many-body model on latent bits), `notes/REPORT_T2_0.md` (disorder probe on binary alloys), `notes/REPORT_T2_1a_T3_0.md` (one model for all alloys; many-body method on a lattice theory), `notes/REPORT_T2_1b.md` (the same on 3,488 alloy systems).

**Continuing this work in a new session: read `notes/HANDOFF.md` first.**

## Install (Roihu, aarch64 nodes)
    module load python-pytorch/2.13
    python3 -m venv --system-site-packages env && source env/bin/activate
    pip install pymatgen==2026.10.24 spglib==2.8.0 rdkit==2026.09.3 igraph==1.0.0
    pip install --no-cache-dir mace-torch==0.3.17   # T2 only; brings ase 3.30.0 and e3nn 0.4.4
Afterwards, in every shell: `source env.sh`.

## Run
    python -m pytest -q                         # M0 acceptance and unit tests
    python experiments/t0_m0_table.py           # M0 table
    python experiments/t0_controls.py           # controls on the interaction-order measure
    ./experiments/t0_fetch_probe.sh             # 60 MAGNDATA files, slowly
    python -I experiments/t0_magndata_probe.py  # magnetic probe
    python -I experiments/t0_mp20_sites.py      # MP-20 -> elements on sites
    python experiments/t0_mp20_pairwise.py      # independent vs pairwise vs one-after-another
    python experiments/t0_mp20_indep_check.py
    python experiments/t0_figures.py            # figures of the first report, from saved results
    python experiments/t0_figures_generation.py # second report: see notes/LOG.md for the experiments
    python experiments/t0_figures_qm9.py
    python experiments/t0_figures_geom.py
    python experiments/t0_figures_husugiyama_authors.py  # needs third_party/Pseudo-Nonlinear, see notes/LOG.md
    python experiments/t1_compare.py && python experiments/t1_figures.py  # T1: comparison of the two routes, from saved results
    # T2-0, disorder probe. Data: BA10-18 (Hugging Face `colabfit/BA10-18`, revision 1219da54) in data/ba10/;
    # MACE-MPA-0 medium weights in data/mace/. Sources and checksums: notes/LOG.md.
    python experiments/t2_ba10_prep.py          # match every arrangement of each 8-site cell to its DFT entry
    python experiments/t2_probe.py              # share of dependence by order; completion test
    sbatch experiments/t2_mace.sbatch dataset   # MACE on the data set (GPU, 8 min); then `cells16`
    python experiments/t2_mace.py --stage post  # MACE against DFT
    python experiments/t2_figures.py
    python experiments/t2_hyper.py              # T2-1a: one model for all alloys, leave one alloy out
    python experiments/t3_lattice.py            # T3-0: many-body method on Ising and phi^4, exact
    python experiments/t2_oqmd_prep.py          # T2-1b: OQMD compounds on fcc and bcc lattices (needs data/oqmd_jarvis/)
    sbatch experiments/t2_oqmd_mace.sbatch      # MACE on them; resumable, repeat until it prints "done"
    python experiments/t2_oqmd.py               # one model for many alloys against a plain regressor and MACE
    python experiments/t3_figures.py
Results and figures land in `results/t0/`, `results/t1/`, `results/t2/` and `results/t3/`. Decision rules are in `notes/PREREG.md`.

## Layout
`src/mbo/` library (projection, symmetry, exact, style) · `tests/` · `experiments/` ·
`results/` (never edited by hand) · `notes/` (LOG, PREREG, CLAIMS, reports) · `data/` (downloads).

## Not in this repository
`env/` (virtual environment), `data/` (downloads: MP-20, QM9, GEOM-Drugs, 60 MAGNDATA files, BA10-18,
MACE weights), `third_party/Pseudo-Nonlinear` (github.com/sleepymalc/Pseudo-Nonlinear, commit 2b316b6a),
model checkpoints (`*.pt`) and two large regenerable result files. Sources, versions and checksums
are in `notes/LOG.md`; `.gitignore` lists what is left out.
