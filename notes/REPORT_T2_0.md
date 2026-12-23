# Report T2-0: disorder probe (2026-12-23)

Request from the researcher: try the method on crystals where two elements mix over the sites
("Go for it"), and "can we apply [the NeurIPS 2023 paper] in some way in our case?".

## 1. Result

- **Pair terms are enough in most alloys.** In 30 alloy cells with exact DFT energies, pair terms
  carry a median 99.1% of the dependence between sites; at least 95% in 21 of 30 cells. This meets
  the bar fixed beforehand (70% of cells) exactly, with nothing to spare.
- **The exceptions are bcc cells** (4 of 10 reach 95%, against 17 of 20 for fcc and hcp).
- **Sugiyama's completion algorithm does not beat ordinary least squares** here: a tie on the
  distribution, worse on energy.
- **The pretrained energy model (MACE) cannot replace DFT** for this purpose.

## 2. What was run

- Data: BA10-18, DFT energies of every arrangement of two elements on fcc, bcc and hcp cells of
  up to 8 atoms, for 10 alloy systems (CC-BY-4.0). No relaxation.
- For each system and lattice, one 8-site cell: all `2^8 = 256` arrangements `s`, each matched to
  its DFT entry (30 of 30 cells matched completely).
- Target distribution: `P_T(s) = exp(−E_f(s) / k_B T) / Z`.
  - `E_f(s)`: formation energy, the energy of arrangement `s` minus that of the pure elements.
  - `k_B T`: temperature in energy units. `T` is set per cell so that the entropy of `P_T` is half
    its maximum (4 of 8 bits): neither frozen nor random. Range 110 K to 4,806 K.
  - `Z`: exact sum over the 256 arrangements.
- Measure: `share_ℓ = 1 − KL(P ‖ P^(ℓ)) / KL(P ‖ P^(1))`.
  - `P^(ℓ)`: closest model with terms on at most `ℓ` sites, tied by the symmetry of the cell.
  - `P^(1)`: independent sites. `share_2` is the part of the dependence that pair terms explain.
- Completion test: hide the energies of half of the distinct arrangements, fit pair terms on the
  rest, predict the hidden ones. Algorithm 1 of the paper ("LBTC") against least squares on the
  energies with the same terms. 30 cells × 10 random masks.
- Energy-model test: MACE-MPA-0 on all 15,890 mixed structures, compared with DFT.
- Rules: `notes/PREREG.md`, section T2-0, written before any energy was read. Commands and five
  deviations: `notes/LOG.md`. 15 GPU-minutes.

## 3. Table and figure

| Question | Measured | Bar set beforehand | Verdict |
|---|---|---|---|
| Cells where pairs explain ≥ 95% | 21 of 30 (70%) | ≥ 70% | pairs suffice (just) |
| Same, one nearest-neighbour coupling only | 9 of 30 (30%) | ≥ 70% | not enough |
| Same, up to three sites / four sites | 29 of 30 / 30 of 30 | | |
| Completion: LBTC better than least squares | 51% of 300 runs | ≥ 60% | tie |
| Completion: energy error, LBTC / least squares | 25 / 18 meV per atom | | least squares better |
| MACE error against DFT | 36 meV per atom | ≤ 15 | fails |
| MACE ranks arrangements like DFT (ρ ≥ 0.9) | 16 of 30 | ≥ 24 of 30 | fails |

![T2-0](../results/t2/fig_t2_probe.png)

Colours: blue pair terms, orange beyond pairs, grey reference method.

## 4. What it means

- A symmetric pairwise model is the right size for this problem: independent sites miss all of
  the dependence, and four-site terms are never needed in these cells.
- The paper's method applies directly (an alloy cell is a `2 × 2 × … × 2` table), and its convex
  fit and its decomposition by order are what produced the numbers above. Its completion
  algorithm, the one new tool the paper offers us, gives no advantage over the standard method of
  the alloy field.
- Extra data cannot be made cheaply with MACE; the comparison that decides the direction needs
  DFT energies.
- Exploratory, not planned beforehand (`results/t2/explore_mace_kl.json`): the distribution implied
  by MACE is a median 1.1 bits from the DFT one, and in 8 of 30 cells further from it than
  independent sites are. The best pair model is 0.03 bits away, but it was fitted to the answer,
  so this shows room for a learned model, not a win.

## 5. Claims with labels

Claims 79 to 98 in `notes/CLAIMS.md`. Measured numbers above: `checked`. Literature:
`agent-reported`, except the NeurIPS 2023 paper (`checked`, read in full).

- Not found after 17 searches: one network that outputs a symmetric pairwise model for many
  alloys. Not found after 4: this decomposition applied to alloys.
- Close neighbours that must be cited: Kristensen et al. 2013 (same objective, one alloy);
  arXiv:2603.21207 (pairs nearly suffice, by energy error); arXiv:2406.17499 (pretrained
  potentials miss mixing energies); arXiv:2603.14695 (small-to-large cells for one alloy).

## 6. What failed or surprised

- Three of my seven predictions were wrong: I expected pairs to explain less (0.85 to 0.97; found
  0.99), the 70% bar to be missed, and LBTC to win the completion test.
- An 8-site cell is a coarse probe: 16 distinct arrangements and two kinds of pair. In 16-site
  cells with MACE energies the pair share is lower (median 97.0%, 11 of 20 cells ≥ 95%), but those
  energies failed the check above, so this is a warning, not a result.
- LBTC did not converge within 5,000 steps in 60 of 300 runs; the verdict is the same without them.
- That pairs dominate alloy energies is known in the alloy field. On its own this result is a
  confirmation in a new measure, not a paper.

## 7. Next step

One recommendation: the deciding test, **one network for all alloys against one fit per alloy**.
Train a network that reads the lattice and the two elements and outputs the pair model; test on
alloy systems it has never seen, given 0, 4, 8 … DFT energies of the new system, against a
cluster expansion fitted to the same energies and against MACE. It wins if it needs clearly fewer
DFT energies. BA10-18 has only 10 systems, so this needs a larger DFT set; I would check size and
licence first and write the rules in `notes/PREREG.md` before training.

What would change it: no larger DFT set that may be used; or the researcher prefers to stop the
disorder direction here.
