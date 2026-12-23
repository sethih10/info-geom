# Report T2-1b: one model for many alloys (2026-12-23)

Request from the researcher: "so where shall we apply? and complete your test", with a second
agent exploring other applications.

## 1. Result

- **The test is complete and it is negative.** On 3,488 alloy systems, a network that outputs a
  lattice model for an unseen alloy is 39% worse than a plain regressor (133 against 95 meV per
  atom) and worse than the pretrained energy model MACE (101).
- **Where to apply next:** measured data where nobody knows the interactions. Best candidate with
  open data: thermally active artificial spin ice (about 1,000 magnets, 7 temperatures).

## 2. What was run

- Data: a copy of the OQMD database (DFT). All compounds of two elements with at most 4 atoms
  that are arrangements on the fcc or bcc lattice: 30,114 compounds in 3,488 systems.
- Target: mixing energy `E_mix = E_f − x E_A − (1 − x) E_B`, in meV per atom.
  - `E_f`: formation energy of the compound; `E_A`, `E_B`: the pure elements on the same lattice;
    `x`: fraction of element A.
- Network: reads the two elements and the lattice, outputs `w_1, w_2, w_3` and `t`, and predicts
  `E_mix = −Σ_s w_s (1 − π_s) + t (τ − (2x − 1))`.
  - `π_s`: how alike neighbours at distance class `s` are (+1 all alike, −1 all unlike);
    `w_s`: pair coupling at that distance; `τ`: the same for triangles; `t`: triplet term.
- Compared with gradient boosting (a standard regressor) on the same inputs but no lattice model,
  and with MACE-MPA-0. Five splits by alloy system: every test system is unseen.
- Rules: `notes/PREREG.md`, section T2-1b, before any energy was analysed. Details: `notes/LOG.md`.

## 3. Table and figure

| Method | Error on unseen systems (meV/atom) | Metal pairs only |
|---|---|---|
| Plain regressor, no lattice model | 95 [86, 106] | 92 |
| Pretrained energy model (MACE) | 101 [91, 113] | 76 |
| **Network that outputs the lattice model** | **133 [124, 143]** | 124 |
| Same, pairs only | 201 | 138 |
| Predict zero | 469 | 337 |

With 1 to 3 known energies of the new system: network as prior 131 to 133, pair fit alone 313 to
391, MACE 101 to 103.

![oqmd](../results/t2/fig_t2_oqmd.png)

## 4. What it means

- With enough alloys the network does transfer (133 against 469 for no model), unlike with 10.
- But the lattice model is the bottleneck: fitted to each system separately it still misses a
  left-out compound by 109 to 136 meV per atom. Forcing predictions through it throws away
  accuracy that a free regressor keeps.
- The earlier 99% result (T2-0) was for unrelaxed arrangements of one alloy at fixed lattice.
  Across the periodic table with relaxed compounds, pair couplings are not enough.
- For predicting energies, the symmetric lattice model has now lost to a flexible model on every
  task tried. Its remaining assets are the exact answer to "how many-body is this?" and work on
  small data.

## 5. Claims with labels

Claims 110 to 119 in `notes/CLAIMS.md`. Numbers above: `checked`. Exploration: `agent-reported`.

## 6. What failed or surprised

- Three of my five predictions failed: I expected a tie with the plain regressor, an error of 40
  to 70, and a benefit from the prior with one known energy.
- AFLOW and OQMD's own sites were unreachable; a copy of OQMD was used. Its licence is listed as
  "unknown", so none of its per-structure data is in the repository.
- One GPU job was lost to the time limit; one unit bug in my code was fixed before any number
  was used.

## 7. Next step

One recommendation: stop using the method as an energy predictor, and test it as a *measuring
instrument* on the spin-ice data already on disk: is a real array of nanomagnets a pairwise
system, and does that change on cooling? Rules to be written first. The exploration agent puts
the odds of a top-venue finding at 10 to 15%; I have no better estimate.

What would change it: the researcher prefers the quantum-gas-microscope snapshots (agent's first
choice, data terms not yet verified), or decides the method should be dropped.
