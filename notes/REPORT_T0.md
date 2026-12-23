# Report T0: trial run on feasibility and novelty (2026-12-21)

## 1. Result first

- **Feasible: yes.** The mathematics, the code and both data routes work on a CPU in minutes.
- **Novel enough for NeurIPS or ICLR as written: not yet, in my judgement.** The planned
  headline finding (how much of a magnetic order is pairwise) is fixed by the orbit size, by a
  published theorem. In the probe, 32 of 33 magnetic orders were exactly pairwise, and all 32
  were guaranteed to be.
- **The generation route has the stronger signal.** On the MP-20 benchmark a pairwise model of
  the elements on three sites beats independent sites by 2.2 bits per held-out compound
  (13.07 against 15.27) and a one-site-after-another model by 0.5 bits.

## 2. What was run

Commands, versions and seeds: `notes/LOG.md`. Decision rules: `notes/PREREG.md`. CPU only.
M1 and M3 were not run.

## 3. Table and figures

| Trial | What was measured | Result |
|---|---|---|
| M0 | Seven-row acceptance table, two solvers | Reproduced; worst error 3e-5 bits; 22 of 22 tests pass |
| Control A | Random targets of 1 to 3 patterns (with flips): exactly pairwise? | 1,800 of 1,800 |
| Control B | All possible orders on a 4x4 square cell: exactly pairwise? | 4 of 432; median two-body share 51% |
| MAGNDATA probe | 60 entries: how many in S1 (collinear, at most 20 sites) | 33 (56 parsed, 37 collinear) |
| | S1 entries that are exactly pairwise | 32 of 33; exception CrN (92.3%, exact with four-body) |
| | Random patterns on the same cells, 5 or more sites | 36 to 40% exactly pairwise |
| | Uniform nearest-neighbour antiferromagnet recovers the order | 6 of 33 |
| MP-20 pilot | Held-out bits per compound: independent / one-after-another / pairwise | 15.27 / 13.61 / 13.07 |
| | Samples that can be charge-balanced: data / independent / pairwise | 24.7% / 17.2% / 25.4% |

Figures in `results/t0/`: `fig_m0_orders.png`, `fig_controls.png`, `fig_magndata_probe.png`,
`fig_mp20_pairwise.png`. Colours: blue = pairwise, orange = beyond pairwise, aqua = observed
data, grey = baseline, violet = one-site-after-another.

## 4. What it means

Governing statement. For a set `A` of configurations, the uniform distribution `U(A)` lies in
the closure of the two-body family exactly when some couplings `J` make `A` the complete set of
ground states:

    exists J :  A = argmax_s  sum_{i<j} J_ij s_i s_j

(`s_i = ±1` is the spin of site `i`; `J_ij` is the coupling of sites `i` and `j`.) Then the
two-body share of section 4.4 is 100%.

- One pattern `s` with its flip always qualifies: take `J_ij = s_i s_j`. Up to three patterns
  always qualify (Kahle 2010, `agent-reported`; confirmed numerically here).
- Observed magnetic orders keep most of the symmetry of their cell, so their orbits are tiny:
  2 configurations for 24 entries, 4 for 8, 8 for one. The measure therefore reports the orbit
  size, not the physics of the interactions.
- The measure is not empty in general: most *possible* orders on a symmetric cell are not
  pairwise (Control B). Real orders are the special ones. That contrast is a small result, and
  probably known to crystallographers in the language of maximal subgroups (`open`).
- The prediction task itself is not trivial: 28 of 32 orders need couplings beyond the nearest
  shell, and the simplest rule recovers 6 of 33.
- For elements on sites the target is a real population of compounds, not one pattern, so the
  dependence between sites is a property of chemistry. There the pairwise model earns its keep.

## 5. Claims with labels

Full list: `notes/CLAIMS.md`. In short: every number in the table is `checked` (computed
here). Every statement about a paper is `agent-reported`. Two items of the brief change status:
the lemma of section 4.5 is published (Koloydenko 2008); the reviewer criticism of Hu and
Sugiyama could not be re-verified, though the paper concedes the point itself (Remark 4.2).

## 6. What failed or surprised

- Surprise: Control B. I predicted the measure would be trivially 100% everywhere; it is only
  trivial for small orbits, which is where the real data sit.
- Surprise: the undirected pairwise model beat the one-after-another model with a network.
  The one-after-another baselines were only lightly tuned (same small grid).
- MAGNDATA: bulk download needs a registered academic account. Two of 60 files list only the
  magnetic atoms, which breaks the symmetry group; two could not be parsed (disordered).
- The task as posed hands the model the magnetic cell, which reveals the propagation vector.
  The MIT network predicts that vector. Reviewers will call our task the easier one.
- Limits of the MP-20 pilot: no network reads the structure; only three-site types (20% of
  MP-20); relabelling symmetry handled crudely; no comparison with a real diffusion generator.

## 7. Next step: one recommendation, awaiting your decision

**Proposal (a change to D5, so I have not acted on it):** lead with elements on known sites
and its use inside a crystal generator on MP-20; keep magnetic order as the second application,
where symmetry breaking is easiest to show; drop the interaction-order share of M2 as a
headline and replace it by "range of couplings needed" and recovery against baselines.

- Why: the only measured effect with room to grow is on the generation side, the data are 50
  to 100 times larger, and the benchmarks are the ones reviewers know.
- What would change it: if a multi-step diffusion or flow generator already closes the
  2.2-bit gap (claim 25, `open`). That is the next experiment and needs a GPU: I would ask first.
- QM9 is a poor fit: five elements, element identity nearly fixed by geometry (`open`), almost
  no molecular symmetry to break, and a saturated benchmark.
- If magnetic order stays in the lead: you would need to register for MAGNDATA bulk access,
  and the M2 decision rule needs rewriting, since its first row is met without any physics.
