# Report T2-1a and T3-0: the hypernetwork idea on alloys, and the many-body method on a lattice theory (2026-12-23)

Request from the researcher, after pointing to arXiv:2607.07127: "first try on your alloy things
and then see if many body can be used on lattice theory problem".

## 1. Result

- **Alloys: no transfer with 10 alloys.** A model that predicts the pair model of an alloy it has
  never seen is 9.6 bits from the true distribution (median). Assuming no interaction at all gives
  4.0 bits; the pretrained energy model MACE gives 1.1.
- **Lattice theory: the method applies, and finds nothing new.** The theory is already a pair
  model, so the fit returns the action itself. Even after one coarse-graining step, pair terms
  keep at least 99.9% (Ising) and 99.3% (field theory) of the dependence.

## 2. What was run

- Alloys. For each of the 30 cells of T2-0, fit the symmetric pair model to the exact thermal
  distribution: `log p(s) = −[h Σ_i s_i + Σ_o J_o Σ_{(i,j)∈o} s_i s_j] / k_B T − log Z`.
  - `s_i = ±1`: which element sits on site `i`. `h`: field. `J_o`: coupling of pair class `o`
    (pairs related by symmetry share one coupling). `Z`: exact sum over 256 arrangements.
  - Hypernetwork: a ridge regression from the two elements (electronegativity, radius, group) to
    `(h, J_o)`. Leave one alloy system out, 10 times.
  - Score: `KL(P_true ‖ P_predicted)` in bits, at the temperature of T2-0.
- Lattice theory. 2D Ising `p(s) ∝ exp(K Σ_<xy> s_x s_y)` on 4 × 4 and 6 × 6 sites, and the
  field theory `p(φ) ∝ exp(−S)`, `S = Σ_x [½ Σ_μ (φ_{x+μ} − φ_x)² + ½ m² φ_x² + λ φ_x⁴]` with the
  field limited to five values, on 3 × 3 and 4 × 4 sites. Everything exact, no sampling.
  - Step A: fit the pair model to the theory itself.
  - Step B: sum out every second site (one coarse-graining step), then measure
    `share_2 = 1 − KL(P ‖ P^(2)) / KL(P ‖ P^(1))`, the part of the dependence that pairs explain.
- Rules: `notes/PREREG.md`, section "T2-1a and T3-0". Commands and repairs: `notes/LOG.md`.

## 3. Table and figures

| Alloy never seen in training (30 cells) | Median distance (bits) | Energy error (meV/atom) |
|---|---|---|
| Pair model fitted to the answer (lower bound) | 0.03 | 19 |
| Pretrained energy model, MACE | 1.1 | 26 |
| No interaction | 4.0 | 38 |
| One model for all alloys | 9.6 | 59 |
| Average pair model of the other alloys | 10.6 | 46 |

| Lattice theory | Measured | Rule | Verdict |
|---|---|---|---|
| Ising: fit returns the coupling | error ≤ 5e-8 | ≤ 1e-6 | pass |
| Field theory: fit returns the distribution / the couplings | 1e-10 bits / not recovered | 1e-8 / 1e-6 | pass / fail |
| Pair share after coarse-graining, lowest value | 99.91% Ising, 99.27% field theory | ≥ 95% | pairs suffice |
| Where the part beyond pairs is largest (Ising) | K = 0.35 | critical K = 0.44 | within 0.1 |

![alloys](../results/t2/fig_t2_hyper.png)
![lattice](../results/t3/fig_t3_lattice.png)

Colours: blue pair model, orange beyond pairs, grey reference methods.

## 4. What it means

- The hypernetwork idea needs many training systems. The paper had 361 for one theory; we have
  10 alloys with 10 different elements, and the couplings of a new alloy cannot be guessed from
  them. Going through a latent space does not help (9.7 bits).
- The latent axis of the 10 fitted alloy models follows the electronegativity difference of the
  two elements (rank correlation 0.71; bar was 0.8, 10 points). Suggestive, not a result.
- For a lattice theory the many-body model is not an approximation: the action is a pair model.
  So the method cannot improve on what the paper does (sampling large lattices); it replaces the
  sampler's 19,689 weights by the two or three numbers of the action, which were known.
- Its hard limit is size: exact normalisation needs every joint state, about 10^7 at most, which
  is 23 two-state sites. The paper's lattices (36 to 121 continuous sites) are out of reach.
- The metric of the model family (Fisher information) peaks near the transition, as the paper's
  latent metric does. This is the specific heat: textbook physics, not a finding.

## 5. Claims with labels

Claims 99 to 109 in `notes/CLAIMS.md`. Numbers above: `checked`. The paper: `agent-reported`.
Not found after 2 searches: the many-body method applied to a lattice field theory.

## 6. What failed or surprised

- The field-theory couplings were not recovered one by one, although the distribution was. The
  outer field values almost never occur, so several couplings are undetermined in practice.
- The first solver diverged on the field theory and was replaced before any result was used.
- Two of my ten predictions failed; one was half right (`notes/LOG.md`).
- Coarse-graining creates far fewer higher-order terms than I expected (0.09% at most, not 3%).

## 7. Next step

Unchanged: the only version of "one model for all alloys" worth testing needs hundreds of alloy
systems with DFT energies (AFLOW library, pending the researcher's yes). The lattice-theory
direction should stop here: the method fits it exactly and adds nothing.

What would change it: a lattice problem where the interactions are *not* known to be pairwise
(for example effective models from experiment), which is where a measure of "how pairwise" is
worth having.
