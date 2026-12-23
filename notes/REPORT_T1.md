# Report T1: two routes on one task (2026-12-22)

Question from the researcher: "go for the both and let's check who is right or better".

## 1. Result

- **Between the two routes, the pairwise model on the sites wins**: it is 0.72 ± 0.04 bits per
  compound better than the many-body model on latent bits.
- **Neither route beats a properly tuned one-site-after-another model.** That model is 0.15 ± 0.04
  bits ahead of the pairwise model, inside the tie band of 0.2 bits fixed beforehand.
- **No latent bit is readable**: 0 of 12.

## 2. What was run

- Task: given a structure type of MP-20 (space group, Wyckoff letter and multiplicity of each
  distinct site; no geometry), give a probability to every assignment of 89 elements to the sites.
- Data: 11,975 training, 4,071 validation, 4,031 test structures with at most three sites.
  Score on the 4,005 test compounds that are not in training.
- Score: `-log2 Σ_{s' ∈ O(s)} p(s' | type)`, in bits; lower is better.
  - `s`: the observed assignment of elements to sites.
  - `O(s)`: its orbit, all relabellings of interchangeable sites that give the same crystal.
  - Every model is normalised exactly, by summing over all `89^n` assignments (`n` ≤ 3 sites).
- Route A, on the sites: `log p(s) = Σ_i θ_i(s_i) + Σ_{i<j} e_{s_i}ᵀ M_ij e_{s_j} − log Z`.
  - `e_a`: learned vector for element `a`; `M_ij`: small matrix for the pair of sites; `Z`: exact.
  - Compared with independent sites and with a one-site-after-another model (each site
    conditioned on the ones already filled). 42 settings tried for each, on validation only.
- Route B, on latent bits: an autoencoder (a network that compresses each compound to a code and
  rebuilds it) with `K` = 12 binary bits `z`, then a many-body model on the bits:
  `p(s) = Σ_z p(z | type) Π_i p(s_i | z, type)`, summed exactly over all `2^12` codes.
- Rules and thresholds: `notes/PREREG.md`, section T1, written before any training.
- Commands: `notes/LOG.md`. Seeds 0, 1, 2. 104 GPU-minutes in total. Two agents ran the routes;
  the comparison between routes is mine: `python experiments/t1_compare.py`.

## 3. Table and figure

| Model | Held-out bits | Against pairwise on sites, paired | Top-10 proposals real |
|---|---|---|---|
| Independent sites | 13.73 ± 0.07 | +1.71 ± 0.05 | 15% |
| Latent bits, no model of the codes | 12.93 ± 0.06 | | |
| Latent bits, two-body | 12.78 ± 0.06 | +0.76 ± 0.04 | 30% |
| Latent bits, three-body (route B) | 12.75 ± 0.06 | **+0.72 ± 0.04** | 31% |
| Pairwise on sites (route A) | 12.03 ± 0.07 | 0 | 52% |
| One site after another, tuned | 11.88 ± 0.06 | **−0.15 ± 0.04** | 46% |

![T1](../results/t1/fig_t1.png)

Colours: grey independent, blue pairwise on sites, violet one-after-another, crimson latent bits.

## 4. What it means

- **Where the interactions live matters.** Pair terms between sites capture 1.71 bits over
  independent sites. A code of 12 bits with independent sites given the code captures 0.99.
- **The many-body model on the codes does little.** Removing it altogether (all codes equally
  likely) costs 0.18 bits. The decoder does the work.
- **Two-body is enough for the codes** (89% of what order three gives), but this depends on the
  noise used in training: 65% without it.
- **The codes are not readable.** The strongest link between a bit and a chemical descriptor
  (contains oxygen, contains a transition metal, and seven more) is 0.11 on a scale from 0 to 1;
  the bar was 0.3. Nothing in the training rewarded readable bits, so this is not surprising.
- **On accuracy, pairwise and one-after-another are level.** The gap is 0.10 bits on the mean of
  three seeds, and it reverses (+0.11 for pairwise) in models trained with four-site structures
  added. Pairwise has 107 thousand parameters against 363 thousand.
- **The earlier pilot overstated the pairwise model.** Its lead over one-after-another (0.54 bits
  on 32 types) came from an untuned competitor.

## 5. Claims

`notes/CLAIMS.md`, items 67 to 78. Scores and paired differences: `checked`, recomputed from the
per-compound files. Tuning counts, convergence, proposal rates and the readability table:
`agent-reported`. Scope of the route B result: one design only (binary bits, per-site decoder, no
geometry); continuous latents and diffusion latents are `open`.

## 6. What failed or surprised

- All four of my predictions held (tie; B behind A; two-body mostly enough; under half readable).
- Bits favour one-after-another, proposals favour pairwise (52% against 46%; no error bars).
- Training route B end to end was worse than two stages, by 0.33 bits.
- Every model scores 0.2 to 0.35 bits worse on test than on validation.
- Route B had fewer settings tried (22) than each route A model (42).
- Departures from the written rules are listed in `notes/LOG.md`. One to note: route A's
  evaluation script was rehearsed once on throwaway models, which read the test split.
- Not handled: equivalent settings of the same crystal (origin shifts).

## 7. Recommendation

Keep the path: elements on crystal sites, pairwise model on the sites. Do not pursue the latent
route in the form tested. Stop looking for an accuracy win over one-after-another models on this
task; the paper cannot rest on it.

Next step, to be approved: measure on the trained pairwise model whether its tables `θ_ij(a, b)`
are readable chemistry (charge balance, electronegativity), with the same yardstick used for the
latent bits. This uses saved models and no GPU.

What would change it: if the pair tables are no more readable than the latent bits, the method
has neither an accuracy nor an interpretability advantage on crystals, and I would advise against
a NeurIPS or ICLR submission on this line.
