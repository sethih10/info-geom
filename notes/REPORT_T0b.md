# Report T0b: generation route, molecules, and Sugiyama's framework (2026-12-21)

Second and closing report of the trial run. The first is `REPORT_T0.md` (magnetic order).

## 1. Result first

- **Feasible: yes.** Unchanged. Everything ran, exactly normalised, in about 104 GPU-minutes.
- **Novel enough for NeurIPS or ICLR as written: not yet.** Unchanged, with sharper reasons.
- **The pairwise model beats independent outputs on every dataset tried** (1.2 to 2.2 bits).
- **It beats a one-site-after-another model only on crystals.** It leads by 0.5 bits on MP-20,
  trails by 0.4 bits on QM9, and trails by 4.2 bits on GEOM-Drugs.
- **Molecules are the wrong venue.** Given 3D geometry, the elements are already fixed
  (0.006 bits per molecule left to model).
- **Sugiyama's framework works as a model of a population of compounds, and is weak as a
  generator of single molecules**: 3.5% valid with the authors' own code at their main
  setting, 35.6% at the best of their settings (added 2026-12-22, T0-l).

## 2. What was run

Six experiments, T0-f to T0-k. Decision rules: `PREREG.md`. Commands, seeds, deviations:
`LOG.md`. The governing model, for site states `s = (s_1, ..., s_n)` on a structure `G`:

    p(s | G) = exp( sum_i theta_i(s_i) + sum_{i<j} theta_ij(s_i, s_j) ) / Z

`theta_i` scores a state on site `i`; `theta_ij` scores a pair of states; `Z` is the sum of
the numerator over all assignments, computed exactly. Molecules are scored on the whole orbit,
`-log2 sum_{s' in orbit(s)} p(s')`, so that no model gains from the file's atom ordering.
(An orbit is the set of assignments that a symmetry of the skeleton turns into each other.)

## 3. Table and figure

Held-out bits per item, lower is better. All rows `checked` (molecule rows: agent's script,
result files read by me).

| Dataset (test items) | Independent | Pairwise, exact Z | One after another |
|---|---|---|---|
| MP-20, 3-site structure types (1,871) | 15.27 | **13.07** | 13.61 |
| QM9, elements on skeleton (6,642) | 7.33 | 6.15 | **5.75** |
| GEOM-Drugs, elements on skeleton (29,667) | 10.00 | 8.73 (7.88 exact-trained) | **4.51** |

| Other measurements | Result |
|---|---|
| MP-20: top-10 unseen proposals that are real compounds | 17.2% / 45.6% / 34.7% (same order) |
| Molecules whose elements break a skeleton symmetry | QM9 37.9%; GEOM-Drugs 28.4% |
| QM9: bits left once 3D geometry is given | 0.006 per molecule (27.5 without) |
| Many-body approximation of the MP-20 table, by order | one-body 15.27; two-body 14.36; three-body 15.23 |
| Hu-Sugiyama generator on QM9, my reimplementation | 0.12% valid; best explored 28.9% |
| Same, authors' own code (5,000 samples per setting) | 3.5% valid (k = 8); 35.6% (k = 3); reference 72.3% |

Figure: `results/t0/fig_summary.png`. Detail: `fig_geom_drugs.png`, `fig_qm9.png`,
`fig_mp20_generation.png`, `fig_sugiyama_framework.png`, `fig_husugiyama_authors.png`. Grey = independent, blue = pairwise,
violet = one-after-another, aqua = observed data, orange = beyond pairwise.

## 4. What it means

- Dependence between sites is real and a pairwise term captures part of it, everywhere.
- The crystal win is the fragile one. On MP-20 both models had separate parameters for each
  structure type and the one-after-another model was lightly tuned. On GEOM-Drugs, where both
  read the structure through the same network, one-after-another wins clearly.
- The GEOM-Drugs gap overstates the weakness of pair terms: there they sat on bonds only, and
  the exact-likelihood training was stopped early. How much of 4.2 bits remains is `open`.
- Symmetry is common but did not help where expected: the pairwise gain is no larger for
  symmetry-breaking molecules (QM9: 1.18 bits in both groups; GEOM-Drugs: 0.88 against 1.42).
- One finding is clean: a one-after-another model profits from atom ordering. On QM9 it puts
  85% of an orbit's probability on the file's member, worth 0.32 bits it has not earned.
- Order two is the right order for the compound table; order three overfits.

## 5. Claims

`CLAIMS.md` items 29 to 53. Literature is `agent-reported`: no pairwise, exactly normalised
element head in any generator read (3 searches); no use of Sugiyama's line on molecules or
materials (5 searches). Not found is not the same as absent.

## 6. What failed or surprised

- Three predictions of mine failed: "QM9 has almost no symmetry to break"; "the pairwise gain
  is largest where symmetry is broken"; "sharing two-body terms across structure types is
  doubtful".
- The Hu-Sugiyama test was first my reimplementation. On 2026-12-22 the authors' code was run
  at the researcher's request: it gives 12.2% valid where mine gave 0.12%, so mine was not
  faithful. Their decoder moves towards the average of the neighbours' tables, mine did not.
  No setting of theirs reached 50%. 71% of molecules share their two-body code with another.
- GEOM-Drugs: one-after-another training had not converged; exact training was 8 epochs.
- Not run: any published diffusion or flow generator as a baseline; M1; M3.

## 7. Recommendation

Keep the path proposed in `REPORT_T0.md`: elements on crystal sites leads, magnetic order
second. Before any further build, run one deciding experiment on MP-20: all structure types
and site counts, one network reading the structure, pairwise against a properly tuned
one-after-another model, threshold written first.

What would change it: if one-after-another wins there too, accuracy is not the paper. What is
left is exact symmetry and exact normalisation, which I judge too thin alone; the next step
would then be a symmetric model with more capacity (a mixture over `theta`, decision D9).
