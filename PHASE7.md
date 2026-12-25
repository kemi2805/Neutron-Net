# Phase 7 — discovering QURs from the latent space (rounds 1–3)

**Setup.**
- **Model:** the z = 16 auto-decoder of Phase 6 (PHASE6.md), three seeds, trained on the 800 train EOSs of EOS/106.
- **Stars:** everything is scored on the **100 test EOSs** (codes fitted on all their stars), on **stable**, valid stars only (the frames' `stable_mask`).
- **Code:** `src/discovery/` (observables.py, score.py, baseline.py, search.py). Tests: `tests/test_discovery.py`.
- **Results:** `reports/phase7/` (search_*.json, search_M_z16.md, latent_vs_data_M_z16.png).

```bash
python -m src.discovery.search RUN_DIR [--device cpu]       # per trained model, ~2.5 min on 40 CPU cores
```

## 1. Method

**Observables**, all as logarithms (relative scatter):
- **Frame channels:** M/M_TOV, R_e/R_TOV, R_p/R_e (proper), χ, Ī, T/W, M₀/M.
- **Derived:**
  - C = M/R_e = (M/R_e)~ C_TOV;
  - MΩ = χ/Ī;
  - σ = Ω²R_e³/M = χ²/(Ī²C³).
- **Left out:** η and Ω/Ω_K are coordinates fixed at mass shedding.
- **Excluded subsets:** those that are exactly dependent by construction ({χ, Ī, MΩ}, {MΩ, σ, C}).
- **C_TOV in the latent world:** a ridge-regularised quadratic head ln C_TOV(z) fitted on the training codes. On the test EOSs it reaches R² = 0.9994–0.9999. A linear head (R² 0.98) left a ~1 % error in its gradient that leaked into every relation containing C.

**Score** (codimension 1; plan Phase 7.2):
- For each star (the decoder at the star's (x, u) and its EOS code z) the score is N = (1 − P_T) ∂y_S/∂z.
  - T is the star family's tangent: span{∂/∂ln x, ∂/∂u} for triples on the 2-D domain, ∂/∂ln x for pairs along a row.
- **Weighting:** z is whitened with the covariance of the training codes. |N Σ^½| is then, to first order, the **standard deviation over the EOS population of the star's displacement off the relation**.
- **Reported number:** divided by the normal component n_i of a member, it becomes that member's scatter at fixed others, the number published QURs quote.
- **Aggregation:** the median over stars where the member is resolvable (|n_i| ≥ 0.1), plus the p90. The best-resolvable member is reported as the dependent.
- **Invariance:** the score is invariant under reparametrisations of (x, u) and of z, since Σ transforms with z.

**Domains:**
- triples on the 2-D domain, rotating stars from the first rotating row (u = 0.2) to the last node below mass shedding (118 candidates, 139,758 stars);
- pairs along the static row (6 candidates) and along the Kepler row (45).

**Controls:**
1. **Synthetic ground truth (tests).** An exactly universal relation scores 0. A near-miss with a known 2 % × σ shift is measured to within 5 %. The naive per-observable spread is large for both, so it cannot tell them apart.
2. **Model-free control.** For each candidate and the same dependent member, a polynomial relation (degree 6 for triples, 8 for pairs, in logarithms) is fitted on the **RNS frames** of the training EOSs and scored on the test EOSs, with no network involved. The robust standard deviation (1.4826 × median |residual|) is reported.
3. **Seeds:** the ranking is recomputed for each of the three seeds.

## 2. Validation

| | triples, 2-D | Kepler-row pairs | static-row pairs |
|---|---|---|---|
| rank correlation (Spearman) latent vs model-free, per seed | **0.95**, 0.95, 0.95 | 0.79, 0.81, 0.80 | 0.60 (6 pairs) |
| latent / model-free scatter, median (16–84 %) | **1.25** (1.02–1.51) | 1.12 (0.97–1.67) | 1.26 (0.71–1.52) |
| latent ranking, seed vs seed | 0.999, 1.000 | 0.993, 0.998 | 1.0, 1.0 |

The latent score agrees with the model-free scatter **in order and in size** over 1.5 decades, from 0.1 % to 5 % (figure).

**Known cases:**

| relation | expected | latent | model-free | rank |
|---|---|---|---|---|
| (M~, R~, C), negative by construction: C = (M~/R~)·C_TOV | ≈ spread of ln C_TOV ≈ 5.6 % | 6.0 % | 4.1 % | **118 / 118** |
| static M₀/M(C), binding energy (Breu & Rezzolla 2016) | universal | 0.36 % | 0.32 % | **1 / 6** |
| Kepler-row C(MΩ): Ω_K ≈ 0.98 √(M/R_e³) | near-exact | 0.31 % | 0.17 % | 3 / 45 |
| Ī(C, χ) (BR16: L∞ ≈ 9 %) | quasi-universal | 1.7 % | 1.7 % | 63 / 118 |
| R_p/R_e(C, σ) (Papigkiotis et al.: max 2.8 %) | quasi-universal | 0.61 % | 0.41 % | 38 / 118 |
| static M~ vs R~ (the plan's known negative) | not universal | 1.5 % median, **16 % p90** | **19 %** | 3 / 6 |

The static M–R pair is the one clear disagreement in size. For relations that are far from universal, the first-order (linear) estimate fails, and the median over stars hides a wide distribution. This does not affect the small-scatter end that discovery cares about. It is why every candidate is checked on the data.

## 3. Candidates (seed 0; range over the three seeds in brackets)

Scatter is the relative population scatter of the dependent member at fixed others. "Naive" is the spread of that member alone at fixed (x, u), which a universality claim must beat. The decoder's own reconstruction error of the dependent member is far below the scatter in every row.

**Triples on the 2-D domain (top 12 of 118):**

| subset | dependent | latent | model-free | naive |
|---|---|---|---|---|
| Ī, T/W, MΩ | MΩ | 0.18 % (0.16–0.18) | 0.11 % | 9.9 % |
| χ, Ī, T/W | χ | 0.18 % (0.16–0.18) | 0.11 % | 2.1 % |
| χ, T/W, MΩ | χ | 0.19 % (0.17–0.19) | 0.12 % | 2.1 % |
| R_p/R_e, T/W, M₀/M | R_p/R_e | 0.22 % (0.22–0.23) | 0.43 % | 0.63 % |
| Ī, M₀/M, C | M₀/M | 0.25 % (0.24–0.25) | 0.18 % | 1.2 % |
| R_p/R_e, M₀/M, C | M₀/M | 0.26 % | 0.20 % | 1.2 % |
| M₀/M, C, σ | M₀/M | 0.28 % (0.28–0.29) | 0.24 % | 1.2 % |
| M₀/M, MΩ, σ | M₀/M | 0.28 % | 0.24 % | 1.2 % |
| M₀/M, C, MΩ | M₀/M | 0.28 % | 0.24 % | 1.2 % |
| χ, T/W, C | χ | 0.29 % (0.28–0.29) | 0.18 % | 2.1 % |
| T/W, M₀/M, C | M₀/M | 0.29 % | 0.21 % | 1.2 % |
| χ, T/W, M₀/M | M₀/M | 0.30 % (0.30–0.32) | 0.71 % | 1.2 % |

**Kepler row (top 4 of 45):**
- M₀/M(MΩ): 0.18 % latent, 0.14 % model-free;
- M₀/M(C): 0.20 % and 0.17 %;
- C(MΩ): 0.31 % and 0.17 %;
- M₀/M(Ī): 0.41 % and 0.38 %.

**Static row:** M₀/M(C) is the best pair, at 0.36 % latent and 0.32 % model-free.

**Reading the top of the list:**
1. **χ, Ī and T/W lie on one surface to ≈ 0.1–0.2 %** over the whole stable rotating domain, about 10× tighter than Ī(C, χ).
   - Since T = JΩ/2 and Ω = χ/(Ī M), it follows that T/W = (χ²/2Ī)·M/|W|.
   - So the relation says |W|/M, the gravitational binding energy per unit mass, is an almost exact function of (Ī, χ), much tighter than of compactness.
   - Whether this is known still has to be checked against the literature. It is the leading candidate for closed-form fitting and validation. *(Round 2, section 10: its static limit and a one-variable dimensional rotating version are published; the two-variable form is not.)*
2. **Binding-energy relations M₀/M(C, spin) are universal to ≈ 0.2–0.3 %,** on rotating stars and on both rows. That is consistent with Breu & Rezzolla's BE/M(C, j) and a good sign that the method recovers known physics.
3. **R_p/R_e(T/W, M₀/M)** is the one top candidate where the latent score (0.22 %) is *below* the model-free scatter (0.43 %). Either the polynomial is too stiff for it, or the decoder smooths the relation. It needs a closer look before any claim. *(Round 2, section 8: the degree-6 polynomial was too stiff; at degree 12 the data give 0.218 %, matching the latent.)*

## 4. Caveats

- **One EOS family.** Everything is over EOS/106, and "universal" means universal over that population. The pQCD families (`pqcd_v1` Hebeler, `pqcd_v2` Drischler N3LO) are the next test. The `pqcd_v1` grid is running.
- **Linear estimate.** The latent score is first order in the EOS spread. It is accurate at the small-scatter end (latent/data = 1.0–1.5) and underestimates strongly non-universal relations (static M–R).
- **Domain.** Stable stars from u = 0.2 to just below mass shedding. The slow-rotation region (u < 0.2) has no grid data, and the decoder's static row is ~3e-3 off zero in χ, Ω/Ω_K and T/W.
- **No Q̄.** The quadrupole is verified in RNS but not yet in the frames, so the I-Q tests ({Ī, Q̄, χ} vs {Ī, Q̄, f}, f in Hz) are still to come (done in §20).

# Round 2

**Code.**
- `src/discovery/critical_pairs.py`: pairs on the critical line and boundary relations.
- `src/discovery/sequences.py`: Krüger–Celato sequences.
- `src/discovery/breaking.py`: maps, spectra and EOS directions.
- `src/discovery/representations.py`: the decoder and PCA-k behind one interface.

**Results:** `reports/phase7/round2/`. Same model, test EOSs and stable stars as round 1. All runs together take about 20 min on one 40-core Goethe node.

```bash
python -m src.discovery.critical_pairs RUN --rns-lines rns_critical_lines.npz --phase5 phase5_eos.csv --workers 40
python -m src.discovery.sequences RUN [--pca k]
python -m src.discovery.breaking RUN [--pca k]
python -m src.discovery.search RUN --pca 16             # PCA as a linear decoder
python -m src.discovery.search RUN --deg-triple 12 --deg-pair 12
```

## 5. Pairs on the critical line and boundary relations

**Method.**
- The decoder's critical line, (∂M/∂ln x)_J = 0 by autograd (PHASE6.md), is traced for every test EOS.
- y = j/j_Kep, where j_Kep is χ at the line's end on the Kepler row: one constant per EOS, as in Musolino et al.
- The line and j_Kep both move when the EOS changes, so the latent scatter at fixed y is taken by **central finite differences of the whole construction** along each whitened latent direction (z ± 0.2 Σ^½ e_k, 33 traces per EOS). This includes the motion of the line and the change of j_Kep, with no implicit-function algebra.
- **Control:** the RNS grid's own critical lines (Phase 5, `rns_critical_lines.npz`) of the same test EOSs. The robust spread of ln Q at fixed y, of ln ℛ, and of the residual of a quadratic ln j_Kep(ln C_TOV) fitted on the train EOSs.
- 99 of 100 test EOSs had complete lines under all perturbations.

| relation | latent | RNS lines | latent / RNS |
|---|---|---|---|
| M_crit/M_TOV at fixed y, y = 0.25 / 0.5 / 0.75 / 1 | 0.11 / 0.46 / 1.08 / 2.07 % | 0.09 / 0.41 / 0.99 / 1.92 % | 1.06–1.14 over the whole line |
| R_p/R_e (proper) at fixed y, same y | 0.17 / 0.67 / 1.40 / 2.23 % | 0.15 / 0.58 / 1.22 / 1.88 % | 1.09–1.19 |
| ℛ = M_crit(y = 1)/M_TOV | 2.07 % | 1.92 % | 1.08 |
| j_Kep | 2.45 % | 2.54 % | 0.96 |
| j_Kep at fixed C_TOV (Most et al.'s χ_Kep(C_TOV)) | 2.42 % | 2.77 % | 0.87 |

**Reading.**
- **The relation itself.** The latent score reproduces the scatter of the paper's relations along the whole critical line to 6–19 %. M_crit/M_TOV(j/j_Kep) is universal to 0.1 % at low spin and 2 % at mass shedding (robust σ), consistent with BR16's "< 2 % at the largest j". For ℛ, Musolino et al.'s 95 % interval (+0.047 / −0.040 on 1.244) corresponds to σ ≈ 1.8 %.
- **j_Kep is not a function of C_TOV in this population**, in the latent and in the data alike. In the RNS data, corr(ln j_Kep, ln C_TOV) = 0.16 (0.12 for BR16's j_Kep).
  - Most et al.'s χ_Kep = 0.045/√C_TOV + 1.112√C_TOV predicts a log-slope of 0.38, i.e. 2.1 % of spread from C_TOV alone. That contribution is absent.
  - On our EOSs the formula is offset by +7.8 % and scatters by 2.85 %, more than j_Kep itself (2.4 %).
  - The C_TOV range of EOS/106 (0.239–0.321) is narrower than Most et al.'s calibration set; the pQCD families will tell whether this is a property of the population. (They do not change it: §22.3.)

## 6. Krüger–Celato sequences (rank-1 pairs)

**Definition.** Along each constant-ε_c column, from the static star (*) to the Kepler model (K):
- Q_n = (Q − Q_*)/(Q_K − Q_*) against Ω_n = Ω/Ω_K;
- Ω ∝ χ/(Ī M~) within one EOS.

**Domain:** x ≤ 1 as in Krüger & Celato, stable stars, 0.2 ≤ u ≤ 0.9956.

**Quantities:** M, M₀, R_e, T/W and the proper R_p/R_e. I is left out: it needs the static Ī, which the frames mask. Krüger & Celato use the coordinate axis ratio, so their R_p/R_e fit is not compared. A side note: the coordinate ratio's Q_n equals u² exactly, by the grid's construction, and the proper one nearly so.

**Two kinds of breaking:**
- **By the EOS at fixed x:** the latent score with the column as the tangent.
- **By x within one EOS:** columns' curves lie apart. To first order this is the slope n·∂_s y / |n_Q| times the spread of ln x over the columns.

**Metric.** Relative errors of Q_n blow up at slow rotation, where Q − Q_* → 0. The decoder floor of ln M_n is 1.3 %, as large as the scatter. The number reported is therefore the relative error of Q given its column's end points, δ ln Q_n · |1 − Q_*/Q|, which is what Krüger & Celato quote.

**Control:** polynomials in ln Ω_n on the RNS frames, fitted three ways (all train stars; per column; per test EOS over its own columns), robust σ of the pooled test residuals.

| Q | EOS at fixed x: latent / data | within EOS: latent / data | total: latent / data | data total p99 / max | published f on our stars: robust σ / p99 / max | K&C's own p99 / max |
|---|---|---|---|---|---|---|
| M | 0.110 / 0.082 % | 0.080 / 0.111 % | 0.15 / 0.13 % | 0.9 / 1.2 % | 0.16 / 1.3 / 1.5 % | 0.80 / 2.29 % |
| M₀ | 0.108 / 0.081 % | 0.088 / 0.117 % | 0.15 / 0.13 % | 1.0 / 1.2 % | 0.16 / 1.3 / 1.6 % | 0.81 / 2.29 % |
| R_e | 0.16 / 0.22 % | 0.13 / 0.25 % | 0.23 / 0.21 % | 1.2 / 2.3 % | 0.14 / 1.0 / 2.2 % | 0.74 / 1.31 % |
| T/W | 0.61 / 0.43 % | 0.45 / 0.44 % | 0.89 / 0.59 % | 5.8 / 17 % | 1.3 / 8.7 / 22 % | 4.59 / 10.6 % |
| R_p/R_e (proper) | 0.24 / 0.31 % | 0.26 / 0.34 % | 0.40 / 0.32 % | 1.6 / 3.7 % | — | (coordinate) 1.39 / 2.35 % |

**Reading.**
- **A known positive, reproduced.** The normalised sequences are universal to 0.1–0.2 % (robust σ) for M, M₀, R_e and R_p/R_e, and 0.6 % for T/W.
  - The latent agrees with the data to a factor 0.7–1.5 in each part.
  - Krüger & Celato's published f describes our stars at about their own quoted accuracy (p99 1.3 % vs their 0.8 % for M), with a median offset of +0.12 % in M.
- **x breaks the relation as much as the EOS does** (the two parts are comparable in every row). A one-function-of-Ω_n relation cannot get below this without an x-like second variable.
- **PCA-16** gives similar totals (M 0.13 %, T/W 0.87 %) but a smaller within-EOS part (0.03 % for M): a global linear model smooths the x-dependence.

## 7. PCA as a linear decoder (baseline)

**Setup.** PCA-k is fitted on the same train EOSs and normalised frames. Its codes for the test EOSs come from the masked encoder. Its derivatives:
- along s and along u (rotating rows only) from cubic splines of the mean and of each component;
- along z from the components themselves, which are the same for every EOS.

It is scored exactly like the decoder (`--pca k`).

| | decoder z = 16 | PCA-16 | PCA-24 |
|---|---|---|---|
| triples, Spearman vs model-free (deg 6) | **0.95** | 0.89 | 0.87 |
| triples, latent / model-free, median (16–84 %) | **1.25** (1.02–1.51) | 1.54 (1.30–2.10) | 1.55 (1.31–2.41) |
| Kepler-row pairs, Spearman | **0.79** | 0.22 | 0.17 |
| triples, ranking vs decoder | 1 | 0.93 | 0.91 |
| χ(Ī, T/W): latent (model-free 0.11 %) | **0.18 %** | 0.35 % | 0.36 % |
| reconstruction floor of χ / Ī (2-D) | **0.03 / 0.07 %** | 0.17 / 0.63 % | 0.10 / 0.28 % |

**Reading.**
- PCA finds the same families at the top of the list: R_p/R_e(T/W, M₀/M), χ–Ī–T/W, M₀/M(·, C). A linear model of the frames already carries the leading universality structure.
- It measures it worse: its scatters are 2–3× the data for the tightest relations, and its floor (reconstruction error) is as large as the scatter itself. More components (24) lower the floor but not the score. The EOS response of a linear model is the same everywhere, so it cannot follow how the relation's breaking changes over the domain.
- It fails on the Kepler row (Spearman 0.2), where the decoder holds (0.8).
- So PCA is a weaker instrument for the same search, as Phase 6 found for reconstruction (45× at z = 16).

## 8. The model-free control, revisited

**Stiffness.** The round-1 control used a degree-6 polynomial for triples. A degree sweep (3, 6, 9, 12) on the breaking candidates shows it converges by degree 9–12 for every relation (e.g. χ(Ī, T/W): 0.33 / 0.114 / 0.103 / 0.102 %), except one:
- **R_p/R_e(T/W, M₀/M)** was still falling at degree 6: 1.75 / 0.43 / 0.28 / 0.218 %.
- At degree 12 it matches the latent 0.223 %. This resolves round 1's open question: the polynomial was too stiff, and the decoder was right.

**Validation with the converged control** (degree 12 for triples and pairs; three seeds):

| | triples, 2-D (118) | Kepler-row pairs (45) | static-row pairs (6) |
|---|---|---|---|
| Spearman latent vs model-free | **0.953, 0.956, 0.953** | 0.785, 0.798, 0.794 | 0.60 |
| latent / model-free, median (16–84 %) | 1.34 (1.06–1.59), 1.30, 1.33 | 1.17 (0.98–1.73), 1.19, 1.18 | 1.24 |

The latent score's systematic excess (about 1.3×) sits at the edges of the domain (section 9). The one notable disagreement among the top 12 is the opposite way: **M₀/M(χ, T/W)**, at 0.30 % latent against 0.64 % model-free.

**Conditioning of the control (found and fixed 2026-11-09, `d3363f0`).** The polynomial was built from standardised monomials and solved with `np.linalg.lstsq(rcond=None)`. At degree 12–15 that design is so ill conditioned that the default cutoff, ε × the number of rows, discards parts of the fit: the residual can grow with degree and with the number of training stars. It showed on the merged pQCD frames (§18), where χ(Ī, T/W) came out 0.148 / 0.136 / 0.223 / 72 % at degree 6 / 9 / 12 / 15, and 1.9 % at degree 12 with all 2.3 M training stars instead of ≤ 400 k. `src/discovery/baseline.py` now fits the same polynomial space in Chebyshev polynomials on the training range, with unit-norm columns and a fixed cutoff of 10⁻¹³; a test with long-tailed inputs fails on the old code. `scripts/control_conditioning.py` (`slurm/goethe_conditioning.sh`) checks it on the real frames:

| robust σ, % (fixed control) | stars | deg 6 | deg 9 | deg 12 | deg 15 |
|---|---|---|---|---|---|
| χ(Ī, T/W), EOS/106 | ≤ 400 k | 0.114 | 0.102 | 0.101 | 0.100 |
| χ(Ī, T/W), pQCD v1 + v2 | ≤ 400 k | 0.148 | 0.136 | 0.135 | 0.134 |
| χ(Ī, T/W), pQCD v1 + v2 | all 2.3 M | 0.148 | 0.136 | 0.135 | 0.134 |

Old against fixed fit on identical EOS/106 stars (today's star set), degree 12 (15):

| relation | old | fixed |
|---|---|---|
| χ(Ī, T/W) | 0.101 (0.315) | 0.101 (0.100) |
| R_p/R_e(T/W, M₀/M) | 0.253 (0.194) | 0.253 (0.189) |
| M₀/M(Ī, C) | 0.226 (0.427) | 0.176 (0.173) |
| M₀/M(χ, T/W) | 0.619 (0.703) | 0.540 (0.533) |

- **EOS/106 is barely affected.** Of these relations only the two M₀/M triples moved at degree 12, and both moved down (the fixed fit always has the lower training RMS). With the fixed control the round-2 validation above holds for the three seeds: 2-D Spearman 0.958 / 0.957 / 0.957, median latent / model-free 1.35 / 1.33 / 1.35, Kepler row 0.785 / 0.798 / 0.794, static row 0.60.
- **pQCD was strongly affected**, with a wider input range and 2.3 M training stars. 63 of 163 triples and 5 Kepler-row pairs (those with T/W, up to 80 % instead of 2.5 %) had a control that was too large. With the fix the 2-D Spearman rises from 0.92 to 0.96 and the Kepler-row value from 0.71–0.77 to 0.78–0.82. The latent column does not change.
- **Closed forms are not affected.** `closed_forms` fits degree ≤ 8 (condition number of the column-scaled design ≤ 2.3 × 10⁴); its W/M(Ī, χ) results equal the Chebyshev fit's to four decimals, in family and transferred.
- **Two round-2 statements change.** The numbers above this paragraph predate the index-based 2-D domain (`593ea64`, about 3 % more stars near the edges). On today's stars R_p/R_e(T/W, M₀/M) is 0.49 / 0.33 / 0.25 / 0.19 % at degree 6 / 9 / 12 / 15: still falling, so its control has not converged. The latent value (0.224 %) lies between the degree-12 and degree-15 values rather than "matching" degree 12. M₀/M(χ, T/W) is 0.54 % model-free (was 0.64 %) against 0.30 % latent, still the main disagreement.

**A local fit is not a valid control on grid data.** A k-nearest-neighbour local-linear regression gave 0.6 % for Ī(C, χ), against 2.30 % for the converged polynomial and 2.6 % latent. The neighbours of a test star are the same (x, u) node of similar train EOSs, so the fit conditions on the grid coordinates as well as on the observables. It was removed.

**Tails.** The robust σ hides heavy tails in some relations (degree-12 residuals, test EOSs):

| relation | robust σ | RMS | p95 |
|---|---|---|---|
| χ(Ī, T/W) | 0.10 % | 0.14 % | 0.27 % |
| M₀/M(Ī, C) | 0.22 % | 0.29 % | 0.60 % |
| R_p/R_e(T/W, M₀/M) | 0.22 % | **0.92 %** | **2.2 %** |
| R_p/R_e(C, σ) (Papigkiotis et al.) | 0.41 % | 0.72 % | 1.6 % |
| C(Ī, χ), i.e. BR16's Ī(C, χ) | 1.6 % | 1.8 % | 3.7 % |

χ–Ī–T/W is well behaved. R_p/R_e(T/W, M₀/M) breaks strongly near mass shedding (section 9), so its 0.2 % is a bulk number only.

## 9. Where and how the top relations break

`breaking.py`, for the top six triples plus two references; `reports/phase7/round2/breaking_*`.

**Maps.** The figure `breaking_maps_M_z16.png` shows, per candidate, the latent scatter (median over test EOSs at each node) next to the model-free residual spread (degree 6 and 12).
- **χ–Ī–T/W:** the data scatter is ≈ 1 × 10⁻³ almost everywhere. It is smallest at low x and largest near x → 1 at high spin.
  - The latent agrees in the interior (0.3 ≤ u ≤ 0.95: 0.148 % vs 0.124 %).
  - It is too high on the first rotating row (u = 0.2: 0.31 % vs 0.11 %), where the decoder's slow-rotation limit is weakest (PHASE6.md's static-row offset).
  - This edge, not the interior, is where the 1.3× excess of section 8 comes from.
- **R_p/R_e(T/W, M₀/M):** small in the bulk; large in the last few u rows before mass shedding, in the latent and in the data alike.
- **Ī(C, χ) and R_p/R_e(C, σ):** smooth, rising with spin; latent and data agree in shape.

**Spectrum and directions.**
- Two whitened EOS directions carry 89–98 % of the breaking for every candidate, in every seed.
- Their order and rotation within the plane differ between seeds, but **the plane is stable**. The fraction of a feature explained by the plane (r₁² + r₂²) agrees to ±0.05 across seeds.

| relation | variance in 2 directions | R²(C_TOV) in the plane (3 seeds) | other features in the plane (R²) |
|---|---|---|---|
| χ(Ī, T/W) | 0.93–0.94 | **0.96, 0.98, 0.98** | log p at 4–4.5 n_sat 0.82–0.88 |
| M₀/M(R_p/R_e, C) | 0.97–0.98 | 0.92–0.94 | log ε_TOV 0.84 |
| M₀/M(Ī, C) | 0.91–0.95 | 0.86–0.90 | log ε_TOV 0.83–0.85 |
| R_p/R_e(C, σ) | 0.93–0.95 | 0.82–0.87 | log ε_TOV 0.81–0.83 |
| R_p/R_e(T/W, M₀/M) | 0.94 | 0.63–0.71 | log ε_TOV, n_c,TOV, R_TOV 0.77–0.81 |
| Ī(C, χ) | 0.92–0.93 | 0.50–0.57 | log p at 2 n_sat, R_2.0, n_c,TOV ≈ 0.8 |

**Reading.**
- **χ–Ī–T/W breaks almost only along C_TOV** (plus pressure at 4–4.5 n_sat, which is strongly correlated with C_TOV in this family). It is "universal plus a correction in C_TOV", the form the plan anticipated (Phase 7.5). Since C_TOV is not a property of one star, the 0.1 % residual is the honest number. A C_TOV-aware version would be tighter still.
- **Ī(C, χ)** breaks mainly along the low-density stiffness (pressure at 2 n_sat, R_2.0): the envelope sets the moment of inertia at fixed compactness. That is consistent with the known physics of I–C.
- The linear regression of the per-EOS projections on all 39 EOS features reaches a CV R² of 0.96–0.99. The breaking directions of the decoder are physical EOS directions, not noise.
- The same analysis with PCA-16 finds less physical directions (CV R² 0.65–0.84 for χ–Ī–T/W).

## 10. Candidates after round 2

Prior art from `docs/literature.md` §2.9. Two exact identities apply first: MΩ ≡ χ/Ī and T/W ≡ (χ²/2Ī)·M/W. So {χ, Ī, T/W}, {χ, MΩ, T/W} and {χ, Ī, W/M} are one relation.

| candidate | status | prior art | next |
|---|---|---|---|
| **W/M(Ī, χ)**, equivalently χ(Ī, T/W) | 0.10 % robust, 0.27 % p95 (data); breaks along C_TOV; stable across seeds and in PCA | static limit Ī(W/M) (Jiang, Wen & Chen 2019); one-variable dimensional rotating fit (Sun, Wen & Wang 2020); the scale-free two-variable form up to mass shedding was not found | closed form reducing to Jiang's at χ = 0; does W/M(Ī) alone already hold on rotating stars? max / P99; pQCD families |
| M₀/M(C, χ), (Ī, C), … | 0.2–0.25 % | BR16's BE/M(C, j); 0.25 % in M₀/M is 1–2.5 % in BE/M | refit BR16's form, quote it in BE/M |
| R_p/R_e(T/W, M₀/M) | 0.22 % bulk, heavy tail at mass shedding (p95 2.2 %) | not found; neighbours Papigkiotis et al. R_p/R_e(C, σ), Gao et al. e/(RΩ)(Ī), Maclaurin | head to head with R_p/R_e(C, σ) on the same stars, by region |
| Kepler row C(MΩ) | 0.17 % | Ω_K ≈ 0.97 √(M/R_e³) (Koliogiannis & Moustakidis 2020) | positive control only |
| critical line M_crit/M_TOV(y), R_p/R_e(y), ℛ | reproduced (section 5) | BR16, Musolino et al. | — |
| Krüger–Celato sequences | reproduced at 0.1–0.6 % (section 6) | Krüger & Celato 2025 | — |
| χ_Kep(C_TOV) | **fails** in this population (corr 0.16) | Most et al. 2020 | ~~test on the pQCD families~~ (done, §22.3: fails there too) |

## 11. Caveats (round 2)

- **One EOS family**, as in round 1. The pQCD families are the out-of-family test. The `pqcd_v1` grid is running on calea; `pqcd_v2` waits for the fixed-RNS production run.
- **Robust σ against max / P99.** Published accuracies are mostly maxima or P99. No "N× tighter" claim until the closed forms are fitted and scored by max and P99 on held-out and out-of-family EOSs.
- **Slow-rotation edge.** The decoder overestimates breaking on the u = 0.2 row and near mass shedding. Interior numbers agree with the data to ≈ 20 %.
- **Still missing:** the I-Q tests (Q̄ is verified in RNS but not yet in the frames: EOS/106 rerun "not now"), the (x, η) coordinate test, and the physics-latent ablation of the score.

## 12. Next (round 3)

1. **Closed forms:** W/M(Ī, χ) with the static limit of Jiang et al.; BR16's BE/M(C, j) refitted; R_p/R_e(T/W, M₀/M) against R_p/R_e(C, σ). Score each by max, P99 and robust σ on the test EOSs, directly on RNS data.
2. **Out of family:** the same fits on the `pqcd_v1` frames once its grid and Phase 4/5 are done, and Musolino's pQCD column.
3. **Remaining controls:** the (x, η) coordinate test, and the score of the physics latent.
4. **Q̄** in the frames (after the fixed-RNS production run): the I-Q positive and the Doneva negative.

# Round 3 (in progress)

**Code:** `src/discovery/closed_forms.py`. No network: every number comes from the RNS frames.
- Forms are fitted on the 800 train EOSs and scored on the 100 test EOSs.
- Stars: stable, 0.2 ≤ u ≤ 1, Kepler row included (154k test stars).
- Errors are relative errors of the dependent quantity, as robust σ / p99 / max.
- Published relations are evaluated on the same stars.
- `--eval-frames` scores the same fits on another family (for the pQCD frames, once built).

**Results:** `reports/phase7/round3/closed_forms_eos106.{md,json}`.

```bash
python -m src.discovery.closed_forms --frames frames_eos106_64x32.h5 [--eval-frames frames_pqcd_v1.h5] --out DIR
```

**Definitions.** RNS defines T = ½JΩ and W = M_p − M + T exactly (`rns.c:1462–1472`). So W/M = χ²/(2Ī·T/W) is read from the frames without assumptions. An error δ in W/M at fixed (Ī, χ) is δ/2 in χ at fixed (Ī, T/W), the chart the search used.

## 13. W/M(Ī, χ): closed form

**Does χ carry information?** Yes.

| form | coefficients | robust σ / p99 / max (W/M, %) |
|---|---|---|
| ln W/M = poly(ln Ī), degree 4 / 8 (Ī alone, the static-relation shape) | 5 / 9 | 1.55 / 4.7 / 5.7, 1.56 / 4.8 / 5.4 |
| Jiang-type, (W/M)⁻² = Σ a_ij Ī^i χ^{2j}, i ≤ 1 / 2, j ≤ 2 | 6 / 9 | 1.56 / 8.0 / 12.5, 0.66 / 2.2 / 14.9 |
| ln W/M = poly(ln Ī, χ²), total degree 3 / 4 / 5 / **6** / 8 | 10 / 15 / 21 / **28** / 45 | 0.61 / 1.8 / 9.9, 0.34 / 1.07 / 6.3, 0.23 / 0.98 / 3.2, **0.21 / 0.98 / 1.84**, 0.20 / 0.99 / 1.80 |
| ln W/M = Σ_{i≤6, j≤3} c_ij (ln Ī)^i χ^{2j} (a χ² expansion with Ī-dependent coefficients) | 28 | 0.22 / 1.00 / 1.89 |
| other charts, (ln Ī, ln χ), (1/Ī, χ²), the search's ln χ(ln Ī, ln T/W) | 28–45 | worse at equal size (max 3–14 %) |

**Converged accuracy.** About 0.2 % robust, 1.0 % p99 and 1.8 % max in W/M, i.e. 0.1 / 0.5 / 0.9 % in χ.
- The p99 floor of ≈ 1 % is reached already at degree 5. It is the population's own tail, not misfit.
- The maxima at low degree come from one EOS (EOS84232, at x < 0.5).
- With Ī alone the error is U-shaped in u: 2.3 % at u = 0.2, 0.24 % at u ≈ 0.7, 2.1 % at mass shedding.

So **the two-variable relation is real**. It is not the static relation surviving rotation: χ tightens it 7.5× (robust), 4.8× (p99) and 3× (max).

**Static limit.** The χ⁰ part of the structured form is stable across shapes: W/M(Ī) = 0.298, 0.222, 0.183, 0.158, 0.135, 0.111, 0.096 at Ī = 6, 8, 10, 12, 15, 20, 25.
- Jiang, Wen & Chen's static fit, Ī = 0.1806 (W/M)⁻² + 9.314, has a pole at Ī = 9.314, below which our compact stars sit.
- On our slowest row (u = 0.2, Ī > 12) it is **+17 % high** (robust σ 14 %).
- **Resolved as a definition problem on their side** (`docs/literature.md` §2.9, follow-up note):
  - Jiang et al. define E_g = M − M_p (Eq. 7), so |E_g| = W in the static case, as we use.
  - But their Ī is never defined for Eq. 13. Mapped through their own figures, it is 0.9× the standard I/M³ at β ≈ 0.075, 1.2× at 0.16 and 2.3× at 0.33. Their data never go below Ī ≈ 10, while maximum-mass stars sit at 4–6.
  - The paper is cited as the qualitative static precursor only. Its coefficients are not comparable.

**Sun, Wen & Wang 2020**, the one-variable rotating precursor:
- **Their form:** log₁₀[(|E_g|/M)⁻²] = Σₙ₌₀⁴ Aₙxⁿ with x = M/χ (M in M☉) and |E_g| = M_p − M = W − T, over 0.1 ≤ x ≤ 5 M☉ (68 % of our test stars).
- **On our stars**, robust σ / p99 / max of |E_g|/M:
  - their coefficients: 19.6 / 254 / 481 %;
  - their form refitted on our train EOSs: 10.6 / 141 / 301 %;
  - our W/M(Ī, χ), mapped to |E_g|/M = W/M − χ²/(2Ī): **0.21 / 1.1 / 2.1 %**.
- x = M/χ is not scale-free: it carries M_TOV and mixes mass with spin. A single-variable relation in it does not hold on a population with a spread in M_TOV.

**Like for like with BR16's Ī(C, χ)**, same machinery, error in Ī:

| relation | robust σ / p99 / max |
|---|---|
| Ī(C, χ), polynomial degree 4 / 6 / 8 | 2.6 / 10.0 / 14.6, 2.6 / 9.3 / 17.4, 2.5 / 9.1 / 14.2 % (BR16 quote L∞ ≈ 9 %) |
| Ī(W/M, χ), from the converged W/M fit (÷ |d ln W/M / d ln Ī| ≈ 0.72; the slope runs from −1.03 to −0.65) | ≈ 0.29 / 1.4 / 2.6 % |

**Ī is 6–9× better fixed by (W/M, χ) than by (C, χ).** That is 8.6× in robust σ, 6.6× in p99 and 5.6× in max, on the same 100 test EOSs.

**Caveat on usefulness.** W (or T/W) is not observable. The relation is structural: given χ and Ī, it fixes T/W, which sets the rotational instabilities, and the binding energy.

## 14. The other candidates as closed forms

**BE/M, BR16.** Errors are in BE/M = M₀/M − 1, with M₀/M in brackets.

| form | coefficients | robust σ / p99 / max |
|---|---|---|
| BR16 published (Eq. 22–23) | — | 5.6 / 26 / 78 % [0.90 / 2.1 / 2.9 %], bias −4 % |
| BR16 published, static, on our static row | — | 6.0 / 30 / 79 % |
| BR16's form refitted | 6 | 2.9 / 8.7 / 40 % [0.32 / 1.3 / 2.4 %] |
| ln BE/M = poly(ln C, χ), degree 4 | 15 | 1.95 / 6.7 / 13 % [0.23 / 1.1 / 2.1 %] |
| ln BE/M = poly(ln Ī, ln C), degree 4 (round 1's M₀/M(Ī, C)) | 15 | 1.70 / 6.4 / 24 % [0.20 / 0.92 / 1.8 %] |

The "0.2 % universality" of M₀/M is 1.7–2.9 % in BE/M, BR16's level. A flexible form beats BR16's by 1.5×; nothing here is new.

**R_p/R_e (proper)**, 15-coefficient polynomials of total degree 4:

| form | robust σ / p99 / max | by u |
|---|---|---|
| (C, σ), Papigkiotis et al.'s variables | 0.47 / 2.6 / 4.2 % | 0.05 % at u = 0.2, rising to 1.3 % at mass shedding |
| (T/W, BE/M), round 1's candidate | 0.69 / 5.2 / 21 % | 0.23–0.4 % for u ≤ 0.75, then up to 1.8 % / max 21 % at mass shedding |

**Round 1's R_p/R_e(T/W, M₀/M) does not survive as a closed form.** Its bulk advantage (search: 0.22 % against 0.41 %) disappears into a heavy mass-shedding tail. It is dropped as a candidate.

**Kepler row, MΩ_K = k C^{3/2}:**
- constant k = 0.9855: 1.24 / 2.7 / 2.9 %;
- k linear in C: 0.42 / 1.2 / 2.6 %;
- the published k = 0.972 (Koliogiannis & Moustakidis, maximum-mass model only): bias −1.3 %, max 4.2 %.

A positive control, as expected.

## 15. What 10⁶ EOSs would change

**Cost.**
- The dense 64 × 32 grid costs 0.68 core-h per EOS (GRID.md: 675 core-h for 1000 EOSs, 10.8 h on one 64-core node). 10⁶ EOSs is therefore ≈ 7 × 10⁵ core-h, about 4.4 days on 100 such nodes.
- A 32 × 16 grid would be 4× cheaper.
- Frames take ≈ 74 kB per EOS in float32, ≈ 74 GB in total.
- Training the auto-decoder on 2 × 10⁹ pixels is a few GPU-days with pixel subsampling. The code table, 10⁶ × 16, is no issue.

**What it would not change.**
- The scatter estimates are already converged. With 100 test EOSs the robust σ is known to ≈ 7 % (≈ 1/√(2N)); all 1000 EOSs, cross-validated, would give ≈ 2 %.
- A relation's population scatter is a property of the EOS prior, not of the sample size. 10⁶ draws from the same piecewise-c_s² prior give the same numbers to within these errors.
- The latent/data ratio (≈ 1.3) is systematic (the decoder's slow-rotation edge), not statistical.

**What it would change.**
1. **Maxima grow with N.** For a near-Gaussian scatter the expected maximum over N EOSs is σ√(2 ln N): 3.0σ at 100, 3.7σ at 10³, 5.3σ at 10⁶, more with heavy tails. Published "max error" numbers (BR16 on ~20 EOSs, Papigkiotis on 70) are not comparable with a 10⁶-EOS maximum; only quantiles (p99, p99.9) are. A 10⁶ set would make p99.9 and the shape of the tails measurable, which decides whether a relation can be trusted for an arbitrary EOS.
2. **Rare EOSs become a population.** EOS/106 has 33 twin-maximum EOSs (3 %). At 10⁶ there would be ~3 × 10⁴, enough to study the breaking subpopulation (and EOS84232-like outliers) on their own. (Twin stars themselves are strongly disfavoured, §21.4; such EOSs are a check of the score, not a target.)
3. **The decoder's floor drops** where the EOS space is sparse, which lowers the level below which universality can be claimed. Phase 6's capacity sweep says dim z, not decoder size, is the limit: a broader prior would probably need z > 16.
4. **Inference** (observation → z → EOS, "Later") benefits most: the latent prior would cover the population densely.

**Recommendation.** Diversity buys more than count. Several parametrisations (as Krüger & Celato did, capped per parametrisation), pQCD-constrained families, 10⁴–10⁵ in total (no dedicated twin-star family: twin stars are strongly disfavoured, Blomqvist, Ecker, Gorda & Vuorinen, arXiv:2512.19477, PRD 113, L111504 (2026)), would test universality more than 10⁶ draws from one prior. With the latent, EOSs could also be *chosen*: screen a 10⁶-EOS pool through an EOS → z head and run RNS only where the score says relations break or the decoder is uncertain.

**Measurable now.** How the decoder floor and the score's agreement with the data scale with the number of training EOSs (100, 200, 400, 800). That predicts the gain from 10⁴–10⁶ before anything is generated.

## 16. Coordinate test: retrained on (x, η)

**Setup.**
- **Frames:** `src/data/resample_eta.py` rewrites the frames on η = χ/χ_Kep(x) instead of u.
  - Each node is the population-median η of the matching u node, so the scored region stays comparable while every EOS's stars move. η(u) differs per EOS by up to ~10 % at slow rotation, and 1 − η ≈ 7.5 (1 − u)² near mass shedding.
  - Interpolation is done in u, through the inverted spline η(u). Interpolating in η is badly conditioned near mass shedding, and monotone interpolation in η left errors of 2 × 10⁻⁴.
  - 99.99 % of nodes are valid. The stable fraction is 0.7784 against 0.7782.
- **Model:** the same z = 16 decoder, retrained from scratch on the η frames (`phase7/eta_z16`). Its held-out reconstruction error is 6.5 × 10⁻⁷, against 5.4 × 10⁻⁷ on u.
- **Domain:** defined by row index in both charts (`search.rotating_rows`).

| | triples, 2-D (118) | Kepler-row pairs (45) | static-row pairs (6) |
|---|---|---|---|
| **latent ranking η vs u** (Spearman) | **0.999** | **0.994** | 1.000 |
| seed vs seed on u, for scale | 0.999 | 0.993 | 1.000 |
| latent scatter η / u, median | 1.006 | 1.002 | 1.000 |
| η latent vs η model-free (degree 12) | 0.959, ratio 1.35 | 0.778, ratio 1.19 | 0.60 |
| u latent vs u model-free, for comparison | 0.953, ratio 1.34 | 0.785, ratio 1.17 | 0.60 |

**Top of the list.** The same six triples: χ(Ī, T/W) 0.205 % (u: 0.177 %), χ(T/W, MΩ), R_p/R_e(T/W, M₀/M), M₀/M(R_p/R_e, C), … u's top six rank 2, 1, 3, 4, 10, 5 on η. The one move, M₀/M(Ī, C), is within a near-tie at 2.5–2.9 × 10⁻³.

**The score does not depend on the chart.** Retraining on a different parametrisation of the same stars changes the ranking no more than a different random seed does. This passes the plan's coordinate test.

## 17. Physics-latent ablation

The same decoder, with each EOS's code fixed to its standardised EOS features (Phase 6's `phys4` and `phys_all`), scored the same way (`search --phys`, degree-12 control):

| code | triples: Spearman vs model-free | latent / model-free | ranking vs learned z | rank of χ(Ī, T/W) | Kepler-row Spearman |
|---|---|---|---|---|---|
| **learned z = 16** | **0.953** | **1.34** | 1 | **2** (tied with MΩ(Ī, T/W)) | **0.785** |
| `phys_all` (39 features: c_s², log p at 1–8 n_sat, M_TOV, R, Λ, C_TOV, …) | 0.902 | 1.53 | 0.926 | 1 | 0.183 |
| `phys4` (C_TOV, M_TOV, R₁.₄, log Λ₁.₄) | 0.877 | 2.26 | 0.884 | **34–40** | 0.140 |
| PCA-16 (section 7) | 0.89 | 1.54 | 0.93 | 1–3 | 0.22 |

**Reading.**
- **Every representation that reconstructs the frames well enough finds χ–Ī–T/W at the top.** That covers the learned latent, PCA-16/24 and the 39-feature physics latent, so the leading candidate is not an artefact of one model.
- **A latent of the four named physics quantities misses it** (rank 34–40, scatters 2.3× too high). Its top list is the M₀/M(·, C) family, which those four quantities describe well. Four features are not enough to describe the EOS family; the learned code is.
- **Only the learned latent works on the Kepler row.** Its Spearman there is 0.79; every baseline is at 0.14–0.22. The mass-shedding edge needs a representation that follows the stars closely.
- So the learned latent is the best instrument, measured against the data. The baselines confirm its top find but cannot replace it.

## 18. Out of family: the pQCD family pqcd_v1

**The family.** 1000 EOSs from our own sampler: Hebeler/Altiparmak monotrope χEFT matching, pQCD imposed by construction, M_TOV ≥ 2.2 M☉. It went through the same grid (old RNS, e76f4ff), finalize, frames (`frames_pqcd_v1_64x32.h5`, every EOS in `test`; 18 invalid nodes) and Phase 5 as EOS/106 (`Something_with_rns/PHASE5.md` §7).
- **Phase 5:** with all EOSs it reproduces Musolino et al.'s pQCD column (ℛ 1.253 vs 1.255, a₂ 0.177 vs 0.18, b₂ 0.417 vs 0.41). With their GW170817 cut only 91 EOSs survive and ℛ = 1.225.
- **It is a different population, not a resample.** It is stiffer at low density: 77 % of its EOSs have R₁.₄ above the EOS/106 maximum (11.65–14.66 km against 11.24–13.30) and 68 % have Λ₁.₄ above it. M_TOV runs 2.20–3.33 M☉ and C_TOV 0.221–0.316.

Reports: `reports/phase7/round3/pqcd_v1/` (closed forms, out-of-family reconstruction and searches for the three z = 16 seeds).

### Closed forms on the RNS frames (no model)

`closed_forms --eval-frames`. Relative error of the dependent quantity, robust σ / p99 / max in %:

| relation | EOS/106 test | pqcd_v1: EOS/106 fit, all stars | … inside the EOS/106 input range (98 % of stars) | refitted on half of pqcd_v1, scored on the other half | one fit to both families |
|---|---|---|---|---|---|
| **W/M(Ī, χ)**, ln W/M = poly(ln Ī, χ²), degree 6 | 0.21 / 0.98 / 1.8 | 0.35 / 1.42 / 39 (bias −0.16) | **0.35 / 1.38 / 3.3** (bias −0.15) | **0.26 / 1.03 / 2.8** | 0.29 / 1.24 / 5.6 on pqcd_v1; 0.23 / 0.89 / 1.8 on EOS/106 |
| W/M(Ī) alone, degree 4 | 1.55 / 4.7 / 5.7 | 2.04 / 4.8 / 37 | 2.00 / 4.8 / 5.6 | | |
| Ī(C, χ) (BR16-type), degree 6 | 2.57 / 9.3 / 17 | 3.50 / 12.5 / (extrapolation) | 3.47 / 12.0 / 20 | 3.16 / 10.5 / 78 | 3.34 / 11.0 / 112 on pqcd_v1; 2.67 / 9.9 / 15 on EOS/106 |
| BE/M, BR16 form refitted | 2.89 / 8.7 / 40 | 3.11 / 9.8 / 172 | | | |
| R_p/R_e(C, σ), Papigkiotis-type | 0.47 / 2.6 / 4.2 | 0.68 / 3.5 / 5.8 | | | |
| M Ω_K = k C^{3/2} on the Kepler row, k from EOS/106 | 1.24 / 2.7 / 2.9 | 1.30 / 3.0 / 3.3 (bias −0.54) | | | |

- **W/M(Ī, χ) holds in the second family.** Inside the range EOS/106 covers, the EOS/106 fit transfers at 0.35 % robust, 1.4 % p99 and 3.3 % max. Refitted on pQCD EOSs it is 0.26 / 1.03 / 2.8 %, slightly wider than within EOS/106.
- **It stays ~10× tighter than Ī(C, χ)** out of family as well (robust 0.35 against 3.5 %, p99 1.4 against 12 %), and χ is still essential (Ī alone: 2.0 %).
- **The 39 % maximum is extrapolation.** The 2 % of stars outside the EOS/106 range are light stars at x = 0.3 (M ≈ 0.07 M_TOV) with Ī up to 385, where the EOS/106 fit saw at most 168. Of the 1453 stars off by more than 3 %, 55 lie inside the range. A refit that sees such stars (the own and joint fits) has no such tail.
- **Shifted or wider?** The shift is small: the median residual of the transferred fit is −0.15 %. Most of the difference is the family's own scatter (0.26 % against 0.21 %). One fit to both families costs little (0.29 % on pqcd_v1, 0.23 % on EOS/106).
- **This difference is a candidate, not a result.** By the triple-check rule (§19), it needs a second, independent pQCD sample and a decoder trained on pQCD. Both are on the way: the pqcd_v1 rerun with Q̄ and pqcd_v2.

### The EOS/106 decoder on pqcd_v1

`src/eval/out_of_family.py`: the decoder is frozen and each pQCD EOS gets a code fitted exactly as the in-family test EOSs did (1000 Adam steps from z = 0, batches of 100). Held-out score: code from half of each EOS's stars, error on the other half.

| | normalised MSE, held out (3 seeds) | median relative error | worst channel, rotating p99 |
|---|---|---|---|
| decoder, EOS/106 test EOSs | 4.9–5.7 × 10⁻⁷ | 6 × 10⁻⁵ | T/W 0.4 % |
| **decoder, pqcd_v1** | **3.3–4.4 × 10⁻⁴** | 1.7 × 10⁻⁴ | Ī 4–8 %, T/W 3–4 % |
| … pqcd_v1 EOSs whose code lies within the training codes' p99 (81–84 %) | 2.3–2.9 × 10⁻⁶ (mean) | | |
| … pqcd_v1 EOSs whose four features (M_TOV, R₁.₄, C_TOV, Λ₁.₄) lie in the EOS/106 range (226) | 2.2–2.6 × 10⁻⁶ (mean) | | |
| PCA-16 from EOS/106, on pqcd_v1 | 7.3 × 10⁻⁴ | 7.3 × 10⁻⁴ | Ī 6 % |

- **It generalises where the new family overlaps the old one.** For EOSs inside the training distribution the error is 4–6× the in-family value, still 10× below PCA in family.
- **It extrapolates where it does not.** 16–19 % of the pQCD codes lie beyond the training codes' p99 (8–12 % beyond their maximum). Those EOSs carry the mean error (1.8–2.7 × 10⁻³). Code distance and per-EOS error correlate with Spearman 0.79–0.85.
- So a decoder trained on one prior is not accurate on another. **The production latent is trained on all families together, the pQCD families first** (§19).

### The search within pqcd_v1, with the EOS/106 decoder

`search --oof-codes`: half of the pQCD EOSs (random, seed 0) supply the code covariance, the C_TOV head and the model-free control's fit. The other 500 are scored, by the latent and by the degree-12 control on the same stars.

| seed | triples, 2-D: Spearman latent vs model-free | median latent / model-free | top candidate (latent = data) | static row (6 pairs) | Kepler row |
|---|---|---|---|---|---|
| in family (EOS/106, seed 0) | 0.953 | 1.34 | Ī–T/W–MΩ ≡ χ–Ī–T/W | 0.60 | 0.785 |
| pqcd_v1, seed 0 | 0.944 | 1.47 | χ–Ī–T/W | 0.943 | 0.777 |
| pqcd_v1, seed 1 | 0.943 | 1.40 | χ–Ī–T/W | 0.943 | 0.781 |
| pqcd_v1, seed 2 | 0.944 | 1.53 | χ–Ī–T/W | 0.943 | 0.702 |

- **The method transfers.** A decoder that never saw a pQCD EOS ranks the pQCD family's relations like the data (0.94). In all three seeds the latent's top candidate is the data's top candidate on the 2-D domain, on the static row (M₀/M–C) and on the Kepler row (M₀/M–MΩ).
- **The ranking holds, the magnitude less.** The latent overestimates the scatter more than in family (median ratio 1.40–1.53 against 1.34). For χ(Ī, T/W) itself it gives 0.28–0.31 % against 0.136 % from the data (in family: 0.177 % against 0.102 %). The decoder's own reconstruction error of χ at those stars (0.6–0.9 %, RMS, dominated by the extrapolating EOSs) is above both, so here the latent value is a bound set by its floor, not a measurement.
- **The C_TOV head is fragile out of family.** Its R² on the scored half is 0.39 / 0.995 / 0.93 for the three seeds. The quadratic head is fitted on 500 inferred codes, some of them far outside the training codes. Relations through C are affected for seed 0.
- **Model-free, the pQCD family's own χ(Ī, T/W) scatter is 0.136 % in χ** (degree-12 control, half/half), against 0.10 % in EOS/106: the same "slightly wider" as the closed forms.

### The decoder's critical line on pqcd_v1

`critical_decoder --oof-codes`, held-out codes, against pqcd_v1's Phase 5 (first 300 EOSs; the sampler's order is random). Absolute error, median / p95 / max over EOSs, three seeds; the last column is the spread of the true value over the family:

| | in family (EOS/106 test, seed 0) | pqcd_v1 | population s.d. (pqcd_v1) |
|---|---|---|---|
| ℛ | 6.0e-5 / 8.1e-4 / 3.0e-3 | 2.1–5.1e-4 / 3.2–5.5e-3 / 1.8–4.6e-2 | 0.027 |
| a₂ | 1.6e-4 / 6.8e-4 / 1.8e-3 | 2.4–7.0e-4 / 1.3–6.4e-3 / 0.036–0.12 | 0.017 |
| j_Kep | 6.6e-5 / 5.9e-4 / 2.9e-3 | 2.7–4.9e-4 / 3.3–5.8e-3 / 0.017–0.027 | 0.021 |
| x at mass shedding | 3.9e-3 / 3.0e-2 / 6.5e-2 | 0.006–0.016 / 0.07–0.11 / 0.32–0.35 | 0.018 |

- At the median the decoder still gives ℛ to 1–2 % of the family's spread, 3–9× worse than in family. The tails (p95 up to 20 % of the spread, maxima of the order of the spread) are the extrapolating codes again.
- Where the line meets mass shedding (x_Kep) the error reaches the population spread at p95. A decoder trained on pQCD data is needed before boundary relations are scored on this family.

### The second pQCD family pqcd_v2: the comparison repeated

**Family.** 1000 EOSs from our sampler with Drischler et al.'s N3LO χEFT band (instead of pqcd_v1's Hebeler monotrope), pQCD imposed by construction. It is the first grid made with the production RNS: quadrupole-fixed, `build_iboga` (`-O3 -march=broadwell`, 245 verification tests passed on iboga), run on 20 iboga nodes in 3 h. 0 failures; finalize left 29 of 2,048,000 nodes rejected. Frames: `frames_pqcd_v2_64x32.h5`, schema 3, with the `Q_bar` channel. R₁.₄ 11.3–14.6 km, M_TOV 2.20–3.29 M☉, C_TOV 0.220–0.313.

**Phase 5** (`Something_with_rns/PHASE5.md` §8), Musolino's estimator on all EOSs:

| | ℛ | a₂ | b₂ (coordinate) | after the strict GW cut |
|---|---|---|---|---|
| pqcd_v2, 999 EOSs | 1.256 | 0.176 | 0.418 | 127 EOSs: ℛ 1.232, a₂ 0.161 |
| pqcd_v1, 998 EOSs | 1.253 | 0.177 | 0.417 | 91 EOSs: ℛ 1.225, a₂ 0.157 |
| Musolino et al., pQCD | 1.255 | 0.18 | 0.41 | (their ensemble after cuts) |

**W/M(Ī, χ) on both pQCD families** (`closed_forms --eval-frames` with both; robust σ / p99 / max in %, `reports/phase7/round3/pqcd_v1_v2/`):

| | pqcd_v1 | pqcd_v2 |
|---|---|---|
| EOS/106 fit, inside the EOS/106 input range | 0.345 / 1.38 / 3.3 (bias −0.155) | 0.342 / 1.26 / 2.4 (bias −0.121) |
| … share of stars inside that range | 98.0 % | 97.2 % |
| refitted on half the family, scored on the other half | 0.261 / 1.03 / 2.8 | 0.251 / 0.97 / 3.8 |
| one fit to EOS/106 + half the family: on the family / on EOS/106 test | 0.291 / 0.230 | 0.273 / 0.232 |
| W/M(Ī) alone, inside range | 2.00 / 4.8 / 5.6 | 1.92 / 4.8 / 5.7 |
| Ī(C, χ), inside range | 3.47 / 12.0 / 20 | 3.45 / 12.3 / 20 |
| Kepler row, M Ω_K = k C^{3/2} with EOS/106's k | 1.30 / 3.0 / 3.3 (bias −0.54) | 1.31 / 3.0 / 3.3 (bias −0.52) |

- **The two pQCD families agree with each other** to within a few hundredths of a per cent in every row, although their χEFT bands differ and v2 was made with a different RNS build. In both, W/M(Ī, χ) is 0.25–0.26 % in its own family, against 0.21 % in EOS/106, and the EOS/106 fit is shifted by −0.12 to −0.16 %.
- **Triple-check status of that difference** (a slightly wider, slightly shifted relation in pQCD families): check 1 (model-free on RNS frames) and check 2 (an independent second sample, pqcd_v2) agree. Check 3 follows below.
- The relation itself, and its ~10× advantage over Ī(C, χ), holds in all three families.

### Check 3: decoders trained on the pQCD families

Reports: `reports/phase7/round3/pqcd_v1v2_decoder/` (training scores, critical line, searches, closed forms on decoded and RNS stars, control conditioning).

**Training set.** pqcd_v1, rerun with the production RNS so that it carries Q̄ (`Something_with_rns/PHASE5.md` §9: Phase 5 unchanged), merged with pqcd_v2 by `rns_driver.dataset.merge`: 2000 EOSs, 10 channels, split 80/10/10 within each family (1600 / 200 / 200). Same configuration as on EOS/106 (z = 16, 6 × 256 with FiLM, 8 Fourier frequencies, 400 epochs), three seeds, Goethe `gpu_test` (`slurm/goethe_phase6.sh`, 57 min for all three).

| held out unless stated | EOS/106, 3 seeds | pQCD v1 + v2, 3 seeds |
|---|---|---|
| normalised MSE, training EOSs with their learned codes | 3.4–4.4 × 10⁻⁷ | 5.7 × 10⁻⁷ |
| normalised MSE, test EOSs (code from half the stars) | 4.9–5.7 × 10⁻⁷ | 2.4–9.8 × 10⁻⁶ |
| PCA-16, same score | 2.4 × 10⁻⁵ | 1.1 × 10⁻⁴ |
| Ī, median relative error, rotating stars | 2.7–2.8 × 10⁻⁴ | 2.3–2.5 × 10⁻⁴ |
| test EOSs with an Ī error above 1 % at some star | 1 of 100 | 10–17 of 200 |
| codes refitted from z = 0 for training EOSs (learned codes) | 3.1–4.9 × 10⁻⁷ (3.1–4.2 × 10⁻⁷) | 2.2 × 10⁻⁶ – 1.0 × 10⁻⁵ (6.0 × 10⁻⁷) |
| ℛ from the decoder's critical line, median / p95 absolute error | 6.0 × 10⁻⁵ / 8.1 × 10⁻⁴ | 1.3–1.4 × 10⁻⁴ / 0.9–1.2 × 10⁻³ |

- **The typical star is reproduced as well as in EOS/106.** The larger mean error is a tail of 5–8 % of the test EOSs. They are largely the same EOSs in every seed (e.g. SMP00969 of both families, SMP00877). None has a twin branch or an incomplete grid; a few sit at the edge of the population (M_TOV 3.06 and 3.29 M☉, above the 95th percentile of 2.93).
- **Part of the tail is inference, not capacity.** For training EOSs a code fitted from z = 0 is 4–17× worse than the learned one and lies 17–35 % of the code norm away from it; on EOS/106 the refit recovers the learned code. Restarts remove it (§21.6): the refit then recovers every learned code, and on test EOSs the p99 error halves. The robust statistics below are insensitive to it.

**W/M(Ī, χ) on identical stars, decoded and RNS.** `src.eval.decoded_frames` writes the held-out predictions for the 200 test EOSs (each EOS's code was fitted on the other half of its stars) and the RNS frames of exactly those stars; `closed_forms --eval-frames` scores both files (`slurm/goethe_check3.sh`). Degree 6, robust σ / bias in %:

| | RNS stars | decoded stars, seeds 0 / 1 / 2 |
|---|---|---|
| EOS/106 fit, inside the EOS/106 input range | 0.348 / −0.128 | 0.359 / −0.137, 0.353 / −0.137, 0.362 / −0.134 |
| refitted on 100 of the test EOSs, scored on the other 100 | 0.264 | 0.299, 0.304, 0.318 |
| for comparison: EOS/106 in its own family | 0.207 | |

- **The decoder reproduces the shift to 0.01 % and the width of the transferred fit to 0.015 %.** The refitted width carries the decoder's own noise (about 0.14 % in quadrature) but stays above EOS/106's 0.21 %.
- **Model-free, the other direction is the mirror image.** Fitted on all 1600 pQCD training EOSs, the relation scores 0.265 % on the pQCD test EOSs and, on all 1000 EOS/106 EOSs, 0.347 % with a bias of +0.160 % (against −0.134 % for the EOS/106 fit on pQCD).

**The search on the pQCD decoders** (degree-12 control in the fixed basis, §8; 200 test EOSs; Q̄ among the observables from u ≥ 0.45, so 163 triples and 55 Kepler-row pairs against EOS/106's 118 and 45):

| decoder | triples, 2-D: Spearman latent vs model-free | median latent / model-free | top candidate (latent = data) | Kepler row | static row | χ(Ī, T/W): latent / model-free / decoder floor, % | its rank without Q̄ |
|---|---|---|---|---|---|---|---|
| EOS/106, seed 0 (in family) | 0.958 | 1.35 | Ī–T/W–MΩ ≡ χ–Ī–T/W | 0.785 | 0.60 | 0.178 / 0.101 / 0.026 | 2 (tied with Ī–T/W–MΩ) |
| pQCD, seed 0 | 0.959 | 1.48 | χ–T/W–Q̄ | 0.781 | 0.943 | 0.248 / 0.135 / 0.080 | 1 |
| pQCD, seed 1 | 0.961 | 1.43 | χ–T/W–Q̄ | 0.823 | 0.943 | 0.242 / 0.135 / 0.058 | 1 |
| pQCD, seed 2 | 0.963 | 1.46 | χ–T/W–Q̄ | 0.800 | 0.943 | 0.255 / 0.135 / 0.114 | 1 |

- **Three routes give the same ratio between the families.** χ(Ī, T/W), pQCD against EOS/106: 1.34× model-free (0.135 against 0.101 %), 1.36–1.43× latent. W/M(Ī, χ) as a closed form: 1.28× (0.265 against 0.207 %).
- **This time the latent value is a measurement.** The decoder's reconstruction error at those stars (0.06–0.11 %) is below the scatter it measures. With the EOS/106 decoder on pqcd_v1 it was above both (0.6–0.9 %), so the value was only a bound.
- The best 2-D triple with Q̄ is χ(T/W, Q̄), first for the latent and for the data in all three seeds. It goes into the Q̄ tests (§19).

**Triple-check result (2026-11-09).** Check 1 (model-free on the RNS frames), check 2 (the independent pqcd_v2 sample; across the two pQCD families the control gives 0.130–0.144 %) and check 3 (the latent score from decoders trained on pQCD, three seeds) agree. **In the pQCD families W/M(Ī, χ), equivalently χ(Ī, T/W), is about 1.3× wider than in EOS/106 (0.26 against 0.21 % in W/M), and the fits of the two populations are offset by 0.13–0.16 %.** It remains the tightest triple in every family and ~10× tighter than Ī(C, χ). This is a statement about these populations (development sets of 1000 EOSs each); the ≥ 5 × 10⁴-EOS production run repeats it.

## 19. Still to do in round 3

> **Population (2026-11-09): the pQCD families are the primary population; generic EOS/106 is the comparison.** Next, the pqcd_v2 family (Drischler et al. N3LO band, fixed RNS with Q̄; grid running on iboga) goes through frames, Phase 5 and the closed forms, and v1, v2 and EOS/106 are compared again. More EOSs or RNS models are generated whenever a test needs them. A relation that differs between families is allowed, but it is stated only after three independent checks (the triple-check rule): model-free on the RNS frames; an independent second sample (or a resolution check); and the latent score from a decoder trained on that family.
>
> **Paper requirement (2026-11-09): the final checks and the paper use at least 50,000 EOSs.** Everything here is on development sets of 1000 EOSs (EOS/106, pqcd_v1). The production run, with the fixed RNS (Q̄) and our own EOS sampler, is sized for ≥ 5 × 10⁴ EOSs: ≈ 3.4 × 10⁴ core-h at 0.68 core-h per EOS on the dense 64 × 32 grid (§15), frames ≈ 3.7 GB. Whether dim z must grow with the larger set is checked on it (§15, item 3).

- ~~pQCD out of family: pqcd_v1 grid, frames, Phase 5, closed forms, Musolino's pQCD column, the decoder on it~~ (done, §18).
- ~~pqcd_v2: grid, frames with Q̄, Phase 5, closed forms; v1 vs v2 vs EOS/106~~ (done, §18).
- ~~The pqcd_v1 rerun with Q̄~~ (done; `Something_with_rns/PHASE5.md` §9).
- ~~A decoder trained on both pQCD families; check 3 of the triple-check rule~~ (done, §18: passed). ~~A decoder trained on all three families~~ (done, §21.7) and ~~better code inference for the 5–8 % tail~~ (done, §21.6: restarts).
- **The model-free control at degree 15** for relations that have not converged at degree 12 (R_p/R_e(T/W, M₀/M), §8).
- ~~Q̄ in the search's observables (from u ≈ 0.45); the I–Q tests~~ (done, §18 and §20). The known negative is {Ī, Q̄, f} with f in Hz, not {Ī, Q̄, MΩ}, which is the positive in other coordinates (§20).
- ~~Jiang et al.'s definitions; Sun et al.'s form on our stars~~ (done, §13).
- ~~The (x, η) coordinate test and the physics-latent score~~ (done, §16–17).

## 20. I–Q: which third observable makes Ī–Q̄ universal?

`src.discovery.iq_test` (`slurm/goethe_iq_test.sh`) on the three pQCD decoders (§18), 200 test EOSs, 217,419 stable rotating stars with u ≥ 0.45 (where RNS resolves Q̄). Model-free: the degree-12 control (§8) fitted on the train EOSs' RNS stars, scored on the test EOSs'. Reports: `reports/phase7/round3/iq_test/`.

**The negative is at fixed physical frequency, not at fixed MΩ.** Doneva et al. (2014) show the breakdown on sequences of fixed f = 160, 480, 800 and 1040 Hz; they note that Pappas & Apostolatos recover universality with a normalised angular momentum instead of the spin frequency. The plan and the lit review had named {Ī, Q̄, MΩ} as the negative. That cannot be: MΩ = χ/Ī exactly, so (Ī, Q̄, χ) and (Ī, Q̄, MΩ) are one surface in two coordinate systems, and either both are universal or neither is. Corrected in both documents. The three triples:

- **{Ī, Q̄, χ}**, the known positive (Chakrabarti et al. 2014; Pappas & Apostolatos 2014).
- **{Ī, Q̄, MΩ}**, a check of the method. With Q̄ dependent, both triples hold (Ī, χ) fixed, so that scatter must agree star by star.
- **{Ī, Q̄, f}** with f = c³ MΩ / (2πG M) in Hz, the known negative (Doneva et al. 2014).

**f needs the EOS's mass scale, which the code does not carry.** The frames are normalised by M_TOV and R_TOV. Rescaling an EOS (p, e → λp, λe) changes M_TOV and changes no frame. A quadratic head on the codes recovers ln M_TOV with R² = 0.58 / 0.84 / 0.89 on the test EOSs (C_TOV, dimensionless: 0.91 / 0.97 / 0.99; with the codes refitted with restarts, §21.6, 0.93 / 0.91 / 0.94 and 0.98 / 0.99 / 0.995). So s = ln M_TOV enters as one more EOS coordinate next to z, with the population covariance of (z, s). Dimensionless observables do not depend on s, and ∂ ln f/∂s = −1. A first version used the head instead; its f floor was 5.5 %, so the value was not a measurement.

Scatter of the dependent member at fixed other two, %, seeds 0 / 1 / 2 (model-free and its p95 are the same for all seeds):

| triple | dependent | latent | model-free (p95) | decoder floor, robust (RMS) |
|---|---|---|---|---|
| Ī, Q̄, χ | **Ī** | **0.393 / 0.385 / 0.409** | **0.239 (0.56)** | 0.03 (0.13–0.23) |
| Ī, Q̄, χ | Q̄ | 0.461 / 0.452 / 0.479 | 0.277 (0.67) | 0.04 (0.16–0.25) |
| Ī, Q̄, MΩ | Q̄ | 0.461 / 0.452 / 0.479 | 0.277 (0.67) | same |
| Ī, Q̄, MΩ | Ī | 0.575 / 0.561 / 0.601 | 0.361 (0.78) | 0.03 |
| Ī, Q̄, f | **Ī** | **4.44 / 4.24 / 4.14** | **2.20 (5.2)** | 0.03 (0.13–0.23) |
| Ī, Q̄, f | Q̄ | 3.96 / 3.79 / 3.68 | 2.35 (5.3) | 0.04 |

Ī at fixed (Q̄, third member), model-free on the RNS stars, in bands, the form in which the papers state it (robust σ / p95 / max, %):

| f (Hz) | 0–300 | 300–600 | 600–900 | 900–1200 | > 1200 |
|---|---|---|---|---|---|
| Ī(Q̄, f) | 0.97 / 2.2 / 4.3 | 1.24 / 2.9 / 5.8 | 2.13 / 5.5 / 12.0 | 2.79 / 5.5 / 12.0 | 1.14 / 2.7 / 6.0 |

| χ | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–1 |
|---|---|---|---|---|
| Ī(Q̄, χ) | 0.19 / 0.43 / 1.2 | 0.25 / 0.52 / 1.1 | 0.25 / 0.55 / 1.2 | 0.24 / 0.59 / 1.2 |

- **The method separates the pair.** The same Ī and Q̄ are universal with χ and not with f, about 10× apart: latent 4.1–4.4 % against 0.39–0.41 %, model-free 2.20 against 0.24 %. The decoder floor (robust 0.03 %) is far below both, so both latent values are measurements. As elsewhere, the latent is larger than the model-free value (1.6–1.7× for the positive, 1.9–2.0× for the negative).
- **The identity holds exactly.** With Q̄ dependent, {Ī, Q̄, MΩ} and {Ī, Q̄, χ} agree to every printed digit, latent and model-free. With Ī dependent they differ (0.58 against 0.39 %) because a different quantity is held fixed; the surface is the same.
- **Both literature results are reproduced.** At fixed χ, Ī(Q̄, χ) has a maximum of 1.2 % and p95 of 0.4–0.6 % over 200 pQCD test EOSs. Chakrabarti et al. give ~1 % maximum and ~0.3 % mean for 0.1 < χ < 0.6. At fixed f, the 600–1200 Hz bands reach 12 % maximum and 5.5 % p95; Doneva et al. give up to 15 % at 800 Hz from a fourth-order fit across six EOSs.
- **The scored stars rotate fast** (u ≥ 0.45: f = 143–1682 Hz, median 960 Hz; χ ≥ 0.3). The slow-rotation end, where the fixed-f relation becomes universal again (Doneva: below 160 Hz), lies below the u range where RNS resolves Q̄. Only the 0–300 Hz band (315 stars) approaches it.
- **The best Q̄ triple in the search is χ(T/W, Q̄)** (§18): 0.12 % model-free and 0.21–0.23 % latent, against 0.135 / 0.24–0.26 % for χ(Ī, T/W). That comparison is not like for like: Q̄ triples are scored on u ≥ 0.45 only. Eliminating Ī between the two universal relations W/M(Ī, χ) and Ī(Q̄, χ) gives such a relation, so it is expected. It is exactly the composition; all four observables together are 6–9× tighter (§20.1).

### 20.1 χ(T/W, Q̄) is the composition, and four observables are much tighter than three (2026-11-10)

`src/discovery/composition.py` and `src/discovery/quad_scan.py` (`slurm/goethe_composition.sh`), model-free on the pQCD RNS frames (200 test EOSs, 217,419 stable stars with u ≥ 0.45; Chebyshev polynomials fitted on the 1600 train EOSs as in the search), latent on the three pQCD decoders with restart codes. Reports: `reports/phase7/round3/composition/`.

**Composition.** If χ(Ī, T/W) and Ī(Q̄, χ) held exactly, eliminating Ī would give χ(T/W, Q̄). Chaining the two fitted parents (Newton solve of c = h(g(ln Q̄, c), ln T/W)) predicts χ from (T/W, Q̄) at the same scatter as the direct fit, in each family:

| robust σ, % | all pQCD | pqcd_v1 | pqcd_v2 |
|---|---|---|---|
| χ(Ī, T/W) | 0.140 | 0.137 | 0.141 |
| Ī(Q̄, χ) | 0.239 | 0.235 | 0.241 |
| χ(T/W, Q̄), direct | 0.120 | 0.116 | 0.122 |
| χ(T/W, Q̄), the two parents chained | 0.120 | 0.117 | 0.122 |
| χ(T/W, Q̄), if the parents' EOS deviations were independent | 0.144 | 0.141 | 0.145 |

- **χ(T/W, Q̄) is the composition of the two parents, nothing more.** It is 1.2× tighter than independent parent errors would give because the parents' EOS deviations partly cancel (correlation of the per-EOS offsets −0.79; latent: cos(r₁, a r₂) = −0.91 … −0.94).
- To first order this is an identity: any two of the four triples among {χ, Ī, T/W, Q̄} imply the other two (the latent check reproduces it to 2 × 10⁻¹⁵). The "independent" row is only a reference: in synthetic tests it can lie above or below the truth.

**What the composition cannot see is how the EOS moves a star off the shared 2-D surface.** The four observables live on a 2-D surface in 4-D, so the EOS displacement of a star lies in a 2-D normal plane. If it is effectively one-dimensional, some combination of all four observables is much tighter than every triple. It is:

| relative error of the dependent member, % (robust σ / p99 / max) | all pQCD → all pQCD | pqcd_v1 fit → pqcd_v2 (own fit) | pqcd_v2 fit → pqcd_v1 (own fit) |
|---|---|---|---|
| χ(Ī, T/W), the top triple (degree 12) | 0.140 / 0.54 / 0.89 | | |
| χ(T/W, Q̄) (degree 12) | 0.120 / 0.54 / 0.85 | 0.127 (0.122), bias −0.022 | 0.114 (0.116) |
| **χ(Ī, T/W, Q̄)** (degree 10) | **0.018 / 0.10 / 0.24** | 0.019 (0.019), bias +0.001 | 0.018 (0.018) |
| Ī(χ, T/W, Q̄) (degree 10) | 0.030 / 0.13 / 0.79 | 0.030 (0.029) | 0.030 (0.030) |
| W/M(Ī, χ) = χ²/(2Ī·T/W) (degree 12) | 0.274 / 1.09 / 1.76 | | |
| W/M(Ī, Q̄) (degree 12) | 0.306 / 1.09 / 1.85 | 0.325 (0.308) | 0.298 (0.300) |
| **W/M(Ī, χ, Q̄)** (degree 10) | **0.029 / 0.17 / 0.42** | 0.030 (0.029) | 0.029 (0.029) |

- **Given (Ī, T/W, Q̄), χ is fixed to 0.018 %**: 7.8× tighter than the top triple in robust σ, 5.4× in p99. As a statement about W/M: W/M(Ī, χ, Q̄) holds to 0.029 % against 0.27 % for W/M(Ī, χ) (9.4×).
- **It is converged and it transfers.** Degree 6 / 8 / 10 / 12: 0.020 / 0.019 / 0.018 / 0.018 %, train equal to test. Fitted on one pQCD family it scores on the other as well as that family's own fit, both ways, with no offset (≤ 0.002 %). The fitted triple χ(T/W, Q̄) shifts by −0.022 % between the families; the four-observable relation does not. It is equally tight below and above u = 0.7 (0.016 / 0.019 %), so it is not set by the slow-rotation end where RNS resolves Q̄ worst.
- **The latent agrees: the EOS displacement is nearly one-dimensional.** In the normal plane its two singular values have the ratio 0.14–0.17 (median over stars; all three decoders, both families). The tightest χ relation the plane allows is 0.062–0.085 % latent, against 0.20–0.25 % for the triples. That is a 3× gain, limited by the decoder's own error of χ there (0.04–0.05 %, §21.6).

**Is Q̄ special?** χ(Ī, T/W, X) for other fourth members (degree 10, robust σ, %):

| X | Q̄ | M₀/M | C | R_p/R_e | R_e/R_TOV | M/M_TOV | ln C_TOV (an EOS constant) | none |
|---|---|---|---|---|---|---|---|---|
| pQCD, u ≥ 0.45 | **0.018** | 0.056 | 0.061 | 0.062 | 0.095 | 0.129 | 0.126 | 0.140 |
| EOS/106, u ≥ 0.45 | (no Q̄) | 0.040 | 0.046 | 0.047 | 0.066 | 0.099 | 0.100 | 0.105 |

- **Any EOS-sensitive star observable helps; Q̄ helps 3× more than the next.** M₀/M, C and R_p/R_e tighten χ(Ī, T/W) by 2.3–2.6× in both families (the same on u ≥ 0.2). Q̄ tightens it by 7.8×.
- **The EOS constant C_TOV does almost nothing** (1.1×). The breaking of the top relation is not an offset set by C_TOV; it is measured by the star's own Q̄. (The breaking direction lies in a span that C_TOV largely explains, §22.2; the direction itself is a different combination within it.)

**Status (triple-check rule).**
- **Check 1, model-free on the RNS frames:** passed.
- **Check 2, independent second sample:** pqcd_v1 and pqcd_v2 separately and in both directions of transfer; passed.
- **Check 3, latent:** the normal plane is nearly one-dimensional in all three decoders; passed qualitatively, its magnitude limited by the decoder floor.

So W/M(Ī, χ, Q̄) at 0.03 % may be stated for these development sets (2000 pQCD EOSs). Before it is a result:
- ~~**RNS precision.** 0.018 % is 1.8 × 10⁻⁴. A resolution check (pQCD EOSs at RNS 201 × 401) must show that the scatter is the EOS, not the grid.~~ Done (§20.2): the scatter is the EOS; RNS's resolution noise is ≤ 17 % of its variance at 151 × 301.
- ~~**Prior art.** It is not checked; `docs/literature.md` §2.9 lists no relation of this kind.~~ Done (§20.2; `docs/literature.md` §2.10): not found; the closest is Papigkiotis et al. 2025 with C as the fourth member, and T/W beats C 3×.
- ~~**A closed form.** The fit has 286 coefficients; a closed form with few coefficients is still missing (PySR).~~ Done (§20.3): (W/M)/Q̄ = P₅(ln Ī, χ²), 21 coefficients, 0.077 % in W/M; the remaining factor ~2 to the full fit needs an exponent of Q̄ that varies with (Ī, χ).
- **Another population.** EOS/106 has no Q̄ (rerun "not now"), so the relation is tested on pQCD only. The ≥ 5 × 10⁴-EOS production run repeats it.

### 20.2 RNS resolution, the fourth member, and prior art (2026-11-10)

**Is the 0.02 % the EOS or RNS?** 20 pQCD test EOSs were rerun with the production RNS source (SHA 2f1979b9…, checkout `Something_with_rns-prod` at 75bc402, `-O3 -march=broadwell` on iboga, same 64 × 32 grid, finalize and frames builder):
- the EOSs: 10 per family, the worst of χ(Ī, T/W, Q̄) (pqcd_v1 SMP00877, 00926, 00860; pqcd_v2 SMP00969, 00973, 00612, 00992) and evenly spaced test EOSs;
- three variants: RNS at 101 × 201 and at 201 × 401 (production 151 × 301), and 151 × 301 with 3000-row instead of 1500-row tables;
- every relation fitted once on the production train EOSs and evaluated on the same stars of each run (`src/discovery/resolution_check.py`; `reports/phase7/round3/resolution_check/`).
- runs on iota: `/mnt/rafast/miler/rns_grid/rescheck_pqcd_v{1,2}_{r101,r201,d3000}` (builds `build_iboga_101x201`, `build_iboga_201x401` in the prod checkout), frames in `rns_grid/datasets/rescheck/`; 0 failures, all critical lines complete.

Δ is the change of a star's residual between runs. It splits into a common change (its median over the 20 EOSs at each node, which a fit absorbs) and an EOS-dependent part Δ_EOS, the only part that can change the scatter. Robust σ in %, u ≥ 0.45, 21,600 stars:

| | χ(Ī, T/W, Q̄) | W/M(Ī, χ, Q̄) | Ī(χ, T/W, Q̄) | χ(Ī, T/W) | Ī(Q̄, χ) |
|---|---|---|---|---|---|
| scatter at 101 × 201 (common change removed) | 0.0248 | 0.0399 | 0.0392 | 0.148 | 0.261 |
| **scatter at 151 × 301 (production)** | **0.0199** | **0.0319** | **0.0331** | 0.149 | 0.260 |
| **scatter at 201 × 401** (common change removed) | **0.0208** | **0.0336** | **0.0339** | 0.149 | 0.261 |
| Δ_EOS, 151 → 201 | 0.0035 | 0.0059 | 0.0053 | 0.0010 | 0.0049 |
| Δ_EOS, 151 → 101 | 0.0091 | 0.0153 | 0.0126 | 0.0027 | 0.0119 |
| Δ_EOS, 1500 → 3000 table rows | 0.0008 | 0.0012 | 0.0012 | 0.0005 | 0.0001 |
| common change, 151 → 201 (median) | +0.0098 | +0.0160 | +0.0153 | +0.0021 | +0.0096 |
| star by star: corr(Δ_EOS 101, Δ_EOS 201); slope (second order: −2.84) | −0.23; −0.98 | −0.30; −0.99 | +0.02; 0.12 | −0.24; −0.58 | −0.04; −0.12 |

- **The scatter is the EOS.** It does not shrink with resolution: 0.020 % at 151 × 301, 0.021 % at 201 × 401, 0.025 % at 101 × 201 (W/M form 0.032 / 0.034 / 0.040 %). The per-EOS maxima keep their size too (SMP00926 0.24 → 0.27 %, SMP00860 0.21 → 0.24 %), while Δ_EOS is at most 0.074 %: the tail is physical.
- **The numerical part is noise, not a smooth truncation error.** In size Δ_EOS scales almost as second order (101 / 201 ratio 2.58 against 2.84). Star by star it does not: the changes towards 101 and towards 201 are nearly uncorrelated (corr −0.23, slope −1 instead of −2.84), so the error pattern changes with the grid. This fits the non-smooth quadrature error of Q̄ and of the surface integrals (`Something_with_rns/VERIFICATION.md` §4). It is twice as large at u < 0.7 (0.0064 %, 36 % of the scatter there) as at u ≥ 0.7 (0.0029 %, 14 %).
- **So Richardson extrapolation does not apply per star.** Extrapolated from either side the scatter comes out at 0.025 %, but the two per-star estimates are uncorrelated (their difference is as large as the correction): noise amplified, not a converged value. Withdrawn.
- **Size of the numerical part at 151 × 301:** between ≈ 0.003 % (independent noise, Δ_EOS(151 → 201)/1.15) and 0.008 % (smooth error, 2.3 Δ_EOS). That is ≤ 40 % of the scatter in σ and, if independent of the EOS signal, ≤ 17 % of its variance. The EOS scatter of these 20 EOSs is therefore 0.018–0.021 % in χ. *Redone 2026-11-29 without the fixed fit (§25.3):* converged 0.018–0.020 %, RNS ≤ 22 % of the variance, mostly below u = 0.7; in EOS/106 0.012–0.014 % against 0.0136 %.
- **Everything else is clean.** Denser tables change nothing (4 % of the scatter). The ε_TOV jitter between builds moves the stars at the nodes by ≤ 0.3 % in ln ε_c, which changes residuals by ≤ 0.001 % (p99). The triples and I–Q are insensitive: Δ_EOS is 0.7–1.9 % of their scatter. The four-observable relation is the first case in this project where RNS's precision matters, and only because it is so tight.
- **The common change** (+0.010 % from 151 to 201, −0.024 % to 101) is the same for every EOS and is absorbed by any fit. It limits the absolute accuracy of a relation fitted at 151 × 301 to about 0.02 %, about its own scatter. That matters when a fit is compared with another code or published coefficients, not for universality.
- **For the ≥ 5 × 10⁴-EOS production run.** At 201 × 401 the noise share drops (about 0.56× if it scales as h²). The 201 × 401 runs took 1.6–1.7 h per EOS-core against 0.9 h at 151 × 301 (1.9×): about 6.5 × 10⁴ instead of 3.4 × 10⁴ core-h. Only needed if the four-observable relation is a headline result. Not decided.

**Is it T/W, or would any fourth member do? (like for like with Papigkiotis et al. 2025.)** Their four-observable fits add C to I–Q. Fitted on our pQCD train EOSs, scored on the test EOSs, u ≥ 0.45, degree 10 (parents 12); robust σ / p99 / max, %:

| dependent | I–Q parent | + C (Papigkiotis et al., Eqs. 15, 17) | + T/W |
|---|---|---|---|
| Ī | Ī(χ, Q̄) 0.239 / 0.79 / 1.30 | Ī(C, χ, Q̄) 0.093 / 0.39 / 0.67 | Ī(χ, T/W, Q̄) **0.030** / 0.13 / 0.79 |
| Q̄ | Q̄(χ, Ī) 0.277 / 0.92 / 1.67 | Q̄(C, χ, Ī) 0.100 / 0.42 / 0.82 | Q̄(χ, Ī, T/W) **0.028** / 0.14 / 0.32 |
| χ | χ(Ī, Q̄) 0.840 / 4.98 / 10.1 | χ(C, Ī, Q̄) 0.301 / 2.14 / 6.73 | χ(Ī, T/W, Q̄) **0.018** / 0.10 / 0.24 |

- **C helps (2.6–2.8× for Ī and Q̄), T/W helps 3× more than C** for every dependent member. MAPE for Ī: 0.205 → 0.090 (C) → 0.029 % (T/W); Papigkiotis et al. report 0.26 → 0.19 % for their neural fits on 70 EOSs (our reading of their table header, see the lit review).
- **Same at u ≥ 0.2**: Ī 0.253 → 0.105 → 0.040 %, Q̄ 0.304 → 0.122 → 0.041 %, χ 1.42 → 1.04 → 0.023 %.
- Given χ and Ī, adding T/W is adding W/M = χ²/(2Ī · T/W), the gravitational binding energy per unit mass (RNS's W = M_p + T − M). The fourth member that removes the EOS dependence of I–Q is this energy, not a compactness.
- `reports/phase7/round3/composition/like4like/`.

**Published closed forms on our stars** (Papigkiotis & Pappas 2023, their coefficients, pQCD test EOSs, u ≥ 0.45; relative error pred/true − 1, %):

| form | stars | robust | bias | MAPE | p99 | max |
|---|---|---|---|---|---|---|
| T/\|W\| = E(χ, ln Q̄), Eq. 14 | their χ, C range | 1.62 | +0.36 | 2.30 | 9.0 | 12.5 |
| | and their T/\|W\| ≤ 0.102 | 0.80 | −0.49 | 0.62 | 1.9 | 3.6 |
| Ī(χ, Q̄), Eq. 16 | their χ, C range | 1.43 | −0.97 | 0.99 | 2.0 | 2.6 |
| Ī = 1/(2π D(χ, ln Q̄)), Eq. 15 | their χ, C range | 1.09 | −0.62 | 0.79 | 2.7 | 4.6 |

- Inside their range they hold at the percent level they quote (≲ 2.8 % and ≲ 5.2 % max). E(χ, ln Q̄) fails above T/|W| = 0.102, where they had no models (half of our u ≥ 0.45 stars).
- Our refit of the same triple, T/W(χ, Q̄), has MAPE 0.23 % (max 1.7 %) on all stars: 3× tighter than theirs inside its range. The four-observable form is another order of magnitude.
- `reports/phase7/round3/composition/like4like/published_u045.md`.

**Prior art** (prior-art session, `docs/literature.md` §2.10):
- **Not found:** a relation among Ī, χ, Q̄ and an energy (T/W, W/M or \|E_g\|/M), or any three-input relation for rapidly rotating stars that gains about an order of magnitude over its triples; nor the claim that the EOS deviation from I–Q-type surfaces is effectively one-dimensional.
- **Published and to be cited:** the triples χ(T/\|W\|, Q̄) and Ī(T/\|W\|, Q̄) (Papigkiotis & Pappas 2023), Ī(Q̄, χ) (Pappas & Apostolatos 2014; Chakrabarti et al. 2014), W/M(Ī, χ)-type relations (Jiang et al. 2019, Sun et al. 2020; §2.9), and the form "a fourth observable added to I–Q" (Papigkiotis, Vardakas & Stergioulas 2025, with C or S̄₃).
- **Formal precursors of the one-dimensional reading** (slow rotation): Hu, Gao & Shao 2026 (the normal-component deviation), Kamata et al. 2026 (two transverse EOS directions for I-Love-Q).

**Status.** The resolution check and prior art are done; the closed form is §20.3. Open: a second population with Q̄ (the production run).

### 20.3 A compact closed form: (W/M)/Q̄ is a function of (Ī, χ) (2026-11-10)

The full four-observable fit has 286 coefficients (degree 10). `src/discovery/closed_form_quad.py`, reports in `reports/phase7/round3/closed_form_quad/`; pQCD train EOSs (both families), scored on the test EOSs, u ≥ 0.45 unless stated.

**Plain monomials do not give a compact form.** Exact forward stepwise selection over the monomials of L = ln(Ī/7.6), X = χ² and Q = ln(Q̄/2.3) up to degree 6:
- it needs 37 terms to come within 15 % of the full degree-6 fit (0.037 % against 0.032 % in W/M), with coefficients up to ±9;
- at 10 / 20 / 30 terms it reaches 0.13 / 0.072 / 0.042 %;
- the reason: on the stars' surface ln Ī, χ² and ln Q̄ are strongly collinear (Q̄ ≈ Q̄(Ī, χ) to 0.3 %).

**The structure that works.** Fit the two triples separately, the binding-energy relation W/M(Ī, χ) and the I–Q relation Q̄(Ī, χ). Their residuals at the same star correlate at +0.975 (train, degree 6), with slope κ = 1.05. So a star that lies above W/M(Ī, χ) lies above I–Q by the same relative amount: **(W/M)/Q̄ depends on (Ī, χ) alone.**

| relation | coefficients | κ | W/M robust / p99 / max | χ robust / p99 / max | pqcd_v1 → v2, v2 → v1 (robust, bias) | slow rows 0.2 ≤ u < 0.45 (χ) |
|---|---|---|---|---|---|---|
| W/M(Ī, χ), the binding-energy triple (§13) | 28 | — | 0.278 / 1.10 / — | 0.140 / 0.54 / 0.89 | | |
| Q̄(Ī, χ), the I–Q triple | 91 | — | 0.277 / 0.92 / 1.67 (in Q̄) | | | |
| **(W/M)/Q̄ = P₅(ln Ī, χ²)** | **21** | **1** | **0.077 / 0.33 / 1.04** | **0.048 / 0.19 / 0.56** | 0.074, +0.010; 0.080, −0.004 | 0.10 / 0.62 / 1.31 |
| (W/M)/Q̄^κ = P₅(ln Ī, χ²), κ fitted | 22 | 1.011 | 0.077 / 0.32 / 1.03 | 0.049 / 0.19 / 0.55 | 0.076, +0.013; 0.080, −0.004 | 0.11 / 0.63 / 1.33 |
| (W/M)/Q̄ = P₅(ln Ī, T/M) (χ²/Ī = 2T/M) | 21 | 1 | 0.066 / 0.29 / 0.74 | 0.042 / 0.16 / 0.38 | 0.068, +0.009; 0.065, −0.006 | 0.15 / 0.68 / 1.35 |
| (W/M)/Q̄ = P₆(ln Ī, χ²) | 28 | 1 | 0.058 / 0.28 / 0.68 | 0.037 / 0.16 / 0.37 | 0.060, +0.009; 0.057, −0.003 | 0.14 / 0.75 / 1.27 |
| (W/M)/Q̄ = P₄ / P₃(ln Ī, χ²) | 15 / 10 | 1 | 0.19 / 0.82 / 3.8, 0.62 / 2.6 / 16 | 0.12, 0.39 | | |
| the full four-observable polynomial (§20.1) | 286 | | 0.029 / 0.17 / 0.42 | 0.018 / 0.10 / 0.24 | | |

- **κ = 1 is chosen by the data.** Fitted freely, κ = 1.011 at degree 5 (1.05 at degrees 6–8, 0.35 / 0.72 at the under-resolved degrees 3 / 4), and κ = 1 is as good. W/M and Q̄ enter only as their ratio.
- **In moments:** (W/M)/Q̄ = W J² / (M² |M₂|), using Q̄ = −M₂/(M³χ²) and χ = J/M². That is the binding energy W = M_p + T − M times J², over the mass squared times the quadrupole moment. With χ²/Ī = 2T/M (T = JΩ/2), (Ī, T/M) is an equivalent chart and slightly more compact.
- **Equivalently, an I–Q relation corrected by the binding energy:** Q̄ = (W/M)/F(Ī, χ) holds to 0.077 %, against 0.277 % for Q̄(Ī, χ). Alternatively, W/M(Ī, χ) improves 3.6× once it is divided by Q̄.
- **It is the cleanest part of the four-observable relation.** One combination carries a 3.6× gain (0.278 → 0.077 %) out of the four-observable fit's 9.6× (→ 0.029 %).
  - The κ = 1 triple levels off at about 0.056 % (degree 7–8, every chart tried).
  - The rest needs an exponent that varies slowly with (Ī, χ): ln W/M = H(L, X) + K(L, X)·ΔQ, with ΔQ = ln Q̄ − ln Q̄_IQ(Ī, χ). That reaches 0.038 % with 66 coefficients (H of degree 6, K of degree 3), or 0.034 % with 83.
- **Transfers and extends.** Fitted on one pQCD family and scored on the other: 0.074–0.080 % (bias ≤ 0.013 %). At 0.2 ≤ u < 0.45, outside the fitted range, the error is 0.10 % in χ. Refitted on all u ≥ 0.2 it is 0.095 % in W/M; the p99 there is 0.73 %, from RNS's Q̄ noise at the slowest rows (§20.2).
- **RNS resolution** (the 20 EOSs of §20.2, which include the worst ones). On those 20 EOSs the scatter is 0.102 % (degree 5) and 0.066 % (degree 6). The EOS-dependent change from 151 × 301 to 201 × 401 is 0.0055 %, i.e. 5 % / 8 % of that scatter; towards 101 × 201 it is 0.014 %; for denser tables 0.0012 %. The scatter at 201 × 401 is the same (0.102 %). RNS's errors in W/M and Q̄ cancel in the ratio, although Q̄ alone changes by up to 0.05 % at the same node.

**The closed form** (degree 5, L = ln(Ī/7.6), X = χ²; valid for 0.26 ≤ χ ≤ 0.79, 4.6 ≤ Ī ≤ 450, 1.3 ≤ Q̄ ≤ 91, u ≥ 0.45; pQCD EOSs):

  ln[(W/M)/Q̄] = Σ_{i+j≤5} a_ij L^i X^j

| term | a |
|---|---|
| 1 | -2.50777882e+00 |
| L | -2.43591341e+00 |
| X | +9.62703403e-01 |
| L^2 | +5.90863114e-01 |
| LX | +1.07907988e+00 |
| X^2 | -9.51590224e-01 |
| L^3 | -1.53758958e-01 |
| L^2X | -1.30374638e+00 |
| LX^2 | -8.03415976e-02 |
| X^3 | +1.06131080e+00 |
| L^4 | +1.90089283e-02 |
| L^3X | +4.51984649e-01 |
| L^2X^2 | +7.37513945e-01 |
| LX^3 | -7.63513067e-01 |
| X^4 | -7.92753484e-01 |
| L^5 | -5.82091775e-04 |
| L^4X | -5.00215259e-02 |
| L^3X^2 | -1.76041391e-01 |
| L^2X^3 | -1.81597119e-01 |
| LX^4 | +7.13691011e-01 |
| X^5 | +2.07012915e-01 |

(`reports/phase7/round3/closed_form_quad/kappa1_charts_u045.md` also has degree 6. The constant is for ln(W/M) − ln Q̄ itself: the first report printed it with ln(Q̄/2.3) and was corrected by −ln 2.3.)

**Status (triple check).**
- **Check 1, model-free:** passed.
- **Check 2, second sample and resolution:** passed.
- **Check 3, latent:** not run for this combination separately. It is a re-expression of the four-observable relation, whose latent normal plane is nearly one-dimensional (§20.1). The direction κ = 1 could still be compared with the latent's.
- **Open:**
  - PySR, for a closed form shorter than 21 terms or for the meaning of W J²/(M²|M₂|);
  - a population with Q̄ other than pQCD (EOS/106 has none; the production run).

### 20.4 Does the latent predict the tightest sets of four observables? (2026-11-10)

So far the four-observable relation came from network-free fits, and the latent only confirmed it. This is the test of the method itself.

**Test** (`src/discovery/quad_search.py`; `reports/phase7/round3/quad_search/`).
- **Sets:** every set of four of the nine observables M/M_TOV, R_e/R_TOV, R_p/R_e, χ, Ī, T/W, M₀/M, C, Q̄, each with every member as the dependent one: 126 sets on pQCD, 70 on EOS/106 (no Q̄).
- **Latent step:** for each, the tightest scatter the decoder allows (codimension-2 score: the best covector in the 2-D normal plane, from the decoder's Jacobians and the code covariance; nothing is fitted). Six decoders: three trained on pQCD and three on EOS/106 (z = 16, restart codes), test EOSs, stable stars with u ≥ 0.45.
- **Blind:** the rankings were committed (dc11285, b2c1879) before the same relations were fitted on the RNS frames (degree 8; triples degree 12; train EOSs fit, test EOSs score). Twelve of the 504 pQCD relations had been fitted earlier the same day (the controls of §20.1–20.2). The rest had not, nor had Ω/Ω_K and η as fourth members.

| latent against measured | EOS/106, three decoders | pQCD, three decoders |
|---|---|---|
| relations compared (resolvable on at least half of the stars) | 244 | 430–437 |
| rank correlation, all relations | 0.966–0.969 | 0.949–0.955 |
| the same, sets without C / with C | 0.97 / 0.96 | 0.98 / 0.94–0.95 |
| the same, only relations measured below 0.1 % (28 / 61) | 0.42–0.68 | 0.25–0.36 |
| rank correlation of the gain over the best triple | 0.68–0.69 | 0.76–0.79 |
| latent / measured scatter, median | 1.36–1.40 | 1.50–1.56 |
| the latent's 10 tightest sets among the 15 tightest measured | 10 | 5 |

**What the latent got right, before any fit.**
- **The overall order**, over two decades of scatter (0.01 % to several %), as for triples (§2).
- **The Q̄ set near the top.** {χ, Ī, T/W, Q̄} is 4th, 5th and 6th of 126 sets in the three pQCD decoders; it is 5th measured.
- **A family nobody had fitted:** R_p/R_e, T/W and M₀/M plus a fourth member. The latent put it first in all six decoders, and it is real: M₀/M(R_p/R_e, Ī, T/W) is 0.039–0.042 % latent and 0.021–0.022 % measured (12–14× its best triple); M₀/M(R_p/R_e, T/W, Q̄) 0.035 % latent, 0.019 % measured (16×).
- **Which fourth member helps, and by how much** (gain over the triple, latent / measured; pQCD decoder seed 0, EOS/106 in brackets):

| added to | Q̄ or T/W | M₀/M | Ω/Ω_K | C | R_p/R_e | η | R_e/R_TOV | ln C_TOV | M/M_TOV |
|---|---|---|---|---|---|---|---|---|---|
| χ(Ī, T/W) | Q̄: 3.5 / 7.4 | 2.4 / 2.5 (2.5 / 2.6) | 2.3 / 2.4 (2.4 / 2.3) | 2.2 / 2.3 (2.2 / 2.2) | 2.2 / 2.2 (2.2 / 2.1) | 2.2 / 2.2 (2.2 / 2.2) | 1.9 / 1.5 (1.7 / 1.6) | 1.3 / 1.1 (1.2 / 1.0) | 1.2 / 1.1 (1.2 / 1.0) |
| Ī(χ, Q̄) | T/W: 3.5 / 7.7 | 2.5 / 2.9 | 2.3 / 2.7 | 2.0 / 2.6 | 2.0 / 2.4 | 2.2 / 2.6 | 1.7 / 1.5 | 1.2 / 1.1 | 1.2 / 1.1 |
| Q̄(χ, Ī) | T/W: 4.1 / 9.4 | 2.7 / 3.1 | 2.3 / 2.7 | 2.2 / 2.8 | 2.0 / 2.4 | 2.2 / 2.6 | 1.7 / 1.5 | 1.3 / 1.1 | 1.2 / 1.0 |

  The order is right in every row, including the two members never fitted before (Ω/Ω_K, η) and the EOS constant C_TOV last. The gains agree to about 10 %, except for the largest one, which the latent halves.

**What it got wrong.**
- **It cannot order the tight end.** Among relations measured below 0.1 % the rank correlation is only 0.25–0.68. The latent's numbers stop near 0.035–0.07 % (the decoder's own error of χ is 0.014–0.027 %, of T/W 0.04–0.11 %), while the fits go down to 0.010 %.
- **It misses compactness relations at that level.** The tightest measured relations contain C (below). The latent ranks the tightest one 15th on EOS/106 (0.13 %) and 64th on pQCD (0.35 %). In the latent, C comes from a head ln C_TOV(z) fitted on the codes, whose error is 0.07–0.13 % on EOS/106 and 0.47–0.80 % on pQCD. No relation with C can score below that.

**New relations from the fits** (robust σ / p99 / max, %; test EOSs, u ≥ 0.45, degree 8, train equal to test):

| relation | EOS/106 | pQCD | best triple, EOS/106 / pQCD | latent: scatter (rank of the set) |
|---|---|---|---|---|
| **R_p/R_e(C, Ī, T/W)** | **0.010** / 0.075 / 0.16 | **0.013** / 0.088 / 0.18 | R_p/R_e(T/W, M₀/M) 0.37 / 0.48; R_p/R_e(C, T/W) 0.59 / 0.71 | 0.13 (15) / 0.35 (64) |
| R_p/R_e(C, Q̄, T/W) | — | 0.014 / 0.104 / 0.30 | | 0.37 (65) |
| M₀/M(C, Ī, R_p/R_e) | 0.017 / 0.089 / 0.17 | 0.015 / 0.106 / 0.24 | | 0.090 (11) / 0.17 (27) |
| M₀/M(C, Ī, T/W) | 0.018 | 0.017 | | 0.081 (9) / 0.14 (20) |
| M₀/M(R_p/R_e, Ī, T/W) | 0.021 / 0.107 / 0.29 | 0.022 / 0.114 / 0.27 | 0.25 / 0.32 | 0.042 (1) / 0.039 (3) |
| M₀/M(R_p/R_e, T/W, Q̄) | — | 0.019 / 0.112 / 0.26 | 0.32 | 0.035 (1) |
| χ(Ī, T/W, Q̄) (§20.1) | — | 0.019 / 0.101 / 0.24 | 0.120 | 0.066 (4) |

- **R_p/R_e(C, Ī, T/W) is the tightest relation found so far**, 0.010–0.013 % in both populations and about 50× tighter than any triple of its members. It needs no Q̄, so all three families have it. Reading: the oblateness is set by T/W (as for Maclaurin spheroids), with the relativistic and structural corrections carried by C and Ī.
- **Not yet claims.** Resolution and transfer between the families are checked in §20.5: R_p/R_e(C, Ī, T/W) passes both, the M₀/M relations are family-dependent. Prior art and the latent check, which the C head blocked here, are in §20.5 and §20.6.
- M₀/M only spans 1.08–1.3, so a relative scatter in M₀/M is a larger fraction of its range than the same number in χ or R_p/R_e.

**What this says about the method.**
- The latent score is a valid search instrument for sets of four observables as it was for triples: it ranks them like the fits, finds real families without a hint, and predicts the effect of adding an observable.
- It is a coarse instrument. Below its own floor (about 0.05–0.1 %) it cannot order relations, and the tightest ones were found by the fits, not by the latent.
- To see compactness relations in the latent, C (or ln C_TOV) has to be a decoder output or a much better head. Done in §20.6: as a decoder output it removes the blind spot. A lower decoder floor needs more training EOSs (§15).

### 20.5 R_p/R_e(C, Ī, T/W): convergence, transfer between families, RNS resolution (2026-11-10)

The fits of §20.4 found R_p/R_e(C, Ī, T/W) at 0.010–0.013 %. Three checks, all network-free and run on iboga (`slurm/iboga_cpu.sh`; reports in `reports/phase7/round3/rpre/`). R_p/R_e is the proper axis ratio, C = M/R_e.

**Degree and range** (own-family fits, robust σ in %, test EOSs):

| | degree 6 / 8 / 10 | p99 / max (degree 8) | u < 0.7 / u ≥ 0.7 (degree 10) |
|---|---|---|---|
| pQCD, u ≥ 0.45 | 0.0153 / 0.0127 / 0.0123 | 0.088 / 0.18 | 0.0045 / 0.0198 |
| pQCD, u ≥ 0.2 | 0.0206 / 0.0097 / 0.0078 | 0.083 / 0.33 | 0.0040 / 0.0199 |
| EOS/106, u ≥ 0.45 | 0.0137 / 0.0102 / 0.0095 | 0.075 / 0.16 | 0.0046 / 0.0149 |
| EOS/106, u ≥ 0.2 | 0.0169 / 0.0077 / 0.0061 | 0.071 / 0.47 | 0.0034 / 0.0150 |

- Converged to about 5 % at degree 8–10 on u ≥ 0.45 (train equal to test). On u ≥ 0.2 the larger domain still gains 20 % from degree 8 to 10.
- It holds on the slow rows too, since it needs no Q̄: 0.006–0.008 % on u ≥ 0.2.
- The scatter grows with spin: 0.004–0.005 % below u = 0.7, 0.015–0.020 % above.
- R_p/R_e is the natural dependent member. T/W(C, Ī, R_p/R_e) is 0.035–0.041 % on u ≥ 0.45, and not converged on u ≥ 0.2 (0.30–0.35 % at degree 10, still falling), where T/W → 0.

**Transfer between families** (degree 8, u ≥ 0.45, three-family frames; scored on the test stars inside the fitted range, 99–100 % of them; robust σ about the bias, bias, in %):

| relation | own fit: EOS/106, pQCD | EOS/106 fit → pQCD | pQCD fit → EOS/106 | one fit for all three: EOS/106, pqcd_v1, pqcd_v2 |
|---|---|---|---|---|
| **R_p/R_e(C, Ī, T/W)** | 0.010, 0.013 | 0.026, +0.013 | 0.019, −0.005 | **0.014 (−0.003), 0.014 (+0.002), 0.013 (+0.001)** |
| M₀/M(C, Ī, R_p/R_e) | 0.017, 0.015 | 0.028, −0.074 | 0.040, +0.079 | 0.035 (+0.047), 0.023 (−0.016), 0.025 (−0.016) |
| M₀/M(R_p/R_e, Ī, T/W) | 0.021, 0.022 | 0.042, −0.086 | 0.049, +0.081 | 0.044 (+0.046), 0.028 (−0.017), 0.029 (−0.017) |
| χ(Ī, T/W), the reference (degree 12) | 0.105, 0.140 | 0.173, +0.057 | 0.165, −0.069 | 0.128 (−0.036), 0.140 (+0.012), 0.145 (−0.001) |

- **R_p/R_e(C, Ī, T/W) is the same relation in all three families.** One fit holds to 0.013–0.014 % in each, with offsets ≤ 0.003 %; that is within 7–35 % of the families' own fits. Fitted on one population and scored on the other it is offset by 0.005–0.013 %, up to its own scatter, as for the reference triple (offset 0.06–0.07 % against a scatter of 0.10–0.14 %), but 5–10× smaller in absolute terms. Between pqcd_v1 and pqcd_v2 it transfers with no offset (0.013 % both ways).
- **The M₀/M relations are not.** Between EOS/106 and pQCD they shift by 0.07–0.09 %, four to five times their scatter, and a joint fit is 2–2.6× wider. They are tight within a family and a different function in each. Cause not checked: M₀ needs the baryon density n(ε) of the EOS table in addition to p(ε). The crust rows of the tables agree between the families, so it is not a global normalisation.
- **A caution for §20.1.** The M₀/M relations pass the pqcd_v1 ↔ pqcd_v2 transfer (0.015 % both ways, no offset) and still fail between EOS/106 and pQCD. The two pQCD families come from the same sampler, so that transfer is a weak test. χ(Ī, T/W, Q̄) has only had that one, because EOS/106 has no Q̄. The EOS/106 rerun with the quadrupole-fixed RNS (about 675 core-h, "not now") is the test that decides it.

**RNS resolution** (the 20 pQCD EOSs of §20.2; for EOS/106 the 20 EOSs of the Phase 5 check at 201 × 401; degree 8, u ≥ 0.45; robust σ in %):

| R_p/R_e(C, Ī, T/W) | pQCD | EOS/106 |
|---|---|---|
| scatter at 151 × 301 (these 20 EOSs) | 0.0140 | 0.0119 |
| scatter at 201 × 401 / 101 × 201, common change removed | 0.0138 / 0.0182 | — |
| EOS-dependent change 151 → 201: robust σ (share of the scatter), max | 0.0024 (17 %), 0.017 | 0.0017 (14 %), 0.012 |
| EOS-dependent change 151 → 101; 1500 → 3000 table rows | 0.0059; 0.0003 | — |
| the same by spin, 151 → 201: u < 0.7 / u ≥ 0.7, against the scatter there | 0.0024 of 0.0064 / 0.0024 of 0.021 | 0.0017 of 0.0057 / 0.0017 of 0.018 |
| common change 151 → 201 / 151 → 101 | +0.012 / −0.030 | +0.013 / — |
| star by star, 101 against 201: correlation, slope (second order: −2.84) | −0.80, −1.78 | — |

- **Above u = 0.7 the scatter is the EOS:** the resolution changes it by about 10 %, and it is the same at 201 × 401 (0.0138 against 0.0140 % overall).
- **Below u = 0.7 the 0.005–0.006 % is at RNS's precision.** The EOS-dependent change is 30–40 % of it, and it is a smooth truncation error here (star by star the two resolutions anticorrelate at −0.80), so the 151 × 301 values are off by roughly the scatter itself. There the number is an upper bound on the EOS scatter. *Corrected 2026-11-29 (§25.3):* the 30–40 % was the fixed fit counting the relation's smooth shift. Without it RNS adds 4–13 % below u = 0.7 (pQCD) and ≤ 5 % (EOS/106), so the scatter is the EOS there too. Converged overall 0.0136–0.0138 % (pQCD), not 0.0156 %.
- **The relation's absolute level moves with the resolution** by +0.012 % from 151 to 201, the same in both populations, i.e. by about its own scatter. It comes from R_p/R_e itself (the triple R_p/R_e(C, T/W) moves by the same amount). Extrapolated at second order, a fit at 151 × 301 is about 0.03 % low. Universality is not affected; coefficients quoted from 151 × 301 would be.
- M₀/M(C, Ī, R_p/R_e) is insensitive to the resolution (EOS-dependent change 1 % of its scatter).

**Status of R_p/R_e(C, Ī, T/W) (triple check).**
- **Check 1, model-free:** passed, in three families.
- **Check 2, second sample and resolution:** passed. One fit covers EOS/106 and both pQCD families, and the scatter above u = 0.7 is not RNS.
- **Check 3, latent:** passed down to the decoder's floor (§20.6). With C_TOV as a decoder output, all six decoders put the set at 0.031–0.047 %, 20–23× tighter than its best triple. They cannot confirm the 0.010–0.013 % itself.
- **Prior art:** partly anticipated. Gao, Shao & Steinhoff 2023 add Ī to the (C, spin) shape relation with χ as the spin variable (about 1 % max for χ ≤ 0.6). T/W as the spin variable, the set (C, Ī, T/W) and any shape relation below the percent level were not found. `docs/literature.md` §2.11, which also lists what to cite and six checks to run before writing it up. Four of them are done in §20.7, which corrects two points of that verdict: T/W is the better spin variable for proper radii only, and the published observable set reaches 0.01 % too once all three inputs are free.
- **Open:** a closed form, and the absolute calibration, which needs RNS at 201 × 401 or an extrapolation in resolution.

### 20.6 Compactness as a decoder output (2026-11-10)

§20.4 left one blind spot: relations with C. There C came from a head ln C_TOV(z) fitted on the codes, and its error (0.04–0.12 % on EOS/106, 0.42–0.79 % on pQCD) was a floor under every such relation. Here C_TOV is one more output of the decoder.

**Set-up** (`scripts/add_ctov_channel.py`, `slurm/goethe_ctov.sh`; reports in `reports/phase7/round3/quad_search_ctov/`).
- **Frames:** C_TOV appended as a channel, the same value at every node of an EOS. C = M/R_e is then a monomial of channels, like every other observable, and no head is used (`observables.exponents`).
- **Decoders:** retrained from scratch with the Phase 6 settings, nothing tuned: z = 16, 400 epochs, three seeds, on pQCD and on EOS/106; 257 more parameters. Codes of the test EOSs refitted with four restarts (§21.6). One Goethe GPU node, six pipelines side by side, 1 h 56 min.
- **Compared with** the fits of §20.4, unchanged. This run is not blind: those fits were known when the decoders were trained.

| latent against measured, head → decoder channel (three decoders each) | EOS/106 | pQCD |
|---|---|---|
| decoder error of ln C_TOV on the test stars (RMS) | 0.04–0.12 → 0.0012–0.0013 | 0.42–0.79 → 0.0024–0.0036 |
| rank correlation, all relations | 0.966–0.969 → 0.970 | 0.949–0.955 → 0.976–0.977 |
| the same, sets with C | 0.961–0.965 → 0.968–0.969 | 0.942–0.949 → 0.971–0.973 |
| the same, sets without C | 0.969–0.971 → 0.969 | 0.977–0.979 → 0.979–0.980 |
| the same, only relations measured below 0.1 % (28 / 61) | 0.42–0.68 → **0.90–0.91** | 0.25–0.36 → **0.90–0.91** |
| latent / measured scatter below 0.1 %: sets with C | 2.6–3.7 → 1.6 | 6.6–8.3 → 2.2–2.4 |
| the same, sets without C | 1.6–1.7 → 1.5–1.6 | 1.8–2.1 → 2.1–2.4 |
| the latent's 10 tightest sets among the 15 tightest measured | 10 → 10 | 5 → 9 |
| the 20 tightest measured sets inside the latent's 20 tightest | 19 → 19 | 11–14 → 20 |
| **R_p/R_e(C, Ī, T/W)**, measured 0.010 / 0.013: latent scatter (rank of the set) | 0.070–0.129 (10–15) → **0.031–0.033 (3–5)** | 0.28–0.36 (47–64) → **0.042–0.047 (11)** |
| its gain over the best triple, measured 58× / 56× | 5–9× → 21–22× | 2.5–3.0× → 20–23× |
| M₀/M(C, Ī, R_p/R_e), measured 0.017 / 0.015 | 0.048–0.090 → 0.026–0.028 (1) | 0.14–0.18 → 0.030–0.036 (2) |
| C(Ī, R_p/R_e, T/W), measured 0.023 / 0.029 | 0.13–0.23 → 0.053–0.054 | 0.54–0.76 → 0.072–0.081 |
| χ(Ī, T/W, Q̄), measured 0.019 | — | 0.066–0.080 (4–6) → 0.064–0.071 (15) |

**The other channels: medians unchanged, tails slightly heavier** (held-out EOSs, rotating stars, relative error; ratio new / old per seed):

| | EOS/106 | pQCD |
|---|---|---|
| median error, all channels | 0.91–1.04 | 0.92–1.08 |
| 99th percentile, all channels | 0.85–1.17 | 0.91–1.37 |
| normalised MSE, three seeds | 4.9–5.5 → 4.8–5.5 × 10⁻⁷ | 1.7–4.0 → 1.9–3.4 × 10⁻⁶ |
| C_TOV channel: median / 99th percentile, % | 0.0005 / 0.004 | 0.0005 / 0.012 |

- The medians are unchanged.
- **EOS/106:** the 99th percentile of M/M_TOV is 7–13 % larger in every seed (0.14–0.15 → 0.16 %), the only change that all three seeds share. M₀/M: +8 % in the mean.
- **pQCD:** the 99th percentiles are 2–24 % larger in the mean over seeds, most for R_e/R_TOV (+24 %) and R_p/R_e (+16 %). Seed 0 is unchanged (1–3 %); seeds 1 and 2 carry it. The seeds of either set differ among themselves by 1.1–1.7×, so three seeds cannot tell whether this is the channel.

**Reading.**
- **The blind spot was the head, not the latent.** With C_TOV decoded, relations with C are scored as well as those without: the same rank correlation (0.97 against 0.97–0.98) and the same ratio to the fits.
- **The latent now orders the tight end.** Among relations measured below 0.1 % the rank correlation rises from 0.25–0.68 to 0.90–0.91 in both populations. The rest of §20.4's "cannot order the tight end" was this, since most relations below 0.1 % contain C.
- **The ranking is reproducible.** The three seeds agree on the rank of R_p/R_e(C, Ī, T/W) (11, 11, 11 on pQCD; 5, 5, 3 on EOS/106) where the head gave 47–64 and 10–15: its error differed from seed to seed.
- **The floor remains.** The latent's numbers stop at 0.024–0.045 %, a factor 1.6 (EOS/106) to 2.1–2.4 (pQCD) above the fits for everything below 0.1 %, and it halves the largest gains (21× against 57×). So it puts the dozen tightest sets in one group and cannot say which is first: on pQCD the tightest measured set is 11th, and χ(Ī, T/W, Q̄) moved from 4th–6th to 15th with its value unchanged, because eleven sets with C now score below it (measured: 5th).
- **Not a blind prediction.** Run this way from the start, the test of §20.4 would have had R_p/R_e(C, Ī, T/W) in the latent's top group on both populations. The fits were known before these decoders existed; what makes the comparison fair is that nothing but the channel was changed.

**Consequences.**
- Decoders for the search carry C_TOV as a channel from now on, the production one included.
- Check 3 for R_p/R_e(C, Ī, T/W) is done as far as the decoder allows (§20.5).
- Not rerun with these decoders: the Hu–Gao–Shao comparison on pQCD (§21.5), where the head was one of two suspects.

### 20.7 The published shape relations on our stars (2026-11-10)

`docs/literature.md` §2.11 asks for six checks before R_p/R_e(C, Ī, T/W) is written up. Items 1, 2, 4 and 5 and the coordinate half of item 3 are done here. They change what is new about the relation.

**Set-up** (`src/discovery/shape_relations.py`; reports in `reports/phase7/round3/shape/`).
- **Radii.** The frames keep the proper axis ratio R_p/R_e and the circumferential R_e. The coordinate axis ratio r_p/r_e (RNS's `r_ratio`) and r_e were read from the per-EOS RNS tables (`shape_relations aux`; the tables' χ agrees with the frames' to 3 × 10⁻⁸). C_i = M/r_e, e_i = √((r_e/r_p)² − 1).
- **Not available:** the circumferential-type polar radius R(μ = 1) used for pulse profiles. The RNS tables do not store the metric at the pole.
- **Published forms are refitted**, not evaluated with their coefficients: Papigkiotis et al.'s are for the circumferential-type ratio.
- **Fits:** train EOSs fit, test EOSs score; stable stars; pQCD (200 test EOSs) and EOS/106 (100). Polynomials in the logs: degree 12 for two inputs, 8 for three, 6 and 8 for four.
- **Stars:** C ≥ 0.088, the lower end of the published fits, unless stated. Our grids reach C = 0.01–0.02; those stars are 3–5 % of the sample.
- Run as SLURM jobs on iboga35–38 (`itp` partition; iboga was full), 2.5 min each.

**The input sets** (u ≥ 0.45, σ = 0.15–1.02; robust σ / P99 / max of the relative error, %):

| inputs | proper R_p/R_e: EOS/106 | pQCD | coordinate r_p/r_e: EOS/106 | pQCD |
|---|---|---|---|---|
| (C, σ), degree 12 (91 coefficients) | 0.72 / 2.5 / 3.9 | 0.89 / 3.4 / 6.1 | 0.56 / 1.8 / 2.5 | 0.71 / 2.5 / 4.5 |
| (C, σ), the form of Papigkiotis et al., Eq. (25) (15) | 0.72 / 2.6 / 4.1 | 0.90 / 3.4 / 5.5 | 0.56 / 1.9 / 2.5 | 0.72 / 2.6 / 4.1 |
| (C, χ) | 0.62 / 4.7 / 7.7 | 0.77 / 5.0 / 9.0 | — | — |
| (C, T/W) | 0.59 / 3.9 / 6.2 | 0.71 / 4.2 / 7.5 | — | — |
| (C, Ī, χ) ≡ (C, Ī, σ) | 0.038 / 0.29 / 0.57 | 0.052 / 0.34 / 0.66 | **0.006 / 0.067 / 0.12** | **0.010 / 0.091 / 0.15** |
| (C, Ī, T/W) | **0.010 / 0.075 / 0.16** | **0.013 / 0.088 / 0.18** | 0.027 / 0.21 / 0.50 | 0.033 / 0.26 / 0.66 |
| (C, Ī, χ, W/M), degree 8 | 0.0046 / 0.030 / 0.056 | 0.0057 / 0.032 / 0.053 | not run | not run |

- With C_i in place of C the robust σ of the coordinate rows is the same within 10 %.
- For σ ≤ 0.25 (u ≥ 0.2), the Eq. (25) form refitted there: 0.14 / 0.61 / 1.0 (EOS/106), 0.17 / 0.79 / 1.4 (pQCD).

**Gao, Shao & Steinhoff's relation** (coordinate radii, u ≥ 0.2 so that χ starts at 0.2; relative error of the eccentricity e_i: robust σ / P99 / max, %; in brackets the axis ratio that e_i implies: robust σ / max):

| fit | stars | EOS/106 | pQCD |
|---|---|---|---|
| their Eq. (12): e_i/(r_eΩ) = Σ_{i,j≤3} A_ij χⁱ lnʲ Ī (16) | 0.2 ≤ χ ≤ 0.6 | 0.50 / 1.2 / 1.6 [0.11 / 0.43] | 0.61 / 1.6 / 2.5 [0.14 / 0.75] |
| a free polynomial in the same two inputs, degree 12 (91) | 0.2 ≤ χ ≤ 0.6 | 0.47 / 1.2 / 1.8 | 0.57 / 1.6 / 2.5 |
| Eq. (12) with T/W in place of χ | 0.2 ≤ χ ≤ 0.6 | 0.47 / 1.2 / 1.6 | 0.58 / 1.6 / 2.5 |
| the same observables, three free inputs: e_i(C_i, Ī, χ) | 0.2 ≤ χ ≤ 0.6 | **0.010 / 0.067 / 0.12 [0.002 / 0.02]** | **0.013 / 0.086 / 0.28 [0.003 / 0.04]** |
| e_i(C_i, Ī, T/W) | 0.2 ≤ χ ≤ 0.6 | 0.058 / 0.33 / 0.64 | 0.078 / 0.39 / 0.84 |
| Eq. (12) | all, χ ≤ 0.77–0.79 | 0.74 / 2.1 / 3.7 | 0.81 / 2.0 / 3.7 |
| e_i(C_i, Ī, χ) | all | 0.020 / 0.11 / 0.29 [0.006 / 0.11] | 0.026 / 0.15 / 0.59 [0.007 / 0.14] |

**Errors relative to the flattening 1 − ratio** (u ≥ 0.45; robust σ / P99 / max, %):

| | EOS/106 | pQCD |
|---|---|---|
| R_p/R_e(C, σ), Eq. (25) form | 2.3 / 5.4 / 7.7 | 2.7 / 6.6 / 12 |
| R_p/R_e(C, Ī, T/W) | 0.034 / 0.14 / 0.25 | 0.039 / 0.15 / 0.35 |
| r_p/r_e(C, Ī, χ) | 0.017 / 0.095 / 0.18 | 0.025 / 0.12 / 0.27 |
| R_p/R_e(C, Ī, χ, W/M) | 0.014 / 0.071 / 0.13 | 0.016 / 0.074 / 0.19 |

On u ≥ 0.2 the flattening falls to 1–2 % on the slow rows. There the maximum relative to it reaches 6–11 % for R_p/R_e(C, Ī, T/W), with P99 at 0.27–0.33 %.

**Reading.**
- **Our populations reproduce the published accuracies.** The two-input forms refitted on our stars: max 1.0–1.4 % for σ ≤ 0.25 (Papigkiotis et al.: 0.96 %), 4.1–5.5 % up to mass shedding (theirs 2.79 %, for another radius definition and 70 EOSs), and 1.6–2.5 % for Eq. (12) on its range (Gao et al.: of order 1 %). So the comparisons below are like for like.
- **(C, σ) has a floor at the percent level, and it is the input set.** A 91-term polynomial is no better than the 15-term published form. This is the floor Ngo, Amason & Morsink ask about, on our stars and for the two radius definitions we have: robust σ 0.6–0.9 %, max 2.5–6 %, or 1.5–3 % of the flattening. Adding Ī removes it: 17–19× (proper) and 75–90× (coordinate) with χ as the spin variable.
- **Gao et al.'s 1 % comes from reducing the relation to two inputs.** Their polynomial order is not the limit (a free polynomial in (χ, Ī) gives the same), nor is the range or our EOS set. With C_i as a third free input the same observables hold to 0.010–0.013 % in e_i, about 50× tighter, and to 0.002–0.003 % in the axis ratio.
- **The best spin variable depends on the radius definition.** For the proper ratio T/W is 3.7–4.0× tighter than χ. For the coordinate ratio χ is 3.4–4.3× tighter than T/W. A possible reason, not tested: the coordinate radii are surface quantities fixed by the exterior field, the argument of §2.11, while the proper polar radius is an integral through the interior, and W/M is a quantity of the interior.
- **T/W is not all that W/M adds.** With χ and W/M as separate inputs the proper ratio holds to 0.005–0.006 % (max 0.05–0.06 %), 2.2–2.3× tighter than with T/W = χ²/(2Ī·W/M). That is 0.003 % below u = 0.7 and 0.006–0.007 % above, where the EOS-dependent change of R_p/R_e with RNS resolution was 0.002 % (§20.5). It needs its own resolution check before it is quoted.
- **Without the cut at C = 0.088** the three-input scatters change by less than 10 %. The maxima of the two-input forms grow (Eq. (12): 9–13 %), from the 3–5 % of stars at C < 0.088.

**What this changes in the claim for R_p/R_e(C, Ī, T/W)** (§2.11's verdict was written before these fits).
- **Still unpublished:** the relation itself, T/W as the spin variable of a shape relation, and a fit of the proper axis ratio over the two-dimensional domain.
- **Corrected:** "T/W is the better spin variable" holds for proper radii only.
- **Corrected:** "0.01 % against a published 1–3 %" is true of the published fits. It is not what T/W or the proper radii bring: Gao et al.'s observable set reaches 0.006–0.010 % in the coordinate axis ratio once all three inputs are free.
- **A simpler statement is now supported:** with Ī as the third input the axis ratio of a uniformly rotating neutron star is fixed to 0.01 % up to mass shedding, in both radius definitions tested, with χ for coordinate radii and T/W for proper radii. The published fits stop at the percent level because of their inputs, (C, σ), or their form, Eq. (12).
- **Not known:** which spin variable suits the circumferential-type ratio of the pulse-profile literature. It needs the metric at the pole from RNS (a new output column and a rerun of a subset).

**Status.**
- **r_p/r_e(C, Ī, χ)** and **R_p/R_e(C, Ī, χ, W/M)**: the family and resolution checks are in §20.8. The first passes; the second is the same in all families but sits at RNS's precision.
- **Of §2.11's list, not done:** the circumferential-type ratio (item 3) and the limits, Bauböck et al.'s Eq. (20) on the slow rows and the Maclaurin relation at low C (item 6).

### 20.8 The two sharper shape relations: families and RNS resolution (2026-11-10)

Second and third checks of r_p/r_e(C, Ī, χ) and R_p/R_e(C, Ī, χ, W/M), with R_p/R_e(C, Ī, T/W) as the reference (`shape_relations transfer`, `resolution_check --aux`, `slurm/iboga_shape_checks.sh`; one job on iboga35, 26 min; reports in `reports/phase7/round3/shape/transfer_*` and `resolution_*`). Degree 8, u ≥ 0.45.

**Between families** (C ≥ 0.088; scored on the test stars inside the fitted range, 98–100 % of them; robust σ about the bias, bias, in %):

| relation | own fit: EOS/106, pQCD | one fit for all three: EOS/106, pqcd_v1, pqcd_v2 | EOS/106 fit → pQCD | pQCD fit → EOS/106 | pqcd_v1 ↔ pqcd_v2 |
|---|---|---|---|---|---|
| r_p/r_e(C, Ī, χ) | 0.006, 0.010 | 0.013 (−0.004), 0.011 (+0.001), 0.011 (+0.001) | 0.027, +0.014 | 0.025, −0.011 | 0.010, 0.000 |
| r_p/r_e(C_i, Ī, χ) | 0.006, 0.009 | 0.011 (−0.003), 0.009 (+0.001), 0.010 (+0.001) | 0.023, +0.010 | 0.020, −0.007 | 0.009, 0.000 |
| **R_p/R_e(C, Ī, χ, W/M)** | 0.005, 0.006 | **0.005 (+0.001), 0.006 (−0.001), 0.006 (−0.001)** | 0.015, −0.011 | 0.006, +0.003 | 0.006, 0.000 |
| R_p/R_e(C, Ī, T/W), reference | 0.010, 0.013 | 0.015 (−0.003), 0.014 (+0.002), 0.013 (+0.001) | 0.027, +0.015 | 0.020, −0.006 | — |

- **R_p/R_e(C, Ī, χ, W/M) is the same function in all three families:** one fit is as tight as each family's own, with offsets ≤ 0.001 %. The pQCD fit holds on EOS/106 unchanged (0.006 %, +0.003 %). The EOS/106 fit is offset by −0.011 % on pQCD, whose stars cover a wider range.
- **r_p/r_e(C, Ī, χ) behaves like the reference.** One fit covers the three families at 0.011–0.013 %, up to twice EOS/106's own 0.006 %. Fitted on one population and scored on the other it is offset by 0.011–0.014 %, about its own scatter. With C_i the offsets are a third smaller.
- Without the cut at C = 0.088 the numbers are the same within 10 % (`transfer_u045`).

**RNS resolution** (20 pQCD and 20 EOS/106 check EOSs, no cut in C; robust σ in %):

| | r_p/r_e(C, Ī, χ): pQCD, EOS/106 | R_p/R_e(C, Ī, χ, W/M): pQCD, EOS/106 | R_p/R_e(C, Ī, T/W): pQCD, EOS/106 |
|---|---|---|---|
| scatter at 151 × 301 (these EOSs) | 0.0110, 0.0081 | 0.0074, 0.0042 | 0.0140, 0.0118 |
| EOS-dependent change 151 → 201 (share of the scatter) | 0.0016 (15 %), 0.0011 (13 %) | 0.0024 (33 %), 0.0017 (39 %) | 0.0024 (17 %), 0.0017 (14 %) |
| EOS-dependent change 151 → 101; 1500 → 3000 table rows (pQCD) | 0.0039; 0.0001 | 0.0061; 0.0005 | 0.0059; 0.0003 |
| scatter extrapolated to infinite resolution, from 201 / from 101 (pQCD) | 0.0127 / 0.0123 | 0.0096 / 0.0094 | 0.0156 / 0.0153 |
| production error, EOS part, second order (pQCD): value, share of the scatter | 0.0037, 34 % | 0.0056, 75 % | 0.0055, 40 % |
| common change 151 → 201 / 151 → 101 (pQCD) | +0.009 / −0.023 | +0.011 / −0.028 | +0.012 / −0.030 |
| star by star, 101 against 201: correlation (pQCD) | −0.64 | −0.77 | −0.80 |

- **r_p/r_e(C, Ī, χ): the scatter is the EOS.** The resolution changes it by 13–15 %, and both extrapolations give 0.012–0.013 % against 0.011 % at production. r_p/r_e itself is an RNS input; the error is in C, Ī and χ. *2026-11-29 (§25.3):* the extrapolations are the fixed fit's; without it the converged scatter equals production to ≤ 3 % (0.011 % pQCD, 0.008 % EOS/106).
- **R_p/R_e(C, Ī, χ, W/M) is at RNS's precision.** The EOS-dependent change is a third of its scatter for one step in resolution, and the estimated production error is three quarters of it. Extrapolated, the scatter is 0.009–0.010 %, not 0.007 %. So 0.005–0.006 % is not an EOS scatter that RNS at 151 × 301 can resolve; "below 0.01 %" is what the data support. *Corrected 2026-11-29 (§25.3):* this was the fixed fit. Refit and smooth correction both put RNS at 3–9 % of σ (pQCD) and ≤ 7 % (EOS/106), so the scatter is the EOS (converged 0.0067–0.0072 % pQCD, 0.0039–0.0042 % EOS/106, these 20 EOSs).
- **Absolute level:** both relations move by +0.009 to +0.012 % from 151 to 201, like the reference. Coefficients from 151 × 301 are low by about 0.02–0.03 %.

**Status (triple check).**
- **r_p/r_e(C, Ī, χ):** check 1 (model-free, two populations) and check 2 (one fit for three families, resolution) passed, with a family offset of about its own scatter, as for R_p/R_e(C, Ī, T/W). Check 3, latent: not possible, r_p/r_e is not a frame channel.
- **R_p/R_e(C, Ī, χ, W/M):** check 1 passed; the family transfer passed; its level is limited by RNS, so it is quoted as < 0.01 %. Check 3 not run (five observables; the latent score is written for three and four). *2026-11-29 (§25.3):* resolution passed too; its 0.005–0.006 % is an EOS scatter.

### 20.9 Closed forms of the shape relations (2026-11-10)

`src/discovery/shape_closed_forms.py`; reports in `reports/phase7/round3/shape/closed_forms_*` (every fit with its coefficients in `shape_closed_forms.json`). One fit on the train EOSs of all three families, scored on the test EOSs; C ≥ 0.088, u ≥ 0.45.

**Form.** The flattening is written as a prefactor that vanishes without rotation times a polynomial in plain variables, 1 − ratio = s · P(v), fitted by least squares on the ratio. L = ln(Ī/10), t = T/W, X = χ², σ = χ²/(Ī²C³). The static limit is then exact. "Select k": forward stepwise selection of k monomials from the degree-6 pool (degree 5 for four inputs).

Robust σ / P99 / max of the ratio, % (number of terms):

| relation | select 12 | select 20 | select 30 | degree 4 | degree 5 | degree 6 |
|---|---|---|---|---|---|---|
| R_p/R_e(C, Ī, T/W) | 0.137 / 0.66 / 2.95 (12) | 0.031 / 0.15 / 0.78 (20) | 0.019 / 0.10 / 0.34 (30) | 0.027 / 0.18 / 1.20 (35) | 0.018 / 0.10 / 0.39 (56) | 0.014 / 0.10 / 0.20 (84) |
| r_p/r_e(C, Ī, χ) | 0.380 / 1.18 / 3.76 (12) | 0.044 / 0.23 / 0.82 (20) | 0.017 / 0.11 / 0.19 (30) | 0.023 / 0.11 / 0.25 (35) | 0.014 / 0.11 / 0.24 (56) | 0.011 / 0.11 / 0.21 (84) |
| R_p/R_e(C, Ī, χ, W/M) | 0.086 / 0.40 / 2.09 (12) | 0.021 / 0.11 / 0.62 (20) | 0.015 / 0.07 / 0.41 (30) | 0.013 / 0.06 / 0.33 (70) | 0.008 / 0.04 / 0.08 (126) | — |

- **None of the three has a short closed form.** Twelve terms give 0.09–0.38 %, twenty give 0.02–0.04 %, and the level of the degree-8 fits in the logs (0.006–0.013 %) needs 56–126 terms. This is unlike (W/M)/Q̄ (§20.3), where 21 terms reach the triple's own floor to 40 %.
- **The flattening form beats ln(ratio) = P(v) at equal size** for the full polynomials up to degree 4–5 (0.027 against 0.055 % at degree 4 for the T/W relation) and is the same at degree 6.
- **One fit serves the three families:** the family biases of the forms below are ≤ 0.016 %, under their scatter.
- **On u ≥ 0.2** the full polynomials hold as well or better (degree 5: 0.013 / 0.011 / 0.008 %). A selection made there is a different set of terms; for the coordinate relation twenty terms then give only 0.09 %.
- **Use.** For a quotable equation the 20-term selections below; for accuracy the degree-5 tables in the JSON (56 or 126 coefficients, 0.008–0.018 %). The coefficients are large and cancel, because the variables are not centred (C spans 0.09–0.32): keep all digits. Coefficients are from RNS at 151 × 301, so the proper ratios are low by about 0.02–0.03 % in absolute level (§20.5, §20.8).

**Valid for** 0.088 ≤ C ≤ 0.32, 4.7 ≤ Ī ≤ 36, 0.022 ≤ T/W ≤ 0.176, 0.34 ≤ χ ≤ 0.79, 0.15 ≤ σ ≤ 1.02 (u ≥ 0.45, stable stars).

**R_p/R_e(C, Ī, T/W)**, 20 terms: 1 − R_p/R_e = t · Σ a·(term), t = T/W. Test EOSs: 0.031 / 0.15 / 0.78 % (robust σ / P99 / max); by family (bias): eos106 0.032 (+0.006), pqcd_v1 0.029 (-0.008), pqcd_v2 0.031 (-0.006).

| term | a | term | a |
|---|---|---|---|
| 1 | +1.367504e+01 | C L^2 | -1.201049e+01 |
| C | -6.804663e+01 | C t^3 | +2.354665e+02 |
| C L | -8.881590e+01 | C L^4 | -1.676912e+00 |
| C^2 t | -9.154270e+01 | C^3 | +3.859402e+02 |
| L t^2 | +2.072802e+00 | C^2 L | +3.368203e+02 |
| t^3 | -1.184163e+01 | L^2 t | -1.809590e+00 |
| C^2 L^2 | +1.318691e+02 | L | +2.265019e+00 |
| C^3 t | +8.174956e+02 | C^3 L^2 t | +1.152039e+03 |
| C^2 L^3 | +2.807950e+01 | t | -7.006766e+00 |
| C^4 L t | +4.078699e+03 | C L^2 t^3 | -2.859057e+02 |

**r_p/r_e(C, Ī, χ)**, 20 terms: 1 − r_p/r_e = σ · Σ a·(term), σ = χ²/(Ī²C³), X = χ². Test EOSs: 0.044 / 0.23 / 0.82 % (robust σ / P99 / max); by family (bias): eos106 0.046 (+0.006), pqcd_v1 0.041 (-0.007), pqcd_v2 0.045 (-0.006).

| term | a | term | a |
|---|---|---|---|
| 1 | -1.312604e-01 | L X | +1.155238e-01 |
| X | -6.420119e-02 | C X^5 | +2.437788e+01 |
| C X^3 | +3.280249e+01 | C^3 X^2 | +1.419403e+01 |
| C L^2 | -2.476992e-01 | C^6 | +6.862656e+02 |
| C^4 X^2 | -6.512186e+01 | C^4 L | +2.171337e+02 |
| C^2 L X^2 | +1.531301e-01 | C^2 L^2 | +1.442803e+01 |
| C^4 L X | -8.700278e+01 | C | +4.024966e+00 |
| C X^2 | -1.018037e+01 | C L^4 | +2.582860e-01 |
| C^2 L^2 X | -6.536888e+00 | C L | +2.040291e+00 |
| C X^4 | -4.586729e+01 | C L X | -1.346920e+00 |

**R_p/R_e(C, Ī, χ, W/M)**, 20 terms: 1 − R_p/R_e = t · Σ a·(term), t = T/W, X = χ². Test EOSs: 0.021 / 0.11 / 0.62 % (robust σ / P99 / max); by family (bias): eos106 0.022 (-0.002), pqcd_v1 0.019 (-0.001), pqcd_v2 0.021 (+0.000).

| term | a | term | a |
|---|---|---|---|
| 1 | +1.405723e+01 | C X | -5.158922e+01 |
| C | -6.561689e+01 | L^3 X | -4.074843e-01 |
| C L | -6.501293e+01 | C t X | +1.588469e+01 |
| C^2 X | +2.863447e+02 | C^3 L X | -9.088234e+02 |
| C L X | -1.320358e+01 | C L^2 | -3.084188e+01 |
| C^2 L^2 | +2.336552e+02 | C^2 L X | +2.836794e+02 |
| C^4 X | -1.555696e+03 | L | +2.210909e+00 |
| C^4 | +1.402572e+03 | C L^3 X | +6.550231e+00 |
| C^2 L^3 | +4.301439e+01 | C^2 L X^2 | +1.638168e+01 |
| C^3 L | +1.115745e+03 | C^3 L^2 | +1.098753e+02 |

**Centred variables and the Maclaurin prefactor do not shorten them** (`--kinds cen mac`; reports `closed_forms_mac_*`). Variables C − 0.2, L, t − 0.08, X − 0.35; "Maclaurin": 1 − ratio = f_M(s)·P(v), with f_M the flattening of the Newtonian incompressible spheroid of the same T/W (proper relations) or the same σ = Ω²R_e³/M (coordinate relation), so that P = 1 is that spheroid. Robust σ / max of the ratio, %:

| relation, prefactor | 4 terms | 6 | 10 | 12 | 16 | 20 | 30 | degree 4 (35 / 70) |
|---|---|---|---|---|---|---|---|---|
| R_p/R_e(C, Ī, T/W), t, plain variables (above) | — | — | — | 0.137 / 2.95 | 0.054 / 1.81 | 0.031 / 0.78 | 0.019 / 0.34 | 0.027 / 1.20 |
| the same, Maclaurin | 0.94 / 9.4 | 0.30 / 6.5 | 0.18 / 2.2 | 0.064 / 1.52 | 0.033 / 0.69 | 0.026 / 0.57 | 0.018 / 0.21 | 0.026 / 1.10 |
| r_p/r_e(C, Ī, χ), σ, plain variables (above) | — | — | — | 0.380 / 3.76 | 0.169 / 1.90 | 0.044 / 0.82 | 0.017 / 0.19 | 0.023 / 0.25 |
| the same, Maclaurin | 0.50 / 2.2 | 0.36 / 1.9 | 0.34 / 1.7 | 0.137 / 1.63 | 0.090 / 1.77 | 0.039 / 0.78 | 0.016 / 0.20 | 0.018 / 0.23 |
| R_p/R_e(C, Ī, χ, W/M), Maclaurin | 0.91 / 9.4 | 0.30 / 6.6 | 0.19 / 1.6 | 0.053 / 1.23 | 0.031 / 0.92 | 0.027 / 0.68 | 0.022 / 0.53 | 0.013 / 0.31 |

- **The curve of accuracy against size is the same.** Below about 0.03 % every variant needs 20 or more terms; the Maclaurin prefactor gains up to 2× between 12 and 16 terms and nothing from 20 on. The relations are smooth but not low-order in these variables.
- **Short forms are at the level of the published two-input fits.** Six terms give 0.30 % (max 6.5 %) for the proper ratio and 0.36 % (max 1.9 %) for the coordinate one.
- **The leading behaviour, readable now** (first-order forms, 0.9–1.0 %):
  - 1 − R_p/R_e ≈ f_M(T/W) · [0.905 − 2.93 (C − 0.2) − 0.116 L + 0.94 (T/W − 0.08)];
  - 1 − r_p/r_e ≈ f_M(σ) · [0.655 − 0.46 (C − 0.2) − 0.073 L + 0.19 (χ² − 0.35)].
  At C = 0.2 and Ī = 10 the proper flattening is 0.9 of the Maclaurin spheroid's at the same T/W and falls with compactness; the coordinate one is 0.66 of the spheroid's at the same σ.
- Centring alone removes the cancelling coefficients but makes the selection worse for the coordinate relation (20 terms: 0.73 %), so the 20-term tables above stay the quotable ones.

**Not done:** PySR or rational forms, and coefficients at 201 × 401.

### 20.10 EOS/106 rerun with Q̄ and the circumferential-type polar radius (2026-11-21)

EOS/106 was rerun with the RNS that prints Q̄ and R_p_circ (`-p 5` column 37; Something_with_rns commit d2ad4c5, build_iboga, 151 × 301): 1000 EOSs, `itp` partition, 4 h 45 min per 100 EOSs on 20 cores; finalize repaired 1392 of 1418 rejected models, 6 nodes stay invalid. Frames `frames_eos106_rpcirc_64x32.h5` (schema 4, channels + Q_bar + Rp_circ_over_Re, the old split), merged with both pQCD families into `frames_eos106rp_pqcd_v1v2_64x32.h5`. Analyses: `slurm/iboga_eos106_rerun.sh` (iboga08, 33 min); reports `reports/phase7/round3/eos106_rerun/`.

**New against old run** (same EOSs and nodes; `compare_old_new`):
- **The relations are unchanged.** For χ(Ī, T/W), W/M(Ī, χ), R_p/R_e(C, Ī, T/W), M₀/M(C, Ī, R_p/R_e) and χ(Ī, T/W, M₀/M) the EOS-dependent change of the residuals is below 10⁻⁶ (robust), and the offsets are 0.
- **The node positions moved for EOSs with a flat maximum.** At the same node the median change of M is 5 × 10⁻⁷, but 1.5 % of the stars differ by more than 10⁻³ and 8 EOSs by up to 2–7 %, mostly at low x. ε_TOV, the vertex of a parabola through RNS's static masses, moved by up to 0.8 % for those EOSs (EOS81004: +0.83 %), while M_TOV moved by < 10⁻⁵ and the independent TOV solver's ε_TOV agrees between the runs to 4 × 10⁻⁴. A shift of ε_TOV moves every node of the EOS along its own family, which is why the relations do not see it.
- **Consequence for the decoder:** at fixed x the frames of such EOSs are uncertain by up to a few % in M/M_TOV at low x. Defining x from the TOV solver's ε_TOV, or from a fit with more static points, would remove it.

**Test A: the four-observable relations outside pQCD** (degree 10, triples 12, u ≥ 0.45; robust σ about the bias (bias), %; test stars inside the fitted range, 99–100 %):

| relation | own fit: EOS/106, pQCD | one fit for all three: EOS/106, pqcd_v1, pqcd_v2 | EOS/106 fit → pQCD | pQCD fit → EOS/106 | pqcd_v1 ↔ v2 |
|---|---|---|---|---|---|
| **χ(Ī, T/W, Q̄)** | **0.012, 0.018** | **0.015 (−0.008), 0.019 (+0.002), 0.019 (+0.003)** | 0.022 (+0.010) | 0.017 (−0.014) | 0.019 (+0.001), 0.018 (−0.001) |
| W/M(Ī, χ, Q̄) | 0.021, 0.029 | 0.024 (−0.012), 0.029 (+0.003), 0.030 (+0.005) | 0.037 (+0.014) | 0.028 (−0.022) | 0.030, 0.029 |
| Ī(χ, T/W, Q̄) | 0.019, 0.030 | 0.023 (−0.014), 0.031 (+0.004), 0.031 (+0.006) | 0.041 (+0.014) | 0.025 (−0.024) | 0.030, 0.030 |
| (W/M)/Q̄ = F(Ī, χ) | 0.048, 0.055 | 0.057 (−0.029), 0.054 (+0.007), 0.055 (+0.014) | 0.062 (+0.035) | 0.065 (−0.046) | 0.057, 0.054 |
| the same, closed form P₅(ln Ī, χ²), 21 terms (in W/M) | | 0.084 (all three) | 0.089 (+0.043) | 0.111 (−0.055) | |
| χ(Ī, T/W), the reference | 0.104, 0.138 | 0.128 (−0.036), 0.140 (+0.012), 0.145 (−0.001) | 0.172 (+0.057) | 0.165 (−0.069) | 0.143, 0.135 |
| Ī(χ, Q̄), I–Q | 0.183, 0.238 | | 0.294 (−0.080) | 0.245 (+0.084) | |

- **χ(Ī, T/W, Q̄) holds in EOS/106 and transfers.** Own fit 0.012 % (degree 8: 0.013 %, converged), tighter than in pQCD as for every rotation relation so far. Between the populations the offset is 0.010–0.014 %, about one scatter, and one fit covers all three families at 0.015–0.019 %. This is the behaviour of R_p/R_e(C, Ī, T/W) (§20.5), not of the M₀/M relations, whose offsets were 4–5 scatters (§20.5). The v1 ↔ v2 transfer happened to be the right verdict.
- **Its status (triple check):** model-free in two populations, passed; second sample (EOS/106 ↔ pQCD) and resolution (§20.2, pQCD), passed; latent (§20.1, §20.4, pQCD decoders), passed. No decoder has been trained on EOS/106 with Q̄.
- The closed form (W/M)/Q̄ = P₅ transfers with a 0.04–0.06 % offset, about its own scatter. A fit on the three families together is the one to quote (0.084 %).

**Test B: the circumferential-type axis ratio** R(μ = 1)/R(μ = 0), the one of the pulse-profile shape functions (EOS/106 only; C ≥ 0.088, u ≥ 0.45; robust σ / P99 / max, %):

| inputs | proper R_p/R_e | circumferential-type | coordinate r_p/r_e |
|---|---|---|---|
| (C, σ), degree 12 | 0.72 / 2.5 / 3.9 | 0.64 / 2.2 / 3.0 | 0.56 / 1.8 / 2.5 |
| (C, σ), the form of Papigkiotis et al. Eq. (25), refitted | 0.72 / 2.6 / 4.1 | 0.64 / 2.2 / 3.2 | 0.56 / 1.9 / 2.5 |
| (C, χ) / (C, T/W) | 0.62 / 0.59 | 0.52 / 0.51 | — |
| (C, Ī, χ) | 0.038 / 0.28 / 0.57 | **0.006 / 0.065 / 0.12** | **0.006 / 0.067 / 0.12** |
| (C, Ī, T/W) | **0.010 / 0.075 / 0.16** | 0.021 / 0.14 / 0.32 | 0.027 / 0.21 / 0.49 |
| (C, Ī, χ, W/M), degree 8 | 0.005 / 0.030 / 0.06 | 0.001 / 0.005 / 0.01 | not run |

- **For the circumferential-type ratio χ is the better spin variable** (3.5×), as for the coordinate ratio; T/W is better only for the proper ratio. That supports the reading of §20.7: the two surface radii follow the exterior field, the proper polar radius, an integral through the star, follows the binding energy.
- **Adding Ī lowers the (C, σ) floor of the shape functions 100×**, from 0.64 % to 0.006 % (max 3.0 % → 0.12 %), up to mass shedding.
- **(C, Ī, χ, W/M) reaches 0.001 %** in the circumferential ratio. That is at RNS's precision for this ratio (2 × 10⁻⁵ at 151 × 301, Something_with_rns VERIFICATION.md §5) and not checked against resolution; no variant run has the column.

**The published shape functions with their own coefficients** (circumferential-type ratio, EOS/106, C ≥ 0.088, u ≥ 0.2 so that the slow rows are included; robust σ, bias, P99, max, %; quoted maxima in the last column):

| form | stars | robust | bias | P99 | max | quoted max |
|---|---|---|---|---|---|---|
| Papigkiotis et al. 2025, Eq. (25) | their range (0.088 ≤ C ≤ 0.31, σ ≤ 0.96) | 1.18 | +0.69 | 5.3 | 7.6 | 2.79 |
| | σ ≤ 0.25 | 0.35 | +0.20 | 1.2 | 1.6 | 0.96 |
| | σ ≤ 0.1 | 0.22 | +0.14 | 0.51 | 0.67 | 0.43 |
| Eq. (26), the ratio from e(C, σ) | their range | 1.05 | +0.52 | 4.1 | 5.7 | 4.57 (in e) |
| AlGendy & Morsink 2014 | σ ≤ 0.1 | 0.23 | +0.14 | 0.52 | 0.86 | rms 0.1 |
| our refit of the Eq. (25) form | all, σ ≤ 0.25 | 0.41, 0.12 | | 2.1, 0.55 | 3.2, 0.87 | |

- **On our stars the published forms are 1.5–3× worse than quoted, and biased.** Their formula makes the stars rounder than RNS does, by 0.14 % at σ ≤ 0.1 and 0.7 % on average over their range, growing with spin. A refit of the same 15-term form removes the bias and leaves 0.41 % (max 3.2 %), the floor of the input set.
- **Not decided:** whether the bias is the EOS population (EOS/106 is one piecewise-c_s² family; they used 70 CompOSE EOSs) or a difference in the models.  (2026-12-24, §27: a third set and another code show the same direction.) The same comparison on pQCD needs the column there (a rerun of a subset).
- Coefficients from 151 × 301 carry the resolution offset of §20.5, about 0.01–0.03 % in the ratio, far below these differences.
- The transcription of their coefficients was checked against their own statements: without rotation Eq. (25) gives R_p = R_e to 0.27 % over their C range (quoted ≤ 0.24 %), and at σ = 0.05 Eqs. (25) and AlGendy & Morsink agree to 0.15 %.

## 21. The remaining Phase 7 controls (2026-11-09)

The plan's Phase 7 list had seven items that had not been run: the control at higher degree, the dim(z) ablation, dependence measures, the twin-star EOSs, Hu–Gao–Shao, better code inference, and a decoder on all three families. `src/discovery/extra_controls.py`, `slurm/goethe_extra_controls.sh`; reports in `reports/phase7/round3/controls/`.

### 21.1 Degree of the model-free control

Searches at degree 15 against degree 12 (fixed basis, §8), all candidates:

| | 2-D triples: median change | changed > 5 % | Kepler pairs: changed > 5 % | static pairs | Spearman latent vs model-free |
|---|---|---|---|---|---|
| EOS/106 (118 / 45 / 6) | −0.3 % | 2 | 1 (χ–T/W, −5 %) | 0 | 0.958 at both degrees |
| pQCD v1 + v2 (163 / 55 / 6) | −0.4 % | 2 | 0 | 0 | 0.959 at both degrees |

Only R_p/R_e(T/W, M₀/M) had not converged. Its degree sweep (robust σ in %, train in parentheses):

| degree | 12 | 15 | 18 | 21 | 24 | 30 | latent |
|---|---|---|---|---|---|---|---|
| EOS/106 | 0.253 (0.259) | 0.189 | 0.192 | 0.178 | 0.173 | 0.169 (test RMS 6 %) | 0.224 |
| pQCD v1 + v2 | 0.257 (0.264) | 0.227 | 0.210 | 0.191 | 0.186 | 0.178 | 0.259 |

- **Degree 12 is converged for every relation but this one.** Train and test agree at every degree, so the sweep is not overfitting; at degree 30 the test RMS jumps (extrapolation in the tails).
- The converged value is about 0.17 % (EOS/106) and 0.18 % (pQCD). The latent is 1.3× and 1.45× that, the typical latent / model-free ratio. Round 2's "matches the latent at degree 12" was a coincidence of an unconverged control.
- χ(T/W, σ) falls slowly (EOS/106 0.85 → 0.75 % from degree 12 to 24) while its test RMS rises from degree 18. It is a percent-level relation, far from the top.

### 21.2 dim(z): does the ranking depend on the latent size?

The existing EOS/106 decoders (Phase 6; same frames, same test EOSs), searched with the fixed degree-12 control:

| z | 2-D ranking vs z = 16 (Spearman) | 2-D latent vs model-free | median latent / model-free | Kepler ranking vs z = 16 | rank of χ(Ī, T/W) | decoder floor of χ there |
|---|---|---|---|---|---|---|
| 2 | 0.652 | 0.666 | 8.35 | 0.169 | 37 | 1.65 % |
| 4 | 0.991 | 0.962 | 1.51 | 0.878 | 7 | 0.41 % |
| 6 | 0.999 | 0.956 | 1.42 | 0.982 | 2 | 0.26 % |
| 8 (3 seeds) | 0.999–1.000 | 0.955–0.956 | 1.38–1.41 | 0.996–0.997 | 1 | 0.12–0.28 % |
| 12 | 1.000 | 0.957 | 1.33 | 0.997 | 1 | 0.032 % |
| 16 (3 seeds) | 0.999–1.000 | 0.957–0.958 | 1.33–1.35 | 0.993–1.000 | 1–2 (tied with Ī–T/W–MΩ) | 0.025–0.027 % |
| 24 | 1.000 | 0.952 | 1.34 | 0.997 | 1 | 0.024 % |

- **The ranking is stable from z = 4 on**: 0.99 or better on the 2-D domain, and from z = 6 on the Kepler row. Only z = 2 fails; there the decoder floor (1.6 %) is larger than most relations.
- **The magnitudes need z ≳ 12.** χ(Ī, T/W) is first from z = 6 on, but its scatter (0.10 % model-free) is above the decoder floor only from z ≈ 12. At z = 8 the floor still varies 2× between seeds (the seed-sensitive inference of Phase 6) while the ranking does not (≥ 0.999).
- So z = 16 is a safe choice, and nothing in the rankings depends on it.

### 21.3 Dependence measures (Manoharan & Kokkotas 2024)

Distance correlation and the Kraskov–Stögbauer–Grassberger mutual information for every pair on the static and Kepler rows (RNS stars of the test EOSs, pooled), against the scatter at fixed other member:

| | static: top pair (model-free = latent) | static: top by MI / dCor | Spearman model-free vs MI / dCor | Kepler: model-free top 3 | Kepler: MI top 3 | Spearman model-free vs MI / dCor |
|---|---|---|---|---|---|---|
| EOS/106 | M₀/M–C (0.32 %) | M₀/M–C / M₀/M–C | 0.54 / 0.37 | M₀/M–MΩ, M₀/M–C, C–MΩ | C–MΩ, M₀/M–MΩ, M₀/M–C | 0.41 / 0.18 |
| pQCD v1 + v2 | M₀/M–C (0.35 %) | M₀/M–C / M₀/M–C | 0.43 / 0.43 | M₀/M–MΩ, M₀/M–C, C–MΩ | C–MΩ, C–Q̄, MΩ–Q̄ | 0.50 / 0.42 |

- **The best pairs agree.** On the static row all four measures pick M₀/M–C. On EOS/106's Kepler row MI's top three are the model-free top three in another order.
- **The orderings differ because the measures reward a different thing.** MI and dCor measure how well one member predicts the other relative to their range, a signal-to-noise ratio. A pair whose members vary by large factors along the row scores high despite percent-level scatter. On pQCD's Kepler row, C–Q̄ and MΩ–Q̄ (0.8 and 1.5 %) come second and third because Q̄ varies widely there. The static M–C pair has dCor 0.987 with 3.5 % scatter. Published QURs quote the scatter at fixed other member, which is what the score and the control rank.

### 21.4 Twin-star EOSs: the known breaking case

EOSs whose critical line switches branch (two static maxima; `crit_line_branch_switch`): 33 in EOS/106 (29 with a code) and 16 in pQCD (14 with a code). Model-free residuals of the top relations (fitted on the train EOSs without a switch), and the latent score at each EOS's own code, against the ordinary test EOSs:

| relation | | EOS/106: switch / ordinary, model-free | latent | pQCD: switch / ordinary, model-free | latent |
|---|---|---|---|---|---|
| χ(Ī, T/W) | all stable stars | 0.125 / 0.101 % | 0.189 / 0.176 % | 0.157 / 0.133 % | 0.293 / 0.247 % |
| M₀/M(Ī, C) | all | 0.184 / 0.172 % | 0.276 / 0.255 % | 0.252 / 0.178 % | 0.536 / 0.382 % |
| R_p/R_e(T/W, M₀/M) | all | 0.327 / 0.252 % | 0.293 / 0.220 % | 0.361 / 0.255 % | 0.358 / 0.258 % |
| R_p/R_e(T/W, M₀/M) | 0.8 ≤ x/x_crit < 0.9 | 0.349 / 0.197 % | 1.16 / 0.56 % | 0.420 / 0.188 % | 1.13 / 0.45 % |
| R_p/R_e(T/W, M₀/M) | 0.9 ≤ x/x_crit < 1 | 0.404 / 0.212 % | 3.38 / 1.93 % | 0.452 / 0.199 % | 3.78 / 1.83 % |
| Ī(C, χ) | all | 2.29 / 2.35 % | 2.37 / 2.60 % | 3.53 / 2.87 % | 4.39 / 4.01 % |

- **The switch EOSs break R_p/R_e(T/W, M₀/M) near the critical line**, by about 2× in both families (model-free 0.35–0.45 against 0.19–0.21 %). The score flags the same region by about 2× (latent 1.1–3.8 against 0.45–1.9 %).
- **They obey the top relation.** For them χ(Ī, T/W) is 1.2× wider, M₀/M(Ī, C) 1.1–1.4× and Ī(C, χ) 1.0–1.2×; the latent moves the same way each time.
- These EOSs have a marginal second maximum, not a strong first-order phase transition. **We do not pursue a twin-star family** (decision 2026-11-09): twin stars are strongly disfavoured once the EOS is constrained by ab-initio theory and observations, with only two fine-tuned classes surviving (Blomqvist, Ecker, Gorda & Vuorinen, arXiv:2512.19477, PRD 113, L111504 (2026)). The branch-switch EOSs stay in the populations as sampled; this test only shows that the score sees where they break.

### 21.5 Hu, Gao & Shao: the linear-deviation picture

Hu, Gao & Shao write the EOS-induced deviation from a universal curve as δy_dep − K δy_other: the change minus its slide along the curve. To first order the score predicts each EOS's deviation as r_lin = (n · ∂y/∂z)(z − z̄)/n_dep, with n the normal of the stars' surface. That prediction is checked against the model-free residual r of every test star, and against the naive prediction (∂y_dep/∂z)(z − z̄) without the projection. Ī is undefined on the static row, so the slow-rotation row u = 0.2 stands in for it. Correlation of r with the prediction:

| relation | EOS/106, seeds 0 / 1: projected | naive | pQCD, seeds 0 / 1 / 2: projected | naive |
|---|---|---|---|---|
| Ī(C), u = 0.2 | **0.81 / 0.87** | 0.18 / 0.19 | **0.28 / 0.44 / 0.54** | 0.01 / 0.01 / 0.04 |
| Ī(C, χ), 2-D | 0.62 / 0.63 | 0.15 / 0.16 | 0.33 / 0.44 / 0.45 | 0.00 / −0.01 / 0.02 |
| χ(Ī, T/W), 2-D | 0.28 / 0.36 | −0.61 / −0.60 | 0.11 / 0.09 / 0.09 | −0.53 / −0.55 / −0.53 |

- **The projection is what predicts the deviation.** Without it the prediction is uncorrelated with the deviation, or anticorrelated where the EOS change is mostly a slide along the surface (χ(Ī, T/W)). That is Hu–Gao–Shao's point, here on learned 2-D surfaces as well as the slow-rotation curve. On EOS/106 the first-order prediction explains 65–76 % of the per-star variance of Ī(C).
- **On pQCD the correlation is lower, and only partly because of the C_TOV head.** C enters the latent through a quadratic head ln C_TOV(z), whose test R² was 0.912 / 0.967 / 0.990 for the three pQCD seeds, against 0.9997 on EOS/106, and the correlation rose in the same order (0.28 / 0.44 / 0.54). With the codes refitted with restarts (§21.6) the head reaches 0.982 / 0.994 / 0.995 and the correlation becomes 0.61 / 0.51 / 0.47: seed 0's low value was its codes, but the remaining gap to EOS/106 (0.81–0.87) does not follow the head and is not explained yet.
- For the tightest relation, χ(Ī, T/W) at 0.10–0.13 %, the per-star deviations are only weakly first order. The population's scatter is still measured (§18), but the individual offsets are not.
- The fitted slope is below 1 (0.56–0.65 on EOS/106): the first-order prediction overstates each deviation by about 1.6×, in line with the latent / model-free ratio.


### 21.6 Code inference with restarts: the pQCD tail

For a new EOS the code is fitted by Adam (1000 steps) from z = 0. On the pQCD decoders this left a tail (§18, check 3): refitting training EOSs from z = 0 missed their learned codes by 8–17 % of the code norm. `infer_latents_multistart` (`src/models/neural_field.py`) adds restarts: it screens the training codes on up to 128 stars of the EOS, starts from z = 0 and from the 4 best, fits all five and keeps the best per EOS. `src.eval.reinfer` rescored the existing Phase 6 decoders with it (`slurm/goethe_reinfer.sh`; the decoders are unchanged, only the codes of the scored EOSs are refitted). For training EOSs the bank leaves out the EOS being refitted. Per-EOS tails from `scripts/multistart_tail.py`. Reports: `reports/phase7/round3/controls/multistart_*`.

| 3 seeds each; zero start → multi-start | EOS/106 | pQCD v1 + v2 |
|---|---|---|
| training EOSs refitted, normalised MSE (learned codes) | 3.1–4.9 → 3.0–4.1 × 10⁻⁷ (3.1–4.2 × 10⁻⁷) | 2.2 × 10⁻⁶ – 1.0 × 10⁻⁵ → 5.9 × 10⁻⁷ (6.0 × 10⁻⁷) |
| their distance from the learned code, RMS (code RMS 0.48) | ≤ 0.001 → ≤ 0.001 | 0.08–0.17 → 0.001–0.002 |
| test EOSs, code from half the stars, normalised MSE | 4.9–5.7 → 4.9–5.5 × 10⁻⁷ | 2.4–9.8 → 1.7–4.0 × 10⁻⁶ |
| p99 relative error, rotating stars, Ī / M/M_TOV / T/W (median seed) | 0.24 / 0.15 / 0.37 → 0.22 / 0.14 / 0.37 % | 1.1 / 0.56 / 1.0 → 0.44 / 0.25 / 0.55 % |
| median relative error, Ī | unchanged | 2.40 → 2.34 × 10⁻⁴ |
| test EOSs with an Ī error above 1 % at some star | 1 / 1 / 1 of 100 → 1 / 1 / 1 | 17 / 10 / 13 of 200 → 7 / 8 / 9 |
| worst test EOS, Ī | 1.1–1.4 % → 1.3–1.4 % | 2.4–11 % → 1.7–3.3 % |
| z = 0 the best start (test EOSs) | 28–34 % | 24–32 % |
| scoring time per decoder | 6.4 → 43 min | 13.5 → 99 min |

- **The pQCD tail was mostly inference.** With restarts every refitted training code lands on its learned code (0.2 % of the code norm), and the refit error equals the learned codes' error. On held-out pQCD EOSs the p99 error halves in every channel and the worst EOS's Ī error falls from up to 11 % to 1.7–3.3 %. The typical star does not change.
- **On EOS/106 there was nothing to fix.** The zero start already reaches the learned codes; the restarts win for most EOSs, but by margins that change no printed digit.
- **What remains in pQCD is the decoder, not the fit.** Held-out pQCD EOSs are still 3–8× worse than EOS/106's (normalised MSE), with 7–9 of 200 above 1 % in Ī, and seed 2 (4.0 × 10⁻⁶) is 2.3× worse than the other two. Since the same procedure recovers every training code, the remainder is most likely the decoder's generalisation to the harder pQCD set, not a missed code.
- **Restarts cost 7× the scoring time** (five fits plus screening). For the ≥ 5 × 10⁴-EOS production run, fewer steps for the bank starts, or only the best one or two, should keep most of the gain; that is not tested here.

**Do the Phase 7 results move with the better codes?** The pQCD search (degree-12 control), the I–Q test and the Hu–Gao–Shao check, rerun on the restart codes of the three pQCD decoders (`reports/phase7/round3/controls/multistart_pqcd/`). The decoders and the RNS stars are the same, so the model-free values agree to 3 × 10⁻⁵ (the scored star sets differ by a few stars):

| pQCD, seeds 0 / 1 / 2; old codes → restart codes | |
|---|---|
| ranking of all candidates, old against new codes (Spearman) | 1.000 (2-D), ≥ 0.999 (Kepler), 1.000 (static) |
| latent against model-free (Spearman), 2-D / Kepler / static | unchanged: 0.959–0.963 / 0.785–0.825 (±0.004) / 0.943 |
| median latent / model-free, 2-D | 1.43–1.48 → 1.43–1.47 |
| top candidates (2-D / Kepler / static) | unchanged: χ–T/W–Q̄ / M₀/M–MΩ / M₀/M–C |
| χ(Ī, T/W): latent, % | 0.248 / 0.242 / 0.255 → 0.242 / 0.241 / 0.253 |
| χ(Ī, T/W): decoder floor, % | 0.080 / 0.058 / 0.114 → 0.041 / 0.044 / 0.054 |
| decoder floor, median over the 2-D candidates | × 0.45 / 0.76 / 0.55 |
| I–Q, all six latent values | change by ≤ 2.5 % (e.g. Ī(Q̄, χ) 0.39–0.41 → 0.38–0.40 %; Ī(Q̄, f) 4.1–4.4 % unchanged) |
| I–Q, decoder floor robust (RMS) | 0.03 (0.13–0.23) → 0.03 (0.10–0.14) % |
| heads on the codes, test R²: ln M_TOV / ln C_TOV | 0.58 / 0.84 / 0.89 → 0.93 / 0.91 / 0.94; 0.91 / 0.97 / 0.99 → 0.98 / 0.99 / 0.995 |
| Hu–Gao–Shao, projected correlation: Ī(C) at u = 0.2 / Ī(C, χ) | 0.28 / 0.44 / 0.54 → 0.61 / 0.51 / 0.47; 0.33 / 0.44 / 0.45 → 0.50 / 0.46 / 0.40 |

- **Nothing in the search or the I–Q test depends on the tail.** The rankings, the top candidates and the latent scatters stay within 2.5 %, because the population scatter is a median over stars and the tail EOSs are few. What changes is the decoder floor: the tail had doubled it for χ(Ī, T/W) on two seeds. Its latent value now sits 4.7–5.9× above the floor instead of 2.2–4.2×, and the model-free value (0.135 %) 2.5–3.3× above it.
- **Per-EOS quantities do change.** Heads on the codes (M_TOV, C_TOV) and the per-star Hu–Gao–Shao prediction use each EOS's own code. Seed 0's outliers there were its codes. §20 and §21.5 are updated accordingly.
- **Restarts should be the default for scoring new EOSs.** They cost scoring time only; the decoders do not change.

### 21.7 One decoder for all three families

**Set-up.** EOS/106, pqcd_v1 and pqcd_v2 in one set (3000 EOSs, ids `FAMILY_…`, split 800 / 100 / 100 within each family), merged by `rns_driver.dataset.merge --fill-missing-channels`. EOS/106 has no Q_bar channel; there it is NaN, masked in the loss, and the normaliser uses only the values that exist. Same configuration as before (z = 16, three seeds), 53–54 min of training on `gpu_test` (pQCD alone: 35 min for 2000 EOSs). Codes of the scored EOSs refitted with restarts (§21.6). Scored family by family (`slurm/goethe_multifamily.sh`, `--family`): each family's own training codes give the code covariance and the C_TOV head, and only that family's test EOSs are scored. Reports: `reports/phase7/round3/all3_decoder/`.

| held out, restart codes; seeds 0 / 1 / 2 | EOS/106 family | pQCD family |
|---|---|---|
| test EOSs with an Ī error above 1 % at some star (own decoder, §21.6) | 0 / 1 / 0 of 100 (1 / 1 / 1) | 9 / 10 / 8 of 200 (7 / 8 / 9) |
| worst test EOS, Ī (own decoder) | 0.74 / 1.1 / 0.95 % (1.3–1.4 %) | 8.1 / 3.1 / 4.1 % (1.7–3.3 %) |
| W/M(Ī, χ), EOS/106 fit: RNS stars, robust σ / bias | 0.207 / −0.010 % | 0.349–0.352 / −0.129 % |
| same fit, decoded stars | 0.216 / −0.012, 0.218 / −0.013, 0.217 / −0.006 % | 0.356 / −0.139, 0.362 / −0.142, 0.355 / −0.131 % |
| W/M(Ī, χ) refitted on 100 test EOSs of the family, scored on the other 100: RNS / decoded | — | 0.265–0.267 / 0.305, 0.287, 0.288 % (pQCD-only decoders: 0.264 / 0.299–0.318 %) |
| search ranking against the family's own decoder, Spearman, 2-D / Kepler | 0.999–1.000 / 0.995–0.997 | 0.994 / 0.989, **0.939 / 0.800**, 0.994 / 0.975 |
| latent against model-free, 2-D / Kepler | 0.951–0.956 / 0.788–0.791 | 0.960 / 0.779, **0.890 / 0.546**, 0.958 / 0.815 |
| χ(Ī, T/W): latent (own decoder) / model-free, % | 0.175 / 0.182 / 0.173 (0.166–0.179) / 0.101 | 0.254 / **0.292** / 0.242 (0.241–0.253) / 0.135 |
| Ī(Q̄, χ) latent (own decoder) / model-free, % | — | 0.448 / **2.40** / 0.421 (0.38–0.40) / 0.239 |
| Ī(Q̄, f) latent (own decoder) / model-free, % | — | 4.43 / 4.78 / 4.37 (4.1–4.4) / 2.20 |

- **One decoder holds both populations.** The EOS/106 family scores as with its own decoder (rankings ≥ 0.995, same top candidates) and its tail is smaller. The pQCD family matches its own decoders in two of three seeds.
- **The family difference is measured inside one latent.** Same decoder, same metric: χ(Ī, T/W) is 1.45 / 1.60 / 1.40× wider in pQCD than in EOS/106 (model-free 1.34×; separate decoders 1.36–1.43×, §18). On decoded stars the W/M(Ī, χ) fit of EOS/106 is offset by −0.13…−0.14 % on pQCD, as on RNS stars (−0.129 %). This removes the "two different decoders" caveat from the triple check (§18).
- **Seed 1 is an outlier on pQCD, and only the seed comparison catches it.** Its reconstruction error is normal (Ī floor 0.036 % robust), but its sensitivity to z is too steep. For M₀/M on the static and Kepler rows it predicts a spread over the EOSs of 1.84 / 1.58 % at fixed (x, u), against 1.42 / 1.21 % measured on the RNS stars of the same test EOSs. The other five decoders (three pQCD-only, seeds 0 and 2 here) give 1.37–1.48 / 1.15–1.20 %. The normal scores are inflated more: Kepler M₀/M(MΩ) 0.51 against 0.19–0.22 %, Ī(Q̄, χ) 2.4 against 0.38–0.45 %.
- **Two consequences for the method.** (1) A decoder's reconstruction error does not certify its z-derivatives, and the score is built from them. (2) The naive spread (∂y/∂z Σ^½, one observable at a time) can be checked against the RNS spread at each node without any fit. This check should run on every decoder before its scores are used; on the production run it is cheap.

## 22. The round-2 analyses on the pQCD families (2026-11-09)

The critical-line relations (§5), the Krüger–Celato sequences (§6) and the breaking directions (§9) had been run only on EOS/106, before the pQCD families became the primary population. Here they run on the three pQCD decoders with restart codes (§21.6), and again on the three EOS/106 decoders with the current code for a like-for-like comparison (`slurm/goethe_boundary.sh`). On EOS/106 seed 0 the sequences and the breaking analysis reproduce round 2 to every printed digit, except the degree-12 control of R_p/R_e(T/W, M₀/M), which carries the basis fix of §8 (0.218 → 0.253 %). `breaking` now scores each candidate only where all its members are defined, as the search does (Q̄ triples from u ≥ 0.45). Reports: `reports/phase7/round3/boundary/`.

### 22.1 Krüger–Celato sequences

Relative error of Q given its column's end points, % (§6). Model-free: robust σ / p99 / max of the pooled polynomial residuals on the test EOSs, split into the part between EOSs at fixed x and the part between the columns of one EOS. Latent: range over three seeds. Krüger & Celato's published f on the same stars: robust σ / p99 / max and median offset.

| Q | model-free, EOS/106 | pQCD | at fixed x / within EOS, EOS/106 | pQCD | latent, EOS/106 | pQCD | K&C published, EOS/106 | pQCD |
|---|---|---|---|---|---|---|---|---|
| M | 0.130 / 0.91 / 1.16 | 0.132 / 0.91 / 1.31 | 0.081 / 0.111 | 0.105 / 0.085 | 0.143–0.152 | 0.174–0.187 | 0.161 / 1.27 / 1.54, +0.12 | 0.124 / 1.11 / 1.58, +0.04 |
| M₀ | 0.131 / 0.95 / 1.20 | 0.133 / 0.94 / 1.35 | 0.081 / 0.117 | 0.106 / 0.086 | 0.143–0.151 | 0.170–0.183 | 0.163 / 1.33 / 1.61, +0.12 | 0.126 / 1.17 / 1.64, +0.05 |
| R_e | 0.207 / 1.22 / 2.26 | 0.197 / 1.20 / 2.60 | 0.221 / 0.254 | 0.237 / 0.229 | 0.230–0.236 | 0.241–0.255 | 0.138 / 0.98 / 2.17, −0.00 | 0.130 / 0.84 / 2.44, +0.03 |
| T/W | 0.59 / 5.8 / 16.7 | 0.63 / 6.1 / 20.6 | 0.43 / 0.44 | 0.53 / 0.34 | 0.83–0.89 | 0.98–1.03 | 1.35 / 8.7 / 22.3, +1.07 | 0.56 / 7.5 / 25.5, +0.15 |
| R_p/R_e | 0.321 / 1.59 / 3.67 | 0.314 / 1.53 / 4.40 | 0.305 / 0.343 | 0.320 / 0.326 | 0.392–0.396 | 0.413–0.433 | — | — |

- **The sequences are as universal in pQCD as in EOS/106.** The total scatter agrees to 0.01–0.04 % in every quantity; only the maxima are 10–20 % higher.
- **The split differs.** In pQCD more of the scatter lies between EOSs at fixed x (M: 0.105 against 0.081 %) and less between the columns of one EOS (0.085 against 0.111 %). The latent sees the same shift (at fixed x 0.14–0.15 against 0.11 %).
- **Krüger & Celato's published f fits the pQCD stars better.** Its median offset is 0.04 % in M (EOS/106: 0.12 %) and 0.15 % in T/W (1.07 %), and its robust σ drops accordingly. Their EOS sample may resemble the pQCD-constrained population more than EOS/106 does; not checked.
- The latent / model-free ratio of the total is 1.1–1.2 on EOS/106 and 1.3–1.4 on pQCD, the usual range. The pQCD decoder floor is 1.5–2× higher (M: 0.043–0.055 against 0.028 %) and stays below the scatter it measures.

### 22.2 Where and along which EOS direction the top relations break

For each relation (§9): the share of the leading EOS direction in the breaking spectrum, and the R² of C_TOV explained by the span of the two leading directions; range over three seeds. The directions are regressed on all 39 EOS features (cross-validated R² 0.95–1.00 on EOS/106 and 0.88–0.98 on pQCD for the top triples).

| relation | model-free, degree 12, %: EOS/106 / pQCD | leading share: EOS/106 / pQCD | C_TOV R² of the span: EOS/106 / pQCD | next features (pQCD) |
|---|---|---|---|---|
| χ(Ī, T/W) | 0.101 / 0.133 | 0.63–0.72 / 0.79–0.87 | 0.96–0.98 / 0.84–0.95 | log p at 3.5–4 n_sat |
| χ(T/W, Q̄), u ≥ 0.45 | — / 0.118 | — / 0.55–0.65 | — / 0.82–0.94 | log p at 3.5–4 n_sat |
| M₀/M(R_p/R_e, C) | 0.192 / 0.202 | 0.81–0.82 / 0.74–0.78 | 0.92–0.94 / 0.80–0.93 | M_TOV, ε_TOV |
| R_p/R_e(T/W, M₀/M) | 0.253 / 0.258 | 0.85–0.86 / 0.78–0.83 | 0.50–0.63 / 0.11–0.34 | R_TOV, M_TOV, n_c,TOV |
| R_p/R_e(C, σ) (Papigkiotis et al.) | 0.426 / 0.540 | 0.71–0.73 / 0.64–0.78 | 0.82–0.87 / 0.74–0.86 | M_TOV, log p at 3.5 n_sat |
| Ī(C, χ) (Breu & Rezzolla) | 2.35 / 2.88 | 0.72 / 0.63–0.69 | 0.53–0.60 / 0.06–0.74 | R_TOV, M_TOV, log p at 2 n_sat |

- **The top relation breaks the same way in both families**: mostly along one EOS direction, which is mostly C_TOV, next the pressure at 3.5–4.5 n_sat. In pQCD a single direction carries more of it (79–87 % against 63–72 %) and C_TOV explains slightly less (0.84–0.95 against 0.96–0.98).
- **χ(T/W, Q̄) also breaks along C_TOV**, but with two comparable directions (55–65 % and 31–42 %).
- **R_p/R_e(T/W, M₀/M) breaks along something other than C_TOV** in both families (TOV radius, M_TOV, central density), more clearly so in pQCD.
- **The seeds agree for the top relations, not for Ī(C, χ).** In pQCD the C_TOV share of its span ranges from 0.06 to 0.74 between seeds, and the features that explain its directions differ. Its breaking is spread over several EOS directions and is not identified.
- The maps show the known edge effect (§11): the latent overestimates the breaking on the u = 0.2 row and along the critical line, where the model-free maps are smooth.

### 22.3 The critical line and the boundary relations

`critical_pairs` (§5) on the pQCD decoders, against the pQCD RNS critical lines (`data/rns_critical_lines_pqcd_v1v2.npz`, packed from Phase 5 by `scripts/critical_lines_npz.py`; the packer reproduces the EOS/106 file exactly). Three pQCD EOSs have no Phase 5 line and are skipped. Robust σ over the test EOSs, %; ranges over three seeds (each seed scores the EOSs whose lines stay complete under all 32 perturbations: 99 / 89 / 77 of 100 on EOS/106, 197 / 150 / 194 of 200 on pQCD).

| relation | RNS lines, EOS/106 | pQCD | latent, EOS/106 | pQCD |
|---|---|---|---|---|
| M_crit/M_TOV at fixed y = j/j_Kep, y = 0.25 / 0.5 / 0.75 / 1 | 0.09 / 0.37–0.41 / 0.93–0.99 / 1.86–1.92 | 0.10 / 0.42–0.44 / 1.03–1.04 / 2.02–2.26 | 0.10–0.11 / 0.43–0.47 / 0.99–1.11 / 1.90–2.12 | 0.14–0.17 / 0.57–0.71 / 1.34–1.67 / 2.54–3.17 |
| R_p/R_e (proper) at fixed y, same y | 0.15–0.16 / 0.58–0.62 / 1.22–1.27 / 1.87–2.05 | 0.15 / 0.57–0.59 / 1.18–1.21 / 1.83–2.04 | 0.16–0.18 / 0.62–0.72 / 1.30–1.50 / 2.02–2.30 | 0.20–0.25 / 0.77–0.97 / 1.63–2.03 / 2.58–3.25 |
| ℛ = M_crit(y = 1)/M_TOV | 1.86–1.92 | 2.02–2.26 | 1.90–2.12 | 2.54–3.17 |
| j_Kep | 2.50–2.64 | 3.04–3.20 | 2.42–2.52 | 2.77–3.39 |
| j_Kep at fixed C_TOV | 2.47–2.77 | 2.78–3.01 | 2.37–2.52 | 2.77–3.24 |

- **The critical-line relations are as universal in pQCD as in EOS/106.** On the RNS lines M_crit/M_TOV(j/j_Kep) and R_p/R_e(j/j_Kep) agree between the families to 0.01–0.3 % at every y. ℛ spreads by 2.0–2.3 % against 1.9 %.
- **The latent overestimates them on pQCD by 1.1–1.7×** (EOS/106: 1.0–1.3×), about the ratio it has on the 2-D domain (§18: 1.43–1.48). The pQCD decoder's own critical line is also less precise (§18, check 3: ℛ error p95 0.9–1.2 × 10⁻³ against 8 × 10⁻⁴), and seed 1 keeps only 150 of 200 lines under all perturbations. On pQCD these latent values are upper bounds.

**χ_Kep(C_TOV) fails in both families.** Model-free, from the Phase 5 tables and the frames' Kepler row, for three definitions of χ_Kep:

| | EOS/106 (C_TOV 0.239–0.321) | pQCD v1 + v2 (C_TOV 0.220–0.316) |
|---|---|---|
| χ at the critical line's end (Musolino et al.): spread / corr(ln χ_Kep, ln C_TOV) | 2.39 % / 0.16 | 3.04 % / 0.08 |
| χ of the maximum-mass Kepler model (BR16) | 2.41 % / 0.12 | 3.09 % / 0.02 |
| maximum χ on the Kepler row (Most et al.'s wording) | 2.30 % / 0.02 | 3.24 % / −0.20 |
| Most et al.'s 0.045/√C_TOV + 1.112√C_TOV: offset / scatter, same three | +7.4 / +7.6 / +8.2 %; 2.85 / 2.85 / 2.95 % | +8.8 / +9.3 / +11.4 %; 3.58 / 3.71 / 4.10 % |
| spread predicted from C_TOV by its log-slope (0.37–0.38) | 2.2 % | 2.5 % |

- **χ_Kep does not follow C_TOV in either population**, whichever Kepler model defines it (|corr| ≤ 0.2). The formula's predicted C_TOV dependence is absent, and its residual scatter is larger than the spread of χ_Kep itself. The latent agrees: holding C_TOV fixed removes almost nothing (2.8–3.2 % against 2.8–3.4 % on pQCD).
- **The narrow C_TOV range of EOS/106 was not the reason** (§5): the pQCD range extends further down (to 0.220), and the result is the same.
- The offset (+7–11 %) matches Phase 5 (`Something_with_rns/PHASE5.md`: +7.9 % on EOS/106, +9.6 % on pqcd_v1). Our Kepler models pass BR16's J_Kep scaling to 1.3 % (Phase 5), so the offset is unlikely to be ours. Most et al.'s fit set and weighting are not described in the paper (lit review), so the discrepancy cannot be traced further here. Since it holds in both families, model-free and latent, it is not a family dependence.

## 23. The QUR engine: every relation, and how many EOS numbers it needs (2026-11-21)

`src/discovery/engine.py` (method in its docstring); runs on iboga/itp, one job per subset size (`slurm/iboga_cpu.sh`, `THREADS=1`, 20 workers; 10 min to 1 h 50 min); catalogs `reports/phase7/round3/engine/{pqcd,eos106}/engine.md`, every relation in `*_s?/relations.jsonl`, the candidate lists from `scripts/engine_candidates.py` in `candidates_pqcd_eos106.txt`.

**What it does.** Every set of 3–5 of M/M_TOV, R_e/R_TOV, R_p/R_e, χ, Ī, T/W, M₀/M, C, Q̄ (and the circumferential ratio R_pc where it exists), every member as the dependent, fitted network-free as ln y = F₀(x) + Σ_{j≤m} ζ_{e,j} F_j(x) for m = 0, 1, 2 EOS numbers per EOS (alternating least squares; F_j shared by all EOSs). Test EOSs: m = 0 directly; m ≥ 1 with ζ_e read off from the other half of the same EOS's stars, or predicted from its static features. Exact identities and sets exact given C_TOV are dropped by a rank test. pQCD: 1284 relations (314 sets); EOS/106 with Q̄ and R_pc: 2324 (553 sets).

**Checks of the engine.** It reproduces the earlier fits: χ(Ī, T/W) 0.139 / 0.105 % (pQCD / EOS/106; quad_scan 0.140 / 0.104), Ī(χ, Q̄) 0.239 / 0.185 %, R_p/R_e(C, Ī, T/W) 0.0127 / 0.0100 %, χ(Ī, T/W, Q̄) 0.0189 / 0.0129 %. On synthetic data it finds a relation with exactly one EOS number and recovers that number (correlation > 0.9999).

**Counts.** A set is counted when it is *minimal*: below the threshold while none of its proper subsets is (adding members to a tight relation only keeps it tight). In both populations / pQCD / EOS/106:

| scatter below | m = 0 | m = 1 | m = 2 |
|---|---|---|---|
| 1 % | 38 / 41 / 70 | 66 / 68 / 102 | 82 / 83 / 118 |
| 0.1 % | 31 / 38 / 59 | 23 / 35 / 54 | 49 / 53 / 85 |
| 0.01 % | 16 / 16 / 47 | 11 / 16 / 46 | 25 / 35 / 66 |

**What is new.**
- **At m = 0 and the 0.1 % level nothing is new.** The 31 minimal sets in both populations are sets of four, all fitted already in §20.4; 19 of them contain M₀/M, which shifts between families (§20.5). No triple is below 0.1 %.
- **New: sets of five, and the circumferential ratio.**
  - **M₀/M(C, χ, Ī, T/W): 0.0006 % in pQCD** (p99 0.003 %, max 0.019 %; pqcd_v1 → v2 0.001 %, no offset), **0.0069 % in EOS/106**; 27× / 2.6× tighter than any set of four. Since (χ, Ī, T/W) fix T/M = χ²/2Ī and W/M, it says that the internal energy E_int = M_p − M₀ is a function of (C, T/M, W/M): M₀/M = 1 + W/M − T/M − E_int/M. A virial-type relation. Not yet checked: EOS/106 ↔ pQCD transfer (the three-family run of sets of five is still running), RNS resolution, and how close it is to an identity of RNS's integrals.
  - R_p/R_e(C, Ī, χ, Q̄) 0.009–0.012 %, 2.3× tighter than its sets of four; R_p/R_e(C, Ī, χ, W/M) (§20.7) is found again (0.005–0.006 %).
  - The circumferential ratio (EOS/106 only): R_pc(C, Ī, χ) 0.006 %, R_pc(C, χ, Q̄) 0.010 %, and with four inputs 0.001–0.006 %, at RNS's precision for this ratio. The conversion from the proper ratio, R_pc(R_p/R_e, C), holds to 0.036 %.
- **New: the EOS numbers (m ≥ 1).**
  - **One EOS number makes a family-dependent relation transfer.** M₀/M(M/M_TOV, χ) scatters by ~1 % and is offset by 0.7–0.9 % between EOS/106 and pQCD. With one EOS number it is 0.067–0.072 %, and with F fitted on one population and only ζ re-measured on the other it still holds at 0.082–0.089 %. ζ follows C_TOV (correlation 0.86). The same for M₀/M(M/M_TOV, T/W) and M₀/M(M/M_TOV, R_p/R_e).
  - χ(Ī, T/W): 0.139 / 0.105 % → 0.060 / 0.051 % with one EOS number (m = 2: 0.024 / 0.021 %); ζ predicted from the static features gives 0.070 / 0.056 %, so it is a property of the EOS, close to M_TOV (correlation 0.72) and p(3 n_sat). Across populations the shared-F transfer is 0.069–0.081 % against 0.17 % for the plain relation.
  - The four M₀/M sets with R/R_TOV and C become 0.018–0.035 % with one EOS number that follows ε_TOV (correlation 0.85–0.88), i.e. the normalisation.
- **Not yet claims.** Every candidate above has had check 1 only (model-free, two populations). Next: the three-family run (transfers), the RNS resolution check for the five-member sets, then the latent.

### 23.1 Checks of the two five-member candidates (2026-11-21)

`slurm/iboga_candidates_check.sh` (iboga37, 14 min); reports `reports/phase7/round3/candidates/`. Robust σ about the bias (bias), %; test stars inside the fitted range, 98–100 %.

**Between populations** (three-family frames, u ≥ 0.45):

| relation | own fit: EOS/106, pqcd_v1, pqcd_v2 | one fit for all three | EOS/106 → pQCD | pQCD → EOS/106 | pqcd_v1 ↔ v2 |
|---|---|---|---|---|---|
| **M₀/M(C, χ, Ī, T/W)**, degree 6 | 0.007, 0.001, 0.001 | 0.012 (+0.014), 0.009 (−0.005), 0.009 (−0.005) | 0.006 (**−0.049**) | 0.010 (**+0.046**) | 0.001 (0.000) both ways |
| the same, degree 8 / u ≥ 0.2 | 0.007, 0.000 / 0.007, 0.001 | | 0.007 (−0.049) / 0.006 (−0.047) | 0.010 (+0.046) / 0.011 (+0.047) | |
| M₀/M(C, Ī, T/W), the set of four | 0.018, 0.017, 0.017 | 0.037 (+0.048), 0.025 (−0.016), 0.026 (−0.017) | 0.030 (−0.077) | 0.042 (+0.080) | 0.017 (0.000) |
| R_p/R_e(C, Ī, χ, Q̄), degree 6 | 0.009, 0.012, 0.012 | 0.011 (+0.002), 0.012 (−0.003), 0.012 (−0.002) | 0.028 (−0.021) | 0.015 (+0.008) | 0.012 (−0.001) |
| R_p/R_e(C, Ī, T/W), the reference | 0.010, 0.013, 0.013 | 0.014 (−0.003), 0.014 (+0.001), 0.013 (+0.001) | 0.026 (+0.014) | 0.019 (−0.005) | 0.013 (0.000) |

**RNS resolution** (the 20 pQCD and 20 EOS/106 check EOSs; EOS-dependent change of the residuals, robust σ, and its share of the scatter):

| relation | scatter at 151 × 301, pQCD / EOS/106 | 151 → 201: pQCD / EOS/106 | 151 → 101 (pQCD) | 1500 → 3000 table rows (pQCD) | extrapolated scatter (pQCD) |
|---|---|---|---|---|---|
| M₀/M(C, χ, Ī, T/W), degree 8 | 0.0006 / 0.0063 | 0.0003 (55 %) / 0.0003 (5 %) | 0.0007 (130 %) | 0.0003 | 0.0008–0.0009 |
| R_p/R_e(C, Ī, χ, Q̄), degree 8 | 0.0126 / — | 0.0048 (38 %) | 0.0119 (94 %) | 0.0002 | 0.019–0.020 |
| R_p/R_e(C, Ī, T/W) | 0.0140 / 0.0118 | 0.0024 (17 %) / 0.0017 (14 %) | 0.0059 | 0.0003 | 0.015–0.016 |

**Verdicts.**
- **M₀/M(C, χ, Ī, T/W) is not one relation for both populations.** Within each it is very tight: in EOS/106 0.0063–0.007 % (the resolution changes it by 5 %, so this is EOS scatter); in pQCD ≤ 0.001 %, which is RNS's own precision (the change with resolution is half to all of it, star by star uncorrelated, −0.09), so there the number is an upper bound. Between EOS/106 and pQCD it is shifted by 0.047–0.049 %, five to fifty times the scatter, while the scatter about that shift stays at 0.006–0.010 %. So the shape is shared and only a constant differs, the same pattern as the other M₀/M relations (§20.5), whose shift is 0.08 %.
  - In the engine's language it is a relation with one EOS number whose correction function is nearly constant, and the number is set by the population, not by the EOS within it.
  - Reading: M₀/M = 1 + W/M − T/M − E_int/M with E_int = M_p − M₀ the internal energy, and (χ, Ī, T/W) fix T/M and W/M. So within a population the internal energy is fixed by (C, T/M, W/M) to 10⁻⁵ of M. The shift between populations is a property of how the tables relate ε to the rest-mass density n; not yet traced.
- **R_p/R_e(C, Ī, χ, Q̄) passes the transfer like R_p/R_e(C, Ī, T/W), but is not tighter.** Its scatter at 151 × 301 is 30–40 % RNS (Q̄ is noisier), and the extrapolated scatter, 0.019–0.020 %, is above the reference's 0.015–0.016 %. Q̄ stands in for the binding energy; nothing is gained. Dropped.
- **So the engine has produced no new cross-population QUR yet among standard relations.** Its new results are the EOS-number relations (§23) and, within a population, M₀/M(C, χ, Ī, T/W).
- Not checked: the circumferential-ratio relations (no resolution run has the column), and the latent for sets of five (the latent score is written for three and four observables).

### 23.2 One EOS number across populations: the three-family run (2026-11-21)

The engine on the three-family frames (EOS/106 with Q̄, pqcd_v1, pqcd_v2; 2324 relations, 13 min to 2 h 41 min per subset size), with transfers for every relation whose plain scatter is below 1 %: F₀ (m = 0) or F₀ and F₁ (m = 1) fitted on one population, the EOS number ζ re-measured on the other population's stars (other half of each EOS). Catalog `reports/phase7/round3/engine/three/`. 642 relations have both transfers EOS/106 → pQCD and pQCD → EOS/106; ratios to the scatter of the population's own fits (1284 transfers):

| ratio | median | quartiles | share below 1 |
|---|---|---|---|
| plain relation transferred / own plain relation (scatter about the offset) | 1.56 | 1.36–1.93 | 0.01 |
| offset of the plain relation / own plain scatter | 1.19 | 0.56–1.94 | 0.43 |
| one EOS number, F from the other population / own plain relation | 0.89 | 0.62–1.43 | 0.57 |
| one EOS number, F from the other population / one EOS number, own F | 1.84 | 1.48–2.70 | 0.03 |

- **Between populations the relations differ in shape, not only in level:** fitted on one and scored on the other, the scatter about the offset is 1.56× the own fit's.
- **One EOS number, measured in the other population, makes up for that difference about as well as refitting:** the transferred m = 1 relation is as tight as the population's own plain relation (median 0.89×; better for 57 %). So the plain relation of one population plus one number per EOS predicts the other population.
- **But the correction function F₁ is not shared:** with F₁ fitted in the population itself, m = 1 is 1.84× tighter than with F₁ from the other one. A single universal "relation plus one EOS number" across populations does not exist at the m = 1 level.

| relation | own: plain, one number (pQCD / EOS/106) | transferred: plain about its offset (offset), one number |
|---|---|---|
| χ(Ī, T/W) | 0.139, 0.060 / 0.105, 0.051 | 0.173 (+0.059), 0.081 / 0.167 (−0.070), 0.069 |
| M₀/M(M/M_TOV, χ) | 0.98, 0.067 / 0.78, 0.072 | 1.09 (−0.88), 0.082 / 0.98 (+0.70), 0.089 |
| χ(Ī, T/W, Q̄) | 0.019, 0.008 / 0.013, 0.006 | 0.022 (+0.011), 0.011 / 0.018 (−0.014), 0.009 |
| R_p/R_e(C, Ī, T/W) | 0.013, 0.008 / 0.010, 0.007 | 0.026 (+0.014), 0.014 / 0.019 (−0.005), 0.011 |
| M₀/M(C, Ī, T/W) | 0.017, 0.006 / 0.018, 0.007 | 0.029 (−0.077), 0.024 / 0.042 (+0.080), 0.026 |
| M₀/M(C, χ, Ī, T/W) | 0.0006, 0.0008 / 0.0069, 0.0033 | 0.006 (−0.049), 0.030 / 0.010 (+0.046), 0.015 |

(Transferred columns: EOS/106 → pQCD / pQCD → EOS/106; %.) This supports the user's rule (§24): a QUR is a property of an EOS family, and its coefficients are family-specific.

## 24. The QUR catalog per EOS family (2026-11-21)

User decision: a QUR only has to hold in one EOS family; family-specific relations are kept, tagged with their family, and given as formulas. Catalog: **`QURS.md`** (repository root), from `src/discovery/formulas.py`; fitted formulas in `reports/phase7/round3/formulas/v1/formulas.json`; CPU job on iboga01, 18 min.

- **Selection:** from the engine catalogs (§23), every relation below 1 % in a family that is at least 3× tighter than every relation among a subset of its members: 71 in pQCD, 117 in EOS/106; after merging formulas in which an input drops out (e.g. M₀/M(R_e/R_TOV, Ī) = M₀/M(Ī)), **69 pQCD and 117 EOS/106 QURs**.
- **Form:** ln y = Σ a · Π ℓ^p, ℓ = ln(x/x₀), monomials chosen by exact forward stepwise least squares from all of total degree ≤ 8, 6, 5 (2, 3, 4 inputs), the fewest terms within 1.2× (or 10⁻⁵) of the full set; at most 40. Fitted on the family's train EOSs; accuracy on its test EOSs and on the other family's.
- **Compactness:** median 20 (pQCD) and 25 (EOS/106) terms, 3 to 40. The formulas are 1.2× less accurate than the full polynomial (median) and that 1.03× less than the engine's fit; for a few tight relations the 40-term formula is up to 14× worse (M₀/M(C, χ, Ī, T/W): 0.020 % against 0.0014 % with all 126 terms), marked in the catalog: they are not compact in logarithms.
- **Tags:** 62 of the pQCD formulas and 54 of the EOS/106 ones also hold in the other family (scatter about the bias and the bias each within 2× of the own scatter). Every entry gives the offset in the other family.
- **Check:** three formulas re-evaluated from the coefficients as printed in `QURS.md` (8 digits) reproduce their stated accuracy exactly.
- **Pending:** the circumferential-type ratio for pQCD (rerun with RNS column 37 running), then the engine and the formulas again.

### 24.1 Shorter formulas and plots (2026-11-21)

`src/discovery/short_formulas.py` (iboga17, 11 min) and `src/discovery/qur_plots.py`; catalog **`QURS.md`** (short), the long formulas in **`QURS_precise.md`**; data and plots in `reports/phase7/round3/formulas/v2/`.

- **Rule:** every input as ln(x/x₀) or x/x₀ − 1 and the dependent as ln y or y/y₀ − 1 (all 2^(k+1) choices), monomials by forward stepwise selection; the fewest terms, at most 15, within 2× of the relation's best fit (otherwise the best 15-term one, marked ⚠).
- **Result:** over all 188 relations the median length falls from 20–25 terms to 8 (pQCD) and 10 (EOS/106); 30 / 44 formulas have at most 5 terms. 39 of 71 (pQCD) and 65 of 117 (EOS/106) reach 2× of the best fit. A linear chart is chosen in 57 / 100 of them, mostly δ_C = C/C₀ − 1.
- **Some relations collapse when shortened:** M₀/M(R_e/R_TOV, C), M₀/M(M/M_TOV, C) and others become M₀/M(C) with two terms, ln M₀/M = 0.146 + 0.151 (C/0.23 − 1), 0.46 % (pQCD); the binding-energy–compactness relation (Lattimer & Prakash 2001 for static stars), here for rotating ones. After merging such duplicates the catalog has 58 pQCD and 103 EOS/106 entries.
- **The tightest relations cannot be shortened.** With 15 terms χ(Ī, T/W, Q̄) is 0.059 % (best 0.019 %), R_p/R_e(Ī, T/W, C) 0.10 % (best 0.013 %), M₀/M(C, χ, Ī, T/W) 0.073 % (best 0.0006 %), with maxima of 1.5–2.8 %; for these use `QURS_precise.md`.
- **Plots:** `overview.png` (scatter against length, per family; filled: holds in both families), `pareto.png` (scatter against number of terms for six headline relations), `residuals.png` (eight headline formulas on the test stars of both families: median and 1–99 % band; the population offset of M₀/M(χ, Ī, T/W, C), −0.1 %, is visible).

### 24.2 The most interesting QURs, and what NICER could use (2026-11-21)

`src/discovery/qur_showcase.py`; figures `reports/phase7/round3/formulas/showcase/{interesting,nicer}.png`, numbers in `showcase.json`.

**interesting.png** (error distributions on the test stars, u ≥ 0.45): (a) circumferential-type axis ratio, R_pc(C, σ) 0.64 % against R_pc(C, Ī, χ) 0.006 % (EOS/106); (b) χ(Ī, T/W) 0.14 % against χ(Ī, T/W, Q̄) 0.018 %, the latter 0.017 % (offset +0.014 %) with the pQCD fit on EOS/106; (c) M₀/M(C) 0.47 % against M₀/M(C, χ, Ī, T/W) 0.0006 % in pQCD, and on EOS/106 a narrow peak at the population offset (−0.046 %, scatter 0.010 %); (d) M₀/M(M/M_TOV, χ) fitted on pQCD and scored on EOS/106: 0.97 % (offset −0.7 %), with one EOS number 0.089 %.

**NICER.** A NICER pulse-profile fit samples M, R_e and the spin frequency (plus geometry), so of our relations only those in (C, σ) are drop-in; the tight ones need Ī and χ or T/W, which NICER does not sample. The NICER pulsars have σ ≈ 0.009–0.042 (approximate published M, R_e, spin: J0437−4715 0.009, J0030+0451 0.019, J0740+6620 0.033, J1231−1411 0.042); our grid starts at σ ≈ 0.024 (u = 0.2), so the first two lie just below it.

| circumferential-type axis ratio, EOS/106, C ≥ 0.088, 0.024 ≤ σ ≤ 0.05 | robust | bias | 90th percentile of |error| | of the flattening (90th pct.) |
|---|---|---|---|---|
| AlGendy & Morsink 2014 (used by NICER) | 0.077 % | +0.11 % | 0.21 % | ≈ 10 % |
| Papigkiotis et al. 2025, Eq. (25) | 0.093 % | +0.10 % | 0.22 % | ≈ 10 % |
| our fit R_pc(C, σ) | 0.041 % | 0.00 % | 0.081 % | ≈ 4 % |
| our fit R_pc(C, Ī, χ) | 0.0037 % | 0.00 % | 0.0062 % | 0.2–0.35 % |

- At NICER spins the published shape function is good enough: for J0740+6620 (flattening ≈ 1.7 %) an error of ≈ 10 % of the flattening is ≈ 0.2 % of R_e, about 20 m, far below NICER's radius uncertainty of order 1 km. Our (C, σ) fit halves the error and removes a +0.1 % bias, which does not matter for current NICER data.
- The errors of the published forms grow with spin (0.5–2 % of the ratio at σ = 0.1–0.3, i.e. ≳ 500 Hz for typical stars), where our (C, σ) fit is 2–5× and R_pc(C, Ī, χ) 50–300× better. Relevant for fast spinners and for more precise future missions; using the Ī relation would need Ī as a parameter tied to M and R by a further relation, not tested.
- Indirect use: from a NICER mass and radius, M₀/M(C) gives the baryon mass to 0.47 % within a family (a binding-energy–compactness relation of the known type).
- Caveats: the circumferential ratio exists only in EOS/106 until the pQCD rerun is in; the pulsar values are approximate; below σ = 0.024 we have no rotating stars.

### 24.3 Three QURs drawn as functions (2026-11-21)

`src/discovery/qur_function_plots.py`; figures `reports/phase7/round3/formulas/functions/`. Each shows the short formula of `QURS.md` as curves with the RNS test stars, and below it formula − RNS in %.
- `m0m_vs_C.png`: M₀/M against C for both families with each family's 2-term formula (0.46 / 0.47 %). The two families lie on top of each other; the residuals grow with C (up to ±1–2 % at C ≈ 0.3).
- `chi_vs_TW.png`: χ against T/W in slices Ī = 6, 8, 12, 20 (±2 %), pQCD, 7-term formula (0.27 %). The stars of all EOSs fall on one curve per slice; the residual stripes are single EOSs.
- `iq.png`: Ī against Q̄ in slices χ = 0.35, 0.5, 0.65, 0.75 (±0.01), pQCD, 8-term formula (0.33 %); the spin dependence of I–Q. The residuals reach 1–2 % at the most compact stars (Q̄ < 2) and at Q̄ > 30.

### 24.4 The new shape relation drawn (2026-11-21)

`src/discovery/qur_new_plot.py`; `reports/phase7/round3/formulas/new/new_qur_rpre.png`. R_p/R_e(C, Ī, T/W) (§20.4–20.5), fitted on pQCD (degree 8), on the pQCD test stars and on EOS/106. Top: stars with C = 0.200 ± 0.004, R_p/R_e relative to the two-input relation R_p/R_e(C, T/W), coloured by Ī; the curves are the new relation at three values of Ī. At this compactness the two-input relation leaves −6 % to +5 % at high T/W, and the stars follow the curve of their Ī. Bottom: all test stars, relation − RNS: pQCD 0.013 % (P99 0.09 %), EOS/106 with the pQCD fit 0.019 % (offset +0.005 %, P99 0.13 %); without Ī 0.71 / 0.74 %.

χ(Ī, T/W, Q̄) (`new_qur_chi.png`) as an added-variable plot: for every test star, χ relative to χ(Ī, T/W) against Q̄ relative to Q̄(Ī, T/W). The two deviations correlate at +0.972 (pQCD) and +0.973 (EOS/106 with the pQCD fit), and the new relation follows the bin medians of the stars; the relation's error is 0.019 % (pQCD) and 0.018 % (EOS/106, offset +0.014 %) against 0.14 / 0.16 % without Q̄. Slices at fixed Ī and T/W cannot show this: there the EOS moves Q̄ by only a fraction of a per cent, less than any usable slice width (a first version with such slices was misleading and was replaced).

## 25. QURs with measurable inputs only (2026-11-21)

User: T/W is not a sensible input (it is not measured; through W = M_p + T − M it carries the proper mass, an interior quantity). The engine was rerun with only measurable quantities allowed as inputs (`engine --inputs measurable`): C = M/R_e, σ = Ω²R_e³/M (mass, radius, spin frequency), χ = J/M², Ī and Q̄; anything may be the dependent, so T/W, M₀/M and the axis ratios appear only as outputs. pQCD 166 relations (no R_pc yet), EOS/106 190; 15–19 min each, formulas 8 min each (iboga/itp). Catalog **`QURS_measurable.md`** (short formulas; equivalent input sets merged, since any three of C, σ, χ, Ī carry the same information); data `reports/phase7/round3/{engine,formulas}/meas_*`.

- **Selection** (below 1 %, 3× tighter than every subset): 50 pQCD and 65 EOS/106 relations, after merging equivalent input sets 35 and 49.
- **The useful ones** (best fit = the engine's; robust σ, pQCD / EOS/106):

| relation | best fit | short formula (terms) | precise formula (terms) | other family |
|---|---|---|---|---|
| pulse-profile axis ratio R_pc(C, σ), the inputs of the published shape functions | — / 0.60 % | 1.13 % (4) | 0.70 % (8) | (no pQCD data yet) |
| R_pc(C, σ, Ī) (= Gao et al.'s set) | — / 0.0061 % (with Q̄ as well 0.0019 %; corrected 2026-11-28, §25.2) | 0.030 % (15) | 0.009 % (40) | |
| proper axis ratio R_p/R_e(C, σ, Ī) | 0.050 / 0.036 % | 0.088 / 0.064 % (14–15) | 0.061 / 0.045 % | offset ≈ 0.08–0.10 % |
| baryon mass M₀/M(C, σ) | 0.23 / 0.22 % | 0.31 / 0.33 % (3) | 0.28 / 0.26 % | offset ≤ 0.04 % |
| M₀/M(C, σ, Ī) | 0.020 / 0.020 % | 0.074 / 0.065 % (15) | 0.033 / 0.037 % | offset 0.08–0.10 % |
| quadrupole Q̄(C, σ, Ī) | 0.10 / 0.077 % | 0.21 / 0.15 % (15) | 0.12 / 0.10 % | offset 0.18–0.25 % |
| T/W(χ, Ī, Q̄) (the four-observable relation with T/W as output) | 0.030 / 0.022 % | 0.095 / 0.085 % (15) | 0.038 / 0.028 % | offset 0.03–0.07 % |
| I–Q, Ī(χ, Q̄) | 0.24 / 0.18 % | 0.33 / 0.37 % (8–9) | 0.29 / 0.22 % | offset 0.03–0.05 % |

- **What changes against the full catalog:** the shape relations lose the factor 3.6–4 that T/W gave the proper ratio (R_p/R_e: 0.036–0.050 % instead of 0.010–0.013 %), but the pulse-profile ratio needs no T/W (0.002–0.006 %). The four-observable relation survives with T/W as the output.
- **Equivalent inputs fit differently.** (C, σ, Ī), (C, σ, χ) and (C, Ī, χ) are the same information, but a degree-8 polynomial in their logarithms reaches different scatters (R_pc: 0.0019 % in (χ, C, σ), 0.0061 % in (Ī, C, σ)): the inputs are strongly correlated and the polynomial basis is conditioned differently. The catalog keeps the most accurate form; for R_pc both numbers are at RNS's precision for this ratio. *(Corrected 2026-11-28, §25.2: wrong for the best fits. ln σ = 2 ln χ − 2 ln Ī − 3 ln C, so a full polynomial in the logarithms of one set is one in any other, and the engine gives the same scatter for all four sets: R_pc 0.0061 % in EOS/106, 0.0093 % in pQCD. The 0.0019 % is R_pc(χ, C, Q̄, σ), with Q̄ as well. Equivalent sets differ only in the short and precise formulas, which use linear variables δ = x/x₀ − 1 for some inputs (40 terms: 0.0115–0.0152 % EOS/106, 0.016–0.051 % pQCD). And the R_pc scatters are not at RNS's precision: the resolution check in §25.2 finds them converged.)*
- **Prior art (from docs/literature.md §2.10–2.11):** Q̄ from (C, χ, Ī) is Papigkiotis et al. 2025's Eq. (17) set (max 2.32 %); the shape from (C, Ī, χ) is Gao et al.'s set (about 1 %); M₀/M of C or Ī alone is the binding-energy relation of Lattimer & Prakash and Jiang et al. New in this list are the accuracies and M₀/M(C, σ, Ī); not new as sets.

### 25.1 pQCD with the circumferential-type axis ratio, and the plots with measurable inputs (2026-11-23)

- **Data:** pqcd_v1 and pqcd_v2 rerun with RNS column 37 (arrays 105531/105534, 2000 EOSs, none failed; merged into `frames_pqcd_v1v2_rpcirc_64x32.h5` and `frames_eos106rp_pqcdrp_64x32.h5`). All ten earlier channels are bit-for-bit identical to the old pQCD frames (same EOS order, valid and stable masks); R_pc is finite at every valid star, exactly 1 on the static row, falls monotonically with u, and is ≈ 0.62 at mass shedding (EOS/106 0.63). Phase 5: SMP00780 (pqcd_v2) fails the critical-line fit as before.
- **Engine** (`engine/meas_pqcd_rpc`, 190 relations; the first submission ran without THREADS=1, oversubscribed 12× and timed out at 118, the resubmission finished in 14 min): 69 pQCD relations selected, **47 pQCD QURs** after merging equivalent input sets (was 35), the 12 new ones all R_pc. `QURS_measurable.md` re-rendered from `formulas/meas_rpc_v2`.
- **R_pc in pQCD:** R_pc(C, σ) best 0.77 % (short 4 terms 1.26 %); R_pc(C, σ, Ī) best 0.0093 %, precise 0.017–0.019 %, short 0.041 % (χ, C, σ), on EOS/106 0.047 % (offset +0.008 %); with Q̄ as well 0.0027 %. Both families now carry every R_pc relation in each other (tags pQCD + EOS/106).
- **Plots** (`--set measurable`; `formulas/meas_showcase`, `meas_new`, `meas_rpc_v2/plots`, `meas_functions`):
  - `interesting.png`, all fits on pQCD: R_pc(C, σ) 0.80 % → R_pc(C, Ī, χ) 0.0094 % (EOS/106 0.023 %, +0.009 %); T/W(χ, Ī) 0.27 % → T/W(χ, Ī, Q̄) 0.029 % (EOS/106 0.028 %, −0.022 %); M₀/M(C) 0.47 % → M₀/M(C, σ, Ī) 0.019 % (EOS/106 0.047 %, offset −0.085 %); Q̄(C, σ, Ī) on EOS/106 0.12 % (bias +0.18 %), with one EOS number 0.043 %.
  - `nicer.png`, now also pQCD (σ ≤ 0.05): AlGendy & Morsink bias +0.14 %, 90th percentile 0.25 %; ours R_pc(C, σ) 0.11 %, R_pc(C, Ī, χ) 0.008 % — as in EOS/106.
  - `meas_qur_rpc.png` (R_pc relative to R_pc(C, σ) at C = 0.20 against σ, by Ī): 0.77 % → 0.009 % (pQCD), EOS/106 0.022 %. The fixed-Ī curves are evaluated only where such stars exist, per grid row (a first version drew them between rows and outside the stars' Ī range, where the polynomial swings by several %).
  - `meas_qur_tw.png` (added variable): correlation −0.976 / −0.974; 0.27 % → 0.030 % (pQCD), EOS/106 0.029 %.
  - Catalog plots: residuals of the eight headline relations; the overview counts relations before merging equivalent input sets (69 / 65 against 47 / 49 catalog entries).

### 25.2 RNS resolution of the R_pc relations (2026-11-28)

The R_pc relations of §25.1 were checked with RNS at other resolutions, as R_p/R_e(C, Ī, T/W) in §20.5 and the shape relations in §20.8. The open question from §25: is the scatter of R_pc(C, Ī, χ) (P023, 0.009 % best fit) the EOS, or RNS?

**Runs** (`slurm/submit_rpc_rescheck.sh`, one call from iota; all on iboga, 16:30–18:20, nothing failed):
- **RNS builds.** The source with column 37 (Something_with_rns d2ad4c5, `-O3 -march=broadwell`) was built at 101 × 201 and 201 × 401. A rebuild at 151 × 301 is bit-identical to the production binary (SHA-256 f3a42496…). At a test model, column 37 at 101 / 151 / 201 is 9.58770 / 9.58899 / 9.58942.
- **EOSs.** The 20 pQCD check EOSs of §20.2 (10 per family) at both resolutions, and with 3000-row tables at 151 × 301. The 20 EOS/106 check EOSs of Phase 5 at both resolutions.
- **Pipeline per run.** Grid, finalize, frames and Phase 5, then `slurm/iboga_rpc_rescheck.sh`, which takes 4 min.
- **Reports.** `reports/phase7/round3/rpc_resolution/{pqcd,eos106}`.
- **Consistency.** The reference R_p/R_e(C, Ī, T/W) reproduces §20.5 and §20.8 to the last digit:
  - pQCD: scatter 0.0140 %; EOS-dependent change 0.0024 / 0.0059 / 0.0003 %; common change +0.012 / −0.030 %; star by star −0.80;
  - EOS/106: scatter 0.0119 %; EOS-dependent change 0.0017 %.

  These are the earlier RNS results, plus column 37.

**A second method: refit.**
- **What the fixed fit misses.** §20.2–§20.8 kept the production fit and evaluated it on each variant. Δ_EOS is Δ minus its median over the EOSs at the same node. Stars at one node of different EOSs sit at different (C, Ī, χ), so a resolution-dependent change of the relation itself, a smooth function of the inputs, is counted as EOS-dependent.
- **What the refit does.** `resolution_check` now also refits every relation in every run on the 20 check EOSs (`refit`). It uses the same stars and degree, and reports:
  - the in-sample robust σ in each run;
  - the difference, with a paired bootstrap over EOSs;
  - for the resolution sequence, the scatter extrapolated for an error that adds in quadrature and converges at second order: s∞² = s₁₅₁² − (s₁₅₁² − s_v²)/(1 − (151/v)⁴).
- **The fit does not absorb errors.** At 151 × 301 the in-sample refit reproduces the population fit's scatter on these EOSs: 0.0107 / 0.0107 % for P023 (pQCD), 0.0030 / 0.0030 % with Q̄. So it does not absorb an EOS's own errors.
- **Toy test** (`test_resolution_check_refit_absorbs_…`). W/M is multiplied by 1 + 2 × 10⁻³ ln Ī in every EOS. The fixed fit sees an EOS-dependent change of 2.9 × 10⁻⁴; the refit sees 1 × 10⁻⁷. A 0.1 % offset in every other EOS is seen by both methods.
- **Out-of-fold refits.** The report also has them: 4 folds by EOS, each EOS scored by a fit to the other 15. They only check the level. A fit to 15 EOSs is poorly constrained off their sheets in input space, and its scatter moves as much with the 3000-row tables as with 101 × 201.

**Results** (degree 8, or as given; u ≥ 0.45; robust σ in %; pQCD / EOS/106):

| relation | scatter at 151 × 301 (population fit, these EOSs) | fixed fit: EOS-dependent change 151 → 201 (share), extrapolated scatter | refit: change of the scatter 151 → 201, 151 → 101 | **refit: extrapolated, from 201 / from 101** |
|---|---|---|---|---|
| R_pc(C, σ), degree 12 | 0.812 / 0.499 | 0.0019 (0.2 %), 0.811 / 0.0012, 0.499 | +0.002, −0.001 / 0.000, −0.001 | ≈ production |
| **R_pc(C, Ī, χ)** = (χ, C, σ) = (Ī, C, σ) (P023) | 0.0107 / 0.0078 | 0.0018 (16 %), 0.0124 / 0.0012 (15 %), 0.0094 | −0.0002 ± 0.0001, +0.0007 ± 0.0002 / −0.0000 ± 0.0001, +0.0006 ± 0.0001 | **0.0105 / 0.0105; 0.0062 / 0.0061** (in-sample 0.0107; 0.0062) |
| R_pc(χ, C, Q̄) | 0.0112 / 0.0120 | 0.0024 (21 %), 0.0137 / 0.0019 (16 %), 0.0130 | +0.0001, +0.0014 / −0.0001, +0.0009 | 0.0110 / 0.0105; 0.0094 / 0.0094 (0.0109; 0.0096) |
| R_pc(χ, Q̄, σ) | 0.0141 / 0.0119 | 0.0013 (10 %), 0.0162 / 0.0008 (7 %), 0.0128 | −0.0000, +0.0004 / −0.0000, +0.0004 | 0.0155 / 0.0154; 0.0089 / 0.0088 (0.0155; 0.0090) |
| **R_pc(χ, C, Q̄, σ)**, degree 6 | 0.0030 / 0.0021 | 0.0022 (75 %), 0.0063 / 0.0016 (76 %), 0.0045 | −0.0001 ± 0.0001, +0.0010 ± 0.0001 / −0.0001 ± 0.0000, +0.0011 ± 0.0001 | **0.0029 / 0.0027; 0.0016 / 0.0013** (0.0030; 0.0017) |
| R_pc(C, Ī, χ, W/M) (W/M is not measurable) | 0.0012 / 0.0007 | 0.0017 (138 %), 0.0040 / 0.0012 (179 %), 0.0028 | −0.0001, +0.0013 / −0.0001, +0.0013 | 0.0009 / 0.0000; 0.0004 / 0.0000: inconsistent |
| R_pc(R_p/R_e, C), the conversion | 0.0527 / 0.0371 | 0.0006 (1 %), 0.0524 / 0.0004 (1 %), 0.0371 | −0.0002, +0.0004 / −0.0001, +0.0003 | ≈ production |
| R_p/R_e(C, Ī, T/W), reference | 0.0140 / 0.0119 | 0.0024 (17 %), 0.0156 / 0.0017 (14 %), 0.0133 | −0.0002, +0.0008 / −0.0000, +0.0005 | 0.0138 / 0.0138; 0.0105 / 0.0104 (0.0141; 0.0105) |

- **The three-input R_pc relations are EOS scatter, both ways.**
  - At 201 × 401 each scatters as at 151 × 301. The difference for P023 is −0.0002 ± 0.0001 % (pQCD) and −0.0000 ± 0.0001 % (EOS/106).
  - At 101 × 201 they are 3–13 % wider. So the errors do scale with resolution, and they are already small at 151 × 301.
  - Extrapolated, the scatter is converged at 151 × 301 to 2 %: 0.0105 % in pQCD, 0.0061–0.0062 % in EOS/106, from both sides of the sequence.
  - The fixed fit puts the converged value at most 16–20 % higher (0.0124 / 0.0094 %). That is an upper bound, since it also counts the relation's own smooth shift.
  - p99 and max do not move with resolution in either method.
  - So the catalog's P023 (best fit 0.009 % pQCD, 0.006 % EOS/106) is an EOS scatter.
- **The four-input R_pc(χ, C, Q̄, σ) is an EOS scatter too.**
  - At 201 × 401 its scatter is unchanged (−0.0001 %). At 101 × 201 it is wider by a third (pQCD) to two thirds (EOS/106).
  - Extrapolated: 0.0027–0.0029 % in pQCD and 0.0013–0.0016 % in EOS/106. The two sides of the sequence agree to 0.0003 %.
  - So the engine's 0.0027 % (pQCD) and 0.0019 % (EOS/106, 100 test EOSs) stand. RNS's share is ≲ 10 % (pQCD) and ≲ 25 % (EOS/106).
  - The fixed fit's 0.006 / 0.0045 % is an upper bound.
- **R_pc(C, Ī, χ, W/M) is not resolved.**
  - 201 × 401 leaves it unchanged, but 101 × 201 more than doubles it. That is faster growth than a second-order error in quadrature allows on top of 0.0010 / 0.0005 %, so the two extrapolations disagree (0.0009 against 0).
  - What the data support is < 0.004 %, the fixed-fit bound. It is not a relation with measurable inputs anyway.
- **Table density** (1500 → 3000 rows, pQCD):
  - Nothing changes in 19 of 20 EOSs: ≤ 0.001 % in R_pc(C, Ī, χ).
  - In pqcd_v2 SMP00417 (M_TOV = 2.86), the lightest stars (x ≈ 0.30) move by up to 1 × 10⁻⁴ in M, R_e, Ī and Q̄. R_pc itself moves by ≤ 3 × 10⁻⁵. The R_pc residuals of these stars move by up to 0.016 % (P023) and 0.095 % (R_pc(C, σ)).
  - That is the 0.013 % Δ_EOS p99 of the d3000 run, and +0.0002 / +0.0003 % in the refitted scatter (three / four inputs).
- **Absolute level.**
  - Every R_pc relation moves by +0.009 to +0.012 % from 151 to 201 and by −0.022 to −0.030 % from 151 to 101. The ratio is 2.4–2.5 (second order: 2.84).
  - Extrapolated, converged stars lie +0.02 % above a fit to 151 × 301 data: P023 +0.022 % from 201 and +0.019 % from 101; EOS/106 +0.023 % and +0.020 %.
  - The shift comes mostly through the inputs. From 151 to 201, M changes by 1.3 × 10⁻⁴ (median); R_pc changes by 3–9 × 10⁻⁵.
  - Universality is not affected. Formulas fitted at 151 × 301 predict R_pc ≈ 0.02 % low: half the short formula's robust error (0.041 %), twice the best fit's scatter. This is the same pattern as R_p/R_e in §20.5 and §20.8.
- **What this means for §20.2–§20.8.**
  - The RNS shares and converged scatters there come from the fixed fit, so they are upper bounds.
  - R_p/R_e(C, Ī, T/W) refitted: 0.0141 → 0.0139 % at 201 × 401, extrapolated 0.0138 % (pQCD); §20.5 had 0.0156 / 0.0153 %. EOS/106: 0.0105 % at both resolutions.
  - §20.5's statement that the scatter below u = 0.7 is at RNS's precision, and §20.8's statement that R_p/R_e(C, Ī, χ, W/M) is, were not refitted.
  - Done in §25.3 (2026-11-29), with a third method and by u band: both statements were the fixed fit's, and both relations are EOS scatter.

**Status of R_pc(C, Ī, χ) = P023 (triple check).**
- **Check 1, model-free:** passed in both populations (§25.1).
- **Check 2, second sample and resolution:** passed. The pQCD formula holds on EOS/106 with an offset of +0.008–0.009 %, about its own scatter, like r_p/r_e(C, Ī, χ) in §20.8. The scatter is the EOS in both populations, converged at 151 × 301 to 2 % (refit; the fixed fit's bound is 20 %).
- **Check 3, latent:** open. The production decoders were trained before frames carried R_pc (schema 4). A decoder with R_pc and C_TOV as channels is needed, which is a GPU job.

**R_pc(χ, C, Q̄, σ):** check 1 passed (engine, both populations); check 2 passed for resolution and for pqcd_v1 ↔ pqcd_v2 (0.003 / 0.002 %). Check 3 is open, as above.

### 25.3 The earlier resolution checks redone without the fixed fit (2026-11-29)

§25.2 showed that the fixed fit counts a relation's own smooth shift with resolution as EOS-dependent. The checks of §20.2 (Q̄ relations), §20.5 (R_p/R_e(C, Ī, T/W)) and §20.8 (the sharper shape relations) were redone with two methods that do not (`slurm/iboga_refit_rerun.sh`, one iboga node, 10–14 min; reports in `reports/phase7/round3/refit_rerun/`).

**Runs.**
- **Same inputs as before.** Production frames, the 101 × 201, 201 × 401 and 3000-row runs, aux files and relation lists of the three sections. The fixed-fit tables come out as reported: §20.5 and §20.8 to the last digit, §20.2 (first run on Goethe) to 3 × 10⁻⁴ relative.
- **New for EOS/106.** The quadrupole-fixed production frames (§20.10) against the 101 × 201 and 201 × 401 runs of the same 20 check EOSs (§25.2). This gives EOS/106 both sides of the sequence (§20.5 and §20.8 had 201 × 401 only), and the first resolution check of the Q̄ relations outside pQCD. At 201 × 401 the old and new EOS/106 runs give identical numbers for every relation without Q̄.

**Three methods** (robust σ in %, u ≥ 0.45):
1. **Fixed fit** (§20.2–§20.8). The production fit is kept; Δ_EOS is Δ minus its median over the EOSs at the node. It counts the relation's smooth shift as EOS-dependent, so it is an upper bound.
2. **Refit** (§25.2). Each run is refitted in sample on the 20 check EOSs.
   - **New caveat.** For P023 the in-sample scatter equals the population fit's (ratio 1.00, §25.2). For many relations here it does not: 0.76 for the Q̄ relations at degree 10, 0.69–0.75 for R_p/R_e(C, Ī, χ, W/M) at degree 8, 0.70–0.89 for most relations in EOS/106.
   - With 20 EOSs a high-degree refit absorbs part of the EOS scatter, and could absorb part of an EOS-dependent numerical change too. Its numbers are in-sample values, below the population's.
3. **Smooth correction** (new, `smooth_corrected`). The population fit and its residuals r_prod are kept.
   - Only a polynomial g of degree d in the inputs, fitted to Δ on these EOSs, is removed from Δ (d = 0 removes the common offset). Δ' = Δ − g.
   - The scatter at the variant is robust(r_prod + Δ'). It is extrapolated in quadrature at second order as in the refit, with a paired bootstrap over EOSs.
   - Reported for d = 0, 1, 2, 4, 6 and the relation's degree. Where Δ' stops falling with d, the smooth shift is removed and the rest is EOS-dependent. For most relations Δ' levels off by d = 4. For the Q̄ relations it keeps falling slowly (χ(Ī, T/W, Q̄): 0.0037 → 0.0021 % from d = 4 to 10).
   - Toy test (`test_resolution_check_smooth_correction_…`): a change ∝ ln Ī vanishes at d = 1 (below 5 % of the fixed fit's Δ_EOS); a 0.1 % offset in every other EOS survives at every d.
- Both new methods also report u < 0.7 and u ≥ 0.7 separately (same global fit; test `…_refit_by_spin_band`).

**Results**, extrapolated to infinite resolution from 201 / from 101. The refit is in sample: production value → extrapolated. The smooth correction uses d ≥ 4 and is on the population's scale.

| relation | population fit, these 20 EOSs | fixed fit | refit, in sample | smooth correction | verdict |
|---|---|---|---|---|---|
| **R_p/R_e(C, Ī, T/W)** (§20.5), pQCD | 0.0140 | 0.0156 / 0.0152 | 0.0141 → 0.0138 / 0.0138 | 0.0136–0.0137 / 0.0137–0.0138 | EOS; RNS ≤ 3 % of σ |
| EOS/106 | 0.0119 | 0.0133 / 0.0131 | 0.0105 → 0.0105 / 0.0104 | 0.0119–0.0121 / 0.0118 | EOS; ≤ 1 % |
| u < 0.7, pQCD | 0.0064 | Δ_EOS 0.0024 (§20.5: "at RNS's precision") | 0.0069 → 0.0061 / 0.0066 | 0.0056–0.0060 / 0.0057–0.0059 | EOS; RNS 4–13 % of σ |
| u < 0.7, EOS/106 | 0.0057 | Δ_EOS 0.0017 | 0.0054 → 0.0053 / 0.0051 | 0.0056–0.0057 / 0.0054–0.0055 | EOS; ≤ 5 % |
| **r_p/r_e(C, Ī, χ)** (§20.8), pQCD | 0.0110 | 0.0127 / 0.0123 | 0.0109 → 0.0106 / 0.0108 | 0.0108–0.0110 / 0.0108 | EOS; ≤ 3 % |
| EOS/106 | 0.0082 | 0.0095 / 0.0095 | 0.0063 → 0.0061 / 0.0061 | 0.0080–0.0081 / 0.0080–0.0081 | EOS; ≤ 3 % |
| **R_p/R_e(C, Ī, χ, W/M)**, degree 8 (§20.8), pQCD | 0.0074 | 0.0096 / 0.0094 | 0.0056 → 0.0051 / 0.0052 | 0.0067–0.0069 / 0.0071–0.0072 | EOS; RNS 3–9 % of σ |
| EOS/106 | 0.0042 | 0.0066 / 0.0064 | 0.0029 → 0.0028 / 0.0027 | 0.0041–0.0042 / 0.0039–0.0040 | EOS; ≤ 7 % |
| the same, degree 6, pQCD / EOS/106 | 0.0084 / 0.0048 | 0.0100 / 0.0072 (from 201) | 0.0073 → 0.0070 / 0.0070; 0.0040 → 0.0038 / 0.0038 | 0.0078 / 0.0081; 0.0046–0.0047 / 0.0045–0.0046 | EOS |
| **χ(Ī, T/W, Q̄)** (§20.2), pQCD | 0.0200 | 0.0246 / 0.0250 | 0.0152 → 0.0134 / 0.0140 | 0.0185–0.0201 / 0.0182–0.0186 | EOS; RNS ≤ 22 % of the variance |
| EOS/106 (first check) | 0.0136 | 0.0169 / 0.0198 | 0.0115 → 0.0107 / 0.0110 | 0.0131–0.0141 / 0.0123–0.0129 | EOS; ≤ 18 % of the variance |
| u < 0.7 / u ≥ 0.7, pQCD | 0.0180 / 0.0209 | — | 0.0141 → 0.0094 / 0.0105; 0.0158 → 0.0155 / 0.0153 | 0.0140–0.0170 / 0.0141–0.0142; 0.0209–0.0219 / 0.0203–0.0204 | u ≥ 0.7: EOS; u < 0.7: RNS 6–33 % of σ |
| W/M(Ī, χ, Q̄), pQCD / EOS/106 | 0.0320 / 0.0223 | 0.0394 / 0.0399; 0.0279 / 0.0322 | 0.0247 → 0.0213 / 0.0224; 0.0183 → 0.0167 / 0.0173 | 0.029–0.033 / 0.029–0.030; 0.021–0.023 / 0.020–0.021 | EOS |
| Ī(χ, T/W, Q̄), pQCD / EOS/106 | 0.0331 / 0.0220 | 0.0400 / 0.0409; 0.0259 / 0.0304 | 0.0250 → 0.0219 / 0.0224; 0.0167 → 0.0151 / 0.0156 | 0.031–0.032 / 0.031; 0.020–0.022 / 0.021 | EOS |

- **R_p/R_e(C, Ī, T/W) is EOS scatter at every spin.** Converged: 0.0136–0.0138 % (pQCD) and 0.0118–0.0121 % (EOS/106), against 0.0140 / 0.0119 % at 151 × 301. §20.5's fixed-fit 0.0156 % was an overestimate.
  - **Correction to §20.5.** Below u = 0.7 the 0.006 % is not at RNS's precision. RNS adds 4–13 % to it in pQCD (converged 0.0056–0.0060 %), and ≤ 5 % in EOS/106. The "30–40 %" there was the fixed fit's smooth shift.
- **r_p/r_e(C, Ī, χ) is EOS scatter.** Converged to ≤ 3 %. §20.8's extrapolated 0.012–0.013 % was the fixed fit.
- **R_p/R_e(C, Ī, χ, W/M) is EOS scatter, not RNS.**
  - **Correction to §20.8.** It said the production error is three quarters of the scatter and quoted "< 0.01 %". Both methods put RNS at 3–9 % of σ in pQCD, ≤ 7 % in EOS/106, at both degrees and from both sides of the sequence. The two spin bands agree: pQCD u < 0.7 0.0042 → 0.0035–0.0039 %, u ≥ 0.7 0.0096 → 0.0087–0.0094 %.
  - So its own-family scatters of §20.8 (0.005 % EOS/106, 0.006 % pQCD) are EOS scatters at 151 × 301.
  - This differs from R_pc(C, Ī, χ, W/M) (§25.2, unresolved), which is 5–6× tighter.
- **The Q̄ four-observable relations are EOS scatter, with RNS a minor part.**
  - χ(Ī, T/W, Q̄) converges to 0.018–0.020 % (pQCD) against 0.020 % at 151 × 301. §20.2 had 0.018–0.021 % and ≤ 17 % of the variance, so it stands.
  - The refit's in-sample ratio (0.88–0.92) gives the same, 0.018 %.
  - The numerical part sits at u < 0.7, where Q̄ has RNS's radial-quadrature noise (Something_with_rns VERIFICATION.md §4). It is 6–33 % of σ there and ≤ 3 % at u ≥ 0.7, as in §20.2 (36 % against 14 % with the fixed fit).
  - **In EOS/106, its first resolution check:** 0.0123–0.0141 %, against 0.0136 % at 151 × 301. RNS's share of the variance is ≤ 18 %, so the Q̄ relations are also EOS scatter outside pQCD.
- **Unchanged in every method and both populations:** the triples and I–Q (χ(Ī, T/W), W/M(Ī, χ), Ī(Q̄, χ), χ(T/W, Q̄); ≤ 0.5 %), the M₀/M relations (≤ 2 %), R_p/R_e(C, Q̄, T/W) (≤ 5 %) and R_p/R_e(C, T/W) (≤ 0.5 %).
- **The (W/M)/Q̄ closed forms** (§20.3) change by ≤ 5 %, within their fit floor.
- **Table density** (3000 rows): every refit difference is ≤ 0.0007 % (≤ 3 %).
- **The absolute level is unchanged.** The common change is a median, the same in every method: +0.009 to +0.013 % from 151 to 201 for the shape relations, +0.010 to +0.018 % for the Q̄ relations. Fits at 151 × 301 stay 0.02–0.03 % low.
- **The fixed fit's numbers in §20.2–§20.8 are upper bounds.** They overstate the converged scatter by 10–20 % for the three-input shape relations, 20–60 % for the Q̄ relations and 30–70 % for R_p/R_e(C, Ī, χ, W/M). The triples are unaffected.

**The R_pc relations of §25.2 with the smooth correction** (`slurm/iboga_rpc_rescheck.sh` rerun, 6 min, `reports/phase7/round3/rpc_resolution_m3/`). The fixed-fit tables are identical to §25.2. Converged from 201 / from 101, d ≥ 4, in %; pQCD; EOS/106:

| relation | population fit, these 20 EOSs | smooth correction | refit (§25.2), in sample |
|---|---|---|---|
| **R_pc(C, Ī, χ)** (P023) | 0.0107; 0.0078 | 0.0104–0.0105 / 0.0105–0.0106; 0.0076–0.0077 / 0.0075–0.0076 | 0.0107 → 0.0105 / 0.0105; 0.0062 → 0.0062 / 0.0061 |
| R_pc(χ, C, Q̄) | 0.0112; 0.0120 | 0.0112–0.0114 / 0.0108–0.0109; 0.0117 / 0.0116–0.0117 | 0.0109 → 0.0110 / 0.0105; 0.0096 → 0.0094 / 0.0094 |
| R_pc(χ, Q̄, σ) | 0.0141; 0.0119 | 0.0143–0.0144 / 0.0141; 0.0118–0.0120 / 0.0118 | 0.0155 → 0.0155 / 0.0154; 0.0090 → 0.0089 / 0.0088 |
| **R_pc(χ, C, Q̄, σ)**, degree 6 | 0.0030; 0.0021 | 0.0029 / 0.0026–0.0027; 0.0019 / 0.0017 | 0.0030 → 0.0029 / 0.0027; 0.0017 → 0.0016 / 0.0013 |
| R_pc(C, Ī, χ, W/M) | 0.0012; 0.0007 | 0.0011–0.0012 / 0.0004–0.0005; 0.0005–0.0006 / 0.0000 | inconsistent (§25.2) |
| R_pc(C, σ), R_pc(R_p/R_e, C) | 0.811, 0.053; 0.499, 0.037 | unchanged (≤ 0.2 %) | unchanged |

- **P023 is EOS scatter by all three methods.** Both new methods put RNS at ≤ 4 % of σ, from both sides of the sequence: converged 0.0104–0.0106 % (pQCD), 0.0075–0.0077 % (EOS/106, population scale). Only the fixed fit, the known upper bound, puts it 16–20 % higher.
- **The four-input R_pc(χ, C, Q̄, σ) is EOS scatter as well.** RNS is 3–13 % of σ in pQCD and 6–24 % in EOS/106 (§25.2: ≲ 25 %).
- **R_pc(C, Ī, χ, W/M) stays unresolved.** From 201 the smooth correction leaves it at production (0.0011–0.0012 %); from 101 it drops to 0.0004 %. The coarse side is not in the second-order regime for a relation this tight, so quote < 0.004 % as before.

**Status (triple check).**
- **R_p/R_e(C, Ī, T/W):** unchanged, checks 1–3 passed (§20.5, §20.6). The resolution part of check 2 now also holds below u = 0.7.
- **r_p/r_e(C, Ī, χ):** checks 1 and 2 passed. Check 3 is still not possible: r_p/r_e is not a frame channel.
- **R_p/R_e(C, Ī, χ, W/M):** check 2 is now passed for resolution as well as for family transfer. Its 0.005–0.006 % is an EOS scatter, no longer only "< 0.01 %". Check 3 has not been run (five observables).
- **χ(Ī, T/W, Q̄):** the resolution part of check 2 now holds in both populations (§20.2 had pQCD only). The family transfer was passed in §20.10.
- **R_pc(C, Ī, χ) = P023:** check 2 (resolution) is now confirmed by three methods. Check 3 (latent) is still open; it needs a decoder with R_pc and C_TOV as channels. *(Done 2026-12-24, §26: passed down to the decoder floor.)*

## 26. Check 3 for P023: R_pc(C, Ī, χ) in the latent (2026-12-24)

P023 is R_pc(C, Ī, χ), the same relation as R_pc(χ, C, σ) and R_pc(Ī, C, σ), since σ = χ²/(Ī²C³). Checks 1 and 2 were passed in §25.1–25.3. Check 3 needed decoders with R_pc and C_TOV as output channels.

**Set-up** (`slurm/iota_cpu_train.sh`, `configs/phase6_cpu.yaml`; reports in `reports/phase7/round3/rpc_latent/`).
- **Frames:** the R_pc frames of §20.10 / §25.1 with C_TOV appended as in §20.6 (12 channels; pQCD 2000 EOSs, EOS/106 1000). All other channels, the split and the masks are identical to the originals.
- **Decoders:** the settings of §20.6, nothing tuned: z = 16, 400 epochs, seeds 0–2 per population, test codes with four restarts, u ≥ 0.45.
- **Trained on CPUs:** Goethe is closed until 2027-01-05. Per run on 20 cores of one iboga node: training 2 h 05 min (EOS/106) and 4 h 25 min (pQCD), code fits and latent score 3 h 05 min and 6 h 10 min. Two changes made this possible, both with tests against the old path: the FiLM factors are computed once per code instead of once per pixel, and the code fits run as one EOS per single-threaded process.
- **Parallel against serial code fits on the trained decoders** (`scripts/check_parallel_code_fits.py`; seed 0 of each population, 8 test EOSs, 1000 steps, five starts; serial = all EOSs in one batch). The final errors agree to 1.3 × 10⁻⁶ relative. EOS by EOS the codes differ by ≤ 1.7 × 10⁻⁴ (rms size 0.38–0.49) and the predictions by ≤ 0.5 % of the decoder's own error. Which start wins can differ, since several starts reach the same code.
- **Not blind for P023:** its fits were known before these decoders existed.

**Decoder quality first** (`decoder_check`, the check of §21.7).
- **Test stars:** the robust error is 0.004 % in R_pc, 0.013–0.022 % in C, 0.033–0.043 % in Ī and 0.008 % in χ, for all six decoders. Refitted codes of training EOSs reach the error of the learned codes (5.1–5.2 against 4.9–5.1 × 10⁻⁷ on pQCD), so the code fits are not a limit.
- **EOS/106:** all three decoders have the RNS stars' spread at fixed (x, u) within 20 %, no flag.
- **pQCD: seed 0 agrees with RNS, seeds 1 and 2 are too steep.** Median ratio to the RNS spread, seeds 0 / 1 / 2: R_pc 0.98 / 1.12 / 1.15, C 1.00 / 1.05 / 1.05, Ī 0.99 / 1.03 / 1.04, χ 0.99 / 1.23 / 1.29, T/W 0.99 / 1.28 / 1.34, R 1.21 / 1.65 / 1.61.
- **The check itself had a gap.** It compared decoders only with each other, so with two of three off it flagged seed 0, the good one. It now also lists every ratio more than 20 % from 1 (`off_rns`, with a test).
- **Consequence:** on pQCD, seed 0 is the one to quote. Seeds 1 and 2 give the same result for P023, so nothing below depends on this choice.

**P023** (seeds 0 / 1 / 2; `summary.md`):

| | pQCD | EOS/106 |
|---|---|---|
| latent scatter, % | 0.036 / 0.033 / 0.033 | 0.024 / 0.022 / 0.023 |
| fit on the RNS stars, degree 8, % | 0.0093 | 0.0061 |
| rank among the 210 sets of four: latent | 6 / 8 / 10 | 2 / 1 / 1 |
| rank: fits | 1 | 1 |
| gain over its best three-member subset: latent | 22 / 25 / 25× | 25 / 28 / 25× |
| gain: fits | 71× | 87× |
| neighbour R_pc(χ, C, Q̄): latent; fit, % | 0.038 / 0.036 / 0.034; 0.011 | 0.026 / 0.023 / 0.024; 0.010 |

**All 210 sets** (definitions of §20.6; the script reproduces that section's numbers from its reports):

| | pQCD | EOS/106 |
|---|---|---|
| rank correlation of latent and fit, all pairs | 0.973–0.975 | 0.976 |
| the same, only relations measured below 0.1 % (149 / 174) | 0.82–0.83 | 0.88–0.89 |
| latent / measured below 0.1 % | 1.8–2.2 | 1.7 |
| the latent's 10 tightest sets among the 15 tightest measured | 8 | 8 |
| the 20 tightest measured sets inside the latent's 20 tightest | 17–18 | 16–17 |
| R_p/R_e(C, Ī, T/W) latent, % (§20.6, trained on Goethe) | 0.041–0.045 (0.042–0.047) | 0.030–0.033 (0.031–0.033) |

**Sets that had no pQCD fit.** 80 of the 84 sets with R_pc had never been fitted on pQCD, and the fits were run only after the latent scores were written. They had been fitted on EOS/106 (engine run of 2026-11-21, §23), so the fair baseline is to use the EOS/106 order as the prediction for pQCD:

| predictor of the pQCD fits | rank correlation, 80 sets | below 0.1 % (40 sets) | of the 10 tightest |
|---|---|---|---|
| latent, seeds 0 / 1 / 2 | 0.954 / 0.952 / 0.955 | 0.66 / 0.63 / 0.65 | 7 / 8 / 8 |
| the EOS/106 fits | **0.992** | **0.94** | 8 |

- The latent named the three tightest of them in the right order in all three seeds: M₀/M(T/W, Q̄, R_pc) 0.0107 %, M₀/M(Ī, T/W, R_pc) 0.0121 %, M₀/M(C, T/W, R_pc) 0.0157 % (latent 0.019–0.026 %). All three need T/W as an input, so they are not QURs one could use with measurements.
- **But the EOS/106 fits predict pQCD better than the latent does.** Once one population is fitted, the latent adds nothing to the ranking in the other. Its use is a first search in a population without fits, and a check that does not share the polynomial fit.

**Reading.**
- **The latent confirms P023 as far as these decoders reach.** Without any fit, it finds R_pc fixed by (C, Ī, χ) to 0.02–0.04 % in both populations, a gain of 22–28× over every three-member subset, among the 10 tightest of 210 sets in all six decoders.
- **It cannot confirm the value.** 0.009 % and 0.006 % lie below the floor of the method (0.02–0.04 %); the latent is 3.6–4.0× above the fits for P023 and 1.7–2.2× for tight relations in general. That P023 is the tightest set is the fits' statement; on pQCD the latent places five to nine sets, all with M₀/M as the dependent, before it.
- **CPU training reproduces the Goethe decoders:** the same rank correlations and the same scatter for R_p/R_e(C, Ī, T/W).

**Status of P023 (triple check): passed.** Check 1, model-free fits in two populations (§20.10, §25.1). Check 2, transfer between the families with an offset of +0.008 % (§25.1) and RNS resolution by three methods (§25.2, §25.3). Check 3, latent, down to the decoder floor (here). What supports the numbers 0.009 % and 0.006 % is checks 1 and 2 alone.

## 27. QURs for observed neutron stars (2026-12-24)

**Question.** How can the QURs be used with observations, and which neutron stars have been measured, how? Literature report: `reports/Measured neutron stars and QUR use.md`; notes with sources in `research_notes/Measured neutron stars and QUR use/`; table `docs/measured_neutron_stars.csv` (`scripts/ns_catalogue.py`): 675 rows, 292 neutron stars, 86 candidates. 141 have a dynamical mass, 49 a radius from X-ray data, 20 a mass, a radius and a spin.

**What observations give.** Mass, radius and spin give C and σ, nothing else. No star has an independent measurement of I, χ or Q; published values came from universal relations or models themselves. So the tight relations of §25 (P023 and those with Ī, Q̄ as inputs) have no data to act on yet, and no measurement tests them.

**Range.** The catalogue formulas are fitted at u ≥ 0.45 (0.15 ≤ σ ≤ 1.02). Observed stars have σ = 0.01–0.04 (NICER pulsars) and 0.03–0.15 (bursters). `src/discovery/slow_spin.py` therefore refits in (C, σ) from u = 0 to σ = 0.25, M ≥ 1 M☉, on both families (fits on iota, jobs 140741 and 140742, 12 s and 8 s; reports in `reports/phase7/round3/slow_spin/`).

**Formulas, pQCD, δ = C/0.2 − 1** (test EOSs: robust σ / 95th percentile, %; tag: both families, offsets below):

    ln(M₀/M) = 0.12453 + 0.14109 δ                                                       [0.36 / 0.96]
    ln Ī     = 2.3029 − 1.5763 δ + 0.88131 δ² − 0.37825 δ³ − 0.25934 σ²                  [2.26 / 4.04]
    ln Q̄     = 1.4321 − 2.0788 δ + 0.46804 δ² − 0.69904 σ + 0.48456 δσ + 4.2622 δ⁴σ      [2.44 / 4.54]
    1 − R_pc = σ (0.64409 − 0.171 δ − 0.22659 δ² − 0.30508 σ + 1.043 δ³σ)                [3.02 / 5.73]
    T/W      = σ (0.21432 + 0.037641 δ − 0.036107 δ² − 0.80232 δ²σ + 1.8793 δ⁵σ + 9.7765 δ⁴σ²)  [4.48 / 8.33]
    χ        = Ī √(σ C³)

The pQCD fit on EOS/106 is off by +0.04 % (M₀/M), +0.8 % (Ī, χ), +1.0 % (Q̄), +1.1 % (1 − R_pc, T/W): below the scatter. M₀ is for RNS's baryon mass, 1.66 × 10⁻²⁴ g.

**Applied to 11 stars, 22 published analyses** (`scripts/observed_stars.py`, `scripts/qur_applications.py`; table `slow_spin/stars/applications.md`). The measurement dominates: I is known to 6–55 % (typically 10–20 %), the relation adds 2.2 %. Different analyses of PSR J0437−4715 give I = 1.36 to 1.84 × 10⁴⁵ g cm². The relation's own error matters only once M and R are known to about 1 %.

**The shape used in pulse-profile modelling.** On both families our stars are flatter than AlGendy & Morsink's (2014) formula by 6–11 % of the flattening for 0.17 ≤ C ≤ 0.275 (3–6 % at C = 0.15); 5–10 % and 3–5 % after the correction of §28; 4–6 % at the measured masses and radii (§29). In the polar radius that is 5–45 m.

- Mauviard et al. (arXiv 2609.00172) refitted that formula for PSR J1614−2230 with another code and 1000 other EOSs: same direction, "a few percent", and a radius larger by about 180 m. This answers part of §20.10's open question: the bias of the published shapes is not special to EOS/106 or to RNS.
- Their formula and ours agree to about 1 % at C = 0.20 and differ by 5–7 % for C = 0.23–0.275 (theirs is rounder). Explained in §§28, 29: they use only 1.94 M☉ stars, and our EOSs with M_TOV < 2.19 M☉ were missing.
- R(θ) between pole and equator and the surface gravity g(θ): §28.

**Links between measurements.** PSR J0737−3039B: if it formed in an electron-capture supernova, M_b = 1.366–1.375 M☉ and M₀/M(C) give R = 11.75 −0.40 +0.44 km; with M_b = 1.360 ± 0.002 M☉ (mass loss) 12.6 ± 0.5 km. PSR J0737−3039A: I to 10 % would give R to ± 0.8 km, I to 3 % to ± 0.3 km.

**The EOS sets.** Both have M_TOV ≥ 2.19 M☉ (medians 2.41 pQCD, 2.39 EOS/106). The revision of PSR J0348+0432 from 2.01 to 1.806 ± 0.037 M☉ (Saffer et al. 2025) does not touch them. EOSs with 2.0 < M_TOV < 2.19 M☉, allowed by PSR J0740+6620 (2.08 ± 0.07 M☉), are not covered.

**Checks.** Test with known functions; the short formulas agree with the full fits to within the scatter; radius and mass values copied by script from the tables; all 333 arXiv numbers exist and belong to the authors named; masses compared with the abstracts wherever those quote one. Not done: posterior samples (M and R are treated as uncorrelated), a resolution study of the slow rows.

## 28. The shape and gravity of the surface (2026-12-24)

*Revised the same day: §29 found an error in the radius of our slow-rotation solver. All fits here were repeated with the corrected solver; the formulas from RNS (2 and 4) did not change, two coefficients of formula 3 changed in the fourth digit. For the formulas with measured inputs use §29.*

**Question.** Why does our flattening differ by 5–7 % from Mauviard et al. (arXiv 2609.00172), and what are R(θ) and g(θ) over the whole surface, as pulse-profile codes need them?

**Definitions.** θ from the rotation axis; R(θ) circumferential-type radius (§20.10), R_e at the equator, R_p at the pole; C = GM/(R_e c²), σ = Ω²R_e³/(GM), δ = C/0.2 − 1, ι = I/(M R_e²) = Ī C², ζ = 10 (ι − 0.35), g₀ = GM/(R_e² √(1 − 2C)). F = 1 − R_p/R_e, E = g_e/g₀ − 1, A = g_p/g₀ − 1.

### The formulas (M ≥ 1 M☉, 0.10 ≤ C ≤ 0.31, σ ≤ 0.25; fitted on 1600 pQCD EOSs)

**1. Pole and equator fix the whole surface** (no free coefficient; tag: both families):

    R(θ)⁻³ = R_e⁻³ sin²θ + R_p⁻³ cos²θ          g(θ)³ = g_e³ sin²θ + g_p³ cos²θ

With exact end points the largest error over θ is 1.0 × 10⁻⁴ of R (median; 1 m) and 1.7 × 10⁻³ of g. For R any other integer exponent is at least 5 times worse; for g the exponent 4 is as good as 3.

**2. From M, R_e and the spin alone** (pQCD fit; flattening 3.1 % / 5.4 % on held-out EOSs, +1.5 % bias on EOS/106; tag: both families, the scatter is the EOS dependence):

    F = σ (0.6459 − 0.183 δ − 0.2615 δ² − 0.4313 σ + 1.277 δ³σ + 0.655 σ²)
    E = σ (−0.5681 + 0.1363 δ − 0.1963 δ² + 0.1827 δ³ − 0.448 σ + 0.6514 σ²)
    A = σ (0.8506 − 0.2284 δ − 0.3542 δ⁴ − 0.03811 σ − 0.5105 δ³σ + 1.817 δ²σ²)

**3. With the moment of inertia, short** (6 numbers, exact Newtonian limit; flattening 1.2 % / 2.6 %, at zero spin ≤ 3 % for every star with C < 0.29, up to 9 % above; tag: both families):

    F = σ D(ι) (1 − 2.418 C)(1 − 0.4211 σ),      D(ι) = (5/2) / [1 + (5/2 − 15ι/4)²]
    E = F − σ (3/2 − 1.023 C − 1.919 C²)
    A = σ (1 − 0.3702 C − 2.044 C²)

At C → 0 these are the Darwin–Radau relation of planetary science and Clairaut's theorem. The limit was not imposed on F in the first trial: a free straight line gave D(ι)(1.0016 − 2.425 C). The second line holds without a spin correction to 1–2.5 % up to σ = 0.25.

**4. With the moment of inertia, precise** (flattening 0.15 % / 0.5 %; tag: both families):

    F = σ D(ι) (0.5314 − 0.4303 δ − 0.2414 σ + 0.2903 δσ + 0.1332 σ² − 0.04754 ζ + 0.01789 ζ²)
    E = σ (−0.6863 − 0.2037 δ − 0.06692 δ² − 0.2324 σ + 0.2158 ζ − 0.07746 ζσ − 0.01221 δζ²)
    A = σ (0.8915 − 0.06087 δ − 0.08827 ζ − 0.03969 δζ)

Largest error over θ, median over the stars; "slow" is σ < 0.1 and 0.18 ≤ C ≤ 0.28, where the published formulas apply (EOS/106 stars, formulas fitted on pQCD):

| formula | flattening: bias, scatter, slow | R(θ), slow (10⁻⁴) | g(θ), slow (10⁻³) |
|---|---|---|---|
| 2, (C, σ) | +0.6 %, 2.6 % | 4.1 | 0.8 |
| 3, short with ι | +0.6 %, 0.8 % | 1.7 | 0.7 |
| 4, precise with ι | +0.1 %, 0.2 % | 0.6 | 0.6 |
| AlGendy & Morsink 2014 | −5.9 %, 2.8 % | 15.6 | 2.8 |
| Mauviard et al. 2026 | −0.6 %, 4.5 % | 9.0 | 1.9 |

**This is P023.** Since χ = Ī √(σC³), a relation in (C, σ, Ī) is one in (C, Ī, χ): formulas 3 and 4 are the slow-spin side of R_pc(C, Ī, χ) (§§20.10, 25.2, 26; found by the search at σ ≥ 0.15, 0.006–0.009 % of R_pc). What §28 adds is its physical origin: P023 is the relativistic Darwin–Radau relation.

**Why ι.** At first order in Ω² the surface is a level surface of the exterior field, which C, Ī and Q̄ determine, and Q̄ follows from Ī. The mass as a third input halves the scatter within a family (3.0 → 1.4 %) but shifts by −2 % and +3 % on the other family; Ī transfers.

**Prior work.** Gao, Shao & Steinhoff (2023, ApJ 954, 16) already tie the axis ratio to Ī and the radius (e/(R_e Ω) as a function of ln Ī, ≤ 1 % in e, i.e. 2 % in the flattening; other coordinates for fast rotation) and name the shape at all latitudes as the next step. AlGendy & Morsink (2014) fit shape and gravity in C and σ. Papigkiotis et al. (2025, arXiv 2501.18544) describe R(θ), its slope and g(θ) with neural networks in C, σ and the eccentricity (or R_p/R_e), so the pole radius must be known (< 0.25 % in R up to mass shedding). New here, as far as two literature searches show: the angular rule, the Darwin–Radau and Clairaut forms with relativistic factors, and the 0.15 % relation at finite spin tested across EOS families. A careful search is needed before claiming this in a paper. Gao et al. find a different relation for bare quark stars; ours is for neutron stars.

### Why Mauviard et al. differ

They fitted one star, 1.94 M☉, with EOSs that may end just above it. Our families all have M_TOV ≥ 2.19 M☉, and §27 used all masses. At C = 0.25 and σ → 0, (1 − R_pc)/σ is:

| stars | value |
|---|---|
| our two families, all masses | 0.577 |
| our two families, 1.94 ± 0.07 M☉ | 0.562 ± 0.010 |
| 1.94 M☉, random EOSs with M_TOV ≥ 1.94 M☉ (below) | 0.539 ± 0.011 |
| Mauviard et al. | 0.545 |

So about half of the difference is the mass of the star and half is the EOSs. (All values from the slow-rotation solver, so free of the static-star error below; the differences to Mauviard et al. are now 4.5 / 5.9 / 5.3 % at C = 0.23 / 0.25 / 0.275.) Our families contain no 1.94 M☉ star with C > 0.27 at all, although PSR J1614−2230 is measured at C = 0.284: there formula 2 rests on heavier stars. The random EOSs are piecewise polytropes with 5 segments above 0.16 fm⁻³, causal, 862 kept of 11,600; the star is solved with our Hartle–Thorne code, without RNS (`tools/flattening_soft_eos.py`). They return Mauviard et al.'s formula to +0.7 % at C = 0.20–0.22, −0.4 % at 0.22–0.24, −0.8 % at 0.24–0.26 and −2 % at 0.26–0.30, with a scatter of 1–2 %. Their code, RNS and our solver therefore agree.

**Consequence: a formula in C and σ alone always contains a choice of EOSs.** On the random EOSs (1.94 M☉ stars, σ → 0; formulas fitted on pQCD), bias and scatter of the flattening by maximum mass:

| formula | M_TOV < 2.0 M☉ (80 EOSs) | 2.0–2.2 M☉ (260) | ≥ 2.2 M☉ (522) |
|---|---|---|---|
| 2, (C, σ) | **+9.0 %**, 2.8 % | **+6.6 %**, 2.8 % | +2.5 %, 2.5 % |
| 3, short with ι | −1.3 %, 0.6 % | −0.1 %, 0.5 % | +0.6 %, 0.3 % |
| 4, precise with ι | +0.5 %, 0.4 % | +0.3 %, 0.3 % | +0.04 %, 0.2 % |

Formulas 3 and 4 hold for EOSs that no fit has seen; the polar gravity A is the weakest part (bias up to 2 %, 3 % for the EOS/106 fit). Formula 2 does not hold for them. Its error of 3 % is valid only for EOSs like ours, with M_TOV ≥ 2.19 M☉.

### Checks

- **RNS option `-S`** (Something_with_rns, PATCHES change 10, tag `rns-surface-verified`): output unchanged without it; the Komar integrals of M and J over the surface return the volume integrals to ≤ 3 × 10⁻⁴ and ≤ 8 × 10⁻⁴; 17 new tests, all 339 pass.
- **Independent slow-rotation solver** (`hartle.py: solve_surface`): exact Newtonian values for an N = 1 polytrope (flattening 15/(2π²) = 0.760, E = −0.740, A = +1.000, to ≤ 2 × 10⁻³); Gao et al.'s published relation to −1.4 ± 1.0 %.
- **RNS's error at slow rotation.** Its general solver gives a static star that is not quite spherical: the pole is 0.5–5 × 10⁻⁴ too low (median 1.8 × 10⁻⁴), 2 % of the flattening at σ = 0.015. The same static star is now computed next to every sequence and subtracted. R_pc in the older data (column 37, §§20–27) contains this error; §27's pQCD formula is 0.9–1.4 % too high at σ = 0.01–0.02 and 0.3–0.7 % at σ = 0.04–0.1 on its own family, below its scatter of 3 %.
- **Formula 4 four ways:** pQCD → EOS/106 (+0.04 % bias, 0.15 % scatter) and EOS/106 → pQCD (−0.01 %, 0.12 %); the slow-rotation solver at zero spin, all 3000 EOSs (bias ≤ 0.12 %, scatter 0.24 %); 201×401 against 151×301 (+0.1 %, 0.07 %); random EOSs of a third kind at zero spin (above; +0.04 to +0.3 %, 0.2–0.3 %).
- Data: 3000 EOSs × 12 central densities × 12 axis ratios = 432,000 models, no failure (`tools/surface_run.py`; iota `rns_grid/surface/{pqcd1,pqcd2,eos106}.h5`). Fits: `src/discovery/surface_shape.py`, test `tests/test_surface_shape.py`; results `reports/phase7/round3/surface/`.

### For the observed stars

See §29, which replaces the first version of this table. The equatorial gravity of these stars is lower than g₀ by 0.5–3 %, the polar gravity higher by 1–4 %.

**For a pulse-profile code** that samples an EOS, Ī is known at every step, and formula 4 with the angular rule replaces the published shapes at 0.2 % of the flattening. Without an EOS, use the formulas of §29.

Figure: `surface/surface_shape.png` (left: flattening against C; right: the same divided by D(ι)).

**Open.** Codes form the tilt of the surface normal as (1 − 2M/R)^(−1/2) d ln R/dθ. Against RNS's radial direction the tilt is smaller by 5 % (C = 0.12) to 20 % (C = 0.28), 0.1–0.5° for observed spins. Part of this is the choice of coordinates, since the star's quadrupole also bends the rays; only a ray-tracing comparison can say what it does to a pulse profile.

## 29. EOSs with a maximum mass of 2.0–2.2 M☉ (2026-12-24)

**Question.** §28 left a gap: our families start at M_TOV = 2.2 M☉, but J0740+6620 (2.08 ± 0.07 M☉) allows less, and the (C, σ) formula fails there. What do the missing EOSs change?

**Answer.** The gap was our own cut, not physics. With 1421 new EOSs the (C, σ) formula holds down to M_TOV = 2.0 M☉, but only as an average: it is +2.4 % off below 2.2 M☉ and −1.5 % above. The mass, which is measured anyway, removes most of this. Mauviard et al. agree with our 1.94 M☉ stars to 0.1 % on average.

### The new EOSs

The sampler's `--mtov-min 2.2` had dropped them; the candidate pools of `pqcd_v1` and `pqcd_v2` still held them. A new option `--mtov-max` (EOSsampler branch `mtov-window`, 7938a27) selects 2.0 ≤ M_TOV < 2.2: `pqcd_v1_low` (729 EOSs) and `pqcd_v2_low` (903), same sampler, same cuts. For the fits only the part of each pool that the old family had used is taken (709 + 712), so old and new EOSs have the weights of the prior. All are causal, match pQCD, pass the table checks, are in none of the old families, and have a single stable branch (no twin stars).

| medians | M_TOV (M☉) | R at 1.4 M☉ (km) | Λ at 1.4 M☉ | central density at M_TOV (n_sat) |
|---|---|---|---|---|
| v1: new / old | 2.09 / 2.41 | 13.2 / 13.8 | 697 / 961 | 5.3 / 4.1 |
| v2: new / old | 2.10 / 2.41 | 13.0 / 13.6 | 630 / 914 | 5.3 / 4.2 |

Surfaces as in §28: 709 + 712 EOSs × 144 stars, no failure.

### The formulas (M_TOV ≥ 2.0 M☉, M ≥ 1 M☉, σ ≤ 0.25; m = M/M☉ − 1.6; other symbols as in §28)

**1. From C and σ** (tag: both families; the scatter is the EOS dependence):

    F = σ (0.6354 − 0.1938 δ − 0.2392 δ² − 0.4557 σ + 1.502 δ³σ + 0.8145 σ²)
    E = σ (−0.5782 + 0.1232 δ − 0.1724 δ² + 0.2342 δ³ − 0.4831 σ + 0.8567 σ²)
    A = σ (0.8547 − 0.2215 δ − 0.4149 δ⁴ − 0.03613 σ − 0.5925 δ³σ + 1.949 δ²σ²)

**2. From C, σ and the mass** (tag: **pQCD**; EOS/106 is shifted by −2 %):

    F = σ (0.5955 − 0.411 δ + 0.1676 δ² − 0.3768 σ + 0.1865 δσ + 0.2903 δ²σ + 0.7897 δ³σ + 0.1442 m − 0.1964 δm)
    E = σ (−0.6242 − 0.07904 δ + 0.4008 δ² − 0.4074 σ + 0.1571 m − 0.2858 δm + 0.04667 δm²)
    A = σ (0.8674 − 0.1442 δ − 0.2244 δ² + 0.442 σ² + 0.9703 δσ² − 0.04835 m + 0.08014 δm − 0.1816 mσ)

**3. With the moment of inertia** the formulas of §28 stay valid: fitted without the new EOSs, formula 4 predicts them to −0.05 % (bias) and 0.15 % (scatter), the short formula 3 to −0.6 % and 1.0 %.

Error of the flattening (bias, scatter):

| formula | held-out pQCD | M_TOV 2.0–2.2 | M_TOV ≥ 2.2 | EOS/106 | random EOSs, 1.94 M☉: M_TOV 2.0–2.2 / ≥ 2.2 |
|---|---|---|---|---|---|
| §28, (C, σ), before | – | +3.8 %, 3.1 % | −0.1 %, 3.1 % | +1.5 %, 2.6 % | +6.6 % / +2.5 % |
| 1, (C, σ) | +0.2 %, 3.6 % | +2.4 %, 2.6 % | −1.5 %, 3.1 % | 0.0 %, 2.9 % | +4.5 % / +0.7 % |
| 2, (C, σ, M) | +0.1 %, 1.5 % | +0.5 %, 1.4 % | −0.2 %, 1.5 % | −2.1 %, 1.7 % | −0.6 % / −0.8 % |
| §28 formula 4, refitted, with ι | 0.0 %, 0.1 % | 0.0 %, 0.1 % | 0.0 %, 0.1 % | +0.1 %, 0.1 % | +0.3 % / 0.0 % |

A refit in C and σ only divides the error between soft and stiff EOSs. The error of formula 1 runs from +3.4 % at M_TOV = 2.05 M☉ to −5 % at 2.95 M☉, that of formula 2 from +0.5 to −2 %, with ι from 0 to −0.4 % (figure, right).

**Formula 2 is a pQCD formula.** Three tests agree on the shift: pQCD → EOS/106 with RNS (−2.1 %), the same with the slow-rotation solver (−2.4 %), and the reverse, EOS/106 → pQCD (+0.7 to +2.5 % on the four sets). At fixed M and C the two families have different moments of inertia, and the flattening follows those.

### Mauviard et al. again

(1 − R_pc)/σ at σ → 0 for stars of 1.94 ± 0.07 M☉ (number of stars in brackets):

| C | new, 2.0–2.2 | old, ≥ 2.2 | all pQCD | EOS/106 | Mauviard et al. |
|---|---|---|---|---|---|
| 0.20 | 0.635 (348) | 0.651 (1023) | 0.647 | 0.642 | 0.639 |
| 0.23 | 0.575 (737) | 0.591 (202) | 0.578 | 0.598 | 0.582 |
| 0.25 | 0.540 (324) | 0.562 (13) | 0.541 | 0.564 | 0.545 |
| 0.26 | 0.524 (150) | – | 0.524 | 0.554 | 0.529 |
| 0.275 | 0.503 (28) | – | 0.503 | – | 0.510 |

For the 1811 pQCD stars of 1.937 ± 0.03 M☉ their formula is −0.1 % off on average, with a scatter of 2.2 %; for EOS/106 it is −2.4 % off. The 5–7 % of §27 are explained: the mass of the star and the missing EOSs. Their formula remains one for 1.94 M☉: at 1.4–1.5 M☉ and C = 0.18–0.19 it gives 4–6 % more flattening than our EOSs.

### The observed stars: what the EOSs themselves say

`surface_low/coverage.md` takes from every EOS the star of the measured mass and compares those within ±0.006 of the measured C with the formulas; `surface_low/stars.md` gives the polar radii and gravities.

- **Correction to §§27, 28 and the report.** At the measured (M, C) our stars are typically 4 % (pQCD; −0.4 to +7 %, one analysis +11 %) and 6 % (EOS/106; −0.7 to +9 %) flatter than AlGendy & Morsink, not 5–10 %. The larger number is the average over all masses at one C. Observed stars are more compact for their mass than our average EOS, and formula 1 is there 3.5 % too flat (up to 5.5 %).
- Formula 2 follows our EOSs to −0.8 % in the median; for the smallest radii that our EOSs still reach (11.2–11.7 km at 1.4 M☉) it is 1.6–3.4 % too low. Those are 20–140 of 3421 EOSs.
- **Four measured central values lie outside both families:** J0614−3329 (Mauviard+ 2025, 10.3 km), J1614−2230 (10.1 km), J1231−1411 (Qi+ 2025, 9.9 km) and Aql X-1 (10.2 km). No EOS of ours has such a star, so every formula with measured inputs extrapolates. In our pQCD EOSs 98 % of the stars have R_e = 11.7–14.6 km at 1.4 M☉ and 11.2–15.3 km at 1.94 M☉. Two random EOSs with M_TOV just above 2.0 M☉ do reach J1614−2230's C: formula 2 is 6 % too low for them, formula 1 is 2 % too high, and the formulas with ι are right to 1 %.
- **Which one to use.** If the EOS is known (sampling codes): with ι, for all EOSs. If only M, R_e and the spin are known: formula 2 inside the radius range above, with 1.5 % scatter plus 2 % for the choice of family. Outside that range no formula is supported by our data.

Figure: `surface_low/surface_mtov.png` (left: 1.94 M☉ stars; right: error against M_TOV).

### Two mistakes found on the way

- **Our slow-rotation solver placed the surface wrongly.** `hartle.py` and `tov.py` used one absolute tolerance for all variables, far above the surface pressure, so the last metres were not resolved. The radius was off by 0.015 % in the median and 0.2 % at the 99th percentile, but by 2–12 % for 5 of about 56,000 stars. It showed as a +27 % outlier of the ι formula. M, Ī and Q̄ changed by ≤ 6 × 10⁻⁸, RNS is a separate code and is not affected. The pressure now has its own tolerance (Something_with_rns 4f5c01e); the new test `test_surface_is_found_exactly` fails on the old code. No star's C differs any more from RNS's static value by over 1 % (median 0.1 %), and all solver values were recomputed.
- **The first run used unrefined tables** (709 instead of about 2200 rows). It was repeated. The comparison gives the effect of the table: 0.05 % in R_e, 0.02 % in M and 0.05 % in Q̄ (median; 0.1–0.4 % at the 99th percentile). The formulas moved by less than 0.1 % of the flattening.

Resolution: 201×401 against 151×301 for 20 new EOSs of each family, flattening +0.08 %, scatter 0.07 %. Fits and tests: `reports/phase7/round3/surface_low/{all,soft,stiff,eos106}`; scripts `surface_coverage.py`, `surface_mtov_figure.py`, `surface_stars.py`. Data on iota: `EOS/pqcd_v{1,2}_low`, `rns_grid/surface/pqcd{1,2}low.h5`.

**Open.** The new EOSs have surface runs only, not the full (ε_c, r_ratio) grids, so the catalogues of §§24–25 still rest on M_TOV ≥ 2.2 M☉.

## 30. Why our EOSs miss the 10 km stars, and the M_TOV cut (2026-12-24)

**Small radii.** Four published central values (§29) have R = 9.9–10.3 km. Within the 68 % intervals the picture is milder. Share of our pQCD EOSs with M_TOV ≥ 2.0 M☉ (in brackets ≥ 2.2) inside the interval at the central mass: Aql X-1 7.0 % (1.0), J1614−2230 1.3 % (0), J0614−3329 0.2 % (0; Miller et al. 2026 for the same star: 17 %), J1231−1411 of Qi+ 2025 none (Salmi+ 2024b find 12.6 km for the same star). The softest 1 % of our EOSs lie 0.6–2.0 upper errors above the four central values. No EOS can match all central values: at 1.44 M☉ J0614−3329 gives 10.3 km and J0030+0451 (Miller+ 2019) 13.0 km.

- **Physics allows about 10 km, but only just.** Smallest radii with our low-density EOSs, causality, pQCD and a single stable branch (soft plateau from 1.1 n_s, then a constant c_s²; scan of 2300 EOSs):

| M_TOV cut | largest c_s² | R at 1.44 M☉ | R at 1.94 M☉ |
|---|---|---|---|
| ≥ 2.0 M☉ | 1.0 / 0.7 / 0.5 | 9.5 / 10.1 / 10.6 km | 9.3 / 9.9 / 10.6 km |
| ≥ 2.2 M☉ | 1.0 / 0.7 / 0.5 | 10.1 / 10.9 / 11.6 km | 10.2 / 11.1 / 11.8 km |

  Such an EOS has c_s² ≈ 0.05 up to 3–4 n_s and then c_s² ≈ 0.7–1. This is close to a strong phase transition, which our families leave out.
- **The prior almost never draws this.** Our sampler's prior repeated with 16,337 EOSs (M_TOV ≥ 2.0; same radii as the families: median 13.51 against 13.48 km at 1.44 M☉): 0.13 % have R(1.44) < 11.3 km, one has < 10.8 km, none reaches 10.06 km at 1.94 M☉ (smallest 10.47). The few compact ones have c_s² = 0.08, 0.21, 0.54, 0.60 on 1.1–2, 2–3, 3–4, 4–6 n_s (average EOS: 0.26, 0.35, 0.32, 0.26). Putting more sound-speed nodes at the star's densities changes little (0.25 %). More random EOSs would not fill the region; it needs a targeted set.

**The cut on M_TOV.** The old lower limit of 2.2 M☉ was too high, 2.0 M☉ is right. With J0740+6620 at 2.08 ± 0.07 M☉ an EOS with M_TOV = 2.15 M☉ is allowed (weight 0.84). Weighting the sampler's prior with this mass, 31 % of the weight lies below 2.2 M☉ and 1.2 % below 2.0. We have no upper cut. GW170817 suggests M_TOV ≤ 2.24 +0.07 −0.11 M☉ if the remnant collapsed to a black hole (Musolino et al. 2024, arXiv 2307.03225); 71 % of the old families lie above 2.31 M☉, 42 % with the new EOSs. PSR J0952−0607 (2.35 ± 0.11 M☉, model-dependent; Romani et al., arXiv 2512.05099) points the other way (M_TOV > 2.27 M☉ at 1σ). So no hard upper cut, but errors should be quoted by M_TOV group. The catalogues of §§24–25 rest on M_TOV ≥ 2.2 M☉ and need the 2.0–2.2 EOSs.

Scripts and output: `reports/phase7/round3/compact_eos/`. The sampling widens the pQCD matching window to 3 % in p and 4 % in n; the TOV integration agrees with `tov.py` to 0.1 % in R and 0.3 % in M_TOV.


## 31. The QURs with measurable inputs on all EOSs with M_TOV ≥ 2.0 M☉ (2026-12-25)

User decision (2026-12-24): the paper uses every EOS with M_TOV ≥ 2.0 M☉ and quotes the errors for 2.0–2.3 M☉ as well. Until now the catalogue rested on M_TOV ≥ 2.2 M☉ (§25). The 1,421 new EOSs of §29 (2.0–2.2 M☉) got full rotating-star grids and the catalogue was refitted.

**Data.** Same settings as the old families (64 × 32, RNS 151 × 301, tables with 1500 rows). 36 shards, 36 × 1.8 h on 20 cores, no EOS failed. 162 rejected stars of 2.9 million, 147 repaired, 9 left out. |GRV3| ≤ 5.3 × 10⁻⁴. Nodes with a flag: 9.2 % (old families 15 %), nearly all `outlier_x` / `eos_feature`, i.e. kinks of the EOS, which are kept. Checks before the run:
- 20 old EOSs with the old code give the old grids bit for bit (5,120 stars). With the corrected TOV solver (§29) the central densities of the grid shift by ≤ 1.5 × 10⁻⁴; at equal ε_c the stars agree to 2 × 10⁻⁹ (median).
- 40 new EOSs: M_TOV from RNS and from the TOV solver agree to 1.5 × 10⁻⁴.
- Phase 5 leaves out 6 of the 1,421 EOSs (critical line not monotonic; 1 of 1,000 in pqcd_v2). They stay in the QUR data.

Merged set: 3,421 pQCD EOSs (`frames_pqcd_mtov20_rpcirc_64x32.h5`, with EOS/106 `frames_eos106rp_pqcd_mtov20_64x32.h5`; tags pqcd_v1, pqcd_v2, pqcd_low1, pqcd_low2; the old EOSs keep their train/test split).

**Three and four inputs hold without a refit, two inputs do not.** The full polynomials fitted on M_TOV ≥ 2.2 M☉, tested on unseen EOSs, scatter (offset) in %:

| relation | M_TOV ≥ 2.3 | 2.0–2.2 | 2.0–2.3 | refit: all | refit: 2.0–2.3 |
|---|---|---|---|---|---|
| Ī(χ, Q̄) | 0.22 (−0.06) | 0.36 (+0.35) | 0.34 (+0.30) | 0.31 (−0.01) | 0.29 (+0.13) |
| M₀/M(C, σ) | 0.22 (−0.06) | 0.35 (+0.31) | 0.32 (+0.26) | 0.29 (−0.02) | 0.26 (+0.11) |
| T/W(χ, Ī) | 0.25 (−0.07) | 0.41 (+0.37) | 0.39 (+0.31) | 0.35 (−0.02) | 0.33 (+0.13) |
| R_pc(C, σ) | 0.72 (+0.17) | 1.04 (−1.11) | 1.00 (−0.95) | 0.97 (−0.01) | 0.82 (−0.46) |
| C(Q̄, σ) | 0.89 (−0.30) | 1.10 (+1.50) | 1.15 (+1.28) | 1.31 (−0.08) | 1.10 (+0.66) |
| M₀/M(C, σ, Ī) | 0.019 (−0.001) | 0.029 (+0.001) | 0.027 (+0.002) | 0.022 (−0.001) | 0.024 (+0.001) |
| R_pc(C, σ, χ) | 0.009 (0.000) | 0.012 (−0.002) | 0.011 (−0.002) | 0.009 (0.000) | 0.009 (−0.001) |
| R_p/R_e(C, σ, Ī) | 0.048 (+0.003) | 0.064 (−0.009) | 0.061 (−0.010) | 0.052 (+0.001) | 0.053 (−0.004) |
| Q̄(C, σ, Ī) | 0.095 (+0.007) | 0.182 (−0.008) | 0.163 (−0.013) | 0.121 (+0.002) | 0.143 (−0.009) |
| T/W(χ, Ī, Q̄) | 0.029 (0.000) | 0.055 (−0.009) | 0.049 (−0.006) | 0.037 (−0.002) | 0.043 (−0.003) |

**Is the shift real? Yes, for 26 of the 27 two-input relations** (`mtov_trend`; one median error per EOS, only EOSs the fit has not seen, slope against M_TOV in each family by itself):
1. pqcd_low1 and pqcd_low2, two independent samples, shift the same way (all 71 relations have the same sign of the offset).
2. The drift is already there inside pqcd_v1 and inside pqcd_v2, which made the fit.
3. EOS/106, another construction and never used in the fit, drifts the same way, with 0.8–1.1× the slope of the old pQCD families (T/W(χ, C) excepted).

  26 relations have the same sign and > 3 standard errors in all five sets. The exception is T/W(χ, C): the new families drift (7 and 9 standard errors), the old ones do not, EOS/106 goes the other way (−4). It is not confirmed.
- **The drift gets steeper towards low M_TOV**: slope 1.7× that of the old families, and the offset is 1.3× (1.1–3.9×) what the line through the old families gives. The error at low M_TOV could not have been extrapolated; the new grids were needed.
- **M_TOV is only a proxy.** It explains 42 % (median) of the EOS-to-EOS error of the two-input relations; the central density of the maximum-mass star explains 83 %, ε_TOV 81 %, R_TOV 79 %, C_TOV 8 %.
- **Three inputs:** mean offset per EOS 0.013 % (median of 34 relations), below 0.05 % except R_pc(C, Ī, Q̄) −0.10, R_p/R_e(C, Ī, Q̄) −0.12 and T/W(Ī, Q̄, σ) +0.36 %. Four inputs: ≤ 0.02 %.
- **A fit for the window 2.0–2.3 M☉ alone** removes the offset and gains 3–15 % in scatter (R_pc(C, σ) 0.71 instead of 0.82 %, M₀/M(C, σ) 0.22 instead of 0.26 %). It would rest on the GW170817 limit, so the catalogue keeps the common fit and quotes the offset.

**Consequence for the paper.** With two measured inputs, quote the offset for the M_TOV range as a systematic error, or give the third input. The statement "universal to 0.2–1 %" for the two-input relations holds for the mixture of EOSs, not for each M_TOV.

**Selection.** The engine selects 62 relations (§25.1: 69): 60 of the old ones, new Ī(χ, Q̄, σ) and T/W(Ī, Q̄, σ). Nine two-input relations drop out because their scatter rises above the 1 % limit (1.00–1.32 %): C(Q̄, σ), Ī(Q̄, σ), R_p/R_e(C, σ), (Q̄, σ), (χ, C), (χ, Ī), (χ, Q̄), R_pc(χ, Ī), (χ, Q̄). They still hold for M_TOV ≥ 2.2 M☉ and stay in the catalogue with that tag.

**Short formulas and the catalogue.** With the old rule (fewest terms within 2× of the best fit) the two-input formulas got too short, because their best fit is now worse: M₀/M(C, σ) kept 2 terms and no σ at all. They were fitted again with 1.3× (`formulas/meas_mtov20_v3`; with 2×: `meas_mtov20_v2`). Scatter on all M_TOV ≥ 2.0 M☉, 2× → 1.3×: M₀/M(C, σ) 0.55 → 0.36 % (3 terms), R_pc(C, σ) 1.55 → 1.23 % (4), M₀/M(χ, C) 0.38 → 0.29 % (4), R_p/R_e(Ī, σ) 1.88 → 1.08 % (6). The three-input formulas mostly use all 15 terms already and hardly change.

`QURS_measurable.md` is rebuilt: **44 pQCD QURs** after merging equivalent input sets, 6 more for M_TOV ≥ 2.2 M☉ only (H001–H006, old formulas), 50 for EOS/106. New columns: offset and scatter for M_TOV 2.0–2.3 and ≥ 2.3 M☉. The numbers P001… changed; the old catalogue is in `formulas/meas_rpc_v2/QURS.md`. Errors of the short formulas, scatter (offset) in %:

| relation | id | terms | all | 2.0–2.3 M☉ | ≥ 2.3 M☉ |
|---|---|---|---|---|---|
| M₀/M(χ, C) | P002 | 4 | 0.29 | 0.28 (+0.10) | 0.30 (−0.12) |
| M₀/M(C, σ) | P004 | 3 | 0.36 | 0.34 (+0.14) | 0.33 (−0.24) |
| Ī(χ, Q̄) | P005 | 8 | 0.39 | 0.35 (+0.15) | 0.32 (−0.26) |
| R_pc(C, σ) | P017 | 4 | 1.23 | 1.10 (−0.24) | 1.26 (+0.48) |
| R_pc(χ, C, σ) | P018 | 15 | 0.039 | 0.037 (−0.006) | 0.042 (−0.002) |
| M₀/M(Ī, C, σ) | P019 | 15 | 0.065 | 0.062 (−0.003) | 0.069 (+0.001) |

Checks: all 100 printed formulas were evaluated from the text of the catalogue and compared with the stored coefficients at random inputs inside their ranges: 98 agree to 0.1 %, R_pc(Ī, C, Q̄) and T/W(Ī, Q̄, σ) to 0.4 % (six printed digits, cancelling terms). Without the new options the renderer still writes the old catalogue unchanged. Weak formulas: T/W(Ī, Q̄, σ) (1.3 %, P99 9.7 %; its best fit is 0.40 %) and T/W(χ, C) (largest error 153 %, P99 3.4 %).
