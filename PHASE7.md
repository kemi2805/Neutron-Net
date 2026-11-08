# Phase 7 — discovering QURs from the latent space (rounds 1–2)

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
- **No Q̄.** The quadrupole is verified in RNS but not yet in the frames, so the I-Q tests ({Ī, Q̄, χ} vs {Ī, Q̄, MΩ}) are still to come.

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
  - The C_TOV range of EOS/106 (0.239–0.321) is narrower than Most et al.'s calibration set; the pQCD families will tell whether this is a property of the population.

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

Prior art from `docs/literature.md` §2.9 (lit-review branch, commit 160c38a). Two exact identities apply first: MΩ ≡ χ/Ī and T/W ≡ (χ²/2Ī)·M/W. So {χ, Ī, T/W}, {χ, MΩ, T/W} and {χ, Ī, W/M} are one relation.

| candidate | status | prior art | next |
|---|---|---|---|
| **W/M(Ī, χ)**, equivalently χ(Ī, T/W) | 0.10 % robust, 0.27 % p95 (data); breaks along C_TOV; stable across seeds and in PCA | static limit Ī(W/M) (Jiang, Wen & Chen 2019); one-variable dimensional rotating fit (Sun, Wen & Wang 2020); the scale-free two-variable form up to mass shedding was not found | closed form reducing to Jiang's at χ = 0; does W/M(Ī) alone already hold on rotating stars? max / P99; pQCD families |
| M₀/M(C, χ), (Ī, C), … | 0.2–0.25 % | BR16's BE/M(C, j); 0.25 % in M₀/M is 1–2.5 % in BE/M | refit BR16's form, quote it in BE/M |
| R_p/R_e(T/W, M₀/M) | 0.22 % bulk, heavy tail at mass shedding (p95 2.2 %) | not found; neighbours Papigkiotis et al. R_p/R_e(C, σ), Gao et al. e/(RΩ)(Ī), Maclaurin | head to head with R_p/R_e(C, σ) on the same stars, by region |
| Kepler row C(MΩ) | 0.17 % | Ω_K ≈ 0.97 √(M/R_e³) (Koliogiannis & Moustakidis 2020) | positive control only |
| critical line M_crit/M_TOV(y), R_p/R_e(y), ℛ | reproduced (section 5) | BR16, Musolino et al. | — |
| Krüger–Celato sequences | reproduced at 0.1–0.6 % (section 6) | Krüger & Celato 2025 | — |
| χ_Kep(C_TOV) | **fails** in this population (corr 0.16) | Most et al. 2020 | test on the pQCD families |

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
