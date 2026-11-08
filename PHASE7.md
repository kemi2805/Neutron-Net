# Phase 7 — discovering QURs from the latent space (round 1)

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
   - Whether this is known still has to be checked against the literature. It is the leading candidate for closed-form fitting and validation.
2. **Binding-energy relations M₀/M(C, spin) are universal to ≈ 0.2–0.3 %,** on rotating stars and on both rows. That is consistent with Breu & Rezzolla's BE/M(C, j) and a good sign that the method recovers known physics.
3. **R_p/R_e(T/W, M₀/M)** is the one top candidate where the latent score (0.22 %) is *below* the model-free scatter (0.43 %). Either the polynomial is too stiff for it, or the decoder smooths the relation. It needs a closer look before any claim.

## 4. Caveats

- **One EOS family.** Everything is over EOS/106, and "universal" means universal over that population. The pQCD families (`pqcd_v1` Hebeler, `pqcd_v2` Drischler N3LO) are the next test. The `pqcd_v1` grid is running.
- **Linear estimate.** The latent score is first order in the EOS spread. It is accurate at the small-scatter end (latent/data = 1.0–1.5) and underestimates strongly non-universal relations (static M–R).
- **Domain.** Stable stars from u = 0.2 to just below mass shedding. The slow-rotation region (u < 0.2) has no grid data, and the decoder's static row is ~3e-3 off zero in χ, Ω/Ω_K and T/W.
- **No Q̄.** The quadrupole is verified in RNS but not yet in the frames, so the I-Q tests ({Ī, Q̄, χ} vs {Ī, Q̄, MΩ}) are still to come.

## 5. Next (round 2)

1. **Pairs on the critical line:** M_crit/M_TOV and R_p/R_e against j/j_Kep, including the line's motion with z (plan, Phase 7.2), and the boundary relations (ℛ, χ_Kep(C_TOV)).
2. **Rank-1 pairs:** the Krüger–Celato normalised constant-ε_c quantities against Ω/Ω_K,seq, built from the frames as (Q − Q_*)/(Q_K − Q_*) and Ω_n = (χ/(Ī M))(x, u)/(χ/(Ī M))(x, 1).
3. **Baselines:** the same score with PCA-16/24 as a linear decoder; the coordinate test (retrain on (x, η)); the physics latent.
4. **Closed forms** for the top candidates (polynomials in log space; PySR later), and validation **directly on RNS data**: test EOSs, the pQCD families, with and without cuts.
5. **Breaking:** where in (x, u) and along which latent direction the top relations break (per-star maps and the direction of N Σ^½ regressed on the c_s² features).
