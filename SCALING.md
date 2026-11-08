# Scaling with the number of training EOS

How the z = 16 auto-decoder (PHASE6.md) and the Phase 7 universality score (PHASE7.md) improve with the number of training EOS, N = 50 … 800, and what that predicts for 10⁴–10⁶ EOS (PHASE7.md §15, "measurable now").

**Summary.**
- **The score is converged at N ≈ 200.** For relations without compactness it is converged at N = 50 already.
  - Spearman of latent vs model-free on the 55 triples without C or σ: 0.936–0.942 at every N.
  - Latent/model-free ratio: ≈ 1.35 at every N ≥ 100.
  - latent(N = 50) ranks the triples like latent(N = 800): ρ = 0.996.
  - The only small-N failure is the quadratic head ln C_TOV(z) (153 coefficients). It needs N ≳ 200; above that every number agrees with N = 800 within the seed spread.
- **What remains is systematic, not statistical.**
  - The ≈ 1.3× excess of the latent score over the model-free control does not move between N = 100 and 800, while the reconstruction error falls 6×.
  - It has two parts (§4, χ(Ī, T/W)).
    - Interior: 1.2–1.3× at every N, so systematic.
    - First rotating row u = 0.2: 6–15×. It falls only as N^−0.23, so at that rate it reaches the model-free level at ~10⁶–10⁷ EOS. The direct fix is the decoder's slow-rotation limit (a hard constraint, or frames below u = 0.2), not more EOS.
  - The model-free control itself needs only ~50 EOS: within 0.4 % (median) and 7 % (worst triple) of the 800-EOS fit.
- **Reconstruction: beyond N ≈ 10³ the model, not the data, sets the error.**
  - Held-out nMSE falls as N^−1.0. It is the sum of the train-EOS fit, which rises as N^+0.4 at fixed model and steps, and the generalisation gap, which falls as N^−1.5.
  - At N = 800 held-out is only 1.4× the fit. With the present model, 10⁴–10⁶ EOS can gain at most that factor 1.4.
  - The median relative error is flat at 6e-5 from N = 200. The worst-channel p99 (3.5e-3) and the static-row offset (3.0e-3) still fall between 400 and 800, but they are already close to what PHASE6.md's z = 24 run reaches at N = 800 (3.3e-3, 2.9e-3).
- **What 10⁴–10⁶ EOS would buy:** tails and rare sub-populations (PHASE7.md §15), and a lower decoder floor *only* together with a larger model (dim z). It would not buy a better score on the same prior. Diversity of EOS beats count.

Figure: `reports/scaling/scaling.png`. Numbers: `reports/scaling/scaling.json` and `scaling_tables.md` (every metric, per N, with fits). Per-run JSONs and breaking maps: `reports/scaling/runs/`.

![scaling](reports/scaling/scaling.png)

## 1. Setup

**Subsets.** Train on the first N of a seeded permutation of the 800 train EOS: `data.train_subset: N`, `data.train_subset_seed` (default = run seed); `src/data/frames.py::nested_subset`. For one seed the subsets are nested (100 ⊂ 200 ⊂ 400).
- Same 100 test EOS, same held-out stars.
- Same channel normalisation, always fitted on all 800 train EOS.
- Runs:
  - N = 100, 200, 400: seeds 0 and 1.
  - N = 50: seed 0 only.
  - N = 800: Phase 6's M_z16, M_z16_s1, M_z16_s2.

**Equal optimiser steps.** `train.match_full_steps` scales epochs (and validation/checkpoint intervals) by 800/N. Every run gets the ≈ 80k steps of M_z16 (batch 8192; 6400 epochs at N = 50) and takes ≈ 17 min on one GPU.
- *Diagnostic:* N = 100 with only 400 epochs (8× fewer steps) is 4× worse in held-out nMSE: 1.05e-5 against 2.5e-6.
- With equal epochs the "data scaling" would mostly measure under-training.

**Per run:**
1. Phase 6 scoring (`src.eval.capacity_sweep --train-subset N`):
   - held-out stars of the test EOS;
   - the fit with the learned train codes;
   - train codes re-fitted from z = 0;
   - PCA-16 on the same N EOS.
2. The decoder's critical line (`src.eval.critical_decoder`).
3. `src.discovery.search --deg-triple 12 --deg-pair 12`, twice:
   - with the model-free control fitted on the run's N EOS;
   - with it fitted on all 800 (`--control-train all`), so that latent/model-free compares against one fixed reference.
4. `src.discovery.critical_pairs`.
5. `src.discovery.breaking` on N800_s0's top six triples plus BR16 and Papigkiotis: latent and model-free maps in (x, u).

**Fits** (`src/eval/scaling.py`). Two fits per metric over the 10 main runs:
- a power law y = a N^−b;
- a power law plus a constant, y = c + a N^−b.

Five values of N barely separate the two, so §6 picks one per quantity on physical grounds. The local slope between 400 and 800 is quoted as well.

The N = 800 searches reproduce PHASE7.md §8:
- Spearman 0.953 / 0.956 / 0.953;
- ratio 1.34 / 1.31 / 1.33;
- Kepler 0.785 / 0.798 / 0.794.

## 2. Reconstruction

Means over seeds; seed range in brackets where it matters.

| N | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|
| held-out nMSE, test EOS | 1.5e-5 | 3.3e-6 | 1.8e-6 | 1.3e-6 (0.76–1.8) | 5.3e-7 |
| fit: train EOS, learned codes | 9.1e-8 | 1.9e-7 | 2.4e-7 | 3.2e-7 | 3.7e-7 |
| gap = held-out − fit | 1.4e-5 | 3.1e-6 | 1.6e-6 | 9.8e-7 | 1.6e-7 |
| median rel. error (median over channels) | 1.6e-4 | 1.1e-4 | 7.2e-5 | 6.7e-5 | 6.4e-5 |
| worst channel's p99 rel. error, rotating | 1.9e-2 | 7.6e-3 | 5.3e-3 | 4.8e-3 | 3.5e-3 |
| static row, largest absolute error | 2.6e-2 | 9.2e-3 | 6.4e-3 | 5.3e-3 | 3.0e-3 |
| PCA-16 on the same N EOS, held-out nMSE | 6.7e-5 | 3.3e-5 | 2.7e-5 | 2.5e-5 | 2.4e-5 |
| critical line: median \|ℛ − ℛ_RNS\| | 2.1e-4 | 1.6e-4 | 1.0e-4 | 9.0e-5 | 8.1e-5 |

**Fit and gap.**
- The gap falls fast: N^−1.50±0.16, with local slope 2.3 between 400 and 800.
- The fit rises: N^+0.42±0.06. With fixed decoder capacity and steps, each EOS gets a smaller share of both.
- At N = 50 the decoder memorises its 50 EOS (fit 9e-8) and generalises badly (gap 150× the fit).
- At N = 800 the gap is 0.4× the fit. Held-out nMSE can therefore drop by at most 1.4× more, unless the fit improves.
- PHASE6.md's z sweep at N = 800 shows what does improve it: z = 24 halves the held-out nMSE (2.4e-7). Per PHASE7.md §15, dim z, not decoder size, is the limit.

**Seed 0 at N = 400** (held-out 1.8e-6 against 7.6e-7 for seed 1) is a code-inference failure, not a worse decoder:
- train codes re-fitted from z = 0 give 1.6e-6, against the learned codes' 2.7e-7;
- its median relative error is normal.

The physical errors flatten:
- **Median relative error:** 400→800 slope 0.06; the floor fit gives c = 6.1e-5.
- **p99 and static row:** still falling between 400 and 800 (slopes 0.41 and 0.77).
  - PHASE6.md's z = 24 at N = 800 reaches nearly the same values (p99 3.3e-3, static 2.9e-3), so a larger z does not lower them.
  - Whether more EOS would, the five N cannot tell: power law and floor fit equally well.
- **The static row** is the known offset of PHASE6.md §6: no data between u = 0 and 0.2. A hard constraint (output × u or u²) removes it whatever N is.

PCA-16 saturates by N = 200 (2.5e-5); a linear basis gains nothing from more EOS of the same prior.

## 3. The score

Model-free control fitted on all 800 train EOS. "Without C, σ": candidates that do not use the compactness C or σ, which the latent world gets from the head ln C_TOV(z). There are 55 such triples (of 118) and 28 Kepler pairs (of 45).

| N | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|
| C_TOV head on test EOS, 1 − R² | 3.9 | 0.74 | 8.4e-4 | 9.9e-4 | 2.9e-4 |
| Spearman latent vs model-free, 118 triples | 0.70 | 0.85 | 0.952 | 0.951 | 0.954 |
| … 45 Kepler pairs | 0.10 | 0.17 | 0.79 | 0.80 | 0.79 |
| … 55 triples without C, σ | 0.935 | 0.939 | 0.942 | 0.937 | 0.936 |
| … 28 Kepler pairs without C, σ | 0.67 | 0.66 | 0.67 | 0.67 | 0.65 |
| latent / model-free, median, 118 triples | 1.55 | 1.55 | 1.31 | 1.35 | 1.33 |
| … triples without C, σ | 1.26 | 1.37 | 1.36 | 1.38 | 1.35 |
| … Kepler pairs without C, σ | 1.02 | 1.08 | 1.05 | 1.12 | 1.10 |
| latent(N) vs latent(N800_s0), Spearman, without C, σ | 0.996 | 0.997 | 0.997 | 0.9986 | 0.9992 (s1, s2) |
| … top 12, median \|Δ ln latent\| | 1.5 % | 2.4 % | 1.7 % | 3.1 % | 0.8 % (s1, s2) |
| χ at fixed (Ī, T/W): latent (model-free 0.10 %) | 0.20 % | 0.18 % | 0.18 % | 0.18 % | 0.17 % |
| C at fixed (Ī, χ), BR16: latent (model-free 1.6 %) | 5.9 % | 4.4 % | 1.55 % | 1.74 % | 1.66 % |
| decoder floor, ln T/W | 1.1e-2 | 3.5e-3 | 2.3e-3 | 1.9e-3 | 1.2e-3 |
| decoder floor, ln Ī | 4.4e-3 | 1.8e-3 | 1.3e-3 | 8.8e-4 | 7.0e-4 |
| decoder floor, ln χ | 1.9e-3 | 5.5e-4 | 3.5e-4 | 2.7e-4 | 2.7e-4 |

**The head.** All small-N losses come from the head ln C_TOV(z): 153 quadratic coefficients on N codes, under-determined at N ≤ 100.
- The losses: ρ 0.70 on all triples, the Kepler ranking lost, C(Ī, χ) 3.7× too broad.
- From N = 200 on, every C-dependent number agrees with N = 800 within the seed spread.
- A linear head, or a head fitted on the frames instead of on N codes, would remove this threshold. It does not matter for N ≥ 200.

**Without the head, nothing depends on N.**
- The ranking (ρ ≈ 0.94), the latent/model-free ratio (≈ 1.35) and the χ(Ī, T/W) excess (1.7–2×) are the same at N = 50 and 800.
- latent(N) agrees with latent(800) better than latent agrees with the model-free control: 1 − ρ 0.004 against 0.06.
- latent(N)–latent(800) agreement is at seed level by N = 400: top-12 0.8–3 % against 0.8 % between N = 800 seeds.

**Decoder floor.** The floor (the decoder's own RMS error in ln y on test stars) still falls for T/W and Ī: 400→800 slopes 0.62 and 0.33. For χ it is flat from N = 400 (slope 0.03).
- At N = 800 the floors are below the scatters of the relations they enter: χ 2.7e-4 against 1.0e-3 for χ(Ī, T/W), Ī 7e-4 against 2.3e-2 for Ī(C, χ).

## 4. Where the excess sits: the slow-rotation edge

`src.discovery.breaking` per run, on N800_s0's top six triples. For each relation it gives:
- the latent scatter map in (x, u), median over test EOS at each node;
- the model-free (degree-12) spread map, the robust σ over test EOS at each node.

Each map is reduced to a median over the nodes of the first rotating row (u = 0.2) and of the interior (0.3 ≤ u ≤ 0.95). The model-free fit uses all 800 train EOS for every N.

| χ(Ī, T/W), latent / model-free | N = 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|
| first rotating row, u = 0.2 | 15 | 12 (11–13) | 11 (9.1–14) | 12 (9.8–14) | 7.2 (6.2–8.0) |
| … latent scatter at u = 0.2 | 6.5e-3 | 4.9e-3 | 4.5e-3 | 4.6e-3 | 3.0e-3 |
| … model-free spread at u = 0.2 | 4.2e-4 | 4.2e-4 | 3.9e-4 | 3.8e-4 | 4.1e-4 |
| interior, 0.3 ≤ u ≤ 0.95 | 1.34 | 1.24 | 1.28 | 1.32 | 1.22 |
| whole 2-D domain (search, pooled) | 1.96 | 1.74 | 1.79 | 1.81 | 1.69 |

**Interior: ≈ 1.25×, flat in N.**
- Power law b = 0.02 ± 0.01; the floor fit gives c = 1.25.
- This is the "≈ 20 %" interior agreement of PHASE7.md §9. It is a property of the latent score (linearised normal velocity, whitened with the codes' covariance), not of the data count.
- Same pattern in the other C-free top relations: χ(T/W, MΩ) 1.22–1.41, MΩ(Ī, T/W) the same as χ(Ī, T/W). R_p/R_e(T/W, M₀/M) is at 1.6–1.7 at every N.

**First rotating row: 6–15×, falling slowly.**
- Latent scatter at u = 0.2: 6.5e-3 at N = 50, 4.5–4.9e-3 at 100–400, 3.0e-3 at 800, i.e. N^−0.24 ± 0.07. All three N = 800 seeds lie below every N ≤ 400 run.
- It falls with N like the static-row offset (9.2e-3 → 3.0e-3 between N = 100 and 800). This fits PHASE7.md's attribution to the decoder's slow-rotation limit: the decoder has no data between u = 0 and 0.2.
- At this rate it reaches the model-free level (4e-4) only at ~10⁶–10⁷ EOS.
- The edge is not uniformly too broad: for R_p/R_e(T/W, M₀/M) the latent is 4× *below* the model-free spread on that row (0.22–0.29 at N ≥ 100).
- Fixes for this row:
  - a hard slow-rotation constraint (output × u or u², PHASE6.md §6);
  - RNS frames between u = 0 and 0.2;
  - excluding u = 0.2 from the score.

**Correction to PHASE7.md §9.**
- §9 quotes 0.31 % latent against 0.11 % model-free on the u = 0.2 row (2.8×). The 0.11 % is the degree-6 control. The converged degree-12 control gives 0.041 % there: the polynomial was too stiff exactly at slow rotation, where the relation is tightest.
- The latent (0.309 %) is reproduced here. Against the converged control the edge excess at N = 800 is 7.5×, not 2.8×.
- The interior itself carries 1.2–1.3×. So "the edge, not the interior" is too strong: the interior gives ≈ 1.25×, and the edge rows raise the pooled χ(Ī, T/W) ratio to 1.7×.

## 5. Model-free control and critical line

**The model-free control needs few EOS.** The degree-12 polynomial fitted on N train EOS, against the same polynomial fitted on all 800, same test stars, all 118 triples:

| N | 50 | 100 | 200 | 400 |
|---|---|---|---|---|
| scatter ratio N / 800, median | 1.001 | 1.004 | 1.004 | 1.001 |
| … 95th percentile | 1.031 | 1.020 | 1.031 | 1.012 |
| … maximum | 1.066 | 1.044 | 1.046 | 1.022 |

On this prior a regression on 50 EOS's RNS frames already gives the converged scatter (a polynomial in 2 variables is a small model).
- Universality claims are limited by the test-EOS count, not the training count. With 100 test EOS a robust σ is known to ≈ 7 % (PHASE7.md §15).

**Critical line** (`critical_pairs`: finite differences of the decoder's critical line, against `data/rns_critical_lines.npz`). Population scatter of ℛ = M_crit(y = 1)/M_TOV, latent / RNS:
- under-dispersed at small N: 0.85 (N = 50), 0.97 (100);
- consistent with 1 from N = 200 on: 0.99 (0.96–1.02), 1.03 (0.87–1.19), 1.08 (1.00–1.14).
- The RNS reference itself differs between runs (σ_ℛ = 0.0186–0.0232), because the test EOS with usable decoder lines differ (71–99 of 100). Most of the ratio's spread at N ≥ 400 is that. The per-EOS error |ℛ − ℛ_RNS| falls as N^−0.34 to 8e-5 (§2).

## 6. Extrapolation to 10⁴–10⁶ EOS

Fixed model (z = 16, 738k parameters) and fixed optimiser steps unless stated.
- "Power law": y = a N^−b fitted over N = 50–800.
- "Floor": y = c + a N^−b; the "1e4–1e6" column then gives c.

| quantity | at N = 800 | b (50–800) | b (400→800) | 10⁴ | 10⁵ | 10⁶ | which, and why |
|---|---|---|---|---|---|---|---|
| gap (held-out − fit), nMSE | 1.6e-7 | 1.50 ± 0.16 | 2.3 | 4e-9 | 1e-10 | 4e-12 | power law: statistical, vanishes |
| fit, train EOS, nMSE | 3.7e-7 | −0.42 ± 0.06 | −0.23 | 1.2e-6 | 3.1e-6 | 8.3e-6 | rises at fixed steps; needs a larger model / more steps |
| held-out nMSE | 5.3e-7 | 1.02 ± 0.12 | 1.16 | 1.2e-6 | 3.1e-6 | 8.3e-6 | = fit + gap. 3.7e-7 (1.4× gain) if the model keeps the fit at its N = 800 level; floor fit c = 3.9e-7. The bare power law (3.9e-8 at 10⁴) is unreachable |
| median rel. error | 6.4e-5 | 0.28 ± 0.05 | 0.06 | 6.1e-5 | 6.1e-5 | 6.1e-5 | floor: flat already |
| worst-channel p99, rotating | 3.5e-3 | 0.48 ± 0.08 | 0.41 | floor 3.6e-3 / power 9.7e-4 | power 3.2e-4 | power 1.1e-4 | undecided; z = 24 at N = 800 gives 3.3e-3 |
| static row, max abs | 3.0e-3 | 0.64 ± 0.08 | 0.77 | floor 2.7e-3 / power 5.8e-4 | power 1.3e-4 | power 3e-5 | undecided; a hard u → 0 constraint removes it |
| decoder floor, ln T/W | 1.2e-3 | 0.64 ± 0.14 | 0.62 | 2.2e-4 | 5.1e-5 | 1.2e-5 | power law, *if* the fit keeps pace (else ≈ 1e-3) |
| decoder floor, ln Ī | 7.0e-4 | 0.57 ± 0.06 | 0.33 | 1.5e-4 | 4.0e-5 | 1.1e-5 | as T/W; floor fit 6.2e-4 |
| decoder floor, ln χ | 2.7e-4 | 0.54 ± 0.11 | 0.03 | 2.7e-4 | 2.7e-4 | 2.7e-4 | floor: flat from N = 400 |
| \|ℛ − ℛ_RNS\|, median | 8.1e-5 | 0.34 ± 0.09 | 0.12 | 6e-5 | 6e-5 | 6e-5 | floor |
| C_TOV head, 1 − R² | 2.9e-4 | — | — | ≲ 3e-4 | | | converged from N = 200 |
| χ(Ī, T/W), latent / model-free at u = 0.2 | 7.2 | 0.23 ± 0.07 | — | 4.5 | 2.7 | 1.6 | power law: slow (§4); reaches 1 at ~10⁶–10⁷ |
| χ(Ī, T/W), latent / model-free, interior | 1.22 | 0.02 ± 0.01 | — | 1.25 | 1.25 | 1.25 | floor: systematic |
| 1 − Spearman, triples without C, σ | 0.064 | −0.01 ± 0.03 | −0.03 | 0.06 | 0.06 | 0.06 | flat at every N: systematic |
| latent / model-free, triples without C, σ | 1.35 | flat (1.26–1.38) | flat | 1.35 | 1.35 | 1.35 | flat: systematic (§4) |
| model-free control, N / 800 | — | — | — | 1.00 | 1.00 | 1.00 | converged at N = 50 |

**At fixed model and steps, more EOS do not help.**
- The gap would vanish by N ≈ 10⁴, but the train fit would rise to ≈ 1e-6. 10⁴ EOS would then reconstruct *worse* than 800 (dotted orange line in the top-left panel).
- The fit's slope is measured only over 50–800 and is flattening (−0.23 between 400 and 800), so the 10⁵–10⁶ values are an upper bound.
- To use 10⁴–10⁶ EOS, model and steps must grow with them; PHASE6.md points at dim z (24 halves the nMSE).

**With the model scaled to hold the fit**, held-out nMSE approaches the fit's level (≤ 1.4× gain).
- The decoder floors of T/W and Ī may keep falling by ~N^−0.5. This is optimistic: it assumes the fit keeps pace.
- The score would hardly change: it is already flat in N while these floors fell 3–6× between N = 100 and 800.

## 7. What saturates: statistical against systematic

**Slowly statistical (still falling at N = 800, slope ≲ 0.8):**
- **The first rotating row u = 0.2:** 6–15× too broad for χ(Ī, T/W), falling as N^−0.24. Closing it by data alone would take ~10⁶–10⁷ EOS; a slow-rotation constraint or frames below u = 0.2 would close it directly.
- **The static-row offset** (3.0e-3, N^−0.64) and the worst-channel p99 (3.5e-3, N^−0.48). A larger z does not lower them at N = 800, and power law and floor fit equally well.
- **The decoder floors of T/W and Ī** (N^−0.6). They keep falling only if the train fit keeps pace (§6).

**Statistical (falls with N, already small or gone at N = 800):**
- the generalisation gap, N^−1.5;
- the head ln C_TOV(z), which needs N ≳ 200;
- the model-free control, converged at N ≈ 50;
- latent(N) vs latent(800): at seed level by N = 400;
- under-dispersion of the critical-line scatter at N ≤ 100.

**Systematic (flat in N; more EOS of the same prior do not touch it):**
- **The latent/model-free excess ≈ 1.3**, the Spearman ceiling 0.94 (C-free triples) / 0.95 (all), and the χ(Ī, T/W) excess (1.7× pooled).
  - All are flat from N = 50 (C-free) or 200 (all), while the held-out error falls 6× and the T/W floor 3×.
  - The interior part (≈ 1.25×, §4) is the latent score itself (linearised, whitened). No amount of data changes it.
- **The train-fit floor** of the z = 16 model (3.7e-7, rising with N at fixed steps). Also flat with it: the median relative error (6e-5, from N = 200) and the χ floor (2.7e-4, from N = 400).
- **Precision of the scatter estimates:** ≈ 7 % from 100 test EOS. This is the next limit for every universality number, and it is set by the *test* count.

## 8. Consequences for the 10⁶-EOS plan (PHASE7.md §15)

- **Do not expect a better score from more EOS of the same prior.** The ranking, the latent/model-free agreement and the relation scatters are converged at N ≈ 200 (≈ 50 without C, σ). This confirms §15's "what it would not change" with measurements.
- **Size a training set by the head and the test set, not by the decoder.**
  - Training: a few hundred EOS per prior suffice for the score.
  - Test: the remaining EOS should go to the test set (scatter precision ≈ 1/√(2 N_test)) and to tails (maxima, p99.9, rare sub-populations: §15 items 1–2).
- **More EOS lower the decoder floor only with a larger model.** At fixed size and steps the train fit degrades as N^+0.4; the held-out gain available at N = 800 is ≤ 1.4×. A larger prior is where z > 16 becomes necessary (§15 item 3).
- **Diversity over count.** Different parametrisations, pQCD-constrained and hybrid/twin EOS test universality. More draws from the one piecewise-c_s² prior only reproduce numbers that are already converged.

## Reproduce

```bash
# Goethe, own checkout /work/astro/miler/codes/Neutron-Net-scaling; runs in /work/astro/miler/neutron_net/scaling
sbatch slurm/goethe_scaling.sh 0 1 2 3 4 5 6 7                       # train + Phase 6 scoring + critical line (gpu_test)
TASKS="search ctlall critpairs" sbatch slurm/goethe_scaling_cpu.sh N50_s0 N100_s0 N100_s1 N200_s0 N200_s1 N400_s0 N400_s1 N100_s0_e400
TASKS="search critpairs" sbatch slurm/goethe_scaling_cpu.sh N800_s0 N800_s1 N800_s2   # reads phase6/M_z16*
TASKS=breaking sbatch slurm/goethe_scaling_cpu.sh N800_s0 N50_s0 N100_s0 N200_s0 N400_s0 N800_s1 N100_s1 N200_s1 N400_s1 N800_s2
# local: copy the JSONs (and breaking/breaking_maps.npz) to reports/scaling/runs/, then
python -m src.eval.scaling reports/scaling/runs --out reports/scaling
```
