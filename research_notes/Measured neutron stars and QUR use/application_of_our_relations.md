# Our own relations applied to the measured stars (own calculation, 24 December 2026)

This note holds this project's own results, not literature. Code: `src/discovery/slow_spin.py`, `scripts/observed_stars.py`, `scripts/qur_applications.py`. Results: `reports/phase7/round3/slow_spin/` (all tables in `stars/applications.md`). Symbols: C = GM/(R_e c²), σ = Ω²R_e³/(GM), χ = cJ/(GM²), Ī = c⁴I/(G²M³), Q̄ = −M₂/(M³χ²), R_pc = surface function R(pole)/R(equator) as used in pulse-profile modelling, R_e equatorial circumferential radius, δ = C/0.2 − 1.

## 1. What observations give, and which of our relations fit

- Mass, radius and spin frequency of a star give C and σ directly, nothing else. No star has an independent measurement of I, J (χ) or Q; the published values were themselves derived from universal relations or models, so they cannot test our relations.
- Our tightest relations, e.g. R_pc = R_pc(C, Ī, χ) with 0.006–0.009 % scatter, or χ and T/W from Ī and Q̄, need Ī or Q̄ as input. With today's data they cannot be used directly. They apply inside a consistent calculation (a star model or waveform that carries I and Q), or once I is measured (PSR J0737−3039A).
- With C and σ alone the scatter is set by the missing EOS information: 0.35 % for M₀/M, 2.2 % for Ī and χ, 2.4 % for Q̄, 3.0 % for the flattening 1 − R_pc, 4.4 % for T/W.
- Range problem and fix: our catalogue formulas (`QURS_measurable.md`) were fitted at 0.15 ≤ σ ≤ 1.02, i.e. for stars near the Kepler limit. The NICER pulsars have σ = 0.01–0.04, accreting bursters 0.03–0.15. New fits therefore cover 0 ≤ σ ≤ 0.25 (a 1.4 M☉, 12 km star up to about 820 Hz), M ≥ 1 M☉, 0.10 ≤ C ≤ 0.317.

## 2. The formulas for observed stars

pQCD family (864,854 stars of 1600 training EOSs; scatter / 95th percentile on EOSs not used in the fit, %):

    ln(M₀/M) = 0.12453 + 0.14109 δ                                                       [0.36 / 0.96]
    ln Ī     = 2.3029 − 1.5763 δ + 0.88131 δ² − 0.37825 δ³ − 0.25934 σ²                  [2.26 / 4.04]
    ln Q̄     = 1.4321 − 2.0788 δ + 0.46804 δ² − 0.69904 σ + 0.48456 δσ + 4.2622 δ⁴σ      [2.44 / 4.54]
    1 − R_pc = σ (0.64409 − 0.171 δ − 0.22659 δ² − 0.30508 σ + 1.043 δ³σ)                [3.02 / 5.73]
    T/W      = σ (0.21432 + 0.037641 δ − 0.036107 δ² − 0.80232 δ²σ + 1.8793 δ⁵σ + 9.7765 δ⁴σ²)  [4.48 / 8.33]
    χ        = Ī √(σ C³)    (exact, no fit)

- The same pQCD fit evaluated on the EOS/106 family is offset by +0.04 % (M₀/M), +0.8 % (Ī, χ), +1.0 % (Q̄), +1.1 % (1 − R_pc), +1.1 % (T/W), less than the scatter.
- M₀ uses a baryon mass of 1.66 × 10⁻²⁴ g (RNS), 0.03 % below the atomic mass unit. With the neutron mass M₀/M would be 0.9 % larger, more than twice the scatter. State the convention.
- Both EOS families have M_TOV ≥ 2.19 M☉ (median 2.39–2.41). The downward revision of PSR J0348+0432 (2.01 → 1.806 ± 0.037 M☉) therefore does not touch them, but EOSs with M_TOV between 2.0 and 2.19 M☉ are not covered, although PSR J0740+6620 (2.08 ± 0.07 M☉) allows them. PSR J0952−0607 (2.35 ± 0.11 M☉), if confirmed, would disfavour a large part of the sets.

## 3. Derived quantities for 11 stars (22 published analyses)

See `stars/applications.md` for the full table. Examples (68 %, measurement and relation error in quadrature; pQCD fit; M and R errors treated as uncorrelated):

| star, analysis | C | σ | χ | I (10⁴⁵ g cm²) | M_b (M☉) | 1 − R_pc (%) |
|---|---|---|---|---|---|---|
| J0740+6620, Salmi+ 2024 | 0.240 | 0.0355 | 0.167 −0.020 +0.025 | 2.91 −0.37 +0.45 | 2.42 −0.10 +0.10 | 2.09 −0.54 +0.74 |
| J0437-4715, Choudhury+ 2024 | 0.181 | 0.0098 | 0.090 −0.009 +0.011 | 1.46 −0.15 +0.18 | 1.58 −0.05 +0.05 | 0.65 −0.13 +0.16 |
| J0437-4715, Miller+ 2026 | 0.158 | 0.0150 | 0.112 −0.023 +0.020 | 1.84 −0.38 +0.35 | 1.58 −0.06 +0.06 | 1.01 −0.36 +0.38 |
| J0437-4715, Stammler+ 2026 (preprint) | 0.179 | 0.0095 | 0.089 −0.005 +0.005 | 1.36 −0.09 +0.10 | 1.54 −0.05 +0.05 | 0.64 −0.07 +0.08 |
| J0030+0451, Kini+ 2026 | 0.166 | 0.0185 | 0.124 −0.018 +0.021 | 1.76 −0.37 +0.45 | 1.60 −0.22 +0.24 | 1.23 −0.34 +0.43 |
| J0614-3329, Mauviard+ 2025 | 0.204 | 0.0235 | 0.138 −0.019 +0.021 | 1.24 −0.18 +0.21 | 1.63 −0.09 +0.08 | 1.51 −0.41 +0.51 |
| J1614-2230, Mauviard+ 2026 (preprint) | 0.274 | 0.0176 | 0.117 −0.012 +0.019 | 1.94 −0.21 +0.31 | 2.31 −0.05 +0.05 | 0.96 −0.26 +0.41 |
| SAX J1810.8-2609, Suleimanov+ 2020 (M fixed, i = 60 deg) | 0.180 | 0.1045 | 0.291 −0.022 +0.022 | 1.72 −0.13 +0.13 | 1.67 −0.01 +0.01 | 6.54 −0.93 +0.99 |

- The measurement error dominates everywhere (I: 6–55 %, typically 10–20 %, against 2.2 % from the relation). Different analyses of the same pulsar differ by more than the relation's error: I of J0437−4715 is 1.36 to 1.84.
- These values contain no information beyond M, R and spin. They must not be fed back into an EOS inference that uses the same M and R.
- J1614−2230, J2124−3358 and Aql X-1: 9 %, 22 % and 8 % of the posterior lie outside the fitted C range and were dropped.

When the relation's own error starts to matter (1.4 M☉, 12 km, 200 Hz; 68 % half-width in %):

| M, R known to | I | M_b | Q̄ | 1 − R_pc |
|---|---|---|---|---|
| 7 %, 8 % (NICER, no radio mass) | 16.0 | 7.9 | 19.3 | 25.6 |
| 3 %, 5 % | 8.8 | 3.4 | 10.6 | 15.7 |
| 1 %, 3 % | 4.8 | 1.2 | 5.7 | 9.2 |
| 1 %, 1 % | 2.1 | 1.1 | 2.6 | 3.2 |
| error of our relation | 2.2 | 0.4 | 2.7 | 3.1 |

So relations in (C, σ) are precise enough until radii are known to about 1 %. Tighter relations would not improve today's results.

## 4. Where our relations could change a result now: the star's shape in pulse-profile modelling

(1 − R_pc)/σ at σ = 0.02:

| C | 0.15 | 0.17 | 0.20 | 0.23 | 0.25 | 0.275 |
|---|---|---|---|---|---|---|
| our fit, pQCD | 0.671 | 0.667 | 0.647 | 0.610 | 0.581 | 0.545 |
| our fit, EOS/106 | 0.654 | 0.650 | 0.635 | 0.609 | 0.585 | 0.548 |
| AlGendy & Morsink 2014 (used by all NICER analyses with an oblate star) | 0.634 | 0.613 | 0.582 | 0.551 | 0.530 | 0.505 |
| Mauviard+ 2026 (fitted for PSR J1614−2230 only) | – | – | 0.639 | 0.582 | 0.545 | 0.510 |

- Our stars are flatter than AlGendy & Morsink's formula by 3–6 % of the flattening at C = 0.15 and 6–11 % for 0.17 ≤ C ≤ 0.275, on both families (their fit used seven EOSs).
- Mauviard+ 2026 found the same direction with another code (LORENE/nrotstar) and 1000 other EOSs: residuals of about 10 % (up to 15 %) of the AM14 oblateness, "a few percent" more oblateness, and a radius of J1614−2230 larger by about 180 m. Their formula and ours agree to about 1 % at C = 0.20 but differ by 5–7 % for C = 0.23–0.275. This difference is unexplained (different EOS sets, codes, or their restriction to one mass and spin) and should be resolved before our formula is proposed to replace theirs.
- In the radius of the pole the difference to AM14 is small: 5–12 m for J0437 and J0030, about 20 m (0.17 %) for J0740+6620, 30–45 m (0.3 %) for a 550 Hz burster such as EXO 0748−676. Above σ ≈ 0.13 the sign changes, because AM14 is linear in σ (its fit covers σ ≤ 0.1). A small change of shape can still move an inferred radius by more, because it changes which rays reach the observer: Mauviard+ 2026 found 180 m.
- We only have the pole-to-equator ratio. A pulse-profile code also needs R(θ) between them, its slope, and the surface gravity g(θ). Those are not yet in our data.

## 5. Two uses that connect different measurements

| input | relation | R_e, pQCD fit (km) | R_e, EOS/106 fit (km) |
|---|---|---|---|
| J0737−3039B, M_b = 1.366–1.375 M☉ (Podsiadlowski+ 2005, no mass loss), M = 1.2489 M☉ | M₀/M(C) | 11.75 −0.40 +0.44 | 11.62 −0.41 +0.45 |
| J0737−3039B, M_b = 1.360 ± 0.002 M☉ (Kitaura+ 2006, with mass loss) | M₀/M(C) | 12.61 −0.46 +0.50 | 12.49 −0.47 +0.51 |
| J0737−3039A, if I = 1.4 × 10⁴⁵ g cm² were measured to 10 % | Ī(C) | 11.88 −0.79 +0.77 | 12.06 −0.81 +0.78 |
| J0737−3039A, if I were measured to 3 % | Ī(C) | 11.88 ± 0.28 | 12.06 ± 0.28 |

- The J0737−3039B result depends on the hypothesis that the star formed in an electron-capture supernova, and on the assumed mass loss (0.9 km between the two rows). It is a consistency test, not a radius measurement. The relation contributes ± 0.4 km, the largest single error for a fixed scenario.
- For J0737−3039A the radius follows from I alone, without a radius measurement; combined with a NICER-type radius it would be the first test of the relation itself.

## 6. How to use the relations correctly

1. Work with posterior samples of (M, R_e), not with medians and errors: compute C, σ and the output for each sample. The samples for nearly all NICER analyses are public on Zenodo.
2. Add the relation's error as one common random offset for all stars (the residual is a property of the EOS, the same for every star); it does not average down with more stars.
3. Quote the shift between the two EOS families separately.
4. Stay inside the range: 0.10 ≤ C ≤ 0.317, σ ≤ 0.25, M ≥ 1 M☉, uniform rotation, cold matter, no strong phase transition.
5. State the baryon-mass convention.
6. For EOS constraints use the M–R posteriors directly in an EOS inference. Relations are for derived quantities of single stars, for shape and quadrupole inside a modelling code, and for tests between two measured quantities.

## 7. Not done

- No posterior samples were downloaded, so the correlation of M and R is not included.
- No surface gravity or full surface shape; no resolution study of these slow rows beyond the existing RNS verification (R_pc at the grid used is good to about 2 × 10⁻⁵ in the ratio, i.e. 0.2–0.3 % of the flattening at σ = 0.01).
- The relations were not refitted on sets with M_TOV between 2.0 and 2.19 M☉.
