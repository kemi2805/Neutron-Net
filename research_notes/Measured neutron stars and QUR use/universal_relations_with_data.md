# Quasi-universal relations of neutron stars applied to observational data (methods, numbers, pitfalls; state December 2026)

**How to read the source tags.** [F] = the full text was opened and the abstract plus the passages relevant to the statement were read (not cover to cover). [A] = only the abstract was read. "UR" = quasi-universal (EOS-insensitive) relation. Symbols: C = GM/(R_e c²), σ = Ω²R_e³/(GM), χ = cJ/(GM²), Ī = c⁴I/(G²M³), Q̄ = normalised quadrupole, Λ = dimensionless tidal deformability. Items under "Inferences" are conclusions or small calculations of the note writer, not statements of the papers.

## 1. Pulse-profile modelling: shape functions and effective gravity

### Takeaway
All NICER mass–radius analyses already contain a UR: the oblate-Schwarzschild (OS) surface R(θ; C, σ), normally in the AlGendy & Morsink (2014) form. At 200–350 Hz its error is small against the statistical error; it starts to matter near and above 600 Hz, and the 2026 tests identify the polar-to-equatorial radius relation as the limiting ingredient. No published work was found that gives the M and R bias from a full Bayesian fit.

### Cited Findings
**Origin and present use**
- Morsink et al. 2007 introduced the OS approximation (Schwarzschild exterior plus oblate surface). Oblateness must be included above about 300 Hz; below that a spherical star with Doppler terms recovers M/R. Shape-fit errors are below 1 %. [Morsink+ 2007, astro-ph/0703123, doi 10.1086/518648](https://arxiv.org/abs/astro-ph/0703123) [F]
- AlGendy & Morsink 2014 (AM14) give shape and effective gravity as functions of C and σ (their Ω̄²) and latitude: R(θ) = R_e[1 + o₂ cos²θ], o₂ = σ(−0.788 + 1.030 C) in the slow-rotation fit (σ ≤ 0.1, rms 0.001). The pole–equator difference of g is about 20 % near 600 Hz. Their moment-of-inertia fit has rms 0.01 on a typical value 0.4, i.e. about 3 %. Coefficients differ by up to 5 % from Bauböck+ 2013, mainly through the choice of EOSs. [AlGendy & Morsink 2014, 1404.0609, doi 10.1088/0004-637X/791/2/78](https://arxiv.org/abs/1404.0609) [F]
- The NICER codes use the AM14 formula. Oblateness is significant for ν ≳ 200 Hz; the shape-function error was estimated at about 0.1 % for a 200 Hz test star; for ≥ 600 Hz the authors advise examining a shape function made for rapid rotation. [Bogdanov+ 2019, 1912.05707, doi 10.3847/2041-8213/ab5968](https://arxiv.org/abs/1912.05707) [F]
- Later analyses keep OS + AM14: PSR J0437−4715 [Miller+ 2025/26, 2512.08790, doi 10.3847/2041-8213/ae5057](https://arxiv.org/abs/2512.08790) [F]; the 447.9 Hz accreting pulsar SRGA J144459.2−604207 with NICER + IXPE, where the authors consider the approximation sufficient below about 600 Hz [Dorsman+ 2026, 2605.18731, doi 10.1093/mnras/stag1340](https://arxiv.org/abs/2605.18731) [F].
- Review statements: at 200–300 Hz the deviation from a sphere is a few per cent; the NICER systematics explored so far have at most a minor effect, and in synthetic tests the radius was not displaced systematically by more than about 1σ. [Miller 2026 review, 2609.36169, doi 10.1146/annurev-nucl-100824-043815](https://arxiv.org/abs/2609.36169) [F]

**How large is the bias?**
- Silva, Pappas, Yunes & Yagi 2021 is the only radius-bias number found. Setup: injected SLy4 stars at 414–1042 Hz, one point-like spot, restricted likelihood (not a full parameter estimation), assumed statistical error δR/R = 0.20 (low inclination) and 0.05 (high inclination). Pulse profiles differ by ≲ 1 %, up to about 30 % at some phases for the fastest star. All shape formulas recover R_e to < 2 % at high inclination at all spins and to < 10 % at low inclination. [Silva+ 2021, 2008.05565, doi 10.1103/PhysRevD.103.063038](https://arxiv.org/abs/2008.05565) [F]
- The same paper, low inclination, AM14 with original coefficients, recovered median versus injected R_e: 414 Hz 11.74 / 12.00 km; 583 Hz 12.04 / 12.27; 711 Hz 12.35 / 12.57; 815 Hz 12.65 / 12.90; 904 Hz 12.94 / 13.27; 979 Hz 13.20 / 13.70; 1042 Hz 13.42 / 14.19 (widths about ±1–1.7 km). Worst case 7.6 % with the original coefficients, 5.8 % with refitted ones. Conclusion of the authors: the shape systematic is subdominant for NICER. [Silva+ 2021](https://arxiv.org/abs/2008.05565) [F]
- Ngo, Amason & Morsink 2026 test five shape functions against RNS surfaces (7 EOSs, 882 models, up to 800 Hz). They quote no M or R bias (no inference was done). [Ngo+ 2026, 2608.27744, doi 10.1103/6tlc-vjx9](https://arxiv.org/abs/2608.27744) [F]
  - Neural-network shape of Papigkiotis+ 2025: maximum surface error 0.25 % **only if the true RNS polar radius is supplied**; 2.77 % with the published polynomial for R_pole/R_e, which is all an application has. For small eccentricity parameter ε < 0.1 the change is 0.02 % → 0.36 %.
  - Silva+ 2021 slow formula: maximum 1.12 % (ε ≤ 0.1), 5.12 % (all). AM14: 0.56 % (ε ≤ 0.1), 44 % (all, outside its fitted range).
  - The network is irregular below its training range (ε < 0.0328, i.e. pulsars near 200 Hz), and its derivative network has errors of about 2 % near the pole where training points were missing.
  - The error of the solid-angle element is about twice the relative radius error plus a term from the slope R′(θ) that grows towards the limb. For a PSR J0740+6620-like star (1.99 M_sun, 12.60 km, 348 Hz) AM14 has a radius error of about 0.2 %, but the solid angle of some spots is underestimated by about 10 % for about 20 % of the phase.
  - Simple polynomial corrections in (cos θ, C, σ) lower the errors of AM14 and Silva+ about tenfold, to mostly ±0.5 % (5–95 %), also for EOSs left out of the fit; a few fast models remain near ±4 %.
  - Advice: impose known quantities (R_e), model shape and slope together, improve the polar radius, calibrate on the range of (C, σ) used, keep errors smooth.

**New relations offered for this use (2023–2026)**
- 70 EOSs; relations for eccentricity, R_p/R_e, g at pole and equator and the maximum slope; networks for R(θ), its logarithmic derivative and g(θ) better than 1 %. In the text the polynomial for the axis ratio has errors ≤ 2.79 % over σ ≤ 0.961, < 0.43 % for slow rotators; eccentricity ≤ 4.57 %; g_pole ≤ 3.07 %. [Papigkiotis+ 2025, 2501.18544, doi 10.1103/PhysRevD.111.083056](https://arxiv.org/abs/2501.18544) [F]
- Related: machine-learned relations [Papigkiotis & Pappas 2023, 2303.04273, doi 10.1103/PhysRevD.107.103050](https://arxiv.org/abs/2303.04273) [A]; network relations mostly within 1 % [Papigkiotis+ 2025b, 2508.05850, doi 10.1103/j8rw-vy8y](https://arxiv.org/abs/2508.05850) [A].
- Axis ratio from the spin fraction: R_p/R_e = 1 − b₂(χ/χ_Kepler)², b₂ ≈ 0.40–0.41, very small scatter over > 10⁶ EOSs; suggested for X-ray surface models. The input χ/χ_Kepler is not directly measured. [Musolino+ 2024, 2307.03225, doi 10.3847/1538-4357/ad1758](https://arxiv.org/abs/2307.03225) [F]

**Other effects of the same or larger size**
- Correct treatment of the surface redshift in OS changes the flux of PSR J0740+6620 by < 1 % with no effect on its M and R; it should be included near 600 Hz. [Jakab & Morsink 2025, 2507.02234, doi 10.3847/1538-4357/ae0e54](https://arxiv.org/abs/2507.02234) [A]
- Synthetic data for 1.6 M_sun, 10 km, 25–700 Hz: the radius interval does not improve above about 200 Hz in that case. [Bootsma+ 2025, 2502.07471, doi 10.1093/mnras/staf259](https://arxiv.org/abs/2502.07471) [A]

### Inferences
- A relation R_p/R_e(C, σ) accurate to well below 1 % addresses exactly the quantity that Ngo+ find limiting. To be usable in a pulse-profile code it also needs a full R(θ) with a consistent slope R′(θ), a calibration that includes σ ≲ 0.03 (most NICER pulsars), and a test on EOS families that were left out.
- Size of the effect with the AM14 coefficients above (own calculation, illustrative M and R): PSR J0740+6620 (1.99 M_sun, 12.6 km, 348 Hz) σ ≈ 0.036, R_p/R_e ≈ 0.980; a 1.44 M_sun, 13 km star at 205.5 Hz σ ≈ 0.019, R_p/R_e ≈ 0.988; 2.35 M_sun, 12 km at 709 Hz σ ≈ 0.11, R_p/R_e ≈ 0.946; 1.4 M_sun, 12 km at 600 Hz σ ≈ 0.13, R_p/R_e ≈ 0.92. A better relation cannot change the present NICER radii noticeably; accreting pulsars at 400–600 Hz are the useful target.
- C and σ both contain M and R_e, so inside a sampler the shape must be recomputed for each (M, R_e) sample at fixed measured ν, not evaluated once at the median.

### Gaps
- No full Bayesian M–R bias study for shape-function errors with realistic spots, atmosphere and background was found; Silva+ 2021 is a simplified study.
- The "Gao et al." shape-function paper named in the task could not be identified.
- Bias caused by the effective-gravity relation alone (through the atmosphere) was not found as a separate number.

## 2. Moment of inertia, quadrupole and spin from M, R or Λ; tests of general relativity

### Takeaway
I–Love is good to below 1 % and I–C to about 10 % at worst, so at present the measured Λ or C sets the error of the inferred I and Q; the exception is the surface eccentricity. GR tests exist only in weak form, because no pulsar has both an independently measured I and a measured R or Λ.

### Cited Findings
**From gravitational-wave Λ**
- PSR J0737−3039A from GW170817: Λ_1.4 → Λ(1.338 M_sun) → I. Relations fitted to 53 EOSs, maximum errors ≤ 3 % (Λ–Λ_1.4) and ≤ 0.6 % (I–Love), propagated as Gaussian errors. Result I = 1.15 (+0.38/−0.24) × 10⁴⁵ g cm² (90 %), χ = 0.020 (+0.007/−0.004). Disagreement with a later timing value would signal a failure of the assumptions. [Landry & Kumar 2018, 1807.04727, doi 10.3847/2041-8213/aaee76](https://arxiv.org/abs/1807.04727) [F]
- Extension to double neutron stars, millisecond pulsars and bursters: maximum residual taken as half-width of the 90 % interval of a Gaussian; R_1.4 = 10.9 (+1.9/−1.5) km (90 %) from Λ_1.4 = 190 (+390/−120); with six bursters Λ_1.4 = 196 (+92/−63); millisecond pulsars χ ~ 0.1, pulsars in double neutron stars χ ~ 0.01. Caution given for hot stars and strong phase transitions. [Kumar & Landry 2019, 1902.04557, doi 10.1103/PhysRevD.99.123026](https://arxiv.org/abs/1902.04557) [F]

**From NICER M and R**
- PSR J0030+0451 (205.53 Hz). NICER M–R samples → C → Ī, λ̄, Q̄, eccentricity. Relations in C have maximum error about 10 % (mean about 1 %), I–Love about 1 %. Error model: σ_y = ε_max y_fit/1.645, marginalised over C. [Silva, Holgado, Cárdenas-Avendaño & Yunes 2021, 2004.01253, doi 10.1103/PhysRevLett.126.181101](https://arxiv.org/abs/2004.01253) [F]

| Quantity (68 %) | Miller+ samples | Riley+ samples |
|---|---|---|
| Ī | 13.1 +1.3/−1.1 | 14.2 +2.6/−1.9 |
| λ̄ | 497 +192/−128 | 675 +552/−269 |
| Q̄ | 5.92 +0.73/−0.61 | 6.50 +1.38/−1.03 |
| I [10⁴⁵ g cm²] | 1.71 +0.64/−0.48 | 1.42 +0.81/−0.53 |
| Q [10⁴³ g cm²] | 1.49 +0.63/−0.49 | 1.27 +0.74/−0.45 |
| eccentricity | 0.156 +0.025/−0.021 | 0.158 +0.029/−0.028 |

- In that work the observational error dominates Ī, λ̄ and Q̄, but for the eccentricity the error of the relation is the larger one. Transfer to PSR J0737−3039A gives I = 1.68 (+0.53/−0.48) or 1.64 (+0.52/−0.37) × 10⁴⁵ g cm². [Silva+ 2021](https://arxiv.org/abs/2004.01253) [F]
- From measured gravitational redshifts of isolated stars: RBS 1223 (z = 0.16 +0.03/−0.02), RX J0720.4−3125 (0.205 +0.006/−0.003), RX J1856.5−3754 (0.22 +0.06/−0.12) → Ī, λ̄, Q̄ through relations in z (which is a function of C only for a static star), with a 10 % tolerance; the authors report that λ̄(z) is not universal. [Chatterjee & Nath 2025, 2502.04943](https://arxiv.org/abs/2502.04943) [F]
- Relations for I, f-mode and Λ written directly in (M, R) instead of C: mean relative error listed as 0.019 against 0.774 for I–C (unit unclear in the table); applied to J0030 and J0740. [Wu & Wen 2025, 2503.03981, doi 10.1088/1674-1137/ad9301](https://arxiv.org/abs/2503.03981) [F]

**Double pulsar timing**
- The Lense–Thirring part of the periastron advance of J0737−3039A is −3.77 × 10⁻⁴ I₄₅ deg/yr, over 30 times the measurement error, so I must be known to extract the masses. The authors take I_A ≈ 1.15–1.48 × 10⁴⁵ (95 %) from a multimessenger radius with a radius–moment-of-inertia relation. Timing alone gives I_A < 3.0 × 10⁴⁵ (90 %), which through a UR is R < 22 km. Inverting the logic, a scale factor of the Lense–Thirring term is 0.7 ± 0.9, consistent with GR but weak and, as they stress, not a generic test. [Kramer+ 2021, 2112.06795, doi 10.1103/PhysRevX.11.041050](https://arxiv.org/abs/2112.06795) [F]
- Direct EOS inference instead of a UR: I_A ≈ 1.30 × 10⁴⁵; for quark stars ≈ 1.55 (+0.13/−0.11) × 10⁴⁵; I–C fits must be separate for (hybrid) neutron stars and quark stars. [Miao+ 2022, 2107.07979, doi 10.1093/mnras/stac2015](https://arxiv.org/abs/2107.07979) [F]
- Outlook: five promising pulsars for a moment-of-inertia measurement [Hu & Freire 2024, 2403.18785, doi 10.3390/universe10040160](https://arxiv.org/abs/2403.18785) [A]; PSR J1757−1854 to about 10 % by 2040 [Fonseca 2025, 2512.00963](https://arxiv.org/abs/2512.00963) [A].

**Tests of gravity with two measurements**
- I_1.4 (from NICER) with λ_1.4 (GW170817) on the I–Love plane: dynamical Chern–Simons scale α^(1/2) ≤ 8.5 km (90 %), seven orders of magnitude below the earlier bound. [Silva+ 2021](https://arxiv.org/abs/2004.01253) [F]
- Love–C with NICER and LIGO/Virgo for scalar-Gauss–Bonnet gravity: inconclusive at present accuracy. [Saffer & Yagi 2021, 2110.02997, doi 10.1103/PhysRevD.104.124052](https://arxiv.org/abs/2110.02997) [A]

**Validity of the relations for spinning stars**
- The usual I-Love-Q numbers are normalised with the mass of the non-rotating background star, not the observable mass; equating them is adequate only for χ < 0.1. [Aranguren+ 2025, 2512.09554, doi 10.1088/1742-6596/3177/1/012041](https://arxiv.org/abs/2512.09554) [A]
- At 716 Hz leading-order Hartle–Thorne is low by 2–13 % in mass, 6–29 % in J and 6–23 % in quadrupole. [Conde-Ocazionez+ 2026, 2611.36737](https://arxiv.org/abs/2611.36737) [A]
- I and T/W of a rotating star from M, R, I of the static star with the same central density: maximum error 1.8 % and mean 0.24 % for I, about per cent level at mass shedding; used in an EOS inference with synthetic data (M, R_e, spin, two f-mode frequencies), robust to about 1 %. [Krüger & Völkel 2023, 2309.05643, doi 10.1103/PhysRevD.108.124056](https://arxiv.org/abs/2309.05643) [F]
- Relations for rotating stars from nine EOS parametrisations (320 EOSs each), meant for EOS-inference codes: 99th percentile of the error < 1.6 % for most, 2.8 % for I, 4.6 % for T/W; clearly worse if stars below about 1 M_sun are included. [Krüger & Celato 2025/26, 2509.11882, doi 10.1093/mnras/stag1522](https://arxiv.org/abs/2509.11882) [F]
- Heavy baryons, I-C-Q for rapid rotation: deviations of order 10 %. [Roy 2025, 2507.03664, doi 10.1088/1475-7516/2025/11/052](https://arxiv.org/abs/2507.03664) [A]
- 110 relations among 11 multipole and tidal parameters, the best with 1–2 % maximum error. [Miyazono+ 2026, 2612.18223](https://arxiv.org/abs/2612.18223) [A]

### Inferences
- The Chern–Simons bound uses an I that was itself obtained from M and R with the GR I–C relation (checked by the authors for the modified theory), so it is not a test with two directly measured quantities. A clean test needs I from pulsar timing and Λ or R of a star of the same mass.
- Relations that use the actual mass and equatorial radius of the rotating star (as the reader's do) avoid the normalisation error above χ ~ 0.1, but must not be mixed with I-Love-Q fits normalised with the background mass.
- For measured M, R and ν, Q̄ and Ī from the reader's relations carry the error of C. A 10 % error of C cannot be repaired by a 0.1 % relation; report both parts separately.

### Gaps
- No 2025–2026 I-Love-Q test of GR with two independent measurements was found.
- The review of Yagi & Yunes [1608.02582](https://arxiv.org/abs/1608.02582) was downloaded but not read.
- The unit of the relative errors in Wu & Wen (fraction or per cent) could not be decided.

## 3. Gravitational waves: binary Love, I-Love-Q, Love–C

### Takeaway
URs are standard in GW analysis: Love–Q fixes the spin-induced quadrupole, binary Love ties Λ₁ and Λ₂, Love–C gives radii. They are harmless at GW170817 quality, but several independent studies find that they become the dominant systematic for third-generation detectors.

### Cited Findings
**Established use**
- Binary Love Λ_a(Λ_s, q): accurate to ≲ 10 %; residual modelled as a Gaussian whose mean and width depend on (Λ_s, q) and marginalised. Tidal uncertainties shrink by a factor 2–10; the relation sets a floor of about 10 % on tidal parameters at any SNR; no bias in injections at SNR 15 and 30. [Chatziioannou, Haster & Zimmerman 2018, 1804.03221, doi 10.1103/PhysRevD.97.104036](https://arxiv.org/abs/1804.03221) [F]
- GW170817 radii: binary Love plus C–Λ (error a zero-mean Gaussian with σ = 6.5 %/3; a uniform ±6.5 % gives no change): R₁ = 10.8 (+2.0/−1.7), R₂ = 10.7 (+2.1/−1.5) km, Λ_1.4 = 190 (+390/−120) (90 %). Without binary Love: 11.8 (+2.7/−3.3) and 10.8 (+2.9/−3.0) km, i.e. the relation cuts the width from 5.9 to 3.6 km. With a parametrised EOS that must support observed pulsar masses: 11.9 ± 1.4 km for both. [Abbott+ 2018, 1805.11581, doi 10.1103/PhysRevLett.121.161101](https://arxiv.org/abs/1805.11581) [F]
- Love–Q sets the quadrupole from Λ in the waveform; this did not noticeably change the tidal results for GW170817. [Abbott+ 2019, 1805.11579, doi 10.1103/PhysRevX.9.011001](https://arxiv.org/abs/1805.11579) [F]
- The spin–quadrupole term dominates the EOS effect for rapid spins and is degenerate with masses and spins; a wrong term biases the result. [Harry & Hinderer 2018, 1801.09972, doi 10.1088/1361-6382/aac7e3](https://arxiv.org/abs/1801.09972) [A] Deviations from Love–Q are testable only for highly spinning stars at design sensitivity, and measurable with third-generation detectors. [Samajdar & Dietrich 2020, 2002.07918, doi 10.1103/PhysRevD.101.124014](https://arxiv.org/abs/2002.07918) [A]
- Recent practice compares priors: the sub-threshold candidate GW231109_235456 was analysed with uniform Λ, with binary Love, and with direct sampling of an EOS set; R_1.4 = 13.35 (+1.70/−1.41) km (default, heavy-pulsar constraint included, 90 %) against 13.30 (+1.59/−1.56) km (UR), practically the same. [Wouters+ 2025/26, 2510.22290](https://arxiv.org/abs/2510.22290) [F] EOS-informed normalising-flow priors as a replacement of URs were applied to GW170817, GW190425 and GW230529. [Wouters+ 2025, 2511.22987, doi 10.1103/8t5h-y4lf](https://arxiv.org/abs/2511.22987) [F]

**Bias and error studies**
- Kastaun & Ohme 2019: lower bounds on Λ and R in GW170817 papers are mostly prior-driven; using a UR outside the range of its calibration EOSs is self-contradictory; the binary-Love fit has a pole and negative Λ₁ at low Λ_s, which excludes a region artificially; C–Λ is unreliable at 1.14 M_sun for Λ ≲ 500. [1909.12718, doi 10.1103/PhysRevD.100.103023](https://arxiv.org/abs/1909.12718) [F]
- Carson+ 2019: refitting on EOSs consistent with GW170817 lowers the EOS scatter by about 60 % (binary Love), 70 % (C–Love) and 50 % (I-Love-Q); radius scatter 880 → 360 m. Maximum relative variation, unconstrained → constrained (their Table II): Ī–Λ 0.0077 → 0.0031, Q̄–Λ 0.013 → 0.0047, Ī–Q̄ 0.015 → 0.0057, C–Λ 0.072 → 0.022, R–Λ 0.056 → 0.022, binary Love 0.57 → 0.21 (q = 0.9), 0.25 → 0.083 (q = 0.75), 0.038 → 0.018 (q = 0.5). I-Love-Q and C–Love survive for hybrid stars, binary Love fails for a mixed hybrid–hadronic binary. Systematic and statistical errors become equal at Voyager class. [1903.03909, doi 10.1103/PhysRevD.99.083016](https://arxiv.org/abs/1903.03909) [F]
- Kashyap+ 2022: residuals reach 25 % at extreme Λ_s. They are fixed for each EOS and are not random numbers, so marginalising with a Gaussian can itself add error; the authors propose an EOS-by-EOS correction for model selection. [2209.02757, doi 10.1103/PhysRevD.106.123001](https://arxiv.org/abs/2209.02757) [F]
- Huxford+ 2024: radius errors about 500 m for current/upgraded detectors, 200/100/50 m with one/two/three next-generation detectors; UR systematics dominate there unless corrected. [2307.05376, doi 10.1103/PhysRevD.109.103035](https://arxiv.org/abs/2307.05376) [F]
- Suleiman & Read 2024: C(Λ), I(Λ), I(C) refitted with three EOS sets (nuclear models, 5 × 10⁴ metamodels, Gaussian processes); C(Λ) maximum error about 6 %, I(Λ) below 1 %. At O4/NICER sensitivity the way of marginalising is irrelevant; for Cosmic Explorer/Einstein Telescope a Gaussian residual overstates the radius precision by about a factor 2 against a uniform one. Direct EOS inference is then more precise; today both are equivalent. [2402.01948, doi 10.1103/PhysRevD.109.103029](https://arxiv.org/abs/2402.01948) [F]
- Legred+ 2024 (non-parametric EOSs): the systematic error of C–Love is about 30 % and that of binary Love about 50 % of the current statistical error; I-Love-Q is good beyond ten times current sensitivity; phase transitions worsen the binary-Love loss tenfold; even a perfect Λ_1.4 leaves about 2 km spread in R_1.4; UR analyses may down-rank hybrid EOSs artificially. EOSs with several stable branches were left out. [2310.10854, doi 10.1103/PhysRevD.109.023020](https://arxiv.org/abs/2310.10854) [F]
- "Doppelgänger" EOSs with radii different by up to 0.5 km have nearly the same Λ at all masses (ΔΛ ≲ 30), through a phase transition at low density. [Raithel & Most 2023, 2208.04294, doi 10.1103/PhysRevLett.130.201403](https://arxiv.org/abs/2208.04294) [F]; [2208.04295, doi 10.1103/PhysRevD.108.023010](https://arxiv.org/abs/2208.04295) [A]
- Williams+ 2026 (Einstein Telescope, two extreme EOSs, the 20 loudest of 1000 events, SNR 195–668): taking Love–Q as exact biases χ_eff, chirp mass and Λ̃ for specially constructed systems with both spins 0.15; freeing the quadrupole removes the bias. Binary Love leaves Λ̃ unbiased but shifts δΛ̃; component Λ errors reach 64–90 %. In the hierarchical EOS result Λ is about 5 % high at 1 M_sun for one EOS and correct by 1.75 M_sun. Overall population bias mostly negligible, but URs do not improve the EOS accuracy either; waveform systematics are larger. [2602.14659, doi 10.1103/c862-2dvz](https://arxiv.org/abs/2602.14659) [F]
- Williams & Dietrich 2026: Love–Q extended to 0.15 ≤ |χ| ≤ 0.6 with RNS models of 128 EOSs; median absolute error 1.66 % against 4.88 % for the slow-rotation relation (66 % lower). In a population with independent spins, mass–spin degeneracies still dominate: χ_eff improves for |χ_a| > 0.3 at the cost of chirp mass and mass ratio. [2609.19975, doi 10.1103/ml9w-26xv](https://arxiv.org/abs/2609.19975) [F]

### Inferences
- The reader's Q̄(C, σ) or Q̄(χ, Ī) is relevant here only for fast components (χ ≳ 0.15); for the observed binaries (χ ~ 0.01–0.02) the slow-rotation relation is sufficient.
- A chain Λ → C → R/other quantities inherits the C–Λ scatter of about 6 %, which hides the 0.01–1 % accuracy of the rotating-star relations.

### Gaps
- No quantified UR error for twin stars (several stable branches) was found.

## 4. Maximum mass and rotating-to-static corrections

### Takeaway
M_max,rot/M_TOV ≈ 1.20 (2016) has become 1.255 (2024), a shift larger than the originally quoted error, because the EOS prior changed. The resulting limits, M_TOV ≲ 2.2–2.3 M_sun, depend at least as strongly on the assumed fate of the GW170817 remnant as on the relation. For real fast pulsars the correction to a static star is small.

### Cited Findings
**The ratio and its use**
- M_max = (1.203 ± 0.022) M_TOV for uniform rotation; an improved I–C relation in the same paper. [Breu & Rezzolla 2016, 1601.06083, doi 10.1093/mnras/stw575](https://arxiv.org/abs/1601.06083) [A]
- GW170817, ratio 1.20 ± 0.02, core fraction 0.95 ± 0.06, blue ejecta 0.014 ± 0.010 M_sun: 2.01 ± 0.04 ≤ M_TOV ≲ 2.16 (+0.17/−0.15); ≲ 2.59 if the remnant did not rotate uniformly at collapse. [Rezzolla, Most & Weih 2018, 1711.00314, doi 10.3847/2041-8213/aaa401](https://arxiv.org/abs/1711.00314) [F]
- Energy argument for the same event with a ratio 1.16–1.21 and M_b = M + 0.075 M² in the analytic estimate. [Margalit & Metzger 2017, 1710.05938, doi 10.3847/2041-8213/aa991c](https://arxiv.org/abs/1710.05938) [F]
- With angular-momentum conservation only M_TOV ≲ 2.3 follows; assuming collapse at mass shedding (factor 1.2) forces a low value ≲ 2.1, so that conclusion comes from the assumption. [Shibata+ 2019, 1905.03656, doi 10.1103/PhysRevD.100.023015](https://arxiv.org/abs/1905.03656) [F]
- GW190814 secondary as a rotating star: χ between 0.49 (+0.08/−0.05) and 0.68 (+0.11/−0.05), M_TOV > 2.08 ± 0.04; with I–C the spin frequency is about 1.21 (1.14) kHz for R = 12.5 (13) km. [Most+ 2020, 2006.14601, doi 10.1093/mnrasl/slaa168](https://arxiv.org/abs/2006.14601) [F]
- More than 10⁶ EOSs with perturbative-QCD constraint: ratio 1.255 (+0.047/−0.040), about 4 % above 2016. It varies with the prior: lower bounds on M_TOV of 2.00/2.20/2.35 give 1.248/1.255/1.260 with, 1.240/1.244/1.248 without the QCD constraint. New limits M_TOV ≤ 2.24 (+0.07/−0.11) and 0.52 ≲ χ₂ ≲ 0.72 for GW190814. Other values cited there: 1.15–1.31 (Bozzola+ 2019), 1.227 (phase transition), 1.208 (heavy baryons). [Musolino+ 2024, 2307.03225, doi 10.3847/1538-4357/ad1758](https://arxiv.org/abs/2307.03225) [F]
- Hot remnant: with entropy per baryon 2–3 the limit relaxes to 2.15 (+0.18/−0.17) … 2.24 (+0.45/−0.44) M_sun. [Khadkikar+ 2021, 2102.00988, doi 10.1103/PhysRevC.103.055811](https://arxiv.org/abs/2102.00988) [A]
- Without the remnant argument (mass function plus EOS reconstruction): M_TOV = 2.25 (+0.08/−0.07) (68 %); the paper notes that UR-based bounds assume cold-star relations hold at tens of MeV. [Fan+ 2024, 2309.12644, doi 10.1103/PhysRevD.109.043052](https://arxiv.org/abs/2309.12644) [F] Maximum mass at mass shedding 2.73 ± 0.09 M_sun (68 %); PSR J0952−0607 and the companion of PSR J0514−4002E could be supramassive. [Tang+ 2026, 2504.21408, doi 10.3847/1538-4357/ae4d48](https://arxiv.org/abs/2504.21408) [F]

**Rotating to static**
- Mapping at **constant central density** from 32 EOSs, as a function of C_* and Ω/Ω_K, both directions; error typically < 2 % for Ω/Ω_K ≤ 0.8, up to 8 % near mass shedding; quark stars up to 5 % at 60 % of mass shedding. The equatorial compactness changes by < 1 % below 90 % of mass shedding. At fixed baryon mass the mapping is less universal. [Konstantinou & Morsink 2022, 2206.12515, doi 10.3847/1538-4357/ac7b86](https://arxiv.org/abs/2206.12515) [F] Examples (their Table 2):

| Static star | ΔM/M, ΔR_e/R at 200 Hz | 400 Hz | 600 Hz |
|---|---|---|---|
| 1.3 M_sun, 13 km | 0.7 %, 0.7 % | 2.8 %, 2.5 % | 7.2 %, 4.1 % |
| 1.4 M_sun, 11 km | 0.3 %, 0.4 % | 1.5 %, 1.4 % | 3.5 %, 2.7 % |
| 1.6 M_sun, 13 km | 0.5 %, 0.5 % | 2.2 %, 2.0 % | 5.5 %, 3.5 % |
| 1.8 M_sun, 12 km | 0.3 %, 0.3 % | 1.3 %, 1.3 % | 3.3 %, 2.5 % |
| 2.0 M_sun, 10 km | 0.1 %, 0.1 % | 0.5 %, 0.5 % | 1.2 %, 1.1 % |

- PSR J0952−0607 (709 Hz): the static-equivalent mass is lower by 0.026 M_sun (0.25σ) for a 12 km star; the lower bounds on M_max drop by about 0.015 M_sun. [Romani+ 2026, 2512.05099, doi 10.3847/1538-4357/ae28c5](https://arxiv.org/abs/2512.05099) [F]
- With and without rotation in an EOS inference that uses J0952−0607 (2.35 ± 0.17 M_sun): R_1.4 = 11.65 against 11.25 km, M_max = 2.45 (+0.42/−0.27) against 2.40 (+0.33/−0.25). [Wu+ 2025, 2502.09200](https://arxiv.org/abs/2502.09200) [F]

### Inferences
- The mapping must state what is held fixed. Constant central density (Konstantinou & Morsink) is right for comparing with a TOV curve in EOS inference; constant baryon mass (Suleimanov+, section 6) is right for spin-down of one star.
- Column order of the table above was checked by evaluating their Eq. (4) for 1.4 M_sun, 11 km, 600 Hz, which gives ΔM/M = 0.035.
- The change 1.203 ± 0.022 → 1.255 shows that the fit error of a relation over one EOS set does not cover the change to another set.

### Gaps
- Breu & Rezzolla 2016 and Khadkikar+ 2021 only as abstracts.

## 5. Baryon mass and binding energy

### Takeaway
M_b(M) alone is good to about 0.1 M_sun and cannot close a kilonova mass budget of a few 0.01 M_sun; relations that include the compactness reach a few per mille of M_b, but then the measured radius and the definition of the baryon mass set the error.

### Cited Findings
- BE ≈ 0.084 M² (M_sun) holds only to ±20 %; BE/M ≈ 0.6β/(1 − 0.5β), β = C. **The choice of the baryon mass (939 or 930 MeV) shifts BE/M by about 0.01.** Strongly softening EOSs deviate. [Lattimer & Prakash 2001, astro-ph/0002232, doi 10.1086/319702](https://arxiv.org/abs/astro-ph/0002232) [F]
- M_b = M + A M² with A = 0.080 (static) or 0.073 (with spin); residual up to 0.12 M_sun (M → M_b) and 0.09 (inverse), with spin 0.14/0.11; M_b = M + M²/R_1.4[km] is good to 1.8 %. The authors discuss the effect on the mass budget of merger remnants with ejecta ≲ 0.1 M_sun. [Gao+ 2020, 1905.03784, doi 10.1007/s11467-019-0945-9](https://arxiv.org/abs/1905.03784) [F]
- About 3 × 10⁴ EOSs: M_b = M(1 + a₂M), a₂ = 0.087 (others 0.075 and 0.080), residual ≲ 0.08 M_sun or ≲ 3 %; refit of BE/M against C with coefficients 0.5627 and 0.8633; atomic mass unit as baryon mass. Applied to PSR J0737−3039B (1.2489 ± 0.0007 M_sun): consistent with an electron-capture supernova (M_b = 1.366–1.375), marginally with 1.360 ± 0.002. [Garibay, Ecker & Rezzolla 2026, 2601.07931, doi 10.1103/tkm4-3pcr](https://arxiv.org/abs/2601.07931) [F]
- 62 EOSs, mean residual 0.39 % in M_b, combined with GW170817/NICER radii; for a collapse window 1.357–1.377 M_sun J0737−3039B fits, the companion of J1829+2456 is excluded, that of J1756−2251 needs 0.01–0.04 M_sun mass loss. [Holgado 2021, 2103.13605 (preprint)](https://arxiv.org/abs/2103.13605) [F]
- Joint GW170817 + NICER EOS inference: I_1.4 = 1.43 (+0.30/−0.13) × 10⁴⁵ g cm², Λ_1.4 = 390 (+280/−210), R_1.4 = 11.8 (+1.2/−0.7) km, BE_1.4 = 0.16 (+0.01/−0.02) M_sun, against 0.18 ± 0.03 from URs with GW data only. [Jiang+ 2019, 1909.06944, doi 10.3847/1538-4357/ab44b2](https://arxiv.org/abs/1909.06944) [F]
- Supernova neutrinos: a Galactic event in Super-Kamiokande gives the binding energy to about 11 % (3 % if energy equipartition is assumed, itself good only to a factor 2), and through BE(C) the compactness. [Gallo Rosso+ 2017, 1708.00760, doi 10.1088/1475-7516/2017/11/036](https://arxiv.org/abs/1708.00760) [F] The energy correlates with Λ; the minimum is about 1.5 × 10⁵³ erg, above 6 × 10⁵³ erg implies a massive star; SN 1987A gave 2–4 × 10⁵³ erg. [Reed & Horowitz 2020, 2008.06108, doi 10.1103/PhysRevD.102.103011](https://arxiv.org/abs/2008.06108) [A plus passages]
- A binding-energy statement should enter as a likelihood L(M_b | M_b(EOS, M)) in EOS inference. [Miller, Chirenti & Lamb 2019, 1904.08907](https://arxiv.org/abs/1904.08907) [F]

### Inferences
- A relation for M₀/M with sub-per-cent accuracy has meaning only together with the baryon mass used in it, because the convention alone moves M₀/M by up to 0.01. The RNS v2.0 source in the reader's project sets MB = 1.66 × 10⁻²⁴ g (`/Users/miler/Codes/Something_with_rns/source/rns.v2.0/consts.h`, line 19), i.e. about the atomic mass unit as in Garibay+ 2026; compare with other papers only after conversion. The rounding of this constant (1.66 against 1.6605) alone is 0.03 %, above the 0.01 % level.
- Error from C with the Lattimer–Prakash form (own calculation): at C = 0.15 an error of 5 % (10 %) in C changes M₀/M by 0.005 (0.011). Measured radii therefore dominate over a relation better than about 0.5 %.
- For J0737−3039B the published a₂ values 0.075, 0.080, 0.087 give M_b = 1.366, 1.374, 1.385 M_sun: the spread (0.019) exceeds the width of the electron-capture window (0.009). The formation argument is thus limited by the relation and the baryon-mass convention. This is a place where M₀/M(C, σ) could help, once a radius is known.
- For ejecta balances the two stars and the remnant share one EOS, so their residuals are correlated; use M_b(M, R) with a common R or EOS label instead of independent quadratic conversions.

### Gaps
- No paper was found that applies a rotating M₀/M(C, σ) relation to an observed fast pulsar.

## 6. Bursters, qLMXBs: rotation corrections to radii

### Takeaway
Between 500 and 700 Hz rotation shifts the inferred radius by some per cent to more than 1 km, and the sign depends on the method. It cannot be corrected by one universal factor.

### Cited Findings
- Blackbody-type spectral radii: neglecting spin **underestimates** the radius, by about 4 % for 1.4 M_sun, 12 km, 600 Hz; flux corrections 1–4 % (10 km, 600 Hz) and 2 % (pole-on) to 12 % (edge-on) for 15 km; empirical formula given. [Bauböck+ 2015, 1407.3277, doi 10.1088/0004-637X/799/1/22](https://arxiv.org/abs/1407.3277) [F]
- Cooling-tail method: neglecting spin **overestimates** the radius, by 3–3.5 km for a face-on 11 km star at 700 Hz. AM14 shape; rotating ↔ static at fixed baryon mass (fit errors ≤ 5 % in R_e, about 1 % in M). SAX J1810.8−2609 (about 532 Hz, 1.5 M_sun): static R = 11.8 ± 0.5 km (i = 60°) or 11.2 ± 0.5 km (face-on), 0.6 and 1.2 km below the non-rotating analysis; equatorial 12.3 ± 0.6 and 11.6 ± 0.6 km. Frame dragging and quadrupole are irrelevant below 500 Hz. [Suleimanov, Poutanen & Werner 2020, 2005.09759, doi 10.1051/0004-6361/202037502](https://arxiv.org/abs/2005.09759) [F]
- Exact numerical spacetime with atmosphere (SLy4, 1.4 M_sun, 716 Hz): R_e = 12.65 km against 11.72 km static; an approximate shape differs by about 100 m there and about 0.5 km at 900 Hz; g varies by about 40 % over the surface but changes the spectrum by < 1 %; a colour-corrected blackbody deviates by about 50 % in the wings. [Vincent+ 2018, 1711.02414, doi 10.3847/1538-4357/aab0a3](https://arxiv.org/abs/1711.02414) [F]
- Quiescent source 47 Tuc X7, X-PSI fit with unknown spin and surface anisotropy marginalised: the curved M–R contour gives R = 12.9 ± 0.4 km at 1.4 M_sun (68 %); ignoring both effects shifts it by < 1 %, and including them does not broaden it much. [Kazantsev+ 2026, 2605.28411, doi 10.1051/0004-6361/202659948](https://arxiv.org/abs/2605.28411) [F] It also enters a 2026 combined EOS inference. [Mendes+ 2026, 2609.00173](https://arxiv.org/abs/2609.00173) [A]

### Inferences
- For bursters with known spin the reader's R_p/R_e and M₀/M relations could replace the fitted shape and the fixed-baryon-mass mapping of Suleimanov+ (errors ≤ 5 % in R_e). The inclination, distance and atmosphere errors stay larger.

### Gaps
- No updated burster sample with 2025–2026 rotating-star relations was found.

## 7. The error of a relation in Bayesian inference; when to use EOS inference instead

### Takeaway
Treat the scatter as one unknown, EOS-fixed offset with a realistic (not only Gaussian) distribution calibrated on held-out EOSs, and never use only the fit-coefficient errors. For constraining the EOS, for combining many stars, or for next-generation precision, sample the EOS directly.

### Cited Findings
- Practices in use: Gaussian with the maximum residual as 90 % half-width [Kumar & Landry 2019](https://arxiv.org/abs/1902.04557) [F], [Silva+ 2021](https://arxiv.org/abs/2004.01253) [F]; Gaussian with mean and width depending on the inputs [Chatziioannou+ 2018](https://arxiv.org/abs/1804.03221) [F]; Gaussian with maximum residual as 3σ, checked against a uniform distribution [Abbott+ 2018](https://arxiv.org/abs/1805.11581) [F].
- Fit-coefficient covariance underestimates the error severely. Example, radius from (M, f-mode, p₁-mode) for a 12.722 km star: 68 % widths 1.9 m (uncalibrated relation, truth far outside), 62 m (calibrated relation), 22 m (simulation-based inference). The authors treat EOS scatter as "EOS noise" and check coverage on held-out EOSs (non-rotating stars). [Krüger & Völkel 2026, 2601.03945, doi 10.1103/62ly-gtjg](https://arxiv.org/abs/2601.03945) [F]
- Residuals are deterministic for each EOS, not random draws. [Kashyap+ 2022](https://arxiv.org/abs/2209.02757) [F]
- The shape of the residual distribution is irrelevant now and matters by a factor 2 for third-generation detectors. [Suleiman & Read 2024](https://arxiv.org/abs/2402.01948) [F]
- Coefficients depend on the EOS population: M_max/M_TOV +4 % [Musolino+ 2024](https://arxiv.org/abs/2307.03225) [F]; scatter reduced by half or more after conditioning on GW170817 [Carson+ 2019](https://arxiv.org/abs/1903.03909) [F]; AM14 coefficients up to 5 % [AlGendy & Morsink 2014](https://arxiv.org/abs/1404.0609) [F]; relations looser when stars ≲ 1 M_sun are included [Krüger & Celato 2025/26](https://arxiv.org/abs/2509.11882) [F].
- Consistency of priors: a UR carries the prior of its calibration EOSs; use outside their range is contradictory. [Kastaun & Ohme 2019](https://arxiv.org/abs/1909.12718) [F] UR analyses usually assume that there is no strong phase transition. [Chatziioannou 2020 review, 2006.03168](https://arxiv.org/abs/2006.03168) [F]
- Phase transitions: see Legred+ 2024, Carson+ 2019 and Raithel & Most 2023 in section 3; quark stars need separate I–C fits [Miao+ 2022](https://arxiv.org/abs/2107.07979) [F].
- Direct against indirect: a dedicated study compares (i) direct posterior inference of EOS parameters from the data of rotating stars with (ii) transforming a finished posterior in (M, R_e) into EOS parameters. Only (i) is well defined; the difference is the prior. Archival M–R posteriors should be reused as approximate likelihoods. [Riley, Raaijmakers & Watts 2018, 1804.09085](https://arxiv.org/abs/1804.09085) [A]
- Direct EOS inference: write the likelihood of each star as an integral over its central density; use full posteriors, not hard bounds or single-mass summaries such as Λ_1.4. [Miller, Chirenti & Lamb 2019, 1904.08907](https://arxiv.org/abs/1904.08907) [F] TOV-based inference is sufficient for the ~200 Hz NICER pulsars but may be biased for more precise data or faster stars. [Konstantinou & Morsink 2022](https://arxiv.org/abs/2206.12515) [F]

### Inferences
**A recipe for the reader's relations y = f(C, σ)(1 + δ)**
1. Work sample by sample: take posterior samples of (M, R_e) with their correlation, add the measured ν, compute C and σ (both contain M and R_e, so they are strongly correlated), then y.
2. Draw δ from the empirical residuals of the EOS set at this (C, σ), preferably from held-out families; do not use the coefficient covariance.
3. When several stars are combined, draw one EOS (or one residual function) per joint sample and use it for all stars. Independent noise per star would average down an error that does not average.
4. Report three numbers separately: observational error, error from δ, and shift when the relation is refitted on another EOS family.
5. Do not refit the relation on EOSs already weighted by a measurement and then apply it to the same measurement; that uses the data twice.
6. A posterior of y derived from M and R contains no new information on the EOS. It must not be fed back into an EOS inference with the same M and R.
7. State the validity: uniform rotation, cold matter, one stable branch, range of (C, σ), family of EOSs, baryon-mass convention.

**Relation or EOS inference?**

| Situation | Better choice |
|---|---|
| Derived quantity (axis ratio, Q̄, Ī, M₀/M, T/W) of one star with measured M, R, ν | relation |
| Fast surface or quadrupole inside a pulse-profile, burst or waveform code | relation |
| Rotating-to-static correction of moderate spins | relation, or RNS in the loop if ν ≳ 600 Hz |
| Consistency test between two measured quantities, GR tests | relation, with full EOS scatter |
| EOS constraint, many stars or events | direct EOS inference, with M–R posteriors divided by their prior and used as likelihoods |
| Strong phase transitions, quark stars, hot remnants | direct inference, or a relation refitted for that class |
| Third-generation GW precision | direct EOS inference |

### Gaps
- No paper was found that quantifies the double use of an EOS prior through a UR; items 5 and 6 are own conclusions, supported indirectly by Kastaun & Ohme 2019, Carson+ 2019 and Riley+ 2018.
- Most papers were read by targeted passages; tables were taken from extracted PDF text. Values intended for a paper should be compared with the published tables.
