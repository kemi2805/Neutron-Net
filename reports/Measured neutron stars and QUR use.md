# Our QURs now describe eleven measured stars

If the mass, the equatorial radius and the spin of a neutron star are measured, our quasi-universal relations (QURs) now give its moment of inertia, dimensionless spin, quadrupole, baryon mass, flattening and ratio of rotational to gravitational energy. **We did this for 11 stars** (own result). For these stars the error of the measurement, typically 10–20 % in the moment of inertia, is much larger than the 2.2 % error of the relation. Tighter relations would therefore not improve today's numbers; this changes only when radii are known to about 1 %. **The one place where our relations could change a published result now is the shape of the star in X-ray pulse-profile modelling**: at the measured masses and radii our stars are typically 4–6 % more flattened than the standard formula says, and a 2026 preprint that refitted this formula moved one pulsar radius by about 180 m. What we cannot do yet is test a relation, because **no star has an independent measurement of its moment of inertia, spin angular momentum or quadrupole**. The literature search behind this report found 292 neutron stars and 86 candidates; 141 have a mass from orbital motion with an error bar, 49 have a radius from X-ray data with an error bar, and only 20 have mass, radius and spin. Our own numbers use published central values and errors, not posterior samples, so the correlation between mass and radius is still missing.

## Mass, radius and spin now give six more quantities

Mass, radius and spin frequency fix two dimensionless numbers, the compactness C and the spin strength σ, and nothing else. All symbols are defined here once.

| Symbol | Meaning |
|---|---|
| M, R_e, Ω | gravitational mass, equatorial circumferential radius, angular frequency (2π × spin frequency) |
| C = GM/(R_e c²) | compactness |
| σ = Ω²R_e³/(GM) | spin strength; small σ means slow rotation |
| χ = cJ/(GM²) | dimensionless spin; J is the spin angular momentum |
| Ī = c⁴I/(G²M³) | normalised moment of inertia I |
| Q̄ = −M₂/(M³χ²) | normalised quadrupole caused by the spin |
| R_pc | R(pole)/R(equator); 1 − R_pc is the flattening |
| M₀ or M_b, T/W | baryon mass; ratio of rotational to gravitational energy |
| δ = C/0.2 − 1 | help variable in our fits |
| Λ | tidal deformability, measured with gravitational waves |

Our older formulas for measurable quantities were fitted for 0.15 ≤ σ ≤ 1.02, that is, for stars near the Kepler limit. Observed stars rotate much more slowly: σ is 0.01–0.04 for the NICER pulsars and 0.03–0.15 for accreting bursters. We therefore made new fits. **They cover 0 ≤ σ ≤ 0.25, 0.10 ≤ C ≤ 0.317 and M ≥ 1 M☉**; for a star of 1.4 M☉ and 12 km this reaches about 820 Hz. The formulas below are own results for our pQCD family of equations of state (EOSs), from 864,854 stars of 1600 training EOSs. The brackets give the scatter and the 95th percentile in %, on EOSs that were not used in the fit ([own note](../research_notes/Measured%20neutron%20stars%20and%20QUR%20use/application_of_our_relations.md)).

    ln(M₀/M) = 0.12453 + 0.14109 δ                                                       [0.36 / 0.96]
    ln Ī     = 2.3029 − 1.5763 δ + 0.88131 δ² − 0.37825 δ³ − 0.25934 σ²                  [2.26 / 4.04]
    ln Q̄     = 1.4321 − 2.0788 δ + 0.46804 δ² − 0.69904 σ + 0.48456 δσ + 4.2622 δ⁴σ      [2.44 / 4.54]
    1 − R_pc = σ (0.64409 − 0.171 δ − 0.22659 δ² − 0.30508 σ + 1.043 δ³σ)                [3.02 / 5.73]
    T/W      = σ (0.21432 + 0.037641 δ − 0.036107 δ² − 0.80232 δ²σ + 1.8793 δ⁵σ + 9.7765 δ⁴σ²)  [4.48 / 8.33]
    χ        = Ī √(σ C³)    (exact, no fit)

On our second family, EOS/106, the same fit is shifted by +0.04 % (M₀/M), +0.8 % (Ī, χ), +1.0 % (Q̄), +1.1 % (1 − R_pc) and +1.1 % (T/W). These shifts are smaller than the scatter. The baryon mass in M₀ is 1.66 × 10⁻²⁴ g; with the neutron mass, M₀/M would be 0.9 % larger, which is more than twice the scatter. The convention must be stated every time ([own note](../research_notes/Measured%20neutron%20stars%20and%20QUR%20use/application_of_our_relations.md)).

### Eleven stars have derived values, and the data set the error

We applied the fits to 22 published analyses of 11 stars: the seven pulsars with a pulse-profile radius (J0030+0451, J0740+6620, J0437−4715, J1231−1411, J0614−3329, J1614−2230, J2124−3358) and four accreting stars (4U 1702−429, SAX J1810.8−2609, EXO 0748−676, Aql X-1). The table shows examples; the [full table](phase7/round3/slow_spin/stars/applications.md) has all 22. All values are **own results**, 68 % intervals, with the errors of measurement and relation added in quadrature.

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

The choice of the published analysis matters more than our relation. For J0437−4715 the derived I runs from 1.36 to 1.84 × 10⁴⁵ g cm², only because the published radii differ. Over all stars the error of I is 6–55 %. Three caveats apply. First, M and R errors were treated as uncorrelated. Second, for J1614−2230, J2124−3358 and Aql X-1, 9 %, 22 % and 8 % of the posterior lie outside the fitted range of C and were dropped ([own note](../research_notes/Measured%20neutron%20stars%20and%20QUR%20use/application_of_our_relations.md)). This cut is the likely reason why our table has C = 0.274 for J1614−2230 while its authors give 0.28 ± 0.03 ([Mauviard et al. 2026](https://arxiv.org/abs/2609.00172)). Third, the radii of 4U 1702−429, EXO 0748−676 and Aql X-1 come from fits with a non-rotating star.

A published calculation of the same type gives a similar answer: with older relations, J0030+0451 has I = 1.71 +0.64 −0.48 or 1.42 +0.81 −0.53 × 10⁴⁵ g cm² (68 %), depending on the NICER analysis ([Silva et al. 2021](https://arxiv.org/abs/2004.01253)). This agreement is a check of the calculation, not a test of the relation.

The next table (own result) shows when the error of our relation starts to matter. It gives the 68 % half-width in % that comes from the measurement alone, for 1.4 M☉, 12 km and 200 Hz.

| M, R known to | I | M_b | Q̄ | 1 − R_pc |
|---|---|---|---|---|
| 7 %, 8 % (NICER, no radio mass) | 16.0 | 7.9 | 19.3 | 25.6 |
| 3 %, 5 % | 8.8 | 3.4 | 10.6 | 15.7 |
| 1 %, 3 % | 4.8 | 1.2 | 5.7 | 9.2 |
| 1 %, 1 % | 2.1 | 1.1 | 2.6 | 3.2 |
| error of our relation | 2.2 | 0.4 | 2.7 | 3.1 |

### The star's shape could move a NICER radius today

Practically all pulse-profile codes already contain a QUR. They need the surface R(θ) of the rotating star and take it from the formula of AlGendy & Morsink (AM14), which depends only on C and σ and was fitted for σ ≤ 0.1 ([AlGendy & Morsink 2014](https://arxiv.org/abs/1404.0609); [Ngo et al. 2026](https://arxiv.org/abs/2608.27744)). The table compares the flattening divided by the spin strength, (1 − R_pc)/σ, at σ = 0.02. The first two rows are own results, averaged over all masses (updated on 2026-12-24 with the surface fits of PHASE7 §29, which include EOSs with maximum masses down to 2.0 M☉).

| C | 0.15 | 0.17 | 0.20 | 0.23 | 0.25 | 0.275 |
|---|---|---|---|---|---|---|
| our fit, pQCD | 0.660 | 0.650 | 0.627 | 0.592 | 0.564 | 0.522 |
| our fit, EOS/106 | 0.649 | 0.643 | 0.624 | 0.596 | 0.572 | 0.535 |
| AM14 | 0.634 | 0.613 | 0.582 | 0.551 | 0.530 | 0.505 |
| Mauviard+ 2026 (fitted for PSR J1614−2230 only) | – | – | 0.639 | 0.582 | 0.545 | 0.510 |

**At the measured masses and radii our stars are typically 4 % (pQCD) and 6 % (EOS/106) flatter than AM14** ([star by star](phase7/round3/surface_low/coverage.md): −0.4 to +7 % for pQCD, one analysis of J0030+0451 +11 %). The first two rows of the table show more, up to 8 %, because they average over all masses, and the observed stars are more compact for their mass than our average EOS. Mauviard et al. found the same direction with another code and 1000 other EOSs. They then repeated the full fit of J1614−2230: the median radius became about 180 m larger and the 68 % interval about 180 m wider. They expect larger radii for other pulsars too, but they did not compute this, and their formula holds only for the mass and spin of J1614−2230 ([Mauviard et al. 2026](https://arxiv.org/abs/2609.00172), preprint).

How important is this? An earlier test with simulated one-spot profiles concluded that the shape error is smaller than the statistical error of NICER ([Silva et al. 2021b](https://arxiv.org/abs/2008.05565)). For a star like J0740+6620, AM14 is wrong by at most 0.2 % in radius, but the solid angle of a spot near the edge of the visible disc can be wrong by about 10 % during about 20 % of the rotation ([Ngo et al. 2026](https://arxiv.org/abs/2608.27744)). Our own difference in the pole radius is equally small: below 10 m for J0437−4715, J0740+6620 and most analyses of J0030+0451 ([own table](phase7/round3/surface_low/stars.md)). The conclusion is that a shift of 180 m is small compared with today's error of about 1 km, but **it will not be negligible at the ±300 m that is projected for NewAthena** (workshop abstract only; [Mauviard & Guillot 2026](https://workshops.ice.csic.es/event/10/contributions/249/)).

**Update of 2026-12-24 (own result, PHASE7 §§28, 29).** Our earlier difference of 4–6 % to Mauviard et al. is explained. Half of it was their fixed mass of 1.94 M☉, the other half was that our EOSs all reached 2.19 M☉. We have added 1421 EOSs with maximum masses of 2.0–2.2 M☉. Their formula now agrees with our 1.94 M☉ stars to 0.1 % on average, with a scatter of 2 %. **No formula in C and σ alone is free of an EOS choice**: ours is off by +3 to −5 % depending on the maximum mass. With the measured mass as a third input the scatter falls from 3.6 % to 1.5 %, but the second EOS family is then shifted by 2 %. With the moment of inertia the flattening follows to 0.1–0.5 % for all EOSs we tried. We also have the whole surface: R⁻³ and g³ are linear in cos²θ, which gives R(θ) to about 1 m once pole and equator are known. A code that samples an EOS knows the moment of inertia and could use this directly. The effect on a published radius has not been computed.

**Four published central values lie outside our EOSs**: J0614−3329 (10.3 km), J1614−2230 (10.1 km), J1231−1411 (9.9 km, one of two analyses) and Aql X-1 (10.2 km). None of our 4421 EOSs has a star of that mass and radius, so our formulas extrapolate there. The measured 68 % intervals are about ±1 km wide.

![Flattening of slowly rotating stars against compactness, and the same divided by the Darwin–Radau factor](phase7/round3/surface/surface_shape.png)

### Two relations connect different kinds of measurement

The double pulsar J0737−3039 offers two such links. If star B formed in an electron-capture supernova, theory gives its baryon mass, and M₀/M(C) then gives a radius. If I of star A is measured, Ī(C) gives a radius without any X-ray data. These are own results; the last two rows assume a measurement that does not exist yet.

| input | relation | R_e, pQCD fit (km) | R_e, EOS/106 fit (km) |
|---|---|---|---|
| J0737−3039B, M_b = 1.366–1.375 M☉ (no mass loss, [Podsiadlowski et al. 2005](https://arxiv.org/abs/astro-ph/0506566)), M = 1.2489 M☉ | M₀/M(C) | 11.75 −0.40 +0.44 | 11.62 −0.41 +0.45 |
| J0737−3039B, M_b = 1.360 ± 0.002 M☉ (with mass loss, [Kitaura et al. 2006](https://arxiv.org/abs/astro-ph/0512065)) | M₀/M(C) | 12.61 −0.46 +0.50 | 12.49 −0.47 +0.51 |
| J0737−3039A, if I = 1.4 × 10⁴⁵ g cm² were measured to 10 % | Ī(C) | 11.88 −0.79 +0.77 | 12.06 −0.81 +0.78 |
| J0737−3039A, if I were measured to 3 % | Ī(C) | 11.88 ± 0.28 | 12.06 ± 0.28 |

The result for star B is a consistency test, not a radius measurement: it depends on the formation hypothesis and on the assumed mass loss, which alone changes the radius by 0.9 km.

### Three smaller uses are ready or close

**Limits on gravitational-wave emission.** Searches for continuous waves from known pulsars quote an ellipticity for a fixed I = 10⁴⁵ g cm². The quantity they really limit is the mass quadrupole Q22, so a better I rescales the result. The O4a limit for J0437−4715 is 8.8 × 10⁻⁹ at 95 % ([LVK 2025](https://arxiv.org/abs/2501.01495)); with our I of 1.36–1.84 × 10⁴⁵ g cm² it becomes about 4.8–6.5 × 10⁻⁹ (simple division, done for this report).

**Rotation corrections for bursters.** Spin changes the radius from X-ray bursts by some per cent at 500–700 Hz, and by up to 3–3.5 km for one method at 700 Hz. The formula in use for the cooling-tail method has errors up to 5 % in radius ([Suleimanov et al. 2020](https://arxiv.org/abs/2005.09759)). That is as large as the correction itself at about 550 Hz, so our relations could help for EXO 0748−676, 4U 1608−52, KS 1731−260 and Aql X-1. We have not done this.

**Fast components in mergers.** Waveforms take the quadrupole from Λ through a slow-rotation QUR. This is enough for the observed binaries. For χ of about 0.15 and very loud signals, imposing it biases masses, spins and Λ ([Williams et al. 2026](https://arxiv.org/abs/2602.14659)). Quadrupole relations that include rotation become useful there, with future detectors.

## No star yet tests a relation, because I, J and Q are unmeasured

A test needs one quantity that was not used as input. Today there is none. The published values of I, χ and Q for single stars were themselves computed from universal relations or EOS models, so using them as a test would be circular.

**Moment of inertia.** The only direct constraint is an upper limit for J0737−3039A, I < 3.0 × 10⁴⁵ g cm² at 90 % ([Kramer et al. 2021](https://arxiv.org/abs/2112.06795)); a later review text calls the same limit 95 % ([Basu et al. 2025](https://arxiv.org/abs/2512.16162)). A first measurement with MeerKAT data is announced as in preparation, but no value was found up to 24 December 2026. The forecast error is about 23 % in 2030 with the present model of the Galaxy, and about 10 % if that model were perfect ([Hu 2025](https://arxiv.org/abs/2507.10221)). This star rotates slowly (44 Hz, χ of about 0.02), so it will test the slow-rotation part of a relation only.

**Quadrupole.** The spin-induced quadrupole has not been measured directly ([Zheng et al. 2025](https://arxiv.org/abs/2510.22137)). One fit to X-ray oscillations of GX 5-1 gives a value with an error of nearly 80 % ([Boshkayev et al. 2017](https://arxiv.org/abs/1604.02398)), and it depends on a model that other data disfavour ([van Doesburgh & van der Klis 2017](https://arxiv.org/abs/1611.05860)). The Q22 of continuous-wave searches is a different quantity and does not help.

**Spin in mergers.** No gravitational-wave event measures the spin of a neutron star. For GW170817 the limits are either the assumed prior (χ ≤ 0.05) or as wide as χ ≤ 0.5–0.6 at 90 % ([Abbott et al. 2019](https://arxiv.org/abs/1805.11579)).

This has a direct consequence for our best relations. R_pc(C, Ī, χ) has a scatter of only 0.006–0.009 %, and χ and T/W follow very tightly from Ī and Q̄, but all of them need Ī or Q̄ as input. **They cannot be applied to observed stars today.** They can be used inside a calculation that already carries I and Q, such as a star model or a waveform, or after I of J0737−3039A is measured ([own note](../research_notes/Measured%20neutron%20stars%20and%20QUR%20use/application_of_our_relations.md)). The chain that starts from Λ has a similar limit: the relation between Λ and C has an error of up to 6.5 % ([Abbott et al. 2018](https://arxiv.org/abs/1805.11581)), which hides any accuracy below 1 % in later steps.

**Relations are also not the right tool to constrain the EOS.** A value of I computed from M and R contains no information beyond M, R and spin. It must not go back into an EOS inference that uses the same M and R. For many stars, or for the precision of next-generation detectors, it is better to sample EOSs directly. Today both ways give equivalent results for gravitational waves, but with Cosmic Explorer or the Einstein Telescope a Gaussian error model for a QUR would overstate the radius precision by about a factor of 2 compared with a uniform one ([Suleiman & Read 2024](https://arxiv.org/abs/2402.01948)).

## The catalogue holds 292 neutron stars, measured in five ways

The full answer to "which stars are measured, and how" is the [catalogue](../docs/measured_neutron_stars.csv). It has **675 rows, one per star and analysis**. The column `star` joins the tables, `table` gives the method and `kind` says how certain the object is. There are **292 neutron stars, 86 candidates and 9 entries that are not single stars** (limits on the maximum mass, whole merger events). The candidates are mostly dark companions found with Gaia; the 2.6 M☉ object of GW190814 is also counted there.

Of the 292 stars, **141 have a mass from orbital motion with an error bar**: 91 from radio timing and 57 from optical or X-ray dynamics, with 7 in both groups. **49 have a radius with an error bar from X-ray data.** For 17 more the tables list a radius that was only derived from GW170817 through universal relations; these are not measurements. **Only 20 stars have mass, radius and spin**, with both error bars from X-ray data. We used 11 of them, where the authors treat the result as a measurement.

| Method | What it gives | Rows | Main weakness |
|---|---|---|---|
| Radio timing | mass, no radius | 126: 91 single masses, 35 total masses only | noise model and priors for Shapiro-delay masses |
| Optical / X-ray dynamics | mass, no radius | 147: 76 neutron stars, 5 of unproven nature, **66 dark companions that are only candidates** | inclination; heated side of the companion |
| Pulse-profile modelling | mass and radius together | 103, for 12 stars | model of the hot spots |
| X-ray spectroscopy | radius, often at an assumed mass | 131, for 72 stars | distance and atmosphere |
| Gravitational waves | masses, Λ | 84 | only GW170817 limits Λ from both sides |
| Spins, I, Q and M_b | spin is measured; the rest are limits or inferences | 84 | I, Q and M_b are not measured |

The count in the second row follows the source note. The column `kind` is a little stricter and marks 75 of the 147 rows as candidates.

### Radio timing gives the best masses

A pulsar in a binary is a clock. Relativistic effects in the orbit (advance of the periastron, Einstein delay, Shapiro delay, orbital decay) each depend on the two masses, so two effects are enough to get both; masses from three or more effects are the most trustworthy. The method gives no radius, and no star in this table has a precise mass and a spin above about 500 Hz. The best index is the [online table of P. Freire](https://www3.mpifr-bonn.mpg.de/staff/pfreire/NS_masses.html). Errors are 68 %.

| Star | M (M☉) | Spin (Hz) | Why it matters |
|---|---|---|---|
| J0737−3039A / B | 1.338185 +0.000012 −0.000014 / 1.248868 +0.000013 −0.000011 | 44.05 / 0.360 | best masses; first candidate for I ([Kramer et al. 2021](https://arxiv.org/abs/2112.06795)) |
| J0740+6620 | 2.08 ± 0.07 | 346.53 | well-established heavy star, also has a NICER radius ([Fonseca et al. 2021](https://arxiv.org/abs/2104.00880)) |
| J1614−2230 | 1.908 ± 0.016, newer 1.937 ± 0.014 | 317.38 | heavy, NICER radius ([Arzoumanian et al. 2018](https://arxiv.org/abs/1801.01837); [Agazie et al. 2023](https://arxiv.org/abs/2306.16217)) |
| J0437−4715 | 1.418 ± 0.044 | 173.69 | several radius results ([Reardon et al. 2024](https://arxiv.org/abs/2407.07132)) |
| J0337+1715 | 1.4380 +0.0012 −0.0011 | 365.95 | triple system ([Voisin et al. 2025](https://arxiv.org/abs/2411.10066)) |
| J0955−6150 | 1.71 ± 0.03 | 500.2 | fastest with a precise timing mass ([Serylak et al. 2022](https://arxiv.org/abs/2203.00607)) |
| J0453+1559, companion | 1.174 ± 0.004 | – | lightest precise mass; may be a white dwarf ([Martinez et al. 2015](https://arxiv.org/abs/1509.08805)) |
| J0348+0432 | 1.806 ± 0.037 or 2.01 ± 0.04 | 25.56 | **disputed** ([Saffer et al. 2025](https://arxiv.org/abs/2412.02850); [Antoniadis et al. 2013](https://arxiv.org/abs/1304.6875)) |

### Optical and X-ray dynamics reach the fastest stars

Here the companion is observed. Its velocity curve gives the mass ratio, and the inclination comes from eclipses, from the light curve or from a Gaia orbit. The method covers X-ray binaries, "spider" pulsars that heat a light companion, and dark companions of normal stars. Spiders are the main source of stars with both a mass and a fast spin: 30 stars here have a mass with an error bar and a spin above 100 Hz, and 29 of them are spiders. Their masses depend on the heating model. A gamma-ray eclipse fixes the inclination by geometry and gives the most reliable spider masses, but the four well-known pulsars above 2 M☉ show no eclipse ([Clark et al. 2023](https://arxiv.org/abs/2301.10995)).

| Star | M (M☉) | Spin (Hz) | Type and state |
|---|---|---|---|
| J0952−0607 | 2.35 ± 0.11 | 707.31 | black widow; **depends on rejected data points**, not confirmed by another group ([Romani et al. 2026](https://arxiv.org/abs/2512.05099)) |
| B1957+20 | 1.81 ± 0.07 | 622.12 | black widow with gamma-ray eclipse; was 2.40 ± 0.12 ([Clark et al. 2023](https://arxiv.org/abs/2301.10995)) |
| J1810+1744 | 2.11 ± 0.04 | 601.4 | black widow; strongly model-dependent ([Kandel & Romani 2022](https://arxiv.org/abs/2211.16990)) |
| J1555−2908 | 1.67 +0.15 −0.09 | 559.44 | black widow with eclipse ([Kennedy et al. 2022](https://arxiv.org/abs/2202.05111)) |
| J2215+5135 | 1.98 ± 0.08 | 383 | redback; was 2.27 ([Sullivan & Romani 2024](https://arxiv.org/abs/2405.13889)) |
| Vela X-1 | 2.12 ± 0.16 | 0.0035 | high-mass X-ray binary; another analysis gives 1.77 ± 0.08 ([Falanga et al. 2015](https://arxiv.org/abs/1502.07126); [Rawls et al. 2011](https://arxiv.org/abs/1101.2465)) |
| Gaia NS1 (J1432−1021) | 1.898 ± 0.030 | – | dark companion, **candidate only** ([El-Badry et al. 2024](https://arxiv.org/abs/2405.00089)) |

### Pulse profiles give mass and radius together

Hot spots on the surface rotate in and out of view. Gravity bends the light, and the shape of the X-ray pulse depends on M and R. This is the most useful method for our relations, because it gives M and R_e for a star with an exactly known spin. **Seven rotation-powered pulsars have a result.** All intervals are 68 %, and all radii are equatorial.

| Star, spin | M (M☉) | R_e (km) | Analysis |
|---|---|---|---|
| J0740+6620, 346 Hz | 2.073 ± 0.069 | 12.49 +1.28 −0.88 | [Salmi et al. 2024](https://arxiv.org/abs/2406.14466) |
| | 2.066 +0.089 −0.090 | 12.92 +2.09 −1.13 | [Dittmann et al. 2024](https://arxiv.org/abs/2406.14467) |
| J0437−4715, 173.69 Hz | 1.418 ± 0.037 | 11.36 +0.95 −0.63 | [Choudhury et al. 2024](https://arxiv.org/abs/2407.06789) |
| | 1.377 +0.038 −0.034 | 11.35 +0.40 −0.39 | [Stammler et al. 2026](https://arxiv.org/abs/2610.41846), preprint |
| | 1.38 ± 0.03 | 13.25 +0.34 −0.35 | [Qi et al. 2026](https://arxiv.org/abs/2605.05429) |
| | 1.431 ± 0.043 | 13.9 (11.8–15.1) | [Miller et al. 2026](https://arxiv.org/abs/2512.08790) |
| J0030+0451, 205.53 Hz | 1.43 +0.20 −0.17 | 12.68 +1.31 −1.04 | [Kini et al. 2026](https://arxiv.org/abs/2602.23743) |
| J0614−3329, 318 Hz | 1.44 +0.06 −0.07 | 10.29 +1.01 −0.86 | [Mauviard et al. 2025](https://arxiv.org/abs/2506.14883) |
| | 1.436 +0.072 −0.070 | 11.16 (9.88–12.77) | [Miller et al. 2026b](https://arxiv.org/abs/2609.00965), preprint |
| J1614−2230, 317 Hz | 1.937 +0.012 −0.013 | 10.06 +1.25 −0.87 | [Mauviard et al. 2026](https://arxiv.org/abs/2609.00172), preprint |
| J1231−1411, 271.45 Hz | 1.04 +0.05 −0.03 | 12.60 +0.31 −0.33, set by an EOS-informed prior | [Salmi et al. 2024b](https://arxiv.org/abs/2409.14923) |
| J2124−3358, 202.79 Hz | 1.8 ± 0.5 | 11.7 +2.6 −3.0 | [Gonzalez-Caniulef et al. 2026](https://arxiv.org/abs/2607.03721), preprint |

The spot model can move the median radius by up to about 4 km, more than the quoted errors. **J0437−4715 has two groups of radii, near 11 km and near 13–14 km.** For J0030+0451, two spot models applied to the same data gave 11.71 and 14.44 km ([Vinciguerra et al. 2024](https://arxiv.org/abs/2308.09469)). J0740+6620 is the most stable case. Five accreting or bursting stars were also fitted, but none has a result that its authors call robust.

### X-ray spectroscopy gives radii with large systematic errors

The flux and temperature of the surface give an apparent size, if the distance and the atmosphere are known. The targets are X-ray bursts, accreting stars in quiet phases and isolated hot stars. Most central values after 2016 lie between 10 and 13 km, but single stars move by 1–4 km when the distance, composition or method changes. For 22 stars, X-ray reflection from the accretion disc gives only an upper limit on the radius.

| Star | R (km), 68 % | Mass (M☉) | State |
|---|---|---|---|
| 4U 1702−429, 329 Hz | 12.4 ± 0.4 | 1.9 ± 0.3 | tightest burst result, non-rotating model ([Nättilä et al. 2017](https://arxiv.org/abs/1709.09120)) |
| SAX J1810.8−2609, 532 Hz | 11.8 ± 0.5 (non-rotating partner star), 12.3 ± 0.6 (equator) | 1.5, fixed | rotating model, inclination 60° ([Suleimanov et al. 2020](https://arxiv.org/abs/2005.09759)) |
| 47 Tuc X7 | 12.9 ± 0.4 | 1.4, assumed | was 11.1 in 2016; spin unknown ([Kazantsev et al. 2026](https://arxiv.org/abs/2605.28411)) |
| EXO 0748−676, 552 Hz | 12.6 +0.6 −0.7 | 1.77 +0.17 −0.22 | for 7.1 kpc; 10.7 km at 5.9 kpc and 14.6 km at 8.3 kpc ([Wang et al. 2026](https://arxiv.org/abs/2606.23466)) |
| J0437−4715 | 13.6 +0.9 −0.8 | 1.44 ± 0.07, from radio | far-UV and X-ray ([González-Caniulef et al. 2019](https://arxiv.org/abs/1904.12114)) |
| 4U 1608−52, 620 Hz | 9.8 ± 1.8 | not given | cooling-tail method: above 13 km ([Özel et al. 2016](https://arxiv.org/abs/1505.05155); [Poutanen et al. 2014](https://arxiv.org/abs/1405.2663)) |
| HESS J1731−347 | 10.4 +0.86 −0.78 | 0.77 +0.20 −0.17 | **disputed**; below our mass range ([Doroshenko et al. 2022](https://doi.org/10.1038/s41550-022-01800-1); [Alford & Halpern 2023](https://arxiv.org/abs/2302.05893)) |

### Gravitational waves give one useful tidal measurement

The orbital signal of a merger gives the masses; the last orbits also depend on Λ. **Only GW170817 limits the tidal parameter from both sides.** The combined value is 300 +420 −230 at 90 % for the low-spin prior ([Abbott et al. 2019](https://arxiv.org/abs/1805.11579)). Its two radii, 10.8 +2.0 −1.7 and 10.7 +2.1 −1.5 km (90 %), already use universal relations ([Abbott et al. 2018](https://arxiv.org/abs/1805.11581)), so a new QUR must start from the original samples. GW190425 gives only upper limits on the tides ([Abbott et al. 2020](https://arxiv.org/abs/2001.01761)). The confident mergers of a neutron star with a black hole (GW200105, GW200115, GW230518, GW230529) give a mass and no tidal information. The neutron star of GW200105 shows how much the waveform model matters: 1.9 M☉ in the discovery paper ([LVK 2021](https://arxiv.org/abs/2106.15163)), but 1.5 +0.2 −0.1 M☉ with an eccentric orbit ([Morras et al. 2025](https://arxiv.org/abs/2503.15393)). The heavy object of GW190814, 2.59 +0.08 −0.09 M☉ at 90 %, is either the heaviest neutron star or the lightest black hole ([Abbott et al. 2020b](https://arxiv.org/abs/2006.12611)). The latest catalogue, with data up to November 2025, adds no significant event with a neutron star ([GWTC-6.0](https://arxiv.org/abs/2612.23563)).

### The fastest spins are known, but mostly without a mass

Spins are measured very precisely from pulses or from oscillations during bursts. The fastest confirmed star is **J1748−2446ad with 716.36 Hz, and it has no mass** ([Hessels et al. 2006](https://arxiv.org/abs/astro-ph/0601337)). The fastest star with a mass is J0952−0607. For 2.35 M☉ and an assumed radius of 12 km it has σ of about 0.11, well inside our new fits. The claimed 1122 Hz of XTE J1739−285 was not confirmed; NICER found 386.5 Hz ([Bult et al. 2021](https://arxiv.org/abs/2012.11416)). The 716 Hz signal of 4U 1820−30 is only a candidate at 2.9σ ([Jaisawal et al. 2024](https://arxiv.org/abs/2504.07328)).

## Disputed inputs and shared errors are the main traps

A relation passes every error of its input on to the output. These stars need special care.

| Star | Conflicting values | Consequence for us |
|---|---|---|
| J0348+0432 | 2.01 ± 0.04 M☉ (white-dwarf spectrum), 1.806 ± 0.037 M☉ (orbital decay); the measured decay is about 4σ from the one expected for the older masses ([Saffer et al. 2025](https://arxiv.org/abs/2412.02850)) | not settled; do not use it as a 2 M☉ limit |
| J0952−0607 | 2.35 ± 0.11 M☉ after removing outlying velocities, 2.549 ± 0.157 M☉ with all data and a bad fit ([Romani et al. 2026](https://arxiv.org/abs/2512.05099)) | if confirmed, it disfavours a large part of our EOS sets |
| SAX J1808.4−3658 | dynamics: 0.97 +0.31 −0.22 M☉ ([Wang et al. 2013](https://arxiv.org/abs/1108.4745)) or above 2.2 M☉ ([Deloye et al. 2008](https://arxiv.org/abs/0810.0489)); pulse profile: 8.3–13.0 km depending on outburst and prior ([Dorsman et al. 2025](https://arxiv.org/abs/2511.07152)) | not used in our table |
| J0437−4715 | radii from 11.35 to 13.9 km (see above) | show at least one value per group |
| J1023+0038 | 1.89 +0.10 −0.09 M☉ ([Stringer et al. 2021](https://arxiv.org/abs/2107.11306)) or 1.65 +0.19 −0.16 M☉ ([Strader et al. 2019](https://arxiv.org/abs/1812.04626)) | depends on heating model and inclination |
| B1957+20 | 1.81 ± 0.07 M☉ (eclipse, [Clark et al. 2023](https://arxiv.org/abs/2301.10995)) or 1.55 +0.06 −0.05 M☉ (light curve, [Kandel & Romani 2022](https://arxiv.org/abs/2211.16990)) | still open |
| J1910−5959A (also J1911−5958A) | 1.556 +0.067 −0.076 M☉ (Shapiro delay, [Corongiu et al. 2023](https://arxiv.org/abs/2301.04055)) or 1.40 +0.16 −0.10 M☉ (white-dwarf spectrum, [Bassa et al. 2006](https://arxiv.org/abs/astro-ph/0603267)) | the two source tables prefer different values; we trust the timing value more |

**The error of a relation is shared by all stars.** For a given EOS the residual is fixed, not random ([Kashyap et al. 2022](https://arxiv.org/abs/2209.02757)). It must enter as one common offset for all stars, and it does not become smaller when more stars are added. The error of the fit coefficients alone is far too small ([Krüger & Völkel 2026](https://arxiv.org/abs/2601.03945)). A change of the EOS family can also be larger than the quoted error: the ratio of the maximum mass with rotation to the maximum mass without it moved from 1.203 ± 0.022 to 1.255 +0.047 −0.040 when more EOSs were used ([Musolino et al. 2024](https://arxiv.org/abs/2307.03225)). We should therefore always quote the shift between our two families separately.

**Our EOS sets have limits.** The relations for I, χ, Q̄, M₀ and T/W rest on EOSs with a maximum static mass of at least 2.19 M☉ (own result); the revision of J0348+0432 does not affect them. Only the shape formulas include EOSs with 2.0–2.19 M☉ so far, although J0740+6620 allows them. Very compact stars (R below about 11.2–11.7 km) are rare or absent in our sets. The relations also assume uniform rotation, cold matter and no strong phase transition.

**The word "radius" has more than one meaning.** Our relations need the equatorial radius of the rotating star. Many burst analyses give the radius of a non-rotating star instead. Neglecting spin makes the radius too small in methods based on the apparent area ([Bauböck et al. 2015](https://arxiv.org/abs/1407.3277)) and too large in the cooling-tail method ([Suleimanov et al. 2020](https://arxiv.org/abs/2005.09759)), so there is no single correction factor.

**Credible levels and depth of reading differ.** X-ray results are mostly 68 %, gravitational-wave results 90 %, and limits often 95 %. The masses of J1829+2456 are quoted with 95 % errors. Some catalogue rows were checked only in an abstract or a compilation; the column `source_checked` tells which. Several December 2026 results based on Gaia DR4 are preprints and only weeks old.

### Next steps, in order of value

**First, use the posterior samples.** Samples of M and R are public on Zenodo for nearly all NICER results; the small files for six of the seven pulsars add up to about 100 MB. Computing C, σ and the output for each sample gives the missing M–R correlation. The exceptions are Miller et al. 2026 on J0437−4715 (on request) and J2124−3358 (contours only). This is cheap and would make our table solid enough for a paper.

**Second, use the shape.** The star's surface R(θ) and gravity g(θ) are now available (update above). The next test is a pulse-profile calculation with the old and the new shape for one NICER pulsar, to see how far the radius moves. Tests of published formulas show that the polar radius is the weak point ([Ngo et al. 2026](https://arxiv.org/abs/2608.27744)), and this is exactly what our relation gives.

**Third, close the EOS gap for the other relations.** The EOSs with maximum masses between 2.0 and 2.19 M☉ exist now, but only the shape was computed for them. **Fourth, give bursters a proper rotation correction**, in particular EXO 0748−676, where the 552 Hz spin was ignored even in the 2026 analysis ([Wang et al. 2026](https://arxiv.org/abs/2606.23466)). **Fifth, prepare the test with J0737−3039A** now: fix the predicted relation between I and R, with its error for both families, before the measured value is published.

## Conclusion

The search suggests a change of priorities. We worked to push the scatter of relations below 0.01 %, but observations do not supply the inputs that such relations need. What observers can use now is simpler: a relation in C and σ alone, calibrated at slow spin, with an honest error. A relation with 3 % scatter in the flattening is useful today because the formula in use differs from it by up to 11 %. A relation with 0.01 % scatter has to wait for a measured moment of inertia, or it has to work inside a star model or waveform.

Our suggestion is therefore to work next on a complete and tested surface model rather than on another tight relation between unmeasured quantities. If our fit and the one of Mauviard et al. can be brought together, two independent codes and three EOS sets would support a replacement for a formula that nearly every NICER radius depends on. The first real test of a relation will probably come from radio timing and not from X-rays; its date depends on how well we know the distance of one pulsar and the acceleration in our Galaxy.
