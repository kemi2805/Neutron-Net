# Literature review: quasi-universal relations of rotating neutron stars from a learned latent space

Written 2026-11-08 for Neutron-Net v2 (`v2-latent`) and the RNS data pipeline (`Something_with_rns`, `audit-fix`).

**How the references were checked.** Every entry below was opened on its arXiv abstract page (or arXiv API record) on 2026-11-08,
and the title, author list, year and journal reference/DOI were copied from there. The one paper that is not on arXiv
(Friedman, Ipser & Sorkin 1988) was checked against its Crossref DOI record. Anything not checked that way is marked
**UNVERIFIED**. Summaries are my own words. Unless marked otherwise, they are based on the abstract plus, for the papers
marked *(full text read)*, the paper itself. Fit coefficients in §2 were transcribed from the papers' full text; see the notes there
for which renderings were used.

Contents

1. [Annotated bibliography](#1-annotated-bibliography)
   - 1.1 [QURs of static and rotating neutron stars](#11-quasi-universal-relations-of-neutron-stars-static-and-rotating)
   - 1.2 [Machine learning for QURs and rotating stars](#12-machine-learning-applied-to-qurs-and-rotating-neutron-stars)
   - 1.3 [The ML methods used here](#13-the-ml-methods-used-here)
2. [Relations Phase 5 and Phase 7 should reproduce](#2-relations-phase-5-and-phase-7-should-reproduce)
3. [Positioning](#3-positioning)
4. [Open questions and suggested reading order](#4-open-questions-and-suggested-reading-order)

---

## 1. Annotated bibliography

### 1.1 Quasi-universal relations of neutron stars, static and rotating

#### Foundations: equilibrium, stability, codes

- **N. Stergioulas, J. L. Friedman (1995)**, *Comparing models of rapidly rotating relativistic stars constructed by two numerical methods*, arXiv:astro-ph/9411032, ApJ 444, 306, doi:10.1086/175605.
  The RNS paper. It builds uniformly rotating relativistic stars with the KEH/CST scheme and compares them against an independent code.
  → The solver behind every frame; cite it as the source of the data.

- **T. Nozawa, N. Stergioulas, E. Gourgoulhon, Y. Eriguchi (1998)**, *Construction of highly accurate models of rotating neutron stars — comparison of three different numerical schemes*, arXiv:gr-qc/9804048, A&AS 132, 431, doi:10.1051/aas:1998304.
  A direct comparison of three rotating-star codes using the same EOSs and interpolation. It quantifies how accuracy depends on interpolation, domain and EOS.
  → The published benchmark already used in `VERIFICATION.md` (model Gmr).

- **N. Stergioulas (2003)**, *Rotating stars in relativity*, arXiv:gr-qc/0302034, Living Rev. Relativ. 6, 3, doi:10.12942/lrr-2003-3; and **V. Paschalidis, N. Stergioulas (2017)**, *Rotating stars in relativity*, arXiv:1612.03050, Living Rev. Relativ. 20, 7, doi:10.1007/s41114-017-0008-x.
  Reviews of equilibrium, stability, sequences, mass shedding and numerical methods. The 2017 update covers universal relations and the turning-point criterion.
  → The standard reference for definitions (Ω_K, T/W, j, supramassive stars, the turning-point line).

- **J. L. Friedman, J. R. Ipser, R. D. Sorkin (1988)**, *Turning-point method for axisymmetric stability of rotating relativistic stars*, ApJ 325, 722, doi:10.1086/166043 (not on arXiv; checked via Crossref).
  Proves that uniformly rotating barotropic stars are secularly unstable on one side of a turning point along sequences of fixed J (or fixed baryon mass). This is a sufficient criterion for instability; Takami et al. (2011) show it is not the exact onset.
  → The basis of the Phase 5 critical line: the zero of ∂(M, J)/∂(x, u), with ∂(M₀, J)/∂(x, u) as a consistency check.

- **K. Takami, L. Rezzolla, S. Yoshida (2011)**, *A quasi-radial stability criterion for rotating relativistic stars*, arXiv:1105.3069, MNRAS 416, L1, doi:10.1111/j.1745-3933.2011.01085.x.
  Computes the F-mode frequency of many rotating stars in full GR and finds that the neutral-stability point, where the frequency vanishes, differs from the turning point. Simulations confirm that the new criterion predicts dynamical stability.
  → A caveat for Phase 5: the turning-point line is a sufficient criterion for instability, not the exact dynamical boundary.

- **P. Haensel, M. Bejger, M. Fortin, J. L. Zdunik (2016)**, *Rotating neutron stars with exotic cores: masses, radii, stability*, arXiv:1601.05368, EPJA 52, 59, doi:10.1140/epja/i2016-16059-4.
  A review of mass-radius relations and stability for rigidly rotating stars with exotic cores, under the 716 Hz and 2 M☉ constraints.
  → Background for EOSs with phase transitions, where the turning-point picture becomes more complicated.

#### Static universal relations

- **K. Yagi, N. Yunes (2013)**, *I-Love-Q*, arXiv:1302.4499, Science 341, 365, doi:10.1126/science.1236462; and **K. Yagi, N. Yunes (2013)**, *I-Love-Q relations in neutron stars and their applications to astrophysics, gravitational waves and fundamental physics*, arXiv:1303.1528, PRD 88, 023009, doi:10.1103/PhysRevD.88.023009 *(full text read for §2)*.
  In the slow-rotation, small-tide limit, the normalised moment of inertia Ī = I/M³, tidal deformability λ̄ and spin-induced quadrupole Q̄ = −Q/(M³χ²) are related almost independently of the EOS, to O(1 %). The PRD paper gives the fits and applications.
  → The canonical QUR. The slow-rotation limit (u → 0) of the frames must reproduce it, but only once Q̄ from RNS is fixed (`VERIFICATION.md` §4).

- **K. Yagi, N. Yunes (2017)**, *Approximate universal relations for neutron stars and quark stars*, arXiv:1608.02582, Phys. Rep. 681, 1, doi:10.1016/j.physrep.2017.03.002.
  The comprehensive review. It covers, among other topics, I-Love-Q, the multipole and no-hair relations, I-C and C-Love, rapid rotation, explanations of why universality emerges, and applications.
  → Read first. It also collects the known ways universality breaks.

- **A. Maselli, V. Cardoso, V. Ferrari, L. Gualtieri, P. Pani (2013)**, *Equation-of-state-independent relations in neutron stars*, arXiv:1304.2052, PRD 88, 023007, doi:10.1103/PhysRevD.88.023007.
  Introduces the quasi-universal relation between the tidal Love number and compactness (C-Love).
  → The compactness relation Di Clemente et al. (2025) impose as prior knowledge; a static control for Phase 7.

- **J. M. Lattimer, B. F. Schutz (2005)**, *Constraining the equation of state with moment of inertia measurements*, arXiv:astro-ph/0411470, ApJ 629, 979, doi:10.1086/431543.
  Gives an approximately EOS-independent fit of I/(MR²) against compactness, aimed at the double pulsar.
  → The earliest I-C relation; Breu & Rezzolla (2016) refine it.

- **K. Yagi (2014)**, *Multipole Love relations*, arXiv:1311.0872, PRD 89, 043011, doi:10.1103/PhysRevD.89.043011.
  Extends universality to higher-ℓ tidal Love numbers.
  → Background only; static, and tidal channels are not in the frames.

- **K. Yagi, K. Kyutoku, G. Pappas, N. Yunes, T. A. Apostolatos (2014)**, *Effective no-hair relations for neutron stars and quark stars: relativistic results*, arXiv:1403.6243, PRD 89, 124013, doi:10.1103/PhysRevD.89.124013; **L. C. Stein, K. Yagi, N. Yunes (2014)**, *Three-hair relations for rotating stars: nonrelativistic limit*, arXiv:1312.4532, ApJ 788, 15, doi:10.1088/0004-637X/788/1/15; **B. Majumder, K. Yagi, N. Yunes (2015)**, *Improved universality in the neutron star three-hair relations*, arXiv:1504.02506, PRD 92, 024020, doi:10.1103/PhysRevD.92.024020.
  The higher multipoles (S₃, M₄) of rotating stars are fixed, nearly EOS-independently, by M, J and Q: an effective "three-hair" property. The 2015 paper finds normalisations that make it tighter.
  → Shows that the choice of normalisation sets how universal a relation looks, which bears on Phase 7's choice of observable metric.

- **K. Yagi, L. C. Stein, G. Pappas, N. Yunes, T. A. Apostolatos (2014)**, *Why I-Love-Q: explaining why universality emerges in compact objects*, arXiv:1406.7587, PRD 90, 063010, doi:10.1103/PhysRevD.90.063010; and **Y.-H. Sham, T. K. Chan, L.-M. Lin, P. T. Leung (2015)**, *Unveiling the universality of I-Love-Q relations*, arXiv:1410.8271, ApJ 798, 121, doi:10.1088/0004-637X/798/2/121.
  Two explanations of why universality emerges: self-similar isodensity contours (an approximately constant eccentricity profile), and the fact that neutron stars are close to the incompressible limit.
  → Physical priors for interpreting whatever the latent score finds. A new QUR should come with a reason of this kind.

- **S. Kamata, J. Minamiguchi, S. Minato (2026)**, *Universal relations for neutron stars from asymptotic analysis*, arXiv:2608.19939 (preprint).
  Derives asymptotic expansions of I-Love-Q and Love-C directly from the structure equations for piecewise-polytropic EOSs, to explain where the insensitivity comes from.
  → The most recent analytic explanation; a reference point for interpreting latent directions.

- **Z. Hu, Y. Gao, L. Shao (2026)**, *Linear analysis of I-C-Love universal relations for neutron stars*, arXiv:2505.13110, PRD 113, 044056, doi:10.1103/3pj7-xts7.
  To linear order in the EOS difference, the deviation from the I-C and I-Love relations is the EOS change minus its slide along the curve, δĨ − KδC. This factorises into the EOS difference times a kernel that depends only on the background star. A pure change of central pressure gives no deviation, and the smallness of the kernel explains the universality.
  → **The closest precedent for the Phase 7 criterion** (§3.1–3.2): the same "normal component" idea, analytic and on 1-D curves. Cite prominently, and reproduce it on the static row as a check.

- **T. K. Chan, A. P. O. Chan, P. T. Leung (2016)**, *Universality and stationarity of the I-Love relation for self-bound stars*, arXiv:1511.08566, PRD 93, 024033, doi:10.1103/PhysRevD.93.024033; and **T. Katagiri, G. R. Mukkamala, K. Yagi (2025)**, *Theoretical modeling of approximate universality of tidally deformed neutron stars*, arXiv:2505.05429 (preprint).
  Universality as first-order stationarity under EOS changes about the incompressible limit, and a semi-analytic model of why the EOS dependence of tidal multipole relations is suppressed.
  → More analytic explanations. Stationarity is exactly what a vanishing normal component expresses.

- **D. A. Godzieba, R. Gamba, D. Radice, S. Bernuzzi (2021)**, *Updated universal relations for tidal deformabilities of neutron stars from phenomenological equations of state*, arXiv:2012.12151, PRD 103, 063036, doi:10.1103/PhysRevD.103.063036; and **Z. Carson, K. Chatziioannou, C.-J. Haster, K. Yagi, N. Yunes (2019)**, *Equation-of-state insensitive relations after GW170817*, arXiv:1903.03909, PRD 99, 083016, doi:10.1103/PhysRevD.99.083016.
  Recalibrate static relations on ~2 × 10⁶ phenomenological EOSs, or under GW170817 constraints. The fitted coefficients and the scatter both depend on the EOS population and the cuts.
  → Supports the Phase 5 rule: gate on per-EOS residuals, not on matching published medians.

- **I. Legred, B. O. Sy-Garcia, K. Chatziioannou, R. Essick (2024)**, *Assessing equation of state-independent relations for neutron stars with nonparametric models*, arXiv:2310.10854, PRD 109, 023020, doi:10.1103/PhysRevD.109.023020; and **L. Suleiman, J. Read (2024)**, *Quasi-universal relations in the context of future neutron star detections*, arXiv:2402.01948, PRD 109, 103029, doi:10.1103/PhysRevD.109.103029.
  Re-assess common relations on Gaussian-process non-parametric EOSs, hadronic-like and with phase-transition-like features, and against the precision of next-generation detectors. Universality claims are only as good as the EOS population and the target precision.
  → Templates for reporting the systematic error of a relation; a baseline style for Phase 7 validation.

- **Z. Wu, D. Wen (2025)**, *Precise constraint on properties of neutron stars through new universal relations and astronomical observations*, arXiv:2503.03981, Chin. Phys. C 49, 045109, doi:10.1088/1674-1137/ad9301.
  Points (M, R, X) for many EOSs lie close to one common surface in 3-D observable space. They fit that surface for X = I, the f-mode frequency and Λ.
  → The "shared surface in observable space" picture that the Phase 7 score formalises, for static stars and hand-picked triples.

#### Rotating and rapidly rotating relations

- **K.-W. Lo, L.-M. Lin (2011)**, *The spin parameter of uniformly rotating compact stars*, arXiv:1011.3563, ApJ 728, 12, doi:10.1088/0004-637X/728/1/12.
  Finds that the spin parameter χ = cJ/(GM²) at the Kepler limit is at most about 0.7 for a wide class of neutron-star EOSs, and that it can exceed 1 for quark stars.
  → An early mass-shedding universality; a cheap check on the u = 1 row (χ_Kep).

- **G. Pappas, T. A. Apostolatos (2012)**, *Revising the multipole moments of numerical spacetimes, and its consequences*, arXiv:1201.6067, PRL 108, 231104, doi:10.1103/PhysRevLett.108.231104.
  Shows that the quadrupole read off naively from codes like RNS is wrong, because of the coordinate choice. It gives the correction in terms of the b coefficient of the metric's asymptotic expansion.
  → Directly needed: the RNS Φ₂ in the data must be corrected this way, and `VERIFICATION.md` §4 has not yet verified it.

- **D. D. Doneva, S. S. Yazadjiev, N. Stergioulas, K. D. Kokkotas (2014)**, *Breakdown of I-Love-Q universality in rapidly rotating relativistic stars*, arXiv:1310.7436, ApJL 781, L6, doi:10.1088/2041-8205/781/1/L6.
  Extends I-Q up to mass shedding. At fixed rotation frequency f in Hz (sequences at 160, 480, 800 and 1040 Hz), the relation becomes EOS-dependent above a few hundred Hz (up to 15 % from a fourth-order fit at 800 Hz), more so for strange stars. They note that Pappas & Apostolatos recover EOS independence with the normalised angular momentum instead of the spin frequency.
  → The classic example of a relation whose universality depends on what is held fixed. In the score's terms (§3.1), that is a choice of observables ({Ī, Q̄, f} against {Ī, Q̄, χ}), not of coordinates. f = MΩ c³/(2πGM) carries the star's mass in physical units, an EOS scale. The dimensionless MΩ does not break it: MΩ = χ/Ī, so {Ī, Q̄, MΩ} is the same surface as {Ī, Q̄, χ} in other coordinates (corrected 2026-11-09; an earlier version named {Ī, Q̄, MΩ} as the negative).

- **G. Pappas, T. A. Apostolatos (2014)**, *Effectively universal behavior of rotating neutron stars in general relativity makes them even simpler than their Newtonian counterparts*, arXiv:1311.5508, PRL 112, 121101, doi:10.1103/PhysRevLett.112.121101.
  With the corrected multipoles (q = −a j², s₃ = −β j³), the reduced spin octupole β is a nearly EOS-independent function of the reduced quadrupole a, and Ī lies on an EOS-independent surface in (j, √a) at any rotation rate (better than 1 %). This paper has no M₄ relation; the M₄ fits are in Yagi et al. 2014 (*full text read for §2*).
  → Known positive for Phase 7 (the I-Q plane as a function of j). Its quadrupole conventions must be matched.

- **S. Chakrabarti, T. Delsate, N. Gürlebeck, J. Steinhoff (2014)**, *I-Q relation for rapidly rotating neutron stars*, arXiv:1311.6509, PRL 112, 201102, doi:10.1103/PhysRevLett.112.201102.
  Universality of I-Q survives rapid rotation when the dimensionless spin χ is held fixed instead of the frequency. They give a fit in (Ī, Q̄, χ).
  → Together with Doneva et al., the clearest case where holding χ rather than f fixed, i.e. which observables enter the relation, decides whether it is universal. A key known positive.

- **M. AlGendy, S. M. Morsink (2014)**, *Universality of the acceleration due to gravity on the surface of a rapidly rotating neutron star*, arXiv:1404.0609, ApJ 791, 78, doi:10.1088/0004-637X/791/2/78; and **S. M. Morsink, D. A. Leahy, C. Cadeau, J. Braga (2007)**, *The oblate Schwarzschild approximation for light curves of rapidly rotating neutron stars*, arXiv:astro-ph/0703123, ApJ 663, 1244, doi:10.1086/518648.
  Fits for the oblate surface shape and the effective surface gravity in terms of compactness and a normalised spin, used in NICER pulse-profile modelling.
  → Prior art for the R_p/R_e and shape relations; a comparison for the Musolino b₂ relation.

- **C. Breu, L. Rezzolla (2016)**, *Maximum mass, moment of inertia and compactness of relativistic stars*, arXiv:1601.06083, MNRAS 459, 646, doi:10.1093/mnras/stw575 *(full text read for §2)*.
  On a set of realistic EOSs, the maximum mass along the turning-point line, normalised by M_TOV and written as a function of j/j_Kep, is quasi-universal. This gives M_max,rot ≈ 1.20 M_TOV, plus improved Ī-C relations.
  → The direct predecessor of Musolino et al. Known positive "M_crit/M_TOV against j/j_Kep".

- **G. Bozzola, N. Stergioulas, A. Bauswein (2018)**, *Universal relations for differentially rotating relativistic stars at the threshold to collapse*, arXiv:1709.02787, MNRAS 474, 3557, doi:10.1093/mnras/stx3002; and **L. R. Weih, E. R. Most, L. Rezzolla (2018)**, *On the stability and maximum mass of differentially rotating relativistic stars*, arXiv:1709.06058, MNRAS 473, L128, doi:10.1093/mnrasl/slx178.
  Extend the turning-point relations (J, M₀, M at the threshold) to differential rotation.
  → Out of scope for uniform rotation, but the same normalisation strategy.

- **L. Rezzolla, E. R. Most, L. R. Weih (2018)**, *Using gravitational-wave observations and quasi-universal relations to constrain the maximum mass of neutron stars*, arXiv:1711.00314, ApJL 852, L25, doi:10.3847/2041-8213/aaa401; **E. R. Most, L. J. Papenfort, L. R. Weih, L. Rezzolla (2020)**, *A lower bound on the maximum mass if the secondary in GW190814 was once a rapidly spinning neutron star*, arXiv:2006.14601, MNRAS 499, L82, doi:10.1093/mnrasl/slaa168; **A. Nathanail, E. R. Most, L. Rezzolla (2021)**, *GW170817 and GW190814: tension on the maximum mass*, arXiv:2101.01735, ApJL 908, L28, doi:10.3847/2041-8213/abdfc6.
  Applications of the M_crit/M_TOV relation to merger remnants and to GW190814.
  → Why the critical-line relation matters observationally; it motivates precise values of R.

- **P. Haensel, J. L. Zdunik, M. Bejger, J. M. Lattimer (2009)**, *Keplerian frequency of uniformly rotating neutron stars and quark stars*, arXiv:0901.1268, A&A, doi:10.1051/0004-6361/200811605.
  Computes the mass-shedding frequency with LORENE and calibrates the empirical formula f_K ≈ C (M/M☉)^½ (R/10 km)^−3/2, where M is the Keplerian mass and R is the radius of the static star of the same mass.
  → The standard Kepler-frequency estimate. Its pairing by equal mass (not equal ε_c) differs from the frames (§2.0).

- **R. Riahi, S. Z. Kalantari, J. A. Rueda (2019)**, *Universal relations for the Keplerian sequence of rotating neutron stars*, arXiv:1902.00349, PRD 99, 043004, doi:10.1103/PhysRevD.99.043004.
  Fits for global quantities along the mass-shedding sequence.
  → Known relations on the u = 1 row; a check for Phase 5.

- **A. Konstantinou, S. M. Morsink (2022)**, *Universal relations for the increase in the mass and radius of a rotating neutron star*, arXiv:2206.12515, ApJ 934, 139, doi:10.3847/1538-4357/ac7b86 *(full text read for §2)*.
  Fits for the fractional increase of M and R_e with rotation, in terms of a normalised spin frequency and the non-rotating compactness, built for NICER inference.
  → A rotating relation defined at fixed central density, close to the frames' own coordinates. A Phase 7 control.

- **A. Konstantinou (2025)**, *The effect of a self-bound equation of state on the structure of rotating compact stars*, arXiv:2512.12298 (preprint).
  Shows that self-bound (strange-star) EOSs violate the mass and radius increase relations. It traces the violation to the surface-to-centre energy-density ratio, using a Newtonian argument about enthalpy and the potential at fixed central and polar enthalpy.
  → A concrete mechanism for universality breaking that the latent score could be checked against.

- **C. Musolino, C. Ecker, L. Rezzolla (2023)**, *On the maximum mass and oblateness of rotating neutron stars with generic equations of state*, arXiv:2307.03225; published as ApJ 962, 61 (2024), doi:10.3847/1538-4357/ad1758. arXiv carries only v1 and no journal reference; the published version was found and checked via Crossref. *(Full text of both read for §2. Table 1 is identical in both.)*
  Uses more than 10⁶ generic sound-speed EOSs and computes rotating stars from slow rotation to mass shedding. It measures the ratio between the maximum masses of rotating and non-rotating stars with unprecedented precision, and finds a new quasi-universal relation for the surface oblateness, R_p/R_e (ratio of proper radii).
  The published text states that R_p/R_e is measured **along the critical line**, and that j_Kep is j at the mass-shedding end of that line.
  → **The baseline paper.** Phase 5 reproduces its critical line, R, a₂ and b₂ (§2).

- **C. J. Krüger, S. H. Völkel (2023)**, *Rapidly rotating neutron stars: universal relations and EOS inference*, arXiv:2309.05643, PRD 108, 124056, doi:10.1103/PhysRevD.108.124056.
  Gives universal relations for I and T/W of uniformly rotating stars in terms of the mass, radius and moment of inertia of the associated non-rotating star, and uses them in Bayesian EOS inference with arbitrary rotation.
  → A competitor for the "rotating bulk quantities" relations; predecessor of Krüger & Celato.

- **C. J. Krüger, M. Celato (2025)**, *Universal relations for fast rotating neutron stars without parametrisation bias*, arXiv:2509.11882, MNRAS 551 (2026), doi:10.1093/mnras/stag1522 *(method read in full text)*.
  About 21 000 constant-ε_c sequences (~10⁶ RNS models) from nine EOS parametrisations, capped per parametrisation to avoid bias. Each normalised quantity (Q − Q_static)/(Q_Kep − Q_static) is fitted as a function of Ω/Ω_K, with inputs M, R, I of the non-rotating star. The 99th-percentile residual is ≤ 1.6 % for most quantities (I: 2.8 %, T/W: 4.6 %). The sequences stop at the non-rotating maximum-mass model, and phase-transition EOSs are excluded.
  → **The closest data set to ours**: constant-ε_c sequences from static to Kepler, normalised per sequence, on a large multi-parametrisation ensemble. It covers neither the supramassive region nor the critical line, which ours does.

- **S.-P. Tang, Y.-J. Huang, Y.-Z. Fan (2025)**, *The maximum mass and rotational kinetic energy of rapidly rotating neutron stars*, arXiv:2504.21408, ApJ 1000, 166 (2026), doi:10.3847/1538-4357/ae4d48.
  Non-parametric EOS analysis under current multimessenger, χEFT and pQCD constraints. It gives the maximum gravitational mass and rotational energy at a given spin period, with M_Kep,crit ≈ 2.73 ± 0.09 M☉.
  → A population-level use of the critical line; a comparison for R in physical units.

- **N. Williams, T. Dietrich (2026)**, *Extending the Love-Q relation to rapidly rotating neutron stars for gravitational-waveform modelling*, arXiv:2609.19975 (preprint).
  Calibrates a spin-dependent Love-Q relation against numerically computed quadrupoles for 0.15 ≤ |χ| ≤ 0.6.
  → Recent evidence that spin-dependent quadrupole relations are an active target. It needs a verified Q̄ to compare.

- **S. Tsiopelas, A. Sedrakian, M. Oertel (2025)**, *Rapidly rotating hot nuclear and hypernuclear compact stars: integral parameters and universal relations*, arXiv:2510.16239, PRD 113, 023013 (2026), doi:10.1103/zsxf-87zc.
  Static and maximally rotating hot stars (fixed entropy, nucleonic and hyperonic). Several universal relations survive at finite temperature.
  → Out of scope (cold EOSs here), but evidence of where the relations are robust.

#### How universality breaks: phase transitions, twin stars, sound-speed features

- **B. Haskell, R. Ciolfi, F. Pannarale, L. Rezzolla (2014)**, *On the universality of I-Love-Q relations in magnetized neutron stars*, arXiv:1309.3885, MNRAS Lett. 438, L71, doi:10.1093/mnrasl/slt161.
  Strong magnetic fields break I-Love-Q at low spin.
  → A non-EOS mechanism; out of scope, but part of the full picture.

- **M. Bejger, D. Blaschke, P. Haensel, J. L. Zdunik, M. Fortin (2017)**, *Consequences of a strong phase transition in the dense matter equation of state for the rotational evolution of neutron stars*, arXiv:1608.07049, A&A 600, A39, doi:10.1051/0004-6361/201629580.
  Rotating high-mass twin stars: two disjoint families of rotating configurations and their stability.
  → The geometry of the (x, u) frame changes for such EOSs (multiple turning points). The latent model must not be trusted there without checks.

- **V. Paschalidis, K. Yagi, D. Alvarez-Castillo, D. B. Blaschke, A. Sedrakian (2018)**, *Implications from GW170817 and I-Love-Q relations for relativistic hybrid stars*, arXiv:1712.00451, PRD 97, 084038, doi:10.1103/PhysRevD.97.084038; and **E. Benitez, J. Weller, V. Guedes, C. Chirenti, M. C. Miller (2021)**, *Investigating the I-Love-Q and w-mode universal relations using piecewise polytropes*, arXiv:2010.02619, PRD 103, 023007, doi:10.1103/PhysRevD.103.023007.
  For third-family (twin) hybrid stars, I-Love-Q agrees with the hadronic relations to ~3 %, for slow and rapid rotation (Paschalidis et al.). On the second stable branch, the relations are about 3× less tight than on the first (Benitez et al.).
  → I-Love-Q is a weak discriminator of phase transitions. Phase 7 should look for relations that do break.

- **G. Bozzola, P. L. Espino, C. D. Lewin, V. Paschalidis (2019)**, *Maximum mass and universal relations of rotating relativistic hybrid hadron-quark stars*, arXiv:1905.00028, EPJA 55, 149, doi:10.1140/epja/i2019-12831-2.
  For hybrid EOSs with a third family, the ratio of the uniformly rotating supramassive limit to M_TOV is not EOS-independent: it lies between 1.15 and 1.31, against ~1.20 for hadronic EOSs. The turning-point relations between J, M₀ and M still hold for uniform rotation. The third family's own supramassive limit is ~16.5 % above its TOV limit.
  → **The key known breaking of R = M_crit/M_TOV.** A latent model trained on smooth EOSs should flag hybrid EOSs as off-surface.

- **T. Demircik, C. Ecker, M. Järvinen (2021)**, *Rapidly spinning compact stars with deconfinement phase transition*, arXiv:2009.10731, ApJL 907, L37, doi:10.3847/2041-8213/abd853.
  Holographic (gauge/gravity) EOSs with a strong first-order deconfinement transition. When the phase transition, rather than secular instability, sets M_max, the ratio rises, and their fit gives M_max/M_TOV = 1.227 (+0.031 −0.016), slightly above Breu & Rezzolla's 1.203 ± 0.022.
  → Same group as the baseline. A quantified shift of ℛ caused by a phase transition, which a latent score should localise at high x.

- **C. Gärtlein, V. Sagun, O. Ivanytskyi, D. Blaschke, I. Lopes (2025)**, *Fastest spinning millisecond pulsars: indicators for quark matter in neutron stars?*, arXiv:2412.07758, PRD 111, 123021, doi:10.1103/PhysRevD.111.123021.
  Rotating hybrid stars with colour-superconducting cores: how the maximum mass, central density and instabilities change with spin.
  → Recent rotating-hybrid data; a candidate out-of-family test set.

- **H. Tan, V. Dexheimer, J. Noronha-Hostler, N. Yunes (2022)**, *Finding structure in the speed of sound of supranuclear matter from binary Love relations* (arXiv title: *The slope, the hill, the drop, and the swoosh…*), arXiv:2111.10260, PRL 128, 161101, doi:10.1103/PhysRevLett.128.161101.
  The slope of the binary Love relation encodes how fast c_s² changes below ~3 n_sat. Twin stars produce characteristic hill, drop and swoosh features.
  → The clearest statement that **departures** from universality carry EOS information. That is the "breaking" half of the Phase 7 goal.

- **C. A. Raithel, E. R. Most (2023)**, *Degeneracy in the inference of phase transitions in the neutron star equation of state from gravitational wave data*, arXiv:2208.04294, PRL 130, 201403, doi:10.1103/PhysRevLett.130.201403.
  Different strong phase transitions can give almost identical tidal data: a degeneracy in the EOS-to-observable map.
  → Universality's mirror image. Regions where ∂f/∂z is small *in all directions* are where EOS inference is degenerate.

- **S. Chatterjee, K. K. Nath (2025)**, *Insights into neutron stars from gravitational redshifts and universal relations*, arXiv:2502.04943, EPJC 85, 862, doi:10.1140/epjc/s10052-025-14611-1.
  New redshift-based relations on sound-speed-parametrised EOSs. Λ and the average c_s² are *not* universal against the redshift.
  → A recent example of testing candidate relations, both positive and negative, on agnostic EOS ensembles.

#### EOS ensembles of the kind used here

- **S. Altiparmak, C. Ecker, L. Rezzolla (2022)**, *On the sound speed in neutron stars*, arXiv:2203.14974, ApJL 939, L34, doi:10.3847/2041-8213/ac9b2a; **C. Ecker, L. Rezzolla (2022)**, *Impact of large-mass constraints on the properties of neutron stars*, arXiv:2209.08101, MNRAS 519, 2615, doi:10.1093/mnras/stac3755; **J.-L. Jiang, C. Ecker, L. Rezzolla (2023)**, *Bayesian analysis of neutron-star properties with parameterized equations of state: the role of the likelihood functions*, arXiv:2211.00018, ApJ 949, 11, doi:10.3847/1538-4357/acc4be.
  The piecewise sound-speed EOS construction and the constraint set (χEFT, pQCD, mass, NICER, GW170817) behind the Musolino et al. ensemble.
  → The `EOS/106` tables are piecewise-c_s² EOSs of this kind (`GRID.md`), so these papers define the population that "universal" refers to.

- **L. Rezzolla, C. Ecker (2026)**, *On the maximum compactness of neutron stars*, arXiv:2510.12870, SciPost Phys. 20, 014, doi:10.21468/SciPostPhys.20.1.014.
  Conjectures, and supports on a large constrained ensemble, that the maximum compactness of each EOS sits at its M_TOV star, and bounds that compactness.
  → C_TOV is the expected first latent direction (plan, Phase 7.3). This paper sets its range.

### 1.2 Machine learning applied to QURs and rotating neutron stars

#### ML universal relations for rotating stars

- **G. Papigkiotis, G. Pappas (2023)**, *Universal relations for rapidly rotating neutron stars using supervised machine-learning techniques*, arXiv:2303.04273, PRD 107, 103050, doi:10.1103/PhysRevD.107.103050.
  Supervised learning, in practice bivariate polynomial regressions chosen by leave-one-out cross-validation, of rotating-star relations such as Q̄(C, σ), Ī(χ, Q̄), T/W(χ, ln Q̄) and S̄₃(Q̄). The data are RNS models for tabulated hadronic, hyperonic and hybrid EOSs. The abstract presents this as a new way of "discovering and validating" relations.
  → The first ML-QUR paper for rotation. The *variables* are still chosen by hand; only the functional form is learned. Two of its coefficient tables contain duplicated entries and fail simple numerical checks (§2.7).

- **G. Papigkiotis, G. Vardakas, A. Likas, N. Stergioulas (2025)**, *Universal description of the neutron star's surface and its key global properties: a machine learning approach for nonrotating and rapidly rotating stellar models*, arXiv:2501.18544, PRD 111, 083056, doi:10.1103/PhysRevD.111.083056.
  ML-assisted regressions for R_p/R_e, the eccentricity and the effective surface gravity at pole and equator. Closed-form polynomial fits in (C = M/R_e, σ = Ω²R_e³/M) are given (§2.2), plus a neural network for the full surface R(μ). Data: ~40 000 rotating and ~2 700 static RNS models for 70 tabulated EOSs.
  → **Directly overlaps the oblateness relation (R_p/R_e)** of Musolino et al. and of Phase 5.

- **G. Papigkiotis, G. Vardakas, N. Stergioulas (2025)**, *Assessing universal relations for rapidly rotating neutron stars: insights from an interpretable deep learning perspective*, arXiv:2508.05850, PRD 113, 023018, doi:10.1103/j8rw-vy8y *(full text partly read)*.
  About 1.1 × 10⁶ RNS models for 70 tabulated CompOSE EOSs (hadronic, hyperonic, hybrid), from ~170 Hz to ~1.9 kHz. A 5-hidden-layer MLP regresses EOS-insensitive "hypersurfaces" such as Ī(χ, Q̄), the multipoles and R_e, mostly to within 1 % (maximum 2.8 % for Ī), and SHAP attributes the inputs. Inputs are global stellar parameters. There is no per-EOS latent, and the input combinations are chosen in advance, not searched.
  → The main ML competitor for rotating QURs. Their test is held-out *stars*, not held-out *EOSs* (75/25 per EOS), which a referee comparison should note.
  → Some of their relations have three or four inputs, e.g. 𝒟(C, χ, log Q̄) = Ī(C, χ, Q̄). This is the precedent for the four-observable W/M(Ī, χ, Q̄); see §2.10.

- **C. J. Krüger, S. H. Völkel (2026)**, *Combining simulation-based inference and universal relations for precise and accurate neutron star science*, arXiv:2601.03945, PRD 113, L121506, doi:10.1103/62ly-gtjg *(full text read)*.
  Treats the EOS as nuisance "noise" and trains neural posterior estimators for one bulk quantity given others, for 602 assignments of six static quantities (M, R, I, Λ, f, p₁; 1491 EOSs). It ranks the assignments by posterior bias and width, recovers the known relations and proposes a new R(M, f, p₁) relation.
  → **The closest prior art for systematic *discovery* of QURs**: an automated search over observable subsets, scored by how well the EOS is marginalised out. It is static only, has no latent or derivative analysis, and scores by predictive posteriors rather than geometry.

- **P. Manoharan, K. D. Kokkotas (2024)**, *Finding universal relations using statistical data analysis*, arXiv:2307.13063, PRD 109, 103033, doi:10.1103/PhysRevD.109.103033.
  Screens static-star features with correlation measures (distance correlation, mutual information) for pairs and with PCA for multivariate combinations. It proposes several new relations, among them a multivariate f-mode relation with a mean relative error of 0.010, against 0.015 for existing bivariate relations.
  → **The other systematic-discovery precedent** (static). Its correlation measures are cheap baselines for the Phase 7 ranking.

#### Physics-informed autoencoders and latent EOS representations

- **F. Di Clemente, M. Scialpi, M. Bejger (2025)**, *Explainable autoencoder for neutron star dense matter parameter estimation*, arXiv:2501.15222, Mach. Learn.: Sci. Technol. 6, 025044, doi:10.1088/2632-2153/add3bd *(full text read)*.
  Static stars, piecewise polytropes (3 segments, SLy4 crust). The "encoder" maps EOS parameters plus central density to a 4-D latent that is *supervised* to equal (M, R, Λ, C). The decoder inverts it to EOS parameters. Losses enforce C = M/R and a literature Λ-C relation. It is used for EOS parameter estimation, including GW170817. It computes no latent derivatives and runs no search for EOS-insensitive relations.
  → **Overlap is the vocabulary ("interpretable latent", "physics-informed autoencoder"), not the method.** Their latent is a star's observables, imposed by supervision, and a known QUR is an input. Here the latent is an unsupervised code per EOS, and QURs are outputs.

- **M.-Z. Han, S.-P. Tang, Y.-Z. Fan (2023)**, *Nonparametric representation of neutron star equation of state using variational autoencoder*, arXiv:2205.03855, ApJ 950, 77, doi:10.3847/1538-4357/acd050.
  A VAE trained on 10⁵ non-parametric EOSs; the 4-parameter decoder serves as an EOS generator for Bayesian inference.
  → An early learned low-dimensional EOS latent; one latent per EOS, as here, but of p(ε), not of the rotating family.

- **A. Ross, T. Zhao, S. Reddy (2026)**, *Data-driven generation of neutron star equations of state using variational autoencoders*, arXiv:2601.21231 (preprint); and **T. Zhao, F. Yan, A. Ross, J. M. Lattimer (2026)**, *A partially supervised latent-space variational autoencoder for generating neutron star equations of state*, arXiv:2605.27562, Mach. Learn.: Sci. Technol., doi:10.1088/2632-2153/aea51c.
  VAEs whose latent mixes supervised observables (M_max, R_1.4) with free variables. On Skyrme EOSs, two supervised observables plus one free variable reconstruct the EOS with high fidelity.
  → Evidence that EOS families can be very low-dimensional (M_max and R_1.4 reproduced to < 0.1 %). A latent half-tied to M_max mirrors the plan's "z₁ ≈ C_TOV".

- **M. Ferreira, M. Bejger (2025)**, *Conditional variational autoencoder inference of neutron star equation of state from astrophysical observations*, arXiv:2403.14266, PRD 111, 023035, doi:10.1103/PhysRevD.111.023035.
  A CVAE that reconstructs the EOS from mass-radius observations.
  → Shares an author (Bejger) with Di Clemente et al.; shows the direction of that line of work (inference, not discovery).

- **R. Mukherjee, R. Mallick (2026)**, *A geometric physics-informed machine learning inference for the neutron star maximum mass and the inverse problem*, arXiv:2602.18191, PRD 114, L081308, doi:10.1103/jhnt-q5wq.
  A transformer predicts M_max and the c_s² profile from two geometric bending parameters of the static M-R curve.
  → Another "geometry of the stellar sequence" representation (static); cites the baseline paper.

#### Neural emulators of stellar structure

- **W. Liu, L. Wang, Z. Zhu (2026)**, *Reconstruction of fast-rotating neutron star observables with the neural network*, arXiv:2604.05428 (preprint) *(method read in full text)*.
  Causal 1-D convolutional networks map p(n_B) (127 points), plus the axis ratio for rotating models, to RNS observables at 40 central pressures, for static, Kepler and rotating stars (r_p/r_e from 0.5 to 0.95). Trained on 20 000 sound-speed-parametrised EOSs, it takes ~50 ms per EOS against ~30 min for RNS. Mean errors are below 1 % in M, R and Ω for static and Kepler stars above ~1 M☉. It has no latent space and does not study universal relations.
  → **The only RNS emulator found.** It is an EOS → observables map, and the natural "EOS → z" head for this project's later emulator.

- **A. Ray (2026)**, *Unsupervised neural operators for rotating relativistic stars: high-fidelity equation of state inference and pulsar spin evolution at scale*, arXiv:2611.05790 (preprint, posted 2026-11-04).
  Physics-informed neural operators that solve the axisymmetric equilibrium equations of rotating stars, for EOS inference and population synthesis.
  → A competing surrogate for the same domain, very recent. No universality analysis.

- **B. T. Reed, R. Somasundaram, S. De, C. L. Armstrong, P. Giuliani, C. Capano, D. A. Brown, I. Tews (2024)**, *Towards accelerated nuclear-physics parameter estimation from binary neutron star mergers: emulators for the Tolman-Oppenheimer-Volkoff equations*, arXiv:2405.20558 (preprint, LA-UR-24-25009).
  Compares emulators of TOV solutions (static) for parameter estimation.
  → The static analogue; baselines for emulator accuracy.

#### Symbolic regression and universal relations

- **M. Cranmer (2023)**, *Interpretable machine learning for science with PySR and SymbolicRegression.jl*, arXiv:2305.01582.
  The PySR library: multi-population evolutionary symbolic regression with a Julia back end.
  → The tool the plan lists under "Later" for closed forms of top-ranked candidates.

- **M. Bejger (2025)**, *Approximating neutron-star radii using gravitational-wave only measurements with symbolic regression*, arXiv:2504.19962, PRD 112, 023044, doi:10.1103/cv6n-xtsf.
  PySR finds a closed form for R in terms of GW-measurable quantities, trained on TOV solutions for piecewise polytropes and checked on realistic EOSs (static).
  → A symbolic-regression EOS-insensitive relation: the precedent for Phase 7's "fit closed forms to top-ranked subsets".

- **N. K. Patra, T. Malik, K. Zhou, C. Providência (2026)**, *Learning the relations between neutron star and nuclear matter properties with symbolic regression*, arXiv:2601.07727 (preprint).
  Symbolic regression plus PCA on RMF Bayesian samples links NS observables to nuclear-matter parameters; confirms the Λ_1.4-p(2n_sat) correlation.
  → Relations between stars and nuclear parameters, not EOS-insensitive relations between stars; adjacent only.

- **V. Martinek, R. Herzog (2026)**, *Symbolic regression for shared expressions: introducing partial parameter sharing*, arXiv:2601.04051 (preprint).
  Symbolic regression that finds one expression across many datasets, with some parameters shared by all, some by groups and some per dataset.
  → A different route to "universal plus per-EOS corrections": the closed-form counterpart of "universal + a correction in z₁".

#### Neural-network EOS inference (only as it bears on latent EOS representations)

- **Y. Fujimoto, K. Fukushima, K. Murase (2018)**, *Methodology study of machine learning for the neutron star equation of state*, arXiv:1711.06748, PRD 98, 023019, doi:10.1103/PhysRevD.98.023019; **(2021)** *Extensive studies of the neutron star equation of state from the deep learning inference with the observational data augmentation*, arXiv:2101.08156, JHEP 03 (2021) 273, doi:10.1007/JHEP03(2021)273; **Y. Fujimoto, K. Fukushima, S. Kamata, K. Murase (2024)**, *Uncertainty quantification in the machine-learning inference from neutron star probability distribution to the equation of state*, arXiv:2401.12688 (preprint).
  Networks that map M-R data directly to EOS parameters, with uncertainty quantification.
  → The inverse map. Not latent learning, but it fixes what "EOS information in observables" means operationally.

- **S. Soma, L. Wang, S. Shi, H. Stöcker, K. Zhou (2022)**, *Neural network reconstruction of the dense matter equation of state from neutron star observables*, arXiv:2201.01756, JCAP 08 (2022) 071, doi:10.1088/1475-7516/2022/08/071; and **(2023)** *Reconstructing the neutron star equation of state from observational data via automatic differentiation*, arXiv:2209.08883, PRD 107, 083028, doi:10.1103/PhysRevD.107.083028.
  The EOS itself is a neural network, optimised through a differentiable TOV solver.
  → A neural representation of the EOS, as opposed to of its stellar family, and a precedent for autograd through stellar structure.

- **F. Morawski, M. Bejger (2020)**, *Neural networks reconstruction of the dense-matter equation of state from neutron-star parameters*, arXiv:2006.07194, A&A 642, A78, doi:10.1051/0004-6361/202038130; **M. Ferreira, C. Providência (2021)**, *Unveiling the nuclear matter EoS from neutron star properties: a supervised machine learning approach*, arXiv:1910.05554, JCAP 07 (2021) 011, doi:10.1088/1475-7516/2021/07/011.
  Supervised maps from observables to EOS or nuclear parameters.
  → Background only.

### 1.3 The ML methods used here

#### Auto-decoders and conditional neural fields

- **J. J. Park, P. Florence, J. Straub, R. Newcombe, S. Lovegrove (2019)**, *DeepSDF: learning continuous signed distance functions for shape representation*, arXiv:1901.05103.
  Introduces the auto-decoder: a per-shape latent code, optimised jointly with an MLP decoder f(z, x) under a Gaussian prior on z. New shapes are encoded at test time by optimising z with the decoder frozen.
  → The exact training and inference scheme of the Neutron-Net model, including test-time code fitting for held-out EOSs.

- **P. Bojanowski, A. Joulin, D. Lopez-Paz, A. Szlam (2018)**, *Optimizing the latent space of generative networks*, arXiv:1707.05776.
  Generative Latent Optimization (GLO): learn one free code per training example jointly with the generator, with no encoder.
  → The older origin of the auto-decoder idea; cite with DeepSDF.

- **Y. Xie, T. Takikawa, S. Saito, O. Litany, S. Yan, N. Khan, F. Tombari, J. Tompkin, V. Sitzmann, S. Sridhar (2022)**, *Neural fields in visual computing and beyond*, arXiv:2111.11426.
  A survey of neural fields: conditioning (concatenation, FiLM, hypernetworks), encodings, priors and auto-decoding.
  → The terminology and design space of f(z, x, u).

- **M. Tancik, P. P. Srinivasan, B. Mildenhall, S. Fridovich-Keil, N. Raghavan, U. Singhal, R. Ramamoorthi, J. T. Barron, R. Ng (2020)**, *Fourier features let networks learn high frequency functions in low dimensional domains*, arXiv:2006.10739.
  Explains through the neural tangent kernel why coordinate MLPs are spectrally biased, and shows that random Fourier features set the bandwidth they can fit.
  → Justifies the *low-frequency* Fourier features chosen to keep ∂f/∂x and ∂f/∂u smooth. The bandwidth trades fit against clean derivatives.

- **N. Rahaman, A. Baratin, D. Arpit, F. Draxler, M. Lin, F. A. Hamprecht, Y. Bengio, A. Courville (2019)**, *On the spectral bias of neural networks*, arXiv:1806.08734 (ICML 2019).
  Networks learn low-frequency components first.
  → Why derivatives of a smooth decoder are trustworthy, and why sharp EOS features (c_s² jumps, `eos_feature` columns) are fitted last.

- **V. Sitzmann, J. N. P. Martel, A. W. Bergman, D. B. Lindell, G. Wetzstein (2020)**, *Implicit neural representations with periodic activation functions*, arXiv:2006.09661.
  SIREN: sine activations with a principled initialisation, giving accurate derivatives of the represented signal.
  → The alternative to Fourier features + SiLU when derivatives matter. A possible ablation for the Jacobian-based score.

- **E. Perez, F. Strub, H. de Vries, V. Dumoulin, A. Courville (2018)**, *FiLM: visual reasoning with a general conditioning layer*, arXiv:1709.07871 (AAAI 2018).
  Feature-wise affine modulation (γ(z) ⊙ h + β(z)) of hidden layers by a conditioning input.
  → The conditioning mechanism of the decoder. Note that it makes ∂f/∂z depend on the modulation path.

- **E. Dupont, H. Kim, S. M. A. Eslami, D. Rezende, D. Rosenbaum (2022)**, *From data to functa: your data point is a function and you can treat it like one*, arXiv:2201.12204.
  Represents each datum as a neural field and does downstream learning on the modulation vectors ("functa").
  → The closest ML framing of "one code per EOS frame": each EOS frame is a function, and its code is the object analysed downstream.

#### Latent models of parametric families of solutions

- **K. Lee, K. Carlberg (2020)**, *Model reduction of dynamical systems on nonlinear manifolds using deep convolutional autoencoders*, arXiv:1812.08373.
  Nonlinear-manifold reduced-order models: the solution manifold of a parametrised PDE is learned by an autoencoder.
  → Solution-manifold learning: the EOS family is a parametrised solution manifold of the Einstein–Euler equations.

- **P. Y. Chen, J. Xiang, D. H. Cho, Y. Chang, G. A. Pershing, H. T. Maia, M. M. Chiaramonte, K. Carlberg, E. Grinspun (2023)**, *CROM: continuous reduced-order modeling of PDEs using implicit neural representations*, arXiv:2206.02607.
  Reduced-order modelling with an implicit neural representation f(z, x): discretisation-agnostic, with derivatives of the field taken through the network.
  → Same architecture class (latent + coordinate MLP, autograd in x). Their use is time stepping, not invariant discovery.

- **S. Pan, S. L. Brunton, J. N. Kutz (2023)**, *Neural implicit flow: a mesh-agnostic dimensionality reduction paradigm of spatio-temporal data*, arXiv:2204.03216.
  A hypernetwork maps parameters or time to the weights of a coordinate network (shape-net / parameter-net split).
  → An alternative to FiLM conditioning for f(z, x, u).

- **Y. Yin, M. Kirchmeyer, J.-Y. Franceschi, A. Rakotomamonjy, P. Gallinari (2023)**, *Continuous PDE dynamics forecasting with implicit neural representations*, arXiv:2209.14855 (ICLR 2023); and **L. Serrano, L. Le Boudec, A. Kassaï Koupaï, T. X. Wang, Y. Yin, J.-N. Vittaut, P. Gallinari (2023)**, *Operator learning with neural fields: tackling PDEs on general geometries*, arXiv:2306.07266 (NeurIPS 2023).
  DINo and CORAL: auto-decoded or meta-learned modulation codes of a neural field, with dynamics or operators learned in code space.
  → The closest ML-for-PDE relatives of the architecture. They also fit codes by test-time optimisation.

- **L. Lu, P. Jin, G. E. Karniadakis (2021)**, *DeepONet: learning nonlinear operators…*, arXiv:1910.03193, doi:10.1038/s42256-021-00302-5; and **Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart, A. Anandkumar (2021)**, *Fourier neural operator for parametric partial differential equations*, arXiv:2010.08895.
  Operator learning: maps from input functions (here, the EOS) to solution functions (here, the frame).
  → The supervised alternative, EOS → frame, i.e. the planned EOS → z emulator head. DeepONet's branch/trunk split is the supervised twin of an auto-decoder.

#### Discovering invariants, conservation laws and symmetries from learned models

- **R. Iten, T. Metger, H. Wilming, L. del Rio, R. Renner (2020)**, *Discovering physical concepts with neural networks*, arXiv:1807.10300, PRL 124, 010508, doi:10.1103/PhysRevLett.124.010508.
  SciNet: an encoder-decoder with a small latent bottleneck, queried by a question input, recovers physically meaningful parameters (e.g. conserved quantities) in its latent.
  → The conceptual ancestor of "read the physics from the latent". It interprets latent *axes*, which identifiability arguments warn against (below).

- **B. Chen, K. Huang, S. Raghupathi, I. Chandratreya, Q. Du, H. Lipson (2022)**, *Discovering state variables hidden in experimental data*, arXiv:2112.10755.
  Estimates the intrinsic dimension of a learned latent to count hidden state variables.
  → The "how many dimensions does the EOS really need" question; compare with the capacity-sweep result (z = 16 needed for 5 × 10⁻⁷ nMSE).

- **Z. Liu, M. Tegmark (2021)**, *AI Poincaré: machine learning conservation laws from trajectories*, arXiv:2011.04698, PRL 126, 180604, doi:10.1103/PhysRevLett.126.180604; **Z. Liu, M. Tegmark (2022)**, *Machine-learning hidden symmetries*, arXiv:2109.09721, PRL 128, 180201, doi:10.1103/PhysRevLett.128.180201; **P. Y. Lu, R. Dangovski, M. Soljačić (2023)**, *Discovering conservation laws using optimal transport and manifold learning*, arXiv:2208.14995, Nat. Commun. 14, 4744, doi:10.1038/s41467-023-40325-7.
  Count or identify conserved quantities from the local dimension of the manifold that trajectories explore (AI Poincaré, optimal-transport embeddings). Or find coordinate changes, parametrised by invertible networks, that minimise the violation of symmetry PDEs and so make hidden symmetries manifest.
  → **Close in spirit:** a conserved quantity is a function constant along the data manifold, and an EOS-insensitive relation is a function constant across the family of manifolds. AI Poincaré's tangent-space dimension count is a direct analogue of the rank of span{∂f/∂x, ∂f/∂u}.

- **S. Ha, H. Jeong (2021)**, *Discovering conservation laws from trajectories via machine learning*, arXiv:2102.04008; and **Z. Liu, V. Madhavan, M. Tegmark (2022)**, *AI Poincaré 2.0: machine learning conservation laws from differential equations*, arXiv:2203.12610, PRE 106, 045307, doi:10.1103/PhysRevE.106.045307.
  ConservNet learns a function that is constant within groups of data sharing an invariant (a noise-variance loss). AI Poincaré 2.0 counts independent conserved quantities with a Jacobian-rank test.
  → ConservNet's "constant within each group" is the EOS-wise analogue of "constant across EOS groups". The Jacobian-rank test parallels the codimension check of §3.1.

- **Y. Mototake (2021)**, *Interpretable conservation law estimation by deriving the symmetries of dynamics from trained deep neural networks*, arXiv:2001.00111, PRE 103, 033303, doi:10.1103/PhysRevE.103.033303.
  Extracts symmetries of the dynamics from DNNs trained on time-series data, using the manifold structure of the data and Noether's theorem, and from them infers conservation laws.
  → A precedent for reading invariants out of a trained network rather than out of the data.

- **S. J. Wetzel, R. G. Melko, J. Scott, M. Panju, V. Ganesh (2020)**, *Discovering symmetry invariants and conserved quantities by interpreting Siamese neural networks*, arXiv:2003.04299, PRR 2, 033499, doi:10.1103/PhysRevResearch.2.033499.
  A Siamese network learns which inputs are "the same"; its learned function is an invariant, interpreted symbolically.
  → The "is this the same surface?" question, approached by metric learning.

- **R. T. Forestano, K. T. Matchev, K. Matcheva, A. Roman, E. Unlu, S. Verner (2023)**, *Deep learning symmetries and their Lie groups, algebras, and subalgebras from first principles*, arXiv:2301.05638; and **A. Roman, R. T. Forestano, K. T. Matchev, K. Matcheva, E. B. Unlu (2023)**, *Oracle-preserving latent flows*, arXiv:2302.00806.
  A symmetry generator is learned as a vector field orthogonal to the gradient of an "oracle" (an invariant function): the condition ∇φ · X = 0 on the data.
  → **The same linear algebra in a different role.** There the invariant is given and the flow is found. Here the flows (∂/∂x, ∂/∂u, ∂/∂z) are given, and the test is whether the z-flow lies in the span of the others.

- **A. Moskalev, A. Sepliarskaia, I. Sosnovik, A. Smeulders (2022)**, *LieGG: studying learned Lie group generators*, arXiv:2210.04345.
  Extracts the symmetries a trained network has learned from the null space of a matrix built from its input gradients.
  → A precedent for null-space analysis of a trained network's Jacobian to detect invariance.

- **S.-M. Udrescu, M. Tegmark (2020)**, *AI Feynman: a physics-inspired method for symbolic regression*, arXiv:1905.11481, Sci. Adv. 6, eaay2631.
  Symbolic regression that tests a fitted network for symmetries and separability through its gradients.
  → Gradient-based structure tests on a learned surrogate before closed-form fitting: the Phase 7 pipeline in miniature.

- **M. Cranmer, A. Sanchez-Gonzalez, P. Battaglia, R. Xu, K. Cranmer, D. Spergel, S. Ho (2020)**, *Discovering symbolic models from deep learning with inductive biases*, arXiv:2006.11287 (NeurIPS 2020).
  Train a network with a structural bias, then distil its components into symbolic expressions.
  → The "network first, symbolic regression second" pattern the plan follows.

#### Closest analogues of the score in other fields (from the novelty search, §3.2)

- **N. Evangelou, N. J. Wichrowski, G. A. Kevrekidis, F. Dietrich, M. Kooshkbaghi, S. McFann, I. G. Kevrekidis (2022)**, *On the parameter combinations that matter and on those that do not*, arXiv:2110.06717; and **G. A. Kevrekidis, Z. Ahmad, M. Maggioni, S. Villar, Y. G. Kevrekidis (2024)**, *Thinner latent spaces: detecting dimension and imposing invariance with conformal autoencoders*, arXiv:2408.16138.
  Data-driven non-identifiability: diffusion maps, conformal autoencoders with orthogonal latent gradients, and jointly smooth functions separate parameter combinations that change the output from those that do not.
  → In the extended (z, x, u) space, a QUR is a redundant direction with a non-zero z component, which is exactly the Phase 7 condition. They do not frame it as relations among outputs.

- **S. Gui, X. Li, S. Ji (2025)**, *Discovering physics laws of dynamical systems via invariant function learning*, arXiv:2502.04495.
  Per-environment codes plus a hypernetwork separate the dynamics shared by all environments (e.g. the ideal pendulum) from environment-specific terms, using an information-based independence principle.
  → A per-system latent used to extract what is invariant across systems. Different criterion and target (an ODE vector field).

- **H. Shao, F. Villaescusa-Navarro, S. Genel, D. N. Spergel et al. (2022)**, *Finding universal relations in subhalo properties with artificial intelligence*, arXiv:2109.04484, ApJ 927, 85, doi:10.3847/1538-4357/ac4d30; and **D. Wadekar et al. (2023)**, *Augmenting astrophysical scaling relations with machine learning: application to reducing the Sunyaev-Zeldovich flux-mass scatter*, arXiv:2201.01305, PNAS 120, e2202074120, doi:10.1073/pnas.2202074120.
  Neural networks and symbolic regression find relations that stay valid across CAMELS simulations with varied cosmological and feedback parameters.
  → The same goal in cosmology, by regression and scatter, without a latent derivative.

- **E. Remelli, A. Lukoianov, S. R. Richter, B. Guillard, T. Bagautdinov, P. Baque, P. Fua (2020)**, *MeshSDF: differentiable iso-surface extraction*, arXiv:2006.03997.
  For a DeepSDF-style auto-decoder, the decoded surface moves with the latent code along its normal, at a rate set by ∂s/∂z.
  → The normal velocity of a decoded surface with respect to an auto-decoder code, the same object the Phase 7 score uses, here for shape optimisation.

- **J. Alsing, B. Wandelt (2019)**, *Nuisance hardened data compression for fast likelihood-free inference*, arXiv:1903.01473, MNRAS, doi:10.1093/mnras/stz1900; and **D. Pagano (2026)**, *Silent coverage failures in rare-event searches and a degeneracy index that predicts them*, arXiv:2608.09203 (preprint).
  The score projected orthogonally to the nuisance directions (the efficient score) makes summaries insensitive to nuisances; a model deformation is split into the part a fit absorbs and the residual.
  → The statistical identity behind §3.1: the universality score is profiled Fisher information about z.

- **M. Bauer, M. Bruveris, P. W. Michor (2014)**, *Overview of the geometries of shape spaces and diffeomorphism groups*, arXiv:1305.1150, J. Math. Imaging Vis. 50, 60, doi:10.1007/s10851-013-0490-z; and **J. D. Tucker, W. Wu, A. Srivastava (2013)**, *Generative models for functional data using phase and amplitude separation*, arXiv:1212.1791, doi:10.1016/j.csda.2012.12.001.
  Shapes of curves and surfaces modulo reparametrisation; tangent vectors to shape space are the normal or horizontal parts of variations; phase/amplitude separation.
  → The mathematics of "same surface, different parametrisation". Universality means the EOS variation is pure phase.

- **P.-G. Reinhard, W. Nazarewicz (2010)**, *The information content of a new observable: the case of the nuclear neutron skin*, arXiv:1002.4140, PRC 81, 051303, doi:10.1103/PhysRevC.81.051303.
  Covariance analysis from model-parameter derivatives: two observables are fully correlated when parameter variations move them along one line.
  → The nuclear-physics ancestor of derivative-based "model-insensitive correlation" hunting.

- **J. Peters, P. Bühlmann, N. Meinshausen (2016)**, *Causal inference using invariant prediction: identification and confidence intervals*, arXiv:1501.01332, J. R. Stat. Soc. B 78, 947.
  Searches over subsets of predictors for a relation that stays invariant across environments.
  → Structurally the same as ranking observable subsets for EOS invariance, with the EOS as the environment.

- **R. Yoneda, K. Harada (2023)**, *Neural network approach to scaling analysis of critical phenomena*, arXiv:2209.01777, PRE 107, 044128, doi:10.1103/PhysRevE.107.044128.
  Neural-network scaling functions for finite-size-scaling data collapse.
  → The data-collapse view of universality, with a parametric family of rescalings. The Phase 7 criterion is its local, non-parametric version.

#### Sensitivity, sloppiness and dimensional analysis

- **P. G. Constantine, E. Dow, Q. Wang (2014)**, *Active subspace methods in theory and practice: applications to kriging surfaces*, arXiv:1304.2070, SIAM J. Sci. Comput. 36, A1500, doi:10.1137/130916138; and **P. G. Constantine, Z. del Rosario, G. Iaccarino (2017)**, *Data-driven dimensional analysis: algorithms for unique and relevant dimensionless groups*, arXiv:1708.04303.
  Active subspaces: the eigenvectors of E[∇f ∇fᵀ] separate parameter directions that change the output from those it is insensitive to. The 2017 paper uses this to find the relevant dimensionless groups of a physical model.
  → **Methodological prior art for "insensitive directions from averaged Jacobian outer products".** The Phase 7 score is an active-subspace analysis of the projected Jacobian.

- **B. B. Machta, R. Chachra, M. K. Transtrum, J. P. Sethna (2013)**, *Parameter space compression underlies emergent theories and predictive models*, arXiv:1303.6738, Science, doi:10.1126/science.1238723; **M. K. Transtrum, B. B. Machta, J. P. Sethna (2011)**, *The geometry of nonlinear least squares with applications to sloppy models and optimization*, arXiv:1010.1449, PRE, doi:10.1103/PhysRevE.83.036701; **M. K. Transtrum et al. (2015)**, *Sloppiness and emergent theories in physics, biology, and beyond*, arXiv:1501.07668.
  Information geometry of models: the Fisher metric's eigenvalues span many decades, so few parameter combinations matter at a given precision. Emergent, universal behaviour corresponds to compressed (sloppy) directions.
  → **The right theoretical frame for the score (§3.1):** the projected Jacobian is the Fisher information about z once the star's (x, u) is profiled out, and a QUR is a sloppy direction of that information.

- **X. Xie, W. K. Liu, Z. Gan (2022)**, *Data-driven discovery of dimensionless numbers and scaling laws from experimental measurements*, arXiv:2111.03583, Nat. Commun. 13, 7562, doi:10.1038/s41467-022-35084-w; and **J. Bakarji, J. Callaham, S. L. Brunton, J. N. Kutz (2022)**, *Dimensionally consistent learning with Buckingham Pi*, arXiv:2202.04643.
  Learn which dimensionless combinations collapse the data.
  → Normalising by M_TOV, R_TOV and ε_TOV is a hand-made data collapse. These methods could search for better normalisations.

- **K. Harada (2011)**, *Bayesian inference in the scaling analysis of critical phenomena*, arXiv:1102.4149, PRE 84, 056704, doi:10.1103/PhysRevE.84.056704.
  Finite-size-scaling collapse done by Gaussian-process inference: find the rescaling under which all curves fall on one universal function.
  → The statistical-physics template for "universality = collapse after the right reparametrisation".

#### Identifiability and comparing latent spaces

- **F. Locatello, S. Bauer, M. Lucic, G. Rätsch, S. Gelly, B. Schölkopf, O. Bachem (2019)**, *Challenging common assumptions in the unsupervised learning of disentangled representations*, arXiv:1811.12359 (ICML 2019).
  Proves that, without inductive biases on models and data, unsupervised disentanglement is impossible: any latent can be remapped by a bijection that leaves the data distribution unchanged. A large study finds that random seeds and hyperparameters matter more than the model.
  → **Individual z axes have no meaning by themselves.** Phase 7 must use quantities invariant under reparametrisations of z (§3.1). Dropping the β-VAE is consistent with this.

- **I. Khemakhem, D. P. Kingma, R. P. Monti, A. Hyvärinen (2020)**, *Variational autoencoders and nonlinear ICA: a unifying framework*, arXiv:1907.04809 (AISTATS 2020); and **A. Hyvärinen, I. Khemakhem, H. Morioka (2023)**, *Nonlinear independent component analysis for principled disentanglement in unsupervised deep learning*, arXiv:2303.16535 (to appear in *Patterns*, per the arXiv comments).
  Identifiability is recovered with auxiliary information, for example latents conditionally independent given an observed variable.
  → The `eos_features` (c_s² profile, M_TOV, R_1.4, Λ_1.4) are such auxiliary variables: regressing z on them is the identifiable route.

- **L. Gresele, J. von Kügelgen, V. Stimper, B. Schölkopf, M. Besserve (2021)**, *Independent mechanism analysis, a new concept?*, arXiv:2106.05200 (NeurIPS 2021); and **P. Reizinger et al. (2022)**, *Embrace the gap: VAEs perform independent mechanism analysis*, arXiv:2206.02416 (NeurIPS 2022).
  Identifiability from a constraint on the decoder Jacobian: its columns should be orthogonal.
  → A Jacobian-structure assumption; a possible regulariser if z axes are wanted for interpretation.

- **M. Rolinek, D. Zietlow, G. Martius (2019)**, *Variational autoencoders pursue PCA directions (by accident)*, arXiv:1812.06775.
  The VAE objective implicitly favours locally orthogonal decoder Jacobians, so its axes align with local PCA directions.
  → A warning: apparently meaningful latent axes can be an artefact of the objective.

- **G. Arvanitidis, L. K. Hansen, S. Hauberg (2018)**, *Latent space oddity: on the curvature of deep generative models*, arXiv:1710.11379 (ICLR 2018).
  The latent space carries the pull-back metric JᵀJ of the decoder; Euclidean distances in z are not meaningful.
  → Distances and gradient norms in z must use a pull-back or a data-driven metric (§3.1).

- **S. Kornblith, M. Norouzi, H. Lee, G. Hinton (2019)**, *Similarity of neural network representations revisited*, arXiv:1905.00414 (ICML 2019).
  Centered kernel alignment (CKA): a similarity index invariant to orthogonal transforms and isotropic scaling.
  → The planned seed-stability check of the codes.

---

## 2. Relations Phase 5 and Phase 7 should reproduce

All coefficients below were transcribed from each paper's full text (arXiv HTML, LaTeX source). The key tables were cross-checked against the PDF text for arXiv:2307.03225, 1601.06083, 1303.1528, 1311.6509, 2206.12515, 2509.11882 and 2303.04273. The headline numbers of Musolino et al. and of Breu & Rezzolla were spot-checked a second time. G = c = 1 unless stated. "(sic)" marks a typo in the paper, and **UNVERIFIED** marks a definition or number the paper does not pin down. The full transcription, with more tables and per-paper notes, is in the shared side-session notes folder as `lit-review-coefficients.md`. The novelty search's full candidate list and query log are next to it in `lit-review-novelty-search.md`. Neither is in the repository.

### 2.0 Conventions that will bite

1. **j/j_Kep is not the frames' η.**
   - In Breu & Rezzolla (2016) and Musolino et al. (2023), j = J/M², and j_Kep is **a single constant per EOS**. BR16 define it as J_Kep/M_Kep² of the maximum-mass Keplerian model. Musolino et al. define it only in words, as j "at the mass-shedding limit along the critical line" (published version). They also note that the two candidate end-point models differ in mass by ≲ 1 %.
   - The frames' η = χ/χ_Kep(x) is normalised **per ε_c column** (`DATASET.md`). The two agree only where the critical line meets the Kepler row.
   - To reproduce a₂, a₄ and b₂, compute j_Kep as χ at the point where the critical line meets u = 1, then use j/j_Kep with that EOS constant. Relations in η are a different, possibly new, parametrisation. The plan's note that η "is the paper's coordinate" should be corrected.
2. **Where R_p/R_e is measured.** Musolino et al. fit R_p/R_e = 1 − b₂(j/j_Kep)² to the medians **along the critical line**. The arXiv v1 only implies this through its figures, but the published ApJ version says it explicitly. Phase 5 should do both: along the critical line, to reproduce b₂, and over all stable stars, to test whether the relation is broader, which would be new.
3. **Which radii.**
   - Proper polar and equatorial radii: Musolino et al. (computation method not stated). This matches `Rp_over_Re`.
   - Coordinate (quasi-isotropic) axis ratio r_p/r_e: Krüger & Celato.
   - Circumferential-type R(θ): AlGendy & Morsink 2014; Papigkiotis et al. 2025.
   - Eccentricity: Yagi et al. 2014 use e = √(R_eq²/R_pol² − 1), while Papigkiotis et al. 2025 use e = √(1 − (R_p/R_e)²).

   These are not interchangeable at the percent level. `VERIFICATION.md` already found a 2.2 × 10⁻³ offset in RNS's embedding eccentricity.
4. **Pairing a rotating star with "its" static star.** Konstantinou & Morsink, Krüger & Celato and Riahi et al. pair stars by **equal central energy density**, as the frames do (u = 0 row at the same x). Haensel et al. (2009) pair by **equal gravitational mass**. Yagi & Yunes normalise by the mass of the non-rotating Hartle–Thorne background. Doneva et al. use the mass of the rotating star and report this works better.
5. **The quadrupole.**
   - Corrected Geroch–Hansen moments, Pappas & Apostolatos (2012), Eqs. (11)–(12): M₂^GH = M₂ − (4/3)(1/4 + b)M³ and S₃^GH = S₃ − (12/5)(1/4 + b) j M⁴. Here b = B̃₀/M² comes from the asymptotics of the metric function B, and M₂ = −ν̃₂ is the value read naively from RNS. The correction vanishes only for b = −1/4, the static value checked in `VERIFICATION.md`.
   - Q̄ = −M₂/(M³χ²) > 0 for oblate stars.
   - Chakrabarti et al. (2014), Eq. (4), prints this correction without the M³ (sic, dimensionally inconsistent). Use the Pappas–Apostolatos or Doneva form.
6. **Symbol clashes.** Rezzolla, Most & Weih (2018) use χ := M_max/M_TOV, a mass ratio, not a spin. Musolino et al. call the mass ratio ℛ, and Most et al. (2020) call it ξ_max.

### 2.1 Critical (turning-point) line and maximum mass — Phase 5 core

| Relation | Form | Coefficients | Accuracy / notes | Source |
|---|---|---|---|---|
| M_crit along the turning-point line | M_crit/M_TOV = 1 + a₂(j/j_Kep)² + a₄(j/j_Kep)⁴ | a₂ = 0.1316, a₄ = 0.07111 (χ²_red = 3.6 × 10⁻⁵) | < 2 % at the largest j for all EOSs, < 1 % for most spins; 28 (or 15, the text is inconsistent) tabulated EOSs | Breu & Rezzolla 2016, Eq. (12) |
| Maximum mass | ℛ := M_max/M_TOV = 1 + a₂ + a₄ | **1.203 ± 0.022** (the error is the largest deviation, not statistical) | | BR16, Eq. (13) |
| Same, generic EOSs | M_crit/M_TOV = 1 + a₂(j/j_Kep)² + a₄(j/j_Kep)⁴, fitted in (a₂, ℛ) with a₄ = ℛ − 1 − a₂ | **ℛ = 1.255 (+0.047 −0.040), a₂ = 0.18 (+0.03 −0.02)**, so a₄ ≈ 0.075 (derived here) | Medians and 95 % intervals, ~10⁶ sound-speed EOSs, pQCD imposed, M_TOV > 2.2 M☉ plus the NICER and GW170817 cuts. Without pQCD: ℛ = 1.244 (+0.050 −0.039), a₂ = 0.17. The quadratic term alone suffices up to j ≈ 0.7 j_Kep. The BR16 median lies outside the new 95 % band. | Musolino et al. 2023, Eq. (1), Table 1 |
| Other cuts (Musolino Table 1) | same | M_TOV > 2.0: ℛ = 1.248 (+0.054 −0.043), a₂ = 0.18 (+0.04 −0.02); M_TOV > 2.35: ℛ = 1.260 (+0.041 −0.034), a₂ = 0.18 (sic: printed "−0.03" as the upper error) | Several a₂ upper errors are printed with a minus sign in the arXiv HTML, the PDF and the published ApJ table; probably typos | Musolino et al. 2023, Table 1 |
| Implicit compactness form | M_crit = (1 + c₂ C_TOV j² + c₄ C_TOV² j⁴) M_TOV, j = J/M_crit² | c₂ = 0.4283, c₄ = 0.7533 | Needs a root-find | BR16, Eq. (18) |
| χ at Kepler | χ_Kep ≃ α₁/√C_TOV + α₂ √C_TOV | α₁ = 0.045 ± 0.021, α₂ = 1.112 ± 0.072 | Same coefficients relabelled: Most et al. Eq. (2) uses a₁ = 0.132, a₂ = 0.071 for BR16's a₂, a₄ | Most et al. 2020, Eq. (4) |
| Rest-mass ratio at the maximum-mass Kepler model | M_b/M_max ≃ 1.171 | σ = 6.8 × 10⁻³ | | Rezzolla, Most & Weih 2018, Eq. (4) |
| M_max ratio, as quoted for GW170817 | M_max ≃ 1.20 M_TOV | abstract: +0.02/−0.05; body: ±0.02 | The abstract and body differ | Rezzolla, Most & Weih 2018 |
| Hybrid EOSs (breaking) | ℛ | 1.15 – 1.31 (no fit) | Spread far larger than for hadronic EOSs. The J-M₀-M turning-point relations still hold. | Bozzola et al. 2019 |
| Holographic EOSs with a deconfinement transition | ℛ | 1.227 (+0.031 −0.016) | Larger when the phase transition sets M_max | Demircik, Ecker & Järvinen 2021 |

### 2.2 Oblateness and surface shape

| Relation | Form | Coefficients | Accuracy / notes | Source |
|---|---|---|---|---|
| **Proper-radius oblateness** | R_p/R_e = 1 − b₂(j/j_Kep)² | **b₂ = 0.41 ± 0.02** (pQCD, M_TOV > 2.2); 0.40 without pQCD; 0.41 for M_TOV > 2.0 and > 2.35 | Fitted to medians; "extremely small" variance, no maximum deviation quoted; along the critical line (§2.0). R_p/R_e ≈ 0.59 at j = j_Kep. | Musolino et al. 2023, Table 1 |
| Slow-rotation oblateness | R_p/R_e = 1 + o₂, with o₂ = Ω̄²(o₂₀ + o₂₁ x), x = M/R_e, Ω̄ = Ω(R_e³/M)^½ | o₂₀ = −0.788, o₂₁ = 1.030 | Valid only for Ω̄² ≤ 0.1; circumferential-type R(θ) | AlGendy & Morsink 2014, Eqs. (20)–(21) |
| Axis ratio over the whole domain | R_p/R_e (circumferential) = Σ_{n+m≤4} Â_nm Cⁿ σᵐ, with C = M/R_e, σ = Ω²R_e³/M | Table 4 of the paper (15 coefficients; Â₀₀ = 0.942328) | Max 2.79 % for 0.088 ≤ C ≤ 0.31, σ ≤ 0.96; < 1 % for σ ≤ 0.25. 70 CompOSE EOSs. | Papigkiotis, Vardakas, Likas & Stergioulas 2025, Eq. (25) |
| Eccentricity, slow rotation | e^(0)/χ = A₀ + A₁C + A₂C², with e = √(R_eq²/R_pol² − 1) | A₀ = 0.997, A₁ = 3.47, A₂ = −9.97 | ~1 % for NSs, ~10 % off for quark stars | Yagi et al. 2014, Eq. (109) |
| Coordinate axis ratio along a constant-ε_c sequence | see §2.3, row 𝔯 | | | Krüger & Celato 2025 |

More shape relations, with their radius definitions and quoted accuracies, are in §2.11: the fast-rotation e(χ, Ī) fit of Gao, Shao & Steinhoff, the shape functions of Morsink et al. and Silva et al., and their 2026 assessment by Ngo, Amason & Morsink.

### 2.3 Along constant-ε_c sequences (the frames' columns)

Krüger & Celato (2025), Eqs. (33)–(35). Here Q_n := (Q − Q_*)/(Q_K − Q_*) and Ω_n := Ω/Ω_K. The subscript * is the static star at the same ε_c (the frames' u = 0 node), and K is the Kepler model (the u = 1 node). Most quantities use f(Ω_n) = Σ_{k=1}^{4} c_{2k} Ω_n^{2k}; R_e and 𝔯 = r_p/r_e (coordinate radii) use f = 1 − (1 − Ω_n^ν)^{1/ν} + Σ c_{2k} Ω_n^{2k}. Units: c = G = M☉ = 1.

| Q | ν | c₂ | c₄ | c₆ | c₈ | P99 / max relative error |
|---|---|---|---|---|---|---|
| M | – | 0.510789 | 0.485213 | −0.502541 | 0.506540 | 0.80 % / 2.29 % |
| M₀ | – | 0.505145 | 0.489682 | −0.509044 | 0.514217 | 0.81 % / 2.29 % |
| I | – | 0.403396 | 0.660051 | −0.872718 | 0.809271 | 2.77 % / 8.49 % |
| T/W | – | 0.752448 | 0.252474 | −0.223819 | 0.218898 | 4.59 % / 10.6 % |
| R_e | 2.178385 | 0.031602 | −0.127447 | 0.078108 | 0.019801 | 0.74 % / 1.31 % |
| 𝔯 = r_p/r_e | 1.681203 | −0.129786 | 0.554007 | −0.553104 | 0.127180 | 1.39 % / 2.35 % |

- The Kepler end points Q_K come from a second set of log-polynomial fits in the static (M_*, R_*, I_*) (their Eq. (40), Table 13).
- **The two Ω_K rows of that table failed a units check** (a factor ~10³ against Ω_K = J_K/I_K from the same table). Treat them as UNVERIFIED and use J_K/I_K instead.
- J and T are not fitted along sequences; they scatter by up to ~40 %.

Konstantinou & Morsink (2022), also at fixed ε_c, use C_* = (M_*/R_*)(km/M☉) (not GM/Rc²; C_GR = 1.4766 C_*), Ω_* = (GM_*/R_*³)^½, and Ω_n = Ω/Ω_K, with Ω_K from their Eq. (1):

| Relation | Form | Coefficients (Table 1) |
|---|---|---|
| Ω_K, Eq. (1) | Ω_K = Ω_* Σ_{i=0}^{4} aᵢ C_*ⁱ | 0.552, 3.304, −35.211, 180.61, −326.48 |
| R_e, Eq. (3) | R_e/R_* = 1 + (e^{A Ω_n²} − 1 + B[ln(1 − (Ω_n/1.1)⁴)]²)(1 + Σ_{i=1}^{5} a_{r,i} C_*ⁱ) | A = 0.203, B = 0.1611; a_r = −15.496, 442.60, −4945.62, 23458.06, −40544.25 |
| M, Eq. (4) | M/M_* = 1 + (e^{A Ω_n²} − 1) Σ_{i=0}^{4} a_{m,i} C_*ⁱ | A = 1.127; a_m = −0.0160, 3.123, −20.721, 41.202, −6.464 |

Accuracy: R_e is typically < 2 % for Ω_n ≤ 0.8. M is off by up to 4 % at Ω_n = 0.8. Both reach ~8 % near Kepler. They give no R_p/R_e fit.

### 2.4 Mass-shedding (Kepler) row

| Relation | Form | Coefficients | Accuracy / notes | Source |
|---|---|---|---|---|
| Kepler maximum-mass model in TOV units | M_Kep ≃ b₁M_TOV; R_Kep ≃ b₂R_TOV; Ω_Kep ≃ b₃(M_TOV/R_TOV³)^½; J_Kep ≃ b₄(M_TOV³R_TOV)^½ | b₁ = 1.204 ± 0.002, b₂ = 1.310 ± 0.014, b₃ = 0.6303 ± 0.0022, b₄ = 0.5543 ± 0.0068 (direct fit) | Radius type and units not stated. Printed Eq. (17) drops 1/b₁², and b₃ disagrees with b₁ and b₂ by 14 % (§2.8) | BR16, Eqs. (14)–(17) |
| Kepler frequency, empirical | f_K ≈ C (M/M☉)^½ (R/10 km)^−3/2, with M the Keplerian mass and R the radius of the static star **of the same M** | C_NS = 1.08 kHz (Lattimer & Prakash's original: 1.04 kHz) | ≲ 2 % typically, ≤ 6 % at the highest masses; LORENE | Haensel, Zdunik, Bejger & Lattimer 2009 (arXiv:0901.1268, A&A, doi:10.1051/0004-6361/200811605) |
| f_K/f_S at the same ε_c | y = a₀ + a₁x + a₂x² + a₃x³, x = (M_S/M☉)(km/R_S), f_S = 1833 (M_S/M☉)^½ (10 km/R_S)^{3/2} Hz | a₀ = 0.5926, a₁ = 1.5933, a₂ = −9.9582, a₃ = 26.2608 | ~2 %, 4 % for x ≤ 0.05 | Riahi, Kalantari & Rueda 2019, Eq. (2) |
| Spin parameter at Kepler | χ_Kep,max | ≈ 0.7 (no fit) | Wide class of NS EOSs; > 1 for quark stars | Lo & Lin 2011 |

### 2.5 Moment of inertia, quadrupole and multipoles — blocked until Q̄ is verified

| Relation | Form | Coefficients | Accuracy / notes | Source |
|---|---|---|---|---|
| I-Love, I-Q, Q-Love (slow rotation) | ln y = a + b ln x + c(ln x)² + d(ln x)³ + e(ln x)⁴ | Ī(λ̄₂): 1.496, 0.05951, 0.02238, −6.953e−4, 8.345e−6; Ī(Q̄): 1.393, 0.5471, 0.03028, 0.01926, 4.434e−4; Q̄(λ̄₂): 0.1940, 0.09163, 0.04812, −4.283e−3, 1.245e−4 | ~1 %; supersedes the 2013 Table I (2013 Ī(Q̄): 1.35, 0.697, −0.143, 0.0994, −0.0124) | Yagi & Yunes 2017, Table 1 (2013: Table I) |
| I-Q at any spin, PA14 plane | √Ī = A₁ + A₂(√Q̄ − ξ₀) + A₃(√Q̄ − ξ₀)², A₂ = B₁ + B₂ j + B₃ j², A₃ = C₁ + C₂ j + C₃ j² | A₁ = 2.16, ξ₀ = 1.13, B = (0.97, −0.14, 1.60), C = (0.09, 0.23, −0.54) | Better than 1 %; 10 EOSs to Kepler | Pappas & Apostolatos 2014, Eq. (8) |
| Same, generic EOSs | same form | pQCD: A₁ = 2.07, B = (0.764, 0.238, 0.816), C = (0.143, 0.0316, −0.128), ξ₀ = 0.908; no pQCD: A₁ = 2.12, B = (0.705, 0.537, 0.519), C = (0.175, −0.100, 0.014), ξ₀ = 0.951 | Within ~1 % of PA14 (2.5 % at low Q̄, high j); sign convention of Q̄ not stated (presumably the magnitude) | Musolino et al. 2023, Appendix, Eqs. (3)–(4), Table 2 |
| I-Q at fixed χ | ln Ī = Σ_{i,j=0}^{4} A_ij a^i (ln Q̂)^j, a = J/M², Q̂ = −Q/(M³a²) | 25 coefficients (their Table I); the A₀ⱼ row equals YY13 | ~1 % max, ~0.3 % mean, for 0.1 < a < 0.6 | Chakrabarti et al. 2014, Eq. (6) |
| I-Q at fixed frequency (breaking) | ln Ī = a₀ + a₁ ln Q̄ + a₂(ln Q̄)², with aᵢ = c₀ + c₁f̂ + c₂f̂² + c₃f̂³, f̂ = f/1 kHz | a₀: 1.406, −0.051, 0.154, −0.131; a₁: 0.489, 0.183, −0.562, 0.471; a₂: 0.098, −0.136, 0.463, −0.273 | Only for a restricted set of 4 EOSs; ~2–4.5 %. Across EOSs, universality is lost at fixed f, by up to 15 % at 800 Hz. | Doneva et al. 2014, Eqs. (6)–(7) |
| Spin octupole | ∛β = A + B(√a)^ν, with q = −a j², s₃ = −β j³ | A = −0.36, B = 1.48, ν = 0.65 (or A = 0: B = 1.17, ν = 0.74) | < 5 % (realistic EOSs) | Pappas & Apostolatos 2014, Eq. (7) |
| Three-hair, slow rotation | ln y = a + b ln x + … (as I-Love-Q) | S̄₃(M̄₂): 3.131e−3, 2.071, −0.7152, 0.2458, −0.03309; M̄₄(M̄₂): −0.02287, 3.849, −1.540, 0.5863, −0.08337 | ~4 % and ~10 % EOS variation | Yagi & Yunes 2017, Table 2 |
| Three-hair, rapid rotation | y = A₀ + B₁x^ν₁ (+ B₂x^ν₂) | (S̄₃)^⅓(M̄₂): −0.925, 1.98, ν₁ = 0.273; (M̄₄)^¼(M̄₂): −0.413, 1.50, ν₁ = 0.466 | ≲ 10 % and ~20 % | Yagi et al. 2014, Table 1 |
| **Note** | Pappas & Apostolatos (2014) contain **no M₄ relation**; the M₄ fits are in Yagi et al. 2014 and the 2017 review | | | |

### 2.6 Static relations (u = 0 row) and compactness

| Relation | Form | Coefficients | Accuracy | Source |
|---|---|---|---|---|
| Ī-C | Ī = Σ_{k=1}^{4} ā_k C^−k | slow rotation: 0.8134, 0.2101, 3.175e−3, −2.717e−4 (also j = 0.2, 0.4, 0.6 rows in their Table 2) | L∞ ≈ 9.4 %; j = 0.6 deviates by up to 20 % from slow rotation | BR16, Eq. (20), Table 2 |
| Ĩ-C (Lattimer–Schutz form) | I/(MR²) = ã₀ + ã₁C + ã₄C⁴ | 0.244, 0.638, 3.202 (LS05: 0.237, 0.674, 4.48) | L∞ ≈ 16 % | BR16, Eq. (19) |
| Ī-C (review) | Ī = Σ a_k C^−k | 1.317, −0.05043, 0.04806, −0.002692 | ≤ 9 % (NS) | Yagi & Yunes 2017, Eq. (77) |
| C-Love | C = a₀ + a₁ ln λ̄ + a₂ (ln λ̄)² | 0.371, −0.0391, 0.001056 (Maselli); YY refit 0.360, −0.0355, 0.000705 | ≲ 2 % (Maselli), 6.5 % (YY, more EOSs) | Maselli et al. 2013, Eq. (4); YY17 Eq. (78) |
| Binding energy | BE/M = c₁C/(1 − c₂C); rotating: d̃₁ = d₁(1 + αj + βj²), d̃₂ = d₂(1 + γj + δj²) in BE/M = d̃₁C + d̃₂C² | c₁ = 0.6213, c₂ = 0.1941; d₁ = 0.619, d₂ = 0.1359; α = −0.01966, β = 0.4272, γ = 0.446, δ = −7.603 | | BR16, Eqs. (21)–(23) |
| Known negative | static M/M_TOV against R/R_TOV | — | no published universal relation; that the M-R curve depends on the EOS is the premise of the field | plan, Phase 7.2 |

### 2.7 Which ones each phase should reproduce

- **Phase 5 (gate).**
  - 2.1: the critical line with the BR16 j_Kep normalisation, then ℛ and a₂ (with a₄ = ℛ − 1 − a₂), compared with Musolino Table 1 and BR16 Eq. (12). Musolino's values are fits to the median curve, not medians of per-EOS fits (§2.8).
  - 2.2: b₂ along the critical line.
  - 2.4: the BR16 b₁–b₄ scalings and χ_Kep(C_TOV), as cheap Kepler-row checks.
  - 2.5: the PA14 or Musolino I-Q plane, **only after** Q̄ is fixed.
- **Phase 7 controls.**
  - Positives: M_crit/M_TOV against j/j_Kep (1-D, on the critical line); R_p/R_e against j/j_Kep (on the critical line); the Krüger–Celato normalised sequences (2.3) as 2-D-domain relations; Ī against (Q̄, χ) once Q̄ exists.
  - Negatives: static M/M_TOV against R/R_TOV; Ī against Q̄ at fixed f (Doneva).
- **For the record.** Papigkiotis & Pappas (2023), Tables II and IV (Q̄(C, σ) and K(χ, Q̄)), contain duplicated coefficients and fail simple numerical checks. Their Ī(χ, Q̄), D, E and S̄₃ tables pass. Do not use the first two without contacting the authors.

### 2.8 Definitions checked for Phase 5

Checked on 2026-11-08 against these full texts:
- Musolino et al.: arXiv v1 HTML and the published ApJ 962, 61 (IOPscience HTML);
- BR16: arXiv HTML and PDF;
- Most et al. 2020, Rezzolla, Most & Weih 2018, and Haensel et al. 2009: arXiv HTML.

"Not stated" means I searched the text and found nothing; treat it as UNVERIFIED.

They are compared with the Phase 5 measurements on the 1000 `EOS/106` EOSs:
- ℛ = 1.250;
- a₂ = 0.162, as the median of per-EOS fits with ℛ fixed per EOS;
- b₂ = 0.358, from proper radii along the critical line;
- the maximum-mass Kepler model gives Ω/(M_TOV/R_TOV³)^½ = 0.719, J/(M_TOV³R_TOV)^½ = 0.605, M/M_TOV = 1.25 and R_e/R_TOV = 1.326, with circumferential R_e.

**Musolino, Ecker & Rezzolla (arXiv:2307.03225; ApJ 962, 61).**

| Question | What the text says | Status |
|---|---|---|
| Critical line | Turning points, ∂M/∂n_c\|_J = 0. RNS models are built along constant-J sequences from J = 0 to J_Kep(n_c). | Same as ours |
| j | Not written out. It is inherited from BR16 (j = J/M²), and j_crit and j_Kep are "also denoted" χ_crit and χ_Kep. | Inferred from BR16 |
| j_Kep | The published version says j at the mass-shedding limit **along the critical line**: one constant per EOS, at the critical line's mass-shedding end. M_max := M_crit(j_crit = j_Kep) is kept separate from M_max,Kep, the end of the Kepler sequence, which is ≲ 1 % heavier. arXiv v1 says only "at the mass-shedding limit". | **Verified** (ApJ). Matches ours |
| Which R_p, R_e | The polar and equatorial **proper** radii, along the critical line (ApJ). How they are computed is not stated. Fig. 1 also calls the radius on the axis of its Kepler-model M–R plot "equatorial proper radii", where a circumferential radius would be usual. So "proper" may be a strict proper length or a loose name for circumferential. | Radius type **UNVERIFIED** |
| b₂ fit | One fit to the **medians** of R_p/R_e at fixed j/j_Kep across EOSs, with 1 − b₂(j/j_Kep)² (intercept fixed at 1, b₂ the only parameter). Weighting, sampling in j and fit range are not stated; Fig. 3 covers 0 ≤ j/j_Kep ≤ 1. How the ±0.02 is obtained is not stated. ApJ adds that the relation holds only for stars close to the critical mass. | Median fit verified; weighting, range and errors **UNVERIFIED** |
| a₂ fit | One fit to the median curve of M_crit/M_TOV against j/j_Kep, with a₂ and ℛ both free and a₄ = ℛ − (a₂ + 1). Note to Table 1 (ApJ): central values are medians, and the a₂ bounds are computed from Eq. (1) using the ℛ bounds. So the a₂ interval is **not** the spread of per-EOS a₂. Weighting and sampling are not stated. | Verified; weighting **UNVERIFIED** |

What this means for the two disagreements:
- **a₂ (0.162 against 0.18).**
  - The two estimators differ. Ours is the median of per-EOS fits with ℛ fixed per EOS. Theirs is one fit to the median curve with ℛ free.
  - The intervals are not comparable either. Ours (0.139–0.195) is a population spread; theirs (+0.03 −0.02) comes from the edges of the ℛ band.
  - A like-for-like test: take the median of M_crit/M_TOV at each y on a uniform y grid, then fit (a₂, ℛ) jointly.
  - The ensembles also differ. Theirs is ~10⁶ 10-segment sound-speed EOSs with pQCD, M_TOV > 2.2 M☉ and the NICER/GW170817 cuts. ℛ agrees, but a₂ is set mainly at y ≲ 0.7, where the two populations need not agree.
- **b₂ (0.358 against 0.41).** The radius definition is the only open definition question. Two points come before it:
  - Their "0.59 at y = 1" is 1 − b₂, not a reported median end point. The paper calls the quadratic very accurate for the medians but quotes no residual.
  - Our quadratic fits badly (max residual 0.036). If the median curve is not quadratic, the fitted b₂ depends strongly on weighting and range.

  Test on the grid: refit the medians with (i) proper R_p over proper R_e (ours), (ii) RNS's coordinate r_ratio, and (iii) proper R_p over circumferential R_e. A variant that lands at b₂ ≈ 0.41 with a good quadratic fit is the likely definition.

**Breu & Rezzolla 2016, Eqs. (14)–(17) (arXiv:1601.06083).**

| Question | What the text says | Status |
|---|---|---|
| Which "Kep" model | Eq. (14) refers to "the mass-shedding model" at a given angular momentum, scaled to the maximum-mass static model; the text does not name it. b₁ = 1.204 equals 1 + a₂ + a₄ = 1.203, so it is the end of the critical line (≈ the maximum-mass Kepler model; BR16 do not separate the two). j_Kep := J_Kep/M_Kep² is defined as the maximum angular momentum normalised to the maximum mass. | Inferred, **UNVERIFIED** as a statement |
| R_Kep, R_TOV | Never defined. The only definition is C := M/R, with R "the radius of the star". Circumferential or coordinate is not stated. | **UNVERIFIED** |
| Ω or f | Written Ω_Kep and set ≃ √(M_Kep/R_Kep³), so it is an angular velocity, although the text calls it the Keplerian frequency. | Ω (inferred from Eq. 15) |
| Units | Not stated. The dimensionless j := J/M² and the scalings imply G = c = 1; whether M☉ = 1 is not stated. | **UNVERIFIED** |

Arithmetic on BR16's own printed numbers. These are checks on the paper, independent of our data:
1. **b₃ disagrees with b₁ and b₂.**
   - The first ≃ in Eq. (15) with b₁ and b₂ gives b₃ = √(b₁/b₂³) = 0.732. The fitted b₃ = 0.6303 is 14 % lower.
   - So in BR16's data Ω_Kep ≈ 0.86 √(M_Kep/R_Kep³). The text does not comment on this.
   - Our 0.719 equals our measured 0.98 × 0.732, consistent with BR16's own b₁ and b₂.
2. **b₄ = b₁b₂²b₃ is off by the factor dropped in Eq. (16).** It gives 1.302, not 0.554, because J ≃ MR²Ω drops I/(MR²) (≈ 0.43 implied). Use only the direct fit, b₄ = 0.5543.
3. **Eq. (17) drops a factor 1/b₁².**
   - From Eqs. (14) and (16), j_Kep = J_Kep/M_Kep² = (b₄/b₁²)/√C_TOV = 0.382/√C_TOV. The printed form is b₄/√C_TOV = 0.554/√C_TOV.
   - At C_TOV = 0.3 the corrected form gives 0.698, close to Most et al.'s Eq. (4) (0.691). The printed form gives 1.01, above the χ_Kep ≈ 0.7 typical of neutron stars (Lo & Lin 2011).

Our Kepler-model numbers, taken apart:
- **M/M_TOV = 1.25 against b₁ = 1.204.** This is the same ℛ shift as against BR16's ℛ (Musolino: 1.255). It is not a definition issue.
- **R_e/R_TOV = 1.326 against b₂ = 1.310.** Within 1.2 %, about one quoted σ.
- **J/(M_TOV³R_TOV)^½ = 0.605 against b₄ = 0.554.** Taking out M_Kep², j_Kep√C_TOV = 0.605/1.25² = 0.387, against BR16's corrected 0.382: agreement to 1.3 %. The 9 % offset in J is almost all the (1.25/1.204)² = 1.078 mass factor.
- **Ω: the 14 % offset remains.** An independent value: Haensel et al. 2009, Eq. (7), quoting Haensel et al. 1995, gives f_max ≈ 1.22 kHz (M_max^stat/M☉)^½ (R^stat/10 km)^−3/2. With their f₀ = 1.8335 kHz, that is Ω_max ≈ 0.665 √(M_TOV/R_TOV³).
  - This is for the maximum-*frequency* model, normalised by the static model's radius.
  - It lies between BR16 (0.630) and ours (0.719).
  - Both literature values are below ours, so the offset is not yet shown to be a pure definition difference.
  - Worth checking: the unit conversion of RNS's Ω output; Ω at the maximum-frequency Kepler model against the maximum-mass one; and whether R_TOV is the areal radius.
  - **Added in §2.9: Koliogiannis & Moustakidis 2020 support our value.**
    - **Static normalisation:** their Table 2 gives f_K = 1266.68 Hz × (M_TOV/M☉)^½(10 km/R_TOV)^{3/2}, i.e. Ω_K ≈ 0.691 √(M_TOV/R_TOV³), with relative error 5.6 %, from 23 EOSs computed with RNS. Ours (0.719) is 4 % above it, inside their error. BR16's 0.630 is 9 % below it.
    - **Own-model normalisation:** for the model's own M and R, they give 1781.90 Hz (≤ 1 %), i.e. Ω_K ≈ 0.972 √(M/R³), matching our 0.98.
    - **Conclusion:** the b₃ discrepancy most likely lies in BR16, not in our data.

**Most, Papenfort, Weih & Rezzolla 2020, Eq. (4) (arXiv:2006.14601).**
- **χ_Kep.** Defined as "the maximum dimensionless spin at the mass shedding limit". Footnote 1 adds that the maximum mass under uniform rotation is the end of neither the turning-point line nor the neutral-stability line, and is larger than both. Which Kepler model gives χ_Kep (maximum spin on the Kepler sequence, end of the critical line, or maximum mass) is not stated: **UNVERIFIED**.
- **Coefficients.** α₁ = 0.045 ± 0.021 and α₂ = 1.112 ± 0.072 are cited to "Most et al., 2020" and built on Koliogiannis & Moustakidis (2020). The fit, its EOS set and its weighting are not described in this paper.
- **C_TOV.** Defined as M_TOV/R_TOV. The radius type is not stated; for a TOV star the usual choice is the areal (circumferential) radius, but this is **UNVERIFIED**.

**Rezzolla, Most & Weih 2018, Eq. (4) (arXiv:1711.00314).**
- **Yes, the same model.** η := M_b/M_max ≃ 1.171 is the baryon-to-gravitational mass ratio of the **maximum-mass model on the mass-shedding sequence**. Fig. 2 shows M_b/M along each EOS's Kepler sequence, and the caption gives η as the mean of M₀/M at the maximum-mass points.
- **σ = 6.8 × 10⁻³** is the spread across EOSs.
- **Which model "M_max" means.** The symbol is M_max, but the model meant is what Musolino et al. call M_max,Kep, ≲ 1 % above the end of the critical line. Compare with the frames' M₀/M at the maximum-mass u = 1 node, not at the end of the critical line.

### 2.9 Phase 7 candidates: prior art

Checked on 2026-11-08: full texts on arXiv (HTML), and journal references from the arXiv abstract pages.

**Searches run:**
- web searches for T/|W| relations, gravitational binding energy against I, Kepler Ω against the rotating star's own M and R_e, and oblateness against T/|W|;
- grep through the full texts already held for §1–§2: BR16, Papigkiotis & Pappas 2023, Papigkiotis et al. 2025 (×2), Krüger & Völkel 2023, Krüger & Celato, Musolino, Haensel et al. 2009.

"Not found" means that, not "does not exist". Papers I did not open in full are marked UNVERIFIED.

**New references, all verified on the abstract page and read in full text:**
- R. Jiang, D. Wen, H. Chen (2019), *Universal behavior of compact star based upon gravitational binding energy*, arXiv:1911.10935, PRD 100, 123010, doi:10.1103/PhysRevD.100.123010.
- Y. Gao, L. Shao, J. Steinhoff (2023), *A tight universal relation between the shape eccentricity and the moment of inertia for rotating neutron stars*, arXiv:2303.14130, ApJ 954, 16, doi:10.3847/1538-4357/ace776.
- F. Cipolletta et al. (2015), *Fast rotating neutron stars with realistic nuclear matter equation of state*, arXiv:1506.05926, PRD 92, 023007, doi:10.1103/PhysRevD.92.023007.
- P. S. Koliogiannis, Ch. C. Moustakidis (2020), *Effects of the equation of state on the bulk properties of maximally-rotating neutron stars*, arXiv:1907.13375, PRC 101, 015805, doi:10.1103/PhysRevC.101.015805.
- A. W. Steiner et al. (2016), *Neutron star radii, universal relations, and the role of prior distributions*, arXiv:1510.07515, EPJA 52, 18, doi:10.1140/epja/i2016-16018-1. Section read only.
- W. Sun, D. Wen, J. Wang (2020), *New quasi-universal relations for static and rapid rotating neutron stars*, arXiv:2008.02958, PRD 102, 023039, doi:10.1103/PhysRevD.102.023039. Found by following the INSPIRE citations of Jiang, Wen & Chen.

**Two identities to apply before counting relations.**
- **MΩ.** Ω = J/I gives MΩ ≡ χ/Ī exactly.
- **T/W.** For uniform rotation T = ½JΩ (RNS's definition; check that the frames satisfy it), so T/W ≡ (χ²/2Ī)·M/W, with RNS's W = M_p + T − M > 0.
- **Consequence.**
  - The surfaces {χ, Ī, T/W}, {χ, MΩ, T/W} and {χ, Ī, W/M} are one relation, not three.
  - Candidate 1 is really **W/M as a function of (Ī, χ)**.
  - Any relation that uses MΩ together with χ and Ī is an identity.

**Accuracy measures differ.** Ours is the population scatter at fixed inputs, which is RMS-like. Most published numbers are a **maximum** relative error or a P99. Report max and P99 next to the scatter before claiming "10× tighter".

| # | Our candidate (our scatter) | Closest published | Published form and accuracy | Verdict |
|---|---|---|---|---|
| 1 | χ, Ī, T/W on one surface (0.1–0.2 %), equivalently W/M(Ī, χ) | **Jiang, Wen & Chen 2019** (static); **Sun, Wen & Wang 2020** (rotating, one variable); Papigkiotis & Pappas 2023; Krüger & Völkel 2023; Krüger & Celato 2025 | **Rotating, closest:** Sun, Wen & Wang fit **log₁₀**[(\|E_g\|/M)⁻²] = Σ_{n≤4} A_n xⁿ, with x = M/α, α = J/M², and **x in M☉** (Eq. 13, Table 1, Fig. 5: A₀..A₄ = 3.013, −1.515, 0.6256, −0.1361, 0.0107). The details: 11 tabulated EOSs; spin frequencies 200–900 Hz in 100 Hz steps; x = M³/J = 1/(ĪΩ) is dimensional, so the fit is tied to their units; E_g = M − M_p is defined as in the static case, so \|E_g\| = W − T in RNS terms; accuracy shown only in the figure (see the follow-up note below). **Static:** Ī = 0.1806 (\|E_g\|/M)⁻² + 9.314, with E_g = M − M_p. For a static star \|E_g\| = W, so this is the **u = 0 limit of our relation**. It holds for neutron and quark stars alike; the accuracy is shown only in their Fig. 3. The authors say it may fail near the Kepler frequency. **Rotating:** T/\|W\| = Σ c_nm χⁿ(ln Q̄)ᵐ, max error 2.8 % (Papigkiotis & Pappas, Eq. 14). Ī(T/\|W\|, Q̄), max 5.6 %. Krüger & Völkel and Krüger & Celato fit T/W and W from the *static* star's (M, R, I) plus Ω/Ω_K: T/W < 4.3 % max, W P99 1.6 %. | **The static limit is published, and so is a one-variable rotating version** (Sun et al.: binding energy against 1/(ĪΩ), dimensional, ≤ 900 Hz, 11 EOSs). The scale-free two-variable form W/M(Ī, χ), equivalently T/W(χ, Ī), up to mass shedding, was not found. A defensible claim is a scale-free, higher-precision generalisation that holds up to mass shedding, citing both papers. Compare with Sun et al.'s form on our stars, using their \|E_g\| = W − T. Test: does W/M(Ī) alone already hold at 0.1–0.2 % on rotating stars (then the news is that the static relation survives rotation), or does χ carry real information? Check u = 0 against Jiang's Eq. 13. |
| 2 | M₀/M from (C, spin), (Ī, C), (C, MΩ): 0.2–0.3 %; Kepler row M₀/M(MΩ) 0.18 %, M₀/M(C) 0.20 %; static M₀/M(C) 0.36 % | BR16 Eqs. 21–23; Lattimer & Prakash 2001 (via BR16); Cipolletta et al. 2015; Rezzolla, Most & Weih 2018; Krüger & Celato 2025; Koliogiannis & Moustakidis 2020; Steiner et al. 2016 | **BR16:** BE := M_b − M; BE/M = c₁C/(1 − c₂C) or d₁C + d₂C²; rotating: d₁ → d₁(1 + αj + βj²), d₂ → d₂(1 + γj + δj²), j = J/M². **They quote only χ²_red** (7.55 × 10⁻⁵ static, 1.62 × 10⁻⁴ rotating), with no percentage and no stated error model, so these cannot be turned into a relative error. Which R enters C for rotating stars is not stated. **Cipolletta:** M_b = M + (13/200)M²(1 − j^1.7/130), with M in M☉ and j := cJ/(GM☉²), a dimensional spin rather than J/M²; within 2 %, 3 RMF EOSs. **Kepler maximum-mass model:** M_b/M = 1.171, σ = 0.0068 (Rezzolla et al.); M_b = 1.17 M, max error < 3.3 % (Koliogiannis & Moustakidis). **Krüger & Celato:** M₀ along sequences from static inputs, P99 0.81 %. **Steiner et al.:** BE/M against 1/Ī (Fig. 24), total BE = Nm_n − M; section read only. | **Known in form**, as BE(C, j) (BR16). Compare like for like: 0.25 % in M₀/M is ≈ 0.0025 absolute, i.e. **1–2.5 % in BE/M**. Refit BR16's Eqs. 22–23 on our data and quote max and P99 in BE/M. The (Ī, C) and (C, MΩ) forms were not found, but they are likely re-expressions of the same compactness dependence. |
| 3 | R_p/R_e (proper) from (T/W, M₀/M): 0.2–0.4 % | Gao, Shao & Steinhoff 2023; Papigkiotis et al. 2025; Musolino et al. 2023; Krüger & Celato 2025; Yagi et al. 2014; Maclaurin spheroids | **Gao et al.:** e/(RΩ) = Σ_{k≤3} a_k (ln Ī)ᵏ, with a₀ = −0.855572, a₁ = 2.185502, a₂ = −0.428061, a₃ = 0.051177; < 1 % in Hartle–Thorne, M and R of the static background. For Ī ≲ 30: e/(RΩ) = 0.11418 + 1.04115 ln Ī. It extends to fast rotation with RNS; the coefficients depend on whether e uses coordinate or circumferential radii. **Papigkiotis et al.:** R_p/R_e(C, σ), max 2.79 %. **Musolino et al.:** b₂ along the critical line. **Krüger & Celato:** 𝔯 = r_p/r_e (coordinate) against Ω/Ω_K, P99 1.39 %. **Newtonian:** along the Maclaurin sequence, eccentricity and T/\|W\| determine each other (classical textbook result, not re-checked here). | **Not found** as oblateness against T/W. The physical content is "shape set by (spin measure, compactness)": T/W is the Maclaurin-style spin measure, and M₀/M stands in for compactness, as C does in Papigkiotis et al. Worth presenting as a relativistic, compressible version of the Maclaurin relation, compared head to head with R_p/R_e(C, σ) on the same stars. |
| 4 | Kepler row: C against MΩ (0.2–0.3 %) | **Koliogiannis & Moustakidis 2020**; Haensel et al. 2009; Riahi et al. 2019; Konstantinou & Morsink 2022; Krüger & Celato 2025 | **Own-model form, maximum-mass Kepler model only:** f_K = 1781.90 Hz (M/M☉)^½(10 km/R)^{3/2}, ≤ 1 %, with M and R that model's own mass and equatorial radius; 23 EOSs, RNS; radius type not stated. That is Ω_K ≈ **0.972** √(M/R³), equivalently MΩ_K ≈ 0.972 C^{3/2}. **Static normalisation:** 1266.68 Hz (5.6 %); Haensel 1.22 kHz for the maximum-frequency model; the same-mass static radius, C_NS = 1.08 kHz (§2.4); f_K/f_S polynomials in the static compactness (Riahi et al.; Koliogiannis & Moustakidis Appendix, ≤ 4 %); Ω_K from static (M, R, I), P99 0.45 % (Krüger & Celato). | **Known in essence.** A Roche-type Ω_K ≈ k√(M/R_e³), with k ≈ 0.97 published at the maximum-mass point. A k(C) fit along the whole Kepler row was not found, but it adds little. Use it as a **positive control** and report k(C), not as a discovery. |

**Bottom line for round 1:**
- **Candidate 1** is the only one whose exact form was not found. Two papers must be cited:
  - its static limit (Jiang, Wen & Chen 2019);
  - a one-variable, dimensional rotating version at ≤ 900 Hz (Sun, Wen & Wang 2020).

  Frame the result as "the binding-energy–Ī relation, made scale-free with χ, holds to 0.1–0.2 % up to mass shedding" (if χ is needed).
- **Candidate 2** is a known relation family; quote accuracies in BE/M.
- **Candidate 3** looks new in this form, but it sits next to Gao et al. and Papigkiotis et al. Its four-observable successor R_p/R_e(C, Ī, T/W) is checked in §2.11.
- **Candidate 4** is a control.

**Search gaps:**
- Of the 23 INSPIRE citations of Jiang, Wen & Chen 2019, I read only Sun, Wen & Wang 2020. Two citing papers have no arXiv version and were not read; their titles suggest static binding-energy relations. UNVERIFIED:
  - *Inferring the gravitational binding energy and moment of inertia of PSR J0030+0451 and PSR J0740+6620 from new universal relations*;
  - *Exploring the universal relations with the correlation analysis of neutron star properties*.
- The Stergioulas Living Review (gr-qc/0302034) and Cook, Shapiro & Teukolsky (1994), the likely sources of Kepler-row folklore, were not read.

**Follow-up note (2026-11-08): the definitions behind the Jiang et al. and Sun et al. fits.**

We found that Jiang et al.'s Eq. (13) misses our u = 0.2 stars by about 14 % and has a pole at Ī = 9.314. I checked against their full text (arXiv HTML) and **their Figs. 2–3 and Sun et al.'s Fig. 5, read by eye**.

*Jiang, Wen & Chen 2019 (arXiv:1911.10935, PRD 100, 123010):*
1. **Definitions.**
   - **E_g and its pieces:**
     - Eq. (1): M = ∫ρ 4πr² dr;
     - Eq. (6): proper mass M_p = ∫ρ 4πr²(1 − 2m/r)^{−1/2} dr, with ρ called the "mass density";
     - **Eq. (7): E_g = M − M_p**, "obviously" negative. So \|E_g\| = M_p − M, which equals RNS's W at T = 0.
     - Masses are tabulated in M☉ (Tables 1–2). No unit convention (G = c = 1 or otherwise) is stated anywhere.
   - **Ī.** It is **never defined for Eq. (13)**. The only definition in the paper is "Ī = I/M³", given under Eq. (12), which quotes Steiner et al.'s *total*-binding-energy relation. The units of I and M are not stated. **UNVERIFIED** whether this is c⁴I/(G²M³).
2. **Validity range and EOS set.**
   - EOSs (Sec. III): about 10,000 parametric nucleonic EOSs (M_max > 2.01 M☉, causal; BPS outer and NV inner crust), plus 11 microscopic EOSs (ALF2, APR3, APR4, ENG, MPA1, SLy, WWF1, WWF2, QMFL40/60/80) and 3 CDDM quark-star EOSs.
   - **Static stars only.** The conclusion says the relations may not apply near the Kepler frequency.
   - No mass, compactness or Ī range is stated in the text. From the figures: Fig. 3 spans (\|E_g\|/M)⁻² ≈ 5–180, i.e. \|E_g\|/M ≈ 0.075–0.45, with the data at **Ī ≈ 10–43**. Fig. 2 spans β = M/R ≈ 0.02–0.35.
   - Residuals in Fig. 3: ≲ 3 % for (\|E_g\|/M)⁻² ≳ 15, rising to roughly 5–10 % at the compact end.
3. **Coefficients and other fits.**
   - **Eq. (13): Ī = 0.1806 (\|E_g\|/M)⁻² + 9.314**, as you quote. The fitted curve in Fig. 3 follows these numbers (41.8 at x = 180, 10.2 at x = 5), so it is not a misprint of the plotted fit.
   - The other fits: **Eq. (14)** Λ = 3.646 × 10⁻² (\|E_g\|/M)⁻⁵ − 4.233 (neutron stars) and **Eq. (15)** Λ = 3.245 × 10⁻³ (\|E_g\|/M)⁻⁵ + 108 (quark stars).
   - Figs. 1–2 show fitted curves of \|E_t\|/M(β) and \|E_g\|/M(β), but give no coefficients. Eqs. (9)–(12) are literature relations (Lattimer et al.; BR16 Eq. 22; Steiner et al.).
   - There is no inverse or higher-order form of Eq. (13).
4. **Their Ī is very probably not c⁴I/(G²M³). My inference, UNVERIFIED:**
   - **Method.** Map x → \|E_g\|/M → β through their Fig. 2, then compare their Ī with the standard slow-rotation Ī(C) (BR16 Eq. 20, Table 2).
   - **Ratio of their Ī to the standard one:**
     - ≈ 0.9 at β ≈ 0.075 (theirs 43, standard ≈ 47);
     - ≈ 1.2 at β ≈ 0.16 (16.5 against ≈ 13.7);
     - ≈ 2.3 at β ≈ 0.33 (10.4 against ≈ 4.5).
   - Their data never go below Ī ≈ 10, while maximum-mass stars have Ī ≈ 4–6 in G = c = 1. That is the pole you hit.
   - Their own Eq. (14) also fails at their own Table 2 maximum-mass APR4 star (\|E_g\|/M = 0.918/2.22 = 0.413 gives Λ ≈ −1.2).
   - **Recommendation.** Do not use Eqs. (13)–(14) as quantitative baselines. Cite them as the qualitative static precursor, and refit their functional form on our u = 0 row.
   - **To locate the problem:** check whether our u = 0 data reproduce their Fig. 2 (\|E_g\|/M ≈ 0.1 at β = 0.1, ≈ 0.2 at β = 0.2, ≈ 0.3 at β ≈ 0.27). If they do, the discrepancy is in their I.

*Sun, Wen & Wang 2020 (arXiv:2008.02958, PRD 102, 023039):*
- **Ī.** They define Ī = I/M_g³ (Fig. 2 caption, Sec. IV.1); units are not stated.
- **x and its units.** In x = M_g/α, with α = J/M_g², the axis of Fig. 5 is labelled **M_g/α (M☉)**, so x = M³/J is in **solar masses**. The units of J are not stated; α is presumably dimensionless (G = c = 1).
- **Fitted quantity.** It is **Y = log₁₀[(\|E_g\|/M)⁻²]** (Fig. 5 caption; their Eq. 13: Y^fit = Σ A_n xⁿ). Check: at x = 1, Σ A_n = 1.998, i.e. (\|E_g\|/M)⁻² ≈ 100, as plotted.
- **Range and errors.** x ≈ 0.1–5 M☉. The residuals are relative errors in Y (a logarithm): ≲ 3 × 10⁻², rising toward 10⁻¹ at both ends. A 1 % error in Y ≈ 2 is about 2 % in \|E_g\|/M.
- **Rotating E_g.** Defined "similar to the static case": E_g = M − M_p, so \|E_g\| = W − T in RNS terms.
- **Same caveat.** It comes from the same group with the same E_g definition, so the Ī caveat above may also apply to their static Fig. 2 relation. UNVERIFIED.

### 2.10 Prior art for the four-observable relation W/M(Ī, χ, Q̄) (PHASE7 §20.1)

Checked on 2026-11-10: full texts on arXiv (HTML, versions given below), journal references from INSPIRE. As in §2.9, "not found" means that, and anything not read in full is marked UNVERIFIED.

**What would anticipate it.**
- With T = ½JΩ, W/M ≡ χ²/(2Ī · T/W) and T/M ≡ χ²/(2Ī) (§2.9). A relation among {Ī, χ, Q̄, T/W} is therefore the candidate in whatever energy variable it is written: T/|W|, W/M, or Sun et al.'s |E_g|/M = W/M − χ²/(2Ī).
- 𝒟 = 1/(2πĪ) or MΩ = χ/Ī may stand in for Ī.
- **Yes:** the same four observables. **Partly:** a three-input relation for rotating stars, or two of the four triples. **No:** neither.

**Searches run:**
- INSPIRE citations of:
  - Papigkiotis & Pappas 2023 (14), Papigkiotis et al. 2025 (4), Krüger & Celato (3), Hu–Gao–Shao (2), Jiang et al. (23) and Sun et al. (21);
  - since 2022, Pappas & Apostolatos 2014 (64) and Chakrabarti et al. 2014 (54).
- INSPIRE full text:
  - "kinetic to gravitational" + "quadrupole", with "universal" in the title (8 hits);
  - "gravitational binding energy" + "rapidly rotating", with "universal" in the title (8);
  - "binding energy" + "universal" in the title (2).
- arXiv abstracts: universal relation + binding energy + rotating (7); multivariate, multi-parameter or three-parameter universal relations (3).
- Grep of about 30 full texts for T/W, binding, multivariate, three-parameter and hypersurface.

**Q1: published relations, and whether they anticipate the candidate.**

| Paper | What it shows | Anticipates? |
|---|---|---|
| **Papigkiotis, Vardakas & Stergioulas 2025** (arXiv:2508.05850v2, PRD 113, 023018) | **Data.** MLP "hypersurfaces" with up to four inputs; 70 CompOSE EOSs, 1.1 × 10⁶ RNS models, χ = 0.14–0.78; the test set is 25 % of each EOS's stars. All 13 relations are listed in Table 13. **The relevant ones:** 𝒟(χ, log Q̄), Eq. (14), max 2.70 %; **𝒟(C, χ, log Q̄), Eq. (15), max 2.35 %**, with the share of test stars above 1 % going from 1.34 % to 0.31 %; Q̄(C, χ, 𝒟), Eq. (17), 2.32 %; S̄₃(χ, 𝒟, log Q̄), Eq. (19), 3.32 %, against 6.64 % for S̄₃(log Q̄); R̄(M̄, χ, Q̄, S̄₃), Eq. (25), 3.81 %. Since 𝒟 = MΩ/(2πχ) = 1/(2πĪ), Eq. (15) is Ī(C, χ, Q̄), a four-observable relation. **MAPE** is printed as 2.62, 2.62 and 1.92 under a "× 10⁻³ (%)" header for Eqs. (13)–(15). Read as a fraction, that is 0.26 % → 0.19 % (my reading of the header, UNVERIFIED). **T/\|W\|** is defined (Sec. II) but enters none of the 13 relations. No closed forms are given. | **Partly; the closest.** Four-observable relations among rotating-star quantities that include Ī, χ and Q̄ are published. Their fourth member is C (or S̄₃), it gains ≲ 1.4× in typical error and 1.15× in max error, and no energy appears. |
| **Papigkiotis & Pappas 2023** (arXiv:2303.04273v1, PRD 107, 103050) | **T/\|W\| = ℰ(χ, ln Q̄)**, an order-5 bivariate polynomial (Eq. 14), max ≲ 2.8 %, on 7046 RNS models with 0.23 ≲ f ≲ 1.75 kHz and T/\|W\| = 0.012–0.102. **Ī(ℰ, Q̄)** (Eq. 21) holds to ≲ 5.6 %. Also Ī(σ, Q̄) (Eq. 20) and Ī(R_eq f̃, Q̄) (Eq. 22). They use W = M_p c² + T − Mc², as RNS does. Every fit has two inputs. | **Partly.** Two of the four triples, χ(T/W, Q̄) and Ī(T/W, Q̄), are published at the percent level. There is no four-observable form. |
| Krüger & Völkel 2023 (arXiv:2309.05643v2, PRD 108, 124056) | (T/W)_K C_⋆⁻⁴ against Ī_⋆ = I_⋆/M_⋆³ of the non-rotating star with the same ε_c (Eq. 6), then T/W = (T/W)_K f(Ω/Ω_K) (Eq. 5). Max error < 4.3 %, on 31 EOSs. W, T, J and M_p are derived from it. W > 0, following Friedman, Ipser & Parker 1986 and Cook, Shapiro & Teukolsky 1992. | No. The three inputs (M_⋆, R_⋆, I_⋆), plus Ω/Ω_K, belong to the static star, and there is no Q̄. |
| Krüger & Celato 2025 (arXiv:2509.11882v3, MNRAS) | W and T/W along constant-ε_c sequences from (M_⋆, R_⋆, I_⋆) and Ω/Ω_K (Table 11): W has P99 1.58 % and max 4.4 %; T/W has P99 4.6 % and max 10.6 %. Kepler values: W_K C_⋆⁻³ against I_⋆C_⋆⁻⁴ (Table 13). Their Eq. (43) is our identity: W^(C) := T/(T/W), with T = ½IΩ². | No, for the same reason. Cite it for the identity and for the W normalisation. |
| Sun, Wen & Wang 2020; Jiang, Wen & Chen 2019 | See §2.9: log₁₀[(\|E_g\|/M)⁻²] against the dimensional M³/J, and the static Ī(\|E_g\|/M). Here \|E_g\| = M_p − M = W − T. | No. At most three observables: the parent W/M(Ī, χ) of §2.9. |
| Breu & Rezzolla 2016; Cipolletta et al. 2015; Becerra et al. 2024 (arXiv:2410.06316v1, PRD 110, 103004) | BE/M(C, j) with BE = M_b − M (BR16, Eqs. 21–23); M_b(M, j) (Cipolletta); BE(C) for slowly rotating anisotropic stars (Becerra, Eq. 63, < 1 %). | No. This is the total binding energy M_b − M, not W, and at most three observables. |
| Pappas & Apostolatos 2014, Eq. (8); Chakrabarti et al. 2014, Eq. (6); Doneva et al. 2014, Eqs. (6)–(7) | Ī(Q̄, χ) to about 1 % (PA14, Chakrabarti), and its breaking at fixed f (Doneva); see §2.5. | No. These are the parent triple Ī(Q̄, χ). |
| Yagi et al. 2014; Stein, Yagi & Yunes 2014; Majumder, Yagi & Yunes 2015 | Three-hair relations: S̄₃ and M̄₄ as one-input functions of Q̄ (or Ī). Majumder et al. pick the normalisation of the moments that minimises the EOS dependence at slow rotation. | No. Multipoles only, one input. |
| Aranguren, Font, Sanchis-Gual & Vera 2024 (arXiv:2407.20151v1, PRD 110, 084027); Aranguren 2026 (arXiv:2601.07734v2, PRD 113, 104076) | I-Love-Q plus a fourth, energy-like member, δM̄ = (M_S − M₀)/(Ω²M₀³Ī²) (2024, Eq. 8): the mass gained by rotation at fixed central pressure. Hartle–Thorne; the relations δM̄(λ̄), δM̄(Ī) and δM̄(Q̄) each have one input (App. A) and are used to recover M₀. | No. Slow rotation, a chain of one-dimensional relations, and δM is not W. |
| Krüger & Völkel 2026 (arXiv:2601.03945v2, PRD 113, L121506) | Static stars: R = R(M, f, p₁) (Eq. 1), found by ranking all 602 data/target assignments of six quantities with NPE. They note that substituting the published f(M, R) into it would lose accuracy, i.e. the four-quantity relation is tighter than the triple it contains. | Partly, in concept only: static stars, other observables. |
| Manoharan & Kokkotas 2024 (arXiv:2307.13063v2, PRD 109, 103033) | Static PCA "multivariate universal relations". log λ̄ against F̂(M, R, C) (Eqs. 30–31) has mean relative error 2.3 %, "approximately the same" as the bivariate fit. A multivariate f-mode relation has mean error 0.010, against 0.015 for the bivariate one (abstract). | Partly, in concept: static stars, gains ≤ 1.5×. |
| Roy & Chaudhuri 2025 (arXiv:2503.19362v1, Astropart. Phys. 170, 103108); Roy 2025 (arXiv:2507.03664v3, JCAP 11, 052) | Ī–C, Q̄–C and Ī–Q̄ fits at fixed χ, to O(10 %). | No. |
| Also opened, nothing relevant | Yeasin et al. 2025 and Tsiopelas et al. 2026 use T/W only as a plot axis against f_Kep. Others: Tang, Huang & Fan 2025 (E_rot at a given period); Williams & Dietrich 2026 (C_Q(Λ, χ)); Konstantinou & Morsink 2022; Gao, Shao & Steinhoff 2023; Wu & Wen 2025 (static X(M, R) surfaces); Bozzola et al. 2019. | No. |

**Q2: has anyone argued that the EOS deviation is effectively one-dimensional?**
- **Hu, Gao & Shao 2026** (arXiv:2505.13110v2, PRD 113, 044056).
  - **What it does:** the linear deviation DĨ = δĨ − K δC, and its I-Love analogue (Eq. 57; Eq. 70 writes it as the derivative at fixed Λ̃), as a kernel integrated against δρ(p). Static or slowly rotating stars, two 1-D curves.
  - **What it lacks:** nothing on the dimension of the deviations, on their correlation between relations, or on adding an observable.
  - **Partly:** the formalism is our normal component; the one-dimensional claim is absent.
- **Kamata, Minamiguchi & Minato 2026** (arXiv:2608.19939v1, preprint).
  - **What it does:** splits a change of the EOS parameters into tangential and transverse parts (Sec. IV.1, Fig. 2, Eqs. 70–72), as we do. For piecewise polytropes, the transverse displacement of I-Love-Q is set at leading order by two of the three surviving parameters, γ and Σ_r (Eq. 76). The third, Σ_p, only slides stars along the curve.
  - **Partly; the closest for Q2:** the deviation space is low-dimensional, but with two parameters, not one. Slow rotation only, and no proposal to measure the deviation with another observable.
- **Chan, Chan & Leung 2016.** I-Love is stationary under EOS changes. This explains why the deviations are small, not their dimension. **No.**
- **Krüger & Völkel 2026** (above). The four-quantity relation beats the triple it contains, but there is no argument about dimension. **Partly.**
- **Papigkiotis et al. 2025.** SHAP attributions and the gain from C; no argument about dimension. **No.**
- **Not found:** that the EOS deviations of rapidly rotating stars from I-Q-type surfaces span effectively one direction, or that one more star observable (Q̄) measures it. Our evidence is the normal-plane singular-value ratio of 0.14–0.17 and the table of fourth members (PHASE7 §20.1).

**Q3: is W/M used under another name?**
- **W itself** is the standard RNS and CST quantity W = M_p + T − M > 0.
  - It is called the gravitational binding energy (Krüger & Völkel 2023, following Friedman, Ipser & Parker and Cook, Shapiro & Teukolsky) or the gravitational energy (Papigkiotis & Pappas 2023).
  - In the universal-relation literature it appears almost only through **T/\|W\|**: Papigkiotis & Pappas, the definitions of Papigkiotis et al. 2025, Krüger & Völkel, Krüger & Celato, Yeasin et al., Tsiopelas et al.
- **W fitted directly:** only Krüger & Celato, along sequences and as W_K C_⋆⁻³ at Kepler. Their W is in units c = G = M☉ = 1, not W/M.
- **\|E_g\|/M**, "gravitational binding energy" over mass: Jiang et al. 2019 for static stars, where \|E_g\| = W. Sun et al. 2020 for rotating stars, where \|E_g\| = M_p − M = W − T, so \|E_g\|/M = W/M − χ²/(2Ī).
- **BE/M with BE = M_b − M** (BR16; Lattimer & Prakash 2001; Cipolletta et al.; Becerra et al.) is the total binding energy, which includes the nuclear part. It is not W.
- **Not found:** W/M (or \|W\|/M) of rapidly rotating stars as a variable in any universal relation. On first use, call it "W/M, the gravitational binding energy per unit mass (RNS's W = M_p + T − M)" and give the identity with T/W.

**Verdict.**
- **Not found anywhere:**
  - a relation among Ī, χ, Q̄ and an energy (T/W, W/M or \|E_g\|/M);
  - any three-input relation for rapidly rotating stars that gains about an order of magnitude over its triples.
- **Published:**
  - the three-observable members of the set: W/M(Ī, χ) in the static and one-variable forms (Jiang et al., Sun et al.; §2.9); χ(T/\|W\|, Q̄) and Ī(T/\|W\|, Q̄) at 2.8 % and 5.6 % max (Papigkiotis & Pappas 2023); Ī(Q̄, χ) (PA14, Chakrabarti et al.);
  - four-observable relations for rotating stars whose fourth member is C or S̄₃: neural-network fits that gain at most about 1.4× (Papigkiotis, Vardakas & Stergioulas 2025).
- **The candidate is new as a relation and as a finding:** Q̄ removes nearly all the EOS scatter left in W/M(Ī, χ), while C, M₀/M, R_p/R_e and C_TOV do not.
- **It is not new as a form.** "Add a fourth observable to an I-Q relation" comes from Papigkiotis, Vardakas & Stergioulas 2025, which must be cited, together with Papigkiotis & Pappas 2023 for the T/\|W\|(χ, Q̄) triple.
- **The one-dimensional reading of the EOS deviation is new.** Hu–Gao–Shao (the normal-component deviation) and Kamata et al. (two transverse parameters at slow rotation) are its formal precursors.
- **State it on our populations:** 2000 pQCD EOSs, χ ≳ 0.3 up to mass shedding. It is only as strong as the RNS resolution check still open in PHASE7 §20.1.

**Before writing it up:**
1. **Like-for-like comparison.** Fit Papigkiotis et al.'s Ī(C, χ, Q̄) (their Eq. 15) and Q̄(C, χ, Ī) (Eq. 17) on our stars, and report robust σ, P99 and max. This shows whether T/W, rather than any fourth member, gives the 8×. Our C row in §20.1 is χ(Ī, T/W, C), a different set.
2. **Published baseline for the triple.** Evaluate Papigkiotis & Pappas's ℰ(χ, ln Q̄) (Eq. 14; the Table VI coefficients are in the shared lit-review notes) on our stars, as the baseline for χ(T/W, Q̄).
3. **Same accuracy measure.** When comparing with published maximum errors, quote max and P99 next to the robust σ: 0.24 % max in χ, 0.42 % in W/M.

**Search gaps:**
- **Not read, UNVERIFIED:**
  - Reina, Sanchis-Gual, Vera & Font 2017 (MNRAS 470, L54), the original I-Love-Q-δM paper.
  - Li, Wang & Wu 2022 (CQG 39) and Yang, Wen & Wang 2022 (PRD 105). Neither has an arXiv version; their titles suggest static binding-energy relations.
- **Not read:** the Stergioulas Living Review, and the bivariate post-merger relations (an analogy only).
- **Limits of the full-text search:** the only full-text sources were INSPIRE's full-text index and arXiv abstracts. A relation buried in a paper indexed by neither would be missed.

### 2.11 Prior art for the axis-ratio relation R_p/R_e(C, Ī, T/W) (PHASE7 §20.4–20.5)

Checked on 2026-11-10: full texts on arXiv (HTML, versions given below), journal references from INSPIRE.
- **Read in full:** Gao, Shao & Steinhoff 2023.
- **The other papers in the table:** I read the sections that define the shape or deformation relation, the radii, the data set and the accuracy, and searched the rest of each text for T/W, kinetic, moment of inertia, eccentricity, axis ratio and polar radius.
- **The "also opened" row:** searched in that way only.
- As in §2.9, "not found" means that, and anything not opened is marked UNVERIFIED. The accuracy numbers below were copied from the texts on that day; the few taken over from §2.2–2.3 point there.

**The candidate.** R_p/R_e (proper polar over proper equatorial radius) as a function of C = M/R_e (circumferential R_e), Ī = I/M³ and T/W (RNS: T = ½JΩ, W = M_p + T − M). Robust σ 0.010–0.013 %, P99 0.075–0.088 %, max 0.16–0.18 %, for u ≥ 0.45 up to just below mass shedding. One fit covers EOS/106, pqcd_v1 and pqcd_v2 at 0.013–0.014 %.

**What would anticipate it.**
- **Identities** for uniform rotation (G = c = 1). Let σ := Ω²R_e³/M, the spin parameter of the shape literature (written ε, Ω̄² or σ there).
  - (MΩ)² = σC³, χ = Ī·MΩ = Ī(σC³)^½, and (R_eΩ)² = σC.
  - T/W = ½Ī(MΩ)²/(W/M) = ĪσC³/(2·W/M).
- **Consequences.**
  - (C, Ī, χ), (C, Ī, σ), (C, Ī, MΩ) and (R_eΩ, χ, Ī) are one input set. "The published (C, σ) form plus Ī" is therefore the relation R_p/R_e(C, Ī, χ) of our own search.
  - Our (C, Ī, T/W) is that set with σ replaced by σ/(W/M). The two differ by W/M, the gravitational binding energy per unit mass of §2.9–2.10, a quantity of the interior.
- **Yes:** an axis ratio or eccentricity of rapidly rotating stars from these three inputs, or from an equivalent set (two of them and an energy).
- **Partly:** (i) the two-input form in (C, spin); (ii) a structural variable (Ī or Q̄) added to (C, spin); (iii) T/|W| as the spin variable of a shape or deformation relation.
- **No:** none of these.

**Why a relation of this kind is expected.** This is my reading; I did not find it argued in this form.
- For a rigidly rotating barotropic star the surface is a level surface of u^t (stated, for example, by Jakab & Morsink 2025, Sec. II).
- That level surface follows from the metric at the surface, Ω and R_e, and the vacuum metric outside is fixed by its multipole moments.
- At second order in the spin this is exact with M, J and Q alone: Bauböck et al.'s Eq. (20) below.
- So the natural inputs are (C, spin, Ī, Q̄), or (C, spin, Ī) once an Ī–Q̄ relation is used.
- The argument covers radii defined on the surface (coordinate or circumferential-type). A proper polar radius is an integral through the interior, so it is not covered directly.

**Searches run:**
- INSPIRE citations, 621 entries, screened by title, and every paper on shapes or on rotating-star relations opened:
  - Gao, Shao & Steinhoff 2023 (9), Papigkiotis et al. 2025 (13), Krüger & Celato 2025 (3), Silva et al. 2021 (29), Musolino et al. 2023 (45);
  - AlGendy & Morsink 2014 (101), Bauböck et al. 2013 (103), Morsink et al. 2007 (149), Frieben & Rezzolla 2012 (169).
- INSPIRE titles: oblateness (4 hits); eccentricity + universal (1); "axis ratio" (0); Maclaurin + relativistic, neutron, post-Newtonian or compact (4); shape + "rotating neutron" (4); flattening (3); ellipticity + rotating + universal (0).
- INSPIRE full text:
  - with "universal" in the title: "axis ratio" + "T/|W|" (4); "Maclaurin" (1); "polar to equatorial" (3); "oblateness" + rotating (7); "eccentricity" + "kinetic" + rotating (2); "polar radius" + "moment of inertia" (4); "T/W" + "eccentricity" (4);
  - "Maclaurin" + "T/|W|" + "eccentricity", rotating neutron stars in the title (5); "T/|W|" + "axis ratio" + "quasi-universal" (5).
- arXiv abstracts: oblateness + universal + neutron (6); "axis ratio" + universal + "neutron star" (0); "polar radius" + universal (3); eccentricity + "universal relation" + rotating (6); oblate + quasi-universal + rotating (2); shape + "universal relation" + "rotating neutron" (2); "T/|W|" + universal + neutron (3); kinetic + oblateness + "neutron star" (0).
- Two web searches; they returned only papers already found.
- Grep of 33 newly opened full texts and of 8 held from §2.9–2.10.

**Q1: published shape relations, and whether they anticipate the candidate.**

| Paper | What it shows | Anticipates? |
|---|---|---|
| **Gao, Shao & Steinhoff 2023** (arXiv:2303.14130v2, ApJ 954, 16) | **Slow rotation** (Hartle–Thorne): e_*/(RΩ) = Σ a_k(ln Ī)ᵏ (Eq. 6; §2.9), max about 1 % for neutron stars and 0.1 % for quark stars; M and R of the static background. **Fast rotation** (RNS): e_i/(R_eq^i Ω) = Σ_{i,j ≤ 3} 𝒜_ij χⁱ logʲ Ī (Eq. 12, Table 2). Quoted: maximum relative errors of order 1 % for neutron stars and 0.3 % for quark stars, and about 0.3 % at fixed χ = 0.6. Range 0.2 ≤ χ ≤ 0.6 (quark stars to 0.8). Eight EOSs are listed for the slow-rotation fit; the fast-rotation set is not restated. **Definitions:** e = √((R_eq/R_p)² − 1) from **quasi-isotropic coordinate radii** (e_i); M is the rotating star's mass. The relation also holds for e_c from the circumferential-type radius r_c = e^{−ν}Br, but as a different function (Fig. 5, no fit). At fixed spin frequency it breaks. **In our variables:** R_eq^i Ω = χ/(Ī C_i) with C_i = M/r_e, so Eq. (12) is a relation among {e_i, C_i, χ, Ī} of the restricted form e_i = χ/(Ī C_i) · F(χ, Ī). The authors note that their relation adds the moment of inertia to the (compactness, spin) parametrisation of the shape functions. | **Partly; the closest.** A shape relation for rapidly rotating stars with three inputs, one of them Ī, is published at about 1 % max. Its observable set is that of our R_p/R_e(C, Ī, χ). It has χ, not T/W; coordinate radii; χ ≤ 0.6, not up to mass shedding; a restricted functional form. |
| **Bauböck, Berti, Psaltis & Özel 2013** (arXiv:1306.0569v2, ApJ 777, 68) | Hartle–Thorne, second order. With ε₀ = f/f₀, f₀ = √(GM₀/R₀³), a = ε₀a*, q = ε₀²q* and e_s = ε₀e_s*, their Eq. (20) is an **analytic** e_s*(ζ, a*, q*) for the eccentricity e_s = √((R_eq/R_p)² − 1) of the surface embedded in flat space. Eq. (22) is the ellipticity 1 − R_p/R_eq in Hartle–Thorne coordinates. In their notation Ī is a*ζ^{−3/2}, up to their frequency convention (their Eq. 25 uses this combination), so a* stands for the moment of inertia. The structural inputs are then removed with fits: a*(ζ) (Eq. 15, residuals < 4 %) and q from Ī–Q̄. The usable formula has inputs (ζ, ε₀) only. Quoted: within a few percent (abstract); about 1 % from Morsink et al. for a 1.4 M☉, 10 km star. Four EOSs. | **Partly; the theory behind it.** At O(Ω²) the surface shape is an exact function of (C, spin, J, Q), i.e. of (C, σ, Ī, Q̄). Slow rotation only, and the paper then reduces it to (C, spin). |
| **Morsink, Leahy, Cadeau & Braga 2007** (arXiv:astro-ph/0703123v2, ApJ 663, 1244) | R(θ)/R_eq = 1 + Σ_{n=0}^{2} a_2n(ζ, ε) P_2n(cos θ) (Eq. 8), ζ = GM/(R_eq c²), ε = Ω²R_eq³/(GM). Each a_2n = c₁ε + c₂ζε + c₃ε² (Table 1), one set for neutron and hybrid stars and one for CFL quark stars. At the pole, for the neutron-star set: R_p/R_eq = 1 − 0.53ε + 0.37ζε + 0.15ε² (my sum of the three rows). Quoted: errors below 1 %; the formula does not return exactly R_eq at the equator. R(θ) is in the Schwarzschild radial coordinate; how the RNS surface is mapped to it is not stated here (UNVERIFIED; AlGendy & Morsink give the circumferential definition). EOSs: Arnett–Bowers A, B, C, F, G, L, N, O, APR, hybrid and hyperon tables. | **Partly:** the (C, σ) form, with the statement that the scaled shape is EOS-independent within a family. |
| **AlGendy & Morsink 2014** (arXiv:1404.0609v1, ApJ 791, 78) | R(θ) = R_e(1 + o₂cos²θ), R_p/R_e = 1 + o₂, o₂ = Ω̄²(o₂₀ + o₂₁x), o₂₀ = −0.788 ± 0.2 %, o₂₁ = 1.030 ± 0.5 %, fit σ = 0.001 (Eqs. 20–21, Table 1; §2.2). Fitted only for Ω̄² ≤ 0.1 (about 5,000 of 39,000 models, 7 EOSs). R_e in the Schwarzschild-like (circumferential) coordinate. Secs. I and III state the two-parameter universality as the working assumption: the secondary properties, oblateness among them, depend only on x = M/R_e and Ω̄, with a weak EOS dependence. | **Partly:** (C, σ), slow rotation. The form used by NICER. |
| **Silva, Pappas, Yunes & Yagi 2021** (arXiv:2008.05565v2, PRD 103, 063038) | Circumferential R(μ) = r_s e^{(γ_s − ρ_s)/2} (Eq. 2), 𝔯 = R_pol/R_eq, e = √(1 − 𝔯²). Six EOSs, 1188 stars up to the Kepler limit. Refits of the two formulas above, and a new elliptical formula (Eq. 16) with e(κ, σ) from Eq. (19) and Table 3. Slow fit (σ ≤ 0.25): e = 1.089σ^½ + 0.168σ − 0.685σκ − 0.802σ². Fast fit (σ ≥ 0.2): e = 0.251 + 0.935σ + 0.709κ + 0.030σκ − 0.472σ² − 2.427κ². **No ensemble-wide percentage** for e(κ, σ) was found in the text. The comparison is on one SLy4 sequence: residuals in R(μ) below 0.1 km at 414 Hz for all formulas, and below 0.5 km at 1046 Hz for the two older ones. Their refit of AlGendy & Morsink over all spins gives (−0.533, +0.203) instead of (−0.788, +1.030). RNS error on R at 1201 × 601: order 10⁻⁵. | **Partly:** (C, σ). The coefficients of the two-input form depend on the spin range fitted. |
| **Papigkiotis, Vardakas, Likas & Stergioulas 2025** (arXiv:2501.18544v1, PRD 111, 083056) | ℛ(C, σ), Eq. (25): **max 2.79 %**; 0.96 % for σ ≤ 0.25; 0.24 % at σ = 0. The 2222 models above 1 % are mainly hyperonic and hybrid EOSs, σ ∈ [0.284, 0.873]. e(C, σ), Eq. (26): max 4.57 %. A network for R(μ) with inputs (\|μ\|, C, σ, e) and both radii: max 0.25 %, given the true polar radius. 70 EOSs, about 4 × 10⁴ rotating models, circumferential R(μ). | **Partly:** (C, σ). The published accuracy benchmark up to σ = 0.96. |
| **Ngo, Amason & Morsink 2026** (arXiv:2608.27744v2, preprint) | Tests the five shape functions above against RNS surfaces for 7 EOSs; all take (θ, ζ, ε). On the Papigkiotis et al. data set, maximum errors in R(μ): their network with the RNS polar radius 0.25 %, with its own polynomial R_pole(ζ, ε) 2.77 %; Silva et al.'s slow fit 5.12 % (1.12 % for ε ≤ 0.1); AlGendy & Morsink 44.11 % (0.56 % for ε ≤ 0.1). **Conclusions:** the model of the polar radius from (R_eq, spin, compactness) is what limits the accuracy; better polar-radius predictions are a stated recommendation. After a polynomial correction in (μ, ζ, ε) the 5th–95th percentile of the errors lies within about ±0.5 %, with a few rapidly rotating models near ±4 %. They leave open whether this is a floor of quasi-universality in (ζ, ε). No new shape function, and no third variable is considered. | **No** as a relation. It states the open problem that our relation answers. Must be cited. |
| Mauviard et al. 2026 (arXiv:2609.00172v1, preprint) | Refit of the oblateness for one pulsar: (R_polar − R_eq)/R_eq = Ω̄²(a₀ + a₁C + a₂/C² + a₃/C⁴), with (0.615, −2.0, −0.0539, 0.00079) (Eq. 1, Table 2). Symbolic regression on 1000 EOSs (CUTER), LORENE/nrotstar, at the spin frequency of PSR J1614−2230 and masses within ±5σ. Residual standard deviation **2 % of the oblateness**; AlGendy & Morsink's formula is off by about 10 % (up to 15 %) on these stars. With a polar flattening of 1–4 %, 2 % of it is 0.02–0.08 % of R_p/R_e (my conversion). Radius type not stated (UNVERIFIED). | **Partly:** (C, Ω̄) at one spin frequency and slow rotation. Shows that errors relative to the flattening must be quoted too. |
| Krüger & Celato 2025 (arXiv:2509.11882v3, MNRAS, doi:10.1093/mnras/stag1522) | Coordinate 𝔯 = r_p/r_e along constant-ε_c sequences against Ω/Ω_K: P99 1.39 %, max 2.35 % (§2.3). Kepler value: 𝔯_K C_⋆^{−5/2} against I_⋆R_⋆^{−3}C_⋆² (Table 13): mean 0.34 %, P95 0.84 %, P99 1.40 %, max 4.1 %. Inputs: the non-rotating star's (M_⋆, R_⋆, I_⋆) and Ω/Ω_K. | **Partly:** a moment of inertia enters, but that of the static star; percent level. |
| Musolino, Ecker & Rezzolla 2023 (arXiv:2307.03225v1, ApJ 962, 61) | R_p/R_e = 1 − b₂(j/j_Kep)², **proper radii**, along the critical line (§2.2, §2.8). | No: one input, a 1-D set. The only other fit in proper radii. |
| Yagi et al. 2014; Koliogiannis & Moustakidis 2020 (arXiv:1907.13375v2, PRC 101, 015805); Konno, Obata & Kojima 2000 (arXiv:astro-ph/0001397v1, A&A 356, 234) | Yagi et al.: e^(0)/χ as a function of C, about 1 % for neutron stars (§2.2). Koliogiannis & Moustakidis: ε_max = 0.799 + 0.01 M_max/M☉ for √(1 − (r_pol/r_eq)²) at the maximum-mass Kepler model (Eq. 24). Konno et al.: slow-rotation ellipticity normalised by R³Ω²/M and plotted against M/R (Fig. 1; text searched only). | No, or (C, spin) at slow rotation. |
| **Pili, Bucciantini & Del Zanna 2017** (arXiv:1705.03795v1, MNRAS 470, 2469) | Rotating magnetised stars in the conformally flat approximation; one n = 1 polytrope, M = 1.40–1.65 M☉. For unmagnetised rotators the mean (quadrupolar) deformation ē is linear in T/W almost up to the fastest rotators, and T/W, unlike Ω² or T/M, absorbs the mass dependence: ē ≃ 3.2 T/W (Eq. 66; the full fit with its magnetic term holds to < 5 %). The surface ellipticity e_s is fitted in Ω² only (Eq. 60), with a mass-dependent coefficient (Table 3). | **Partly:** T/W as the mass-independent spin variable of a deformation relation in GR. Not the surface shape, one EOS, 5 %. |
| Frieben & Rezzolla 2012 (arXiv:1207.4035v2, MNRAS 427, 3406) | ε_s = r_e/r_p − 1 (coordinate radii) and the quadrupole distortion ε. **Newtonian:** ε = −a_B ℳ/\|W\| + a_Ω T/\|W\| with a_B = a_Ω = 3.750 (their Eq. 72, after Wentzel 1960 and Ostriker & Gunn 1969; incompressible). **Relativistic:** ε_s = −b_B⟨B²₁₅⟩ + b_Ω Ω² (Eq. 73), with dimensional coefficients per EOS at M = 1.4 M☉ (Table 5), b_Ω ∝ R_circ³; ≲ 8 % for one polytrope up to Ω = 2 × 10³ s⁻¹. T/\|W\| only labels the models. Eight EOSs. | No for the relativistic relation. The Newtonian T/\|W\| form is the Maclaurin limit. |
| Lai & Shapiro 1995 (arXiv:astro-ph/9408053v1, ApJ 442, 259) | Newtonian compressible ellipsoids: along the axisymmetric sequence T/\|W\| = 3/(2e²)·[1 − e(1 − e²)^½/sin⁻¹e] − 1 (their Eq. 2.1), the Maclaurin formula, valid for any polytropic index within the ellipsoidal approximation of Lai, Rasio & Shapiro 1993 (not read). | **Partly (Newtonian):** an EOS-independent relation between eccentricity and T/\|W\|, in an approximation. The C → 0 limit of ours. |
| Gondek-Rosińska & Gourgoulhon 2002 (arXiv:gr-qc/0205102v1, PRD 66, 044021); Shapiro & Zane 1998 (arXiv:gr-qc/9711050v1, ApJS 117, 531); Zhou, Tsokaros, Rezzolla, Xu & Uryū 2018 (arXiv:1711.00198v2, PRD 97, 023013); Chen & Lin 2023 (arXiv:2307.01598v2, PRD 108, 064007) | T/\|W\| and the eccentricity as the two indicators of the Jacobi-like bifurcation. **Gondek-Rosińska & Gourgoulhon** (homogeneous bodies, M/R ≤ 0.275): (T/\|W\|)_crit is 30 % above the Newtonian value at M/R = 0.275, the coordinate eccentricity only 2 %; Ω² against e and against T/\|W\| for sequences of fixed compaction (Figs. 3–4). Their T/\|W\| uses the baryon mass in place of M_p (Eq. 34). **Shapiro & Zane** (post-Newtonian): a figure of T/\|W\| against eccentricity next to the Maclaurin curve (captions read only). **Zhou et al.:** T/\|W\| against the eccentricity **in proper length** for quark-star sequences at C = 0.1, 0.15, 0.2 (Figs. 4–5), no fit. Zhou et al. (Eq. 30) and Chen & Lin (Eq. 29) quote (T/\|W\|)_crit = 0.1375 + 0.126 C(1 + C), good to 3 % for two quark-star EOSs (Zhou et al.) and to 4 % in Chen & Lin's simulations; I did not find this formula in the Gondek-Rosińska & Gourgoulhon text (source UNVERIFIED). | **Partly, as evidence:** at a fixed shape T/\|W\| depends on the compactness, which is why C must be an input. Homogeneous or self-bound stars, no fit of e(T/\|W\|, C), nothing across neutron-star EOSs. |
| Jakab & Morsink 2025 (arXiv:2507.02234v3, ApJ 994, 163); Konstantinou & Morsink 2022 (arXiv:2206.12515v2, ApJ 934, 139) | Jakab & Morsink: a universal fit of the redshift; the shape is taken from AlGendy & Morsink. Konstantinou & Morsink: along constant-ε_c sequences R_p shrinks at about the rate at which R_e grows (asymmetry (2R_⋆ − R_e − R_p)/(2R_⋆) small, Fig. 7, Schwarzschild-like coordinate); no fit and no accuracy for it. | No. |
| Also opened, nothing relevant | Axis ratio or T/W only as a sequence parameter, a table column or a network input: Krüger & Völkel 2023; Papigkiotis, Vardakas & Stergioulas 2025 (no shape relation among its 13); Bozzola, Stergioulas & Bauswein 2018; Iosif & Stergioulas 2021; Cassing & Rezzolla 2024; Ray 2026 (arXiv:2611.05790); Liu, Wang & Zhu 2026 (arXiv:2604.05428). Eccentricity plotted, not fitted: Cipolletta et al. 2015; Gao, Lai, Shao & Xu 2021 (slow rotation). No shape content: Konstantinou 2026; Riahi et al. 2019; Lenka, Char & Banik 2017; Salinas & Piekarewicz 2024; Nam et al. 2026; Yeasin et al. 2025; Nättilä & Pihajoki 2018; Cadeau et al. 2007; Yang, Zhao & Xu 2026 (arXiv:2610.02653). | No. |

**Q2: T/|W| as the spin variable, and a structural variable added to (C, spin).**
- **T/|W| for a surface-shape relation of relativistic stars across EOSs: not found.**
  - Closest in GR: Pili et al., ē ≃ 3.2 T/W for the quadrupolar deformation of one polytrope. Their surface ellipticity is fitted in Ω².
  - Newtonian: the Maclaurin relation (Lai & Shapiro's Eq. 2.1, independent of the polytropic index in their approximation) and ε = 3.75 T/|W| for the distortion (Frieben & Rezzolla's Eq. 72).
  - Homogeneous and quark stars: plots of T/|W| against eccentricity at fixed compactness, for the bar-mode bifurcation, without fits (Gondek-Rosińska & Gourgoulhon; Shapiro & Zane; Zhou et al.).
  - Among the universal-relation papers T/|W| is fitted as an output (Papigkiotis & Pappas 2023; Krüger & Völkel; Krüger & Celato; §2.10), or used as an input for Ī (Papigkiotis & Pappas, Eq. 21). It is never the input of a shape relation.
- **Definitions of T/|W| differ.** RNS: W = M_p + T − M. Frieben & Rezzolla subtract the magnetic energy as well. Gondek-Rosińska & Gourgoulhon use the baryon mass in place of M_p.
- **A structural variable added to (C, spin): found once for rapidly rotating stars.**
  - Gao, Shao & Steinhoff: Ī, with χ and R_eqΩ.
  - Bauböck et al.: J and Q, exact at O(Ω²), then removed by fits.
  - Krüger & Celato: the static star's I_⋆, for the Kepler axis ratio.
  - All five shape functions used for pulse profiles, and the 2026 assessment of them, stay with (C, σ).

**Q3: which radii.** The three axis ratios are different functions (Gao et al., Fig. 5).

| Radii | Used by |
|---|---|
| Proper polar and equatorial | Musolino et al. (how they are computed is not stated, §2.8); Zhou et al. (eccentricity in proper length, plots only). **No other fit.** |
| Circumferential-type, R(μ) = r_s e^{(γ_s − ρ_s)/2} | Morsink et al. (as the Schwarzschild coordinate); AlGendy & Morsink; Silva et al.; Papigkiotis et al.; Ngo et al.; Konstantinou & Morsink |
| Coordinate (quasi-isotropic) | Gao et al. (the fitted e_i); Krüger & Celato; Frieben & Rezzolla; Pili et al.; Gondek-Rosińska & Gourgoulhon; Chen & Lin; Koliogiannis & Moustakidis (RNS r_pol/r_eq, presumably coordinate, UNVERIFIED) |
| Hartle–Thorne coordinate or flat-space embedding | Bauböck et al.; Gao et al. (slow rotation); Yagi et al. |

- Ours: proper R_p over proper R_e for the ratio, circumferential R_e in C. No published fit can be compared with it number for number.
- For the pulse-profile community the relevant ratio is the circumferential-type one, R(μ = 1)/R(μ = 0).

**What our fits already say about the published input sets.** From `reports/phase7/round3/quad_search/{eos106,pqcd}/measured.json` (degree 8, triples degree 12, u ≥ 0.45, test EOSs, proper R_p/R_e); robust σ / P99 / max in %:

| Inputs | EOS/106 | pQCD |
|---|---|---|
| (C, Ī, T/W), the candidate | 0.010 / 0.075 / 0.16 | 0.013 / 0.088 / 0.18 |
| (C, T/W, Q̄) | — | 0.014 / 0.104 / 0.30 |
| (C, χ, Q̄) | — | 0.028 / 0.19 / 0.30 |
| (C, Ī, χ) ≡ (C, Ī, σ), the observable set of Gao et al. | 0.036 / 0.28 / 0.58 | 0.050 / 0.34 / 0.66 |
| (C, T/W) | 0.59 / 3.8 / 20 | 0.71 / 4.1 / 8.0 |
| (C, χ) | 0.62 / 4.7 / 7.4 | 0.78 / 5.1 / 8.6 |

- **The structural variable does most of the work, with either spin variable.** Adding Ī to (C, χ) gains 16–17×; adding it to (C, T/W) gains 56–58×. The first is the published idea (Gao et al.; exact at O(Ω²) in Bauböck et al.).
- **T/W in place of χ gains a further 3.5–3.9× with Ī, and 2× with Q̄.** This part has no published counterpart.
- **R_p/R_e(C, σ) itself was never fitted on our stars.** It is the form of all five shape functions, but it is not one of our triples, because σ = (χ/Ī)²/C³ needs Ī.

**Verdict: partly anticipated.**
- **Not found anywhere:**
  - R_p/R_e(C, Ī, T/W), or any equivalent set with an energy;
  - T/|W| (or W/M) as the spin variable of a surface-shape relation for relativistic stars across EOSs;
  - a shape relation for rapidly rotating stars quoted below the percent level: the best published are about 1 % max for χ ≤ 0.6 (Gao et al.) and 2.79 % max up to σ = 0.96 (Papigkiotis et al.);
  - a fit in proper radii over the two-dimensional domain (Musolino et al. fit one input on the critical line).
- **Published:**
  - the shape from (C, σ), the standard since Morsink et al. 2007, at the percent level, with five competing fits;
  - a fast-rotation shape relation with Ī as a third input (Gao et al., Eq. 12), whose observable set is that of our R_p/R_e(C, Ī, χ);
  - the exact second-order result that the shape is fixed by (C, spin, J, Q) (Bauböck et al., Eq. 20);
  - T/W as the spin variable of the quadrupolar deformation of one polytrope (Pili et al.), and the Newtonian relation between eccentricity and T/|W|.
- **The relation is not new as a form.** "Add Ī to the (C, spin) shape relation" is Gao, Shao & Steinhoff's, and must be cited as such.
- **What is new:**
  - T/W as the spin variable, 3.5–3.9× tighter than χ on the same stars;
  - the accuracy, 0.010–0.013 % against a published 1–3 %;
  - the range, up to mass shedding;
  - one fit for three EOS families;
  - proper radii.
- **A defensible claim:** the axis ratio of a uniformly rotating neutron star is fixed to 0.01 % by (C, Ī, T/W), a relativistic and compressible form of the Maclaurin relation between shape and T/|W|.
- **It bears on the question Ngo, Amason & Morsink leave open.** On our stars two inputs (C with χ or with T/W) leave 0.6–0.8 % of EOS scatter, and one structural variable removes it. Whether (C, σ) itself has the same floor is item 1 below; until then this is not shown.
- **A limit on its use.** Ī and T/W are not sampled in a pulse-profile fit, which has (M, R_e, ν). The relation is not a drop-in replacement for a shape function.
- **State it on our populations:** 3000 EOSs in three families, u ≥ 0.45 (u ≥ 0.2 holds too, PHASE7 §20.5), RNS at 151 × 301, with the absolute level known to about its own scatter (PHASE7 §20.5).

**What must be cited:**
- the (C, σ) shape functions and their accuracy: Morsink et al. 2007; AlGendy & Morsink 2014; Silva et al. 2021; Papigkiotis et al. 2025 (2.79 % max);
- the open problem: Ngo, Amason & Morsink 2026;
- the closest relation: Gao, Shao & Steinhoff 2023;
- the second-order result: Bauböck et al. 2013;
- the other proper-radius relation: Musolino et al. 2023; the coordinate axis ratio along sequences: Krüger & Celato 2025;
- T/W and deformation: Pili et al. 2017; Frieben & Rezzolla 2012; and a source for the Maclaurin relation (Chandrasekhar's *Ellipsoidal Figures of Equilibrium*, or Lai, Rasio & Shapiro 1993; neither read here, Lai & Shapiro 1995 was);
- optional: Gondek-Rosińska & Gourgoulhon 2002 and Zhou et al. 2018 for the compactness dependence of T/|W| at fixed eccentricity; Mauviard et al. 2026.

**Before writing it up:**
1. **The published two-input form on our stars.** Fit R_p/R_e(C, σ), with Papigkiotis et al.'s Eq. (25) (order 4 in C and σ; coefficients in the shared lit-review notes) and with our own polynomial; report robust σ, P99 and max. This is the floor that Ngo et al. ask about.
2. **Gao et al.'s form on our stars.** Fit e_i/(r_eΩ) against (χ, ln Ī) with coordinate radii, for 0.2 ≤ χ ≤ 0.6 and for the full range, then with T/W in place of χ. This shows whether the gain of T/W survives in their variables, and whether their 1 % comes from the form, the range or the EOS set.
3. **The three radius definitions.** Repeat the candidate with the coordinate ratio (RNS's `r_ratio`) and with the circumferential-type ratio R(μ = 1)/R(μ = 0), if the frames keep γ and ρ at the pole. Every published number is in one of these two.
4. **The same accuracy measures.** Quote max and P99 next to the robust σ, and the errors relative to the flattening 1 − R_p/R_e, as Mauviard et al. do.
5. **Why T/W beats χ.** The two input sets differ by W/M only. A fit R_p/R_e(C, Ī, χ, W/M) shows whether W/M is the whole difference.
6. **The limits.** Compare the slow rows (u ≥ 0.2, pQCD, where Q̄ exists) with Bauböck et al.'s Eq. (20), and the low-C end with the Maclaurin relation.

**Update, 2026-11-10 (PHASE7 §20.7): items 1, 2, 4 and 5 and the coordinate half of item 3 are done.** Two points of the verdict above change.
- "T/W as the spin variable, 3.5–3.9× tighter than χ" holds for the proper axis ratio only. For the coordinate ratio r_p/r_e, χ is 3.4–4.3× tighter than T/W.
- Gao et al.'s observable set reaches 0.006–0.010 % in the coordinate axis ratio when C_i is a third free input (e_i to 0.010–0.013 %). Their published 1 % is the reduction to two inputs; Eq. (12) refitted on our stars gives max 1.6–2.5 % on its range. So the accuracy is not what is new in our relation; that the Ī-augmented shape relation holds to 0.01 % up to mass shedding is.
- R_p/R_e(C, σ) has a floor of 0.6–0.9 % (robust), max 2.5–6 %, set by the input set: a 91-term polynomial is no better than the form of Papigkiotis et al.'s Eq. (25).
- Still open: the circumferential-type ratio (not stored by RNS) and item 6.

**Search gaps:**
- **Not read, UNVERIFIED:**
  - Wu, Bao, Ju, Hu et al. 2026, *Symmetry energy effect on rotating neutron stars* (A&A 706, A132). It cites Gao et al.; no arXiv version was found on INSPIRE.
  - Lai, Rasio & Shapiro 1993 (cited by Lai & Shapiro as their Paper I; reference not checked) and Chandrasekhar's book, the sources of the Maclaurin relation and of its compressible form.
  - Relativistic and post-Newtonian figures of homogeneous bodies, found by the INSPIRE title search: Bardeen 1971 (ApJ 167, 425); Abramowicz & Miller 1990; Petroff 2003 (arXiv:gr-qc/0309017, PRD 68, 104029); Meinel 2009 (arXiv:0911.4939). Each has one EOS (constant density), and may contain e(T/|W|, M/R) in closed or tabulated form.
  - Friedman, Ipser & Parker 1986 and Cook, Shapiro & Teukolsky 1994. From memory, their tables list T/W next to the axis ratio; they contain no fit that I know of.
  - The Stergioulas Living Review (its arXiv HTML did not load).
- **Title screening only.** The 621 citing papers were screened by title. A shape relation inside a paper with an unrelated title would be missed. This holds most for the magnetised-star literature (169 papers citing Frieben & Rezzolla), of which only Pili et al. was opened; fits of a deformation against T/W for other EOSs may exist there.
- **Limits of the full-text search:** INSPIRE's full-text index and arXiv abstracts, as in §2.10.
- **Reading depth:** as stated at the top. Only Gao et al. was read from the first line to the last.

---

## 3. Positioning

### 3.1 The Phase 7 score in established language

This section is analysis, not a literature summary. It places the planned score in existing frameworks, because that shapes both the novelty claim and what a referee will ask.

**Setup.** For an observable subset S with k members, write y = f_S(z, x, u) ∈ ℝᵏ. For one EOS, its stars form the surface Σ_z = f_S(z, D) over the grid domain D. A relation among S is universal when Σ_z is the same set for every z. Infinitesimally, ∂f_S/∂z then lies in the tangent space T = span{∂ₓf_S, ∂ᵤf_S}: changing the EOS only reparametrises the surface. The score is the normal part N = (1 − P_T) ∂f_S/∂z, a k × dim(z) matrix.

- **Physics precedent.** Hu, Gao & Shao (2026) linearise the I-C and I-Love relations in the EOS. They write the deviation as δĨ − K δC (K is the slope of the universal curve), i.e. the EOS-induced change minus its slide along the curve. They show a pure central-pressure change gives zero, and trace universality to a small kernel that depends only on the background star. That is the same normal component, done analytically for 1-D curves of static and slowly rotating stars. Chan, Chan & Leung (2016) similarly describe I-Love universality as first-order *stationarity* under EOS changes. **The planned score generalises Hu–Gao–Shao from analytic 1-D curves to learned 2-D surfaces, and from checking known relations to ranking candidate ones.** Cite them prominently.
- **Statistics: the efficient score and profiled Fisher information.** Suppose one star's y is observed with Gaussian noise of variance σ², and its (x, u) is unknown, i.e. a nuisance. The Fisher information about z after profiling out (x, u) is the Schur complement of the full Fisher matrix, NᵀN/σ². The projection (1 − P_T) is the one that defines the efficient score in semiparametric statistics. So the score measures **how much one star's S-observables reveal about the EOS when its mass and spin are unknown**. A QUR is a direction with (almost) no such information, and the eigenvectors of NᵀN say which EOS directions break it.
  - The same projection is used in cosmology to make summaries nuisance-insensitive (Alsing & Wandelt 2019), and in a recent "degeneracy index" (Pagano 2026).
  - It links the score to sloppy-model information geometry (Machta et al. 2013) and to active subspaces (Constantine et al. 2014).
- **Geometry.** N is the normal velocity of the surface Σ_z under a change of z: the horizontal part of a variation in the shape space of immersions modulo reparametrisation (Bauer, Bruveris & Michor 2014), and the "amplitude" as opposed to "phase" part of elastic shape analysis (Tucker, Wu & Srivastava 2013). In neural implicit surfaces, MeshSDF (Remelli et al. 2020) computes exactly this kind of normal velocity of a DeepSDF-decoded surface with respect to its latent code, for shape optimisation. Equivalently, universality says f is invariant under a vector field ∂_z + ξ∂ₓ + ζ∂ᵤ in the extended (z, x, u) space. That is a LieGG-style symmetry test, or Evangelou et al.'s (2022) "parameter combinations that do not matter".
- **Exactly invariant under reparametrisations of (x, u).** P_T depends only on the span, so the score cannot distinguish (x, u) from (x, η) or (M, J) as coordinates. The Doneva (2014) / Chakrabarti (2014) dichotomy is then a statement about **which observables** enter S ({Ī, Q̄, f} with f in Hz against {Ī, Q̄, χ}), never about coordinates. **But this invariance does not set the method apart from regression-based searches.** Fitting y_k = g(other members of S) across all EOSs and scoring the residual (Krüger & Völkel 2026; Papigkiotis et al.; Manoharan & Kokkotas 2024) never uses (x, u) either. The invariance matters against the naive measures (per-pixel spread, raw ‖∂f/∂z‖), which a referee will not count as the competition. What *is* distinctive:
  - the score is local, per star and per region of (x, u);
  - it is differential, through a smooth EOS latent;
  - it treats all observables symmetrically, with no target variable to choose;
  - it attributes breaking to latent directions that can be regressed on EOS features.
- **Covariant, not invariant, under reparametrisations of z.** Under z → z′, N → N ∂z/∂z′. By Locatello et al. (2019) and the auto-decoder's gauge freedom, raw magnitudes are meaningless. What is invariant:
  - whether N vanishes;
  - the rank of N;
  - its column space in observable space, i.e. the directions in which the EOS pushes the surface;
  - its singular values once z is whitened by the population covariance of the codes (invariant under affine z maps).

  The fully invariant version needs no z at all: finite normal distances between the actual EOS surfaces (§3.5, baseline 2). To first order, ‖N δz‖ is the distance between neighbouring EOS surfaces.
- **The metric in observable space matters.** The literature quotes relative deviations, so work in log-observables. To compare with published fits, also report the normal displacement along a chosen dependent variable.
- **Dimension counting.** T has rank r ≤ 2. If k ≤ r, for example a pair of observables over the full 2-D domain, the normal space is empty and **every pair scores as perfectly universal** (the independent search flagged this too). The score means something only with codimension k − r ≥ 1:
  - triples on the 2-D domain, e.g. {Ī, Q̄, χ} (the "hypersurface" setting of Papigkiotis et al. and of Wu & Wen 2025);
  - pairs on 1-D sets: the static row (I-Love-Q-type pairs), the critical line (M_crit/M_TOV against j/j_Kep), the Kepler row;
  - pairs whose within-EOS map is degenerate (rank 1).

  So the search must compute the singular values of [∂ₓf_S, ∂ᵤf_S], report k − r, and regularise P_T near rank deficiency, where it is ill-conditioned.
- **Floor.** A small score can also mean the decoder has averaged EOS dependence away, so compare ‖N‖ with the held-out reconstruction error. The capacity sweep's median per-channel relative error, 2 × 10⁻⁵ to 1.5 × 10⁻⁴, is far below the ~1 % QUR scatter. But its p99 near the Kepler edge (up to 3 × 10⁻³ for T/W) is close to the tightest published relations, so results at the edge need care.

### 3.2 The novelty question, answered

> *Has anyone used a learned per-EOS latent, and the decoder's sensitivity to it, to discover EOS-insensitive relations — in particular with the part of ∂f/∂z perpendicular to span{∂f/∂x, ∂f/∂u}?*

**No such work was found, in neutron-star physics or elsewhere.** Two searches checked this independently: mine, and a separate one that did not see my conclusions. Between them they used the arXiv API, arXiv abstract pages, INSPIRE full-text search and citation chasing, Crossref, and web search; the query list is kept with the working notes. INSPIRE full-text search returns **zero** papers that combine "universal relations" with any of "auto-decoder", "neural field", "latent code", "hypernetwork", "implicit neural representation" or "DeepSDF".

What does exist, in decreasing order of closeness:

| Closeness | Work | Overlap | Difference |
|---|---|---|---|
| **Same criterion, different setting** | Hu, Gao & Shao 2026 (arXiv:2505.13110) | EOS-induced deviation minus the along-curve slide, δĨ − KδC; zero for pure central-pressure changes | Analytic, linearised TOV; I-C and I-Love only; static or slowly rotating; no ML, no search |
| **Same goal (systematic discovery), static stars** | Krüger & Völkel 2026 (arXiv:2601.03945); Manoharan & Kokkotas 2024 (arXiv:2307.13063) | Automated ranking of observable subsets by EOS-insensitivity (posterior width and bias of neural posterior estimators; distance correlation, mutual information, PCA) | Static only; no latent; global scatter, not a local geometric score. Krüger & Völkel name rotation as future work. |
| **Same domain, hand-picked relations** | Papigkiotis & Pappas 2023; Papigkiotis, Vardakas (Likas), Stergioulas 2025 ×2; Krüger & Celato 2025 | Rotating stars on RNS, three-observable "hypersurfaces", neural networks, constant-ε_c sequences | No search (correlation screening plus hand choice); no latent; no derivative |
| **Same goal in other fields** | Shao et al. 2022 (subhalo relations, CAMELS); Wadekar et al. 2023 (SZ Y-M, CAMELS) | ML search for relations robust across simulations with varied hidden parameters | Regression plus symbolic regression; scatter-based; no latent derivative |
| **Per-environment latent, invariant part extracted** | Gui, Li & Ji 2025 (DIF, arXiv:2502.04495); Evangelou et al. 2022 (arXiv:2110.06717); Kevrekidis et al. 2024 (arXiv:2408.16138) | A latent or code per environment or parameter, with the invariant part separated out; gradient-orthogonality criteria (Evangelou, Kevrekidis) | Different criteria (information independence, conformal autoencoders); targets are dynamics or parameter redundancy, not relations among outputs |
| **Same mathematics, other purposes** | MeshSDF 2020; Alsing & Wandelt 2019; Pagano 2026; shape analysis (Bauer et al. 2014; Tucker et al. 2013); LieGG; oracle-preserving flows | Normal velocity under a latent change; efficient-score projection; reparametrisation-invariant shape variation | Shape optimisation, nuisance hardening, symmetry detection: not universality discovery |
| **Vocabulary only** | Di Clemente, Scialpi & Bejger 2025 | "Explainable / physics-informed autoencoder" for neutron stars | Static; a supervised latent equal to (M, R, Λ, C); a known QUR used as a loss term; EOS parameter estimation |

**Verdict, stated plainly.**
- The *combination* is new as far as two independent searches could find: an unsupervised per-EOS latent of the full rotating family, a reparametrisation-invariant normal-velocity score from its decoder, and a systematic ranking of observable subsets for rotating stars, including the supramassive region and the critical line.
- **Each ingredient has prior art.** The criterion's mathematics is classical, and in neutron-star physics it was used analytically by Hu, Gao & Shao. Systematic QUR discovery was claimed first by Manoharan & Kokkotas and by Krüger & Völkel, for static stars.
- The defensible claim is therefore *a method and its validation* (§3.5–3.6), not "the first systematic search for QURs".
- The Di Clemente et al. overlap is mainly framing.

**Search gaps.** Semantic Scholar was rate-limited throughout, so a forward-citation chase of DeepSDF into physics and engineering was not done; INSPIRE covers HEP/astro but not CS venues. ML workshop papers (ML4PS, AI4Science) that are not on arXiv were covered only by web search. One APS March Meeting 2025 abstract, "Improving the I-Love-Q universal relations with machine learning" (Demiroglu, Gupta, Gamba), was seen only as a search snippet; its page returned 404, so it is **UNVERIFIED**. It may be worth a follow-up, since nothing about its method is known.

### 3.3 What is new here and what is not

**Not new. Each of these has clear prior art.**

| Ingredient | Prior art |
|---|---|
| QURs for rapidly rotating stars from RNS on large EOS ensembles, including the critical line, ℛ and R_p/R_e | Breu & Rezzolla 2016; Musolino et al. 2023 (> 10⁶ EOSs); Krüger & Celato 2025 (~10⁶ models, constant-ε_c sequences normalised between static and Kepler) |
| Normalising each sequence by its static and Kepler end points, and the mass by M_TOV | Breu & Rezzolla 2016; Konstantinou & Morsink 2022; Krüger & Celato 2025 |
| Neural networks as regressors for rotating QURs, with interpretability (SHAP) | Papigkiotis & Pappas 2023; Papigkiotis et al. 2025 (two papers) |
| Neural emulators or solvers of rotating stars | Liu, Wang & Zhu 2026; Ray 2026 (neural operators, arXiv:2611.05790) |
| A learned low-dimensional latent per EOS | Han et al. 2023, Ross et al. 2026, Zhao et al. 2026 (VAEs of p(ε)); Di Clemente et al. 2025 (supervised) |
| Automated search over observable subsets for EOS-insensitive relations | **Krüger & Völkel 2026; Manoharan & Kokkotas 2024** (static); Shao et al. 2022 and Wadekar et al. 2023 (other fields) |
| "EOS change minus the slide along the relation" as the measure of universality | **Hu, Gao & Shao 2026** (analytic, 1-D, static) |
| Auto-decoders and conditional neural fields with test-time code fitting | DeepSDF, GLO, functa, DINo, CORAL, CROM |
| Invariants from Jacobian null spaces or gradient orthogonality; normal velocity under a latent change | LieGG; Forestano et al. 2023; Evangelou et al. 2022; MeshSDF; active subspaces; sloppy-model analysis |

**New, as far as found.**
1. An **unsupervised per-EOS latent of the whole uniformly rotating family**, from static stars through the supramassive region to mass shedding, including the critical line, on one EOS-normalised (x, u) grid.
   - Krüger & Celato stop at the static maximum-mass model.
   - Papigkiotis et al. regress individual stars rather than families.
   - No one learns a code per EOS family.
2. A **local, differential, symmetric universality score**: the decoder's sensitivity to that code, projected off the stellar-family tangent space, read as profiled Fisher information. It ranks observable subsets on a 2-D family and localises where in (x, u), and along which EOS direction, a relation breaks. This is Hu–Gao–Shao's analytic criterion carried over to learned surfaces and used for search.
3. A **coordinate-free statement of the Doneva/Chakrabarti dichotomy**: whether I-Q is universal depends on the observable set, not on coordinates. This has not been found stated in this form.

Items 2 and 3 are a *method* novelty, and their value rests on the score agreeing with direct, model-free measures (§3.5). A referee will ask what the latent adds beyond running a Krüger–Völkel or Manoharan–Kokkotas search on the RNS data. The honest answers are:
- locality in (x, u);
- symmetric treatment of the observables;
- attribution of breaking to latent directions, which can be regressed on c_s² features and C_TOV;
- interpolation to unseen EOSs;
- a cheap, differentiable search.

### 3.4 Closest competitors and the risk of being scooped

| Group / paper | What they have | What they lack | Risk |
|---|---|---|---|
| **Krüger & Völkel 2026**; **Krüger & Celato 2025**; Krüger & Völkel 2023 | An automated discovery pipeline (SBI over observable subsets) plus a large rotating RNS database of constant-ε_c sequences. Rotation is named as their future work. | Latent per EOS; geometric score; supramassive region and critical line; breaking analysis | **High** for "automated discovery of rotating QURs". **Low** for the latent/projected-Jacobian method. |
| **Manoharan & Kokkotas 2024** | Systematic correlation, mutual-information and PCA search for QURs (static) | Rotation; latent; local score | **Moderate.** A rotating extension is easy for them. |
| **Papigkiotis, Vardakas (Likas), Stergioulas 2023–2025** | Three ML-QUR papers on RNS with 70 CompOSE EOSs, including hybrid and hyperonic, plus SHAP; the RNS author is in the group | Per-EOS latent; automated search; EOS-held-out tests (they split stars, not EOSs) | **Moderate.** "Discovery" is a natural next step for them. |
| **Hu, Gao & Shao 2026** | The criterion, analytically | ML; rotation; search | **Low–moderate.** A rotating or learned extension would overlap item 2. |
| **Musolino, Ecker, Rezzolla 2023** (and Rezzolla & Ecker 2025) | Baseline relations and a > 10⁶-EOS rotating data set | ML; systematic search | **Moderate** for new rotating relations on the same kind of ensemble; **low** for the method. |
| **Di Clemente, Scialpi, Bejger 2025**; Ferreira & Bejger 2025; Bejger 2025 (PySR) | Physics-informed autoencoder vocabulary, VAEs, symbolic regression | Rotation; unsupervised latent; discovery (their QUR is a loss term) | **Low–moderate.** The "scooped a bit" feeling is about framing ("interpretable latent of NS physics"), not method. |
| **Liu, Wang & Zhu 2026; Ray 2026** | Fast RNS emulators and neural-operator solvers | Latent; universality | **Low**; complementary (an EOS → z head). |

**Practical consequence.** Krüger's group is the most likely to publish "automated rotating QURs" first, by a different route. The defensible contribution is the method plus its validation: a latent-based, reparametrisation-invariant score that ranks known positives above known negatives, agrees with model-free measures, and localises breaking. Rotating relations found with it and confirmed directly on RNS data would be the results. A short methods paper with the known-positive/negative controls would establish priority for the idea.

### 3.5 Baselines a referee will expect

1. **Direct universality on the data.**
   - For every candidate relation, report the max and RMS relative deviation from a best closed-form fit over all EOSs, with and without cuts, as BR16, Musolino et al. and Krüger & Celato do.
   - Do it on held-out and out-of-family EOSs: the classic RNS tables and, ideally, CompOSE hybrid and hyperonic EOSs, the set Papigkiotis et al. used.
   - The large-ensemble assessments of Legred et al. (2024) and Suleiman & Read (2024) show how such checks are reported.
2. **A model-free normal distance between EOS surfaces.**
   - The frames share a grid, so each Σ_z is a mesh. For EOS pairs, or each EOS against the population median surface, measure the point-to-surface distance in the chosen observable metric.
   - This is the finite, network-free version of the score, and it is reparametrisation-invariant. The plan's per-pixel spread is not: it calls I-Q non-universal for the same reason a raw ‖∂f/∂z‖ would.
   - **The most important control.** The latent score must agree with it (rank correlation across all candidate subsets), and then show what it adds.
3. **Search baselines from the literature, run on the same frames.**
   - Predictive regression: y_k = F(rest) with an MLP or gradient boosting, trained on training EOSs and scored on held-out-EOS residuals. This is the Papigkiotis et al. approach and the simplest form of Krüger & Völkel's ranking.
   - Manoharan & Kokkotas-style distance correlation and mutual information for pairs on 1-D slices.
   - They must give the same top candidates, or the difference must be explained.
4. **Ablations of the latent model.**
   - PCA-k (a linear decoder) and the "physics latent" z = (C_TOV, M_TOV, R_1.4, …) through the same decoder, scored the same way.
   - dim(z) ∈ {4, 8, 16} and 3 seeds. The rankings must be stable: compare them by rank correlation, and compare codes by CKA, not raw z.
5. **The published relations of §2 evaluated on the same frames**, as the reference for every new candidate.

### 3.6 Suggested validations

1. **The central claim, tested directly.** Recompute the score after resampling the frames to (x, η) or (M/M_TOV, η) (`DATASET.md` stores η). The ranking must not change, while a raw ‖∂f/∂z‖ ranking will.
2. **Synthetic ground truth.**
   - Extend `src/data/synthetic.py` with a relation that is universal only in a combination of channels: each channel depends on z, but the triple lies on a shared surface.
   - Add a near-miss: the same relation, but the surface shifts with z by a known small amount.
   - The score must find the first, measure the second's shift, and the raw-‖∂f/∂z‖ score must fail on both.
3. **Reproduce Hu, Gao & Shao.** On the static row, the score for {Ī, C} should reproduce their linear-deviation picture. This also ties the method to the closest precedent.
4. **Known positives and negatives (plan, Phase 7.2).**
   - Positives: M_crit/M_TOV against j/j_Kep on the critical line (1-D, so pairs are legitimate there); R_p/R_e against j/j_Kep on the critical line; the Krüger–Celato normalised quantities against Ω/Ω_K.
   - Negatives: static M/M_TOV against R/R_TOV; once Q̄ exists, {Ī, Q̄, f} with f in Hz (negative, Doneva) against {Ī, Q̄, χ} (positive, Chakrabarti/PA14). That pair is the cleanest possible test of the method. ({Ī, Q̄, MΩ} is not a negative: MΩ = χ/Ī makes it the same surface as the positive.)
5. **Dimension and conditioning checks.** Report the codimension k − r and the smallest singular value of [∂ₓf, ∂ᵤf] for every scored subset. Exclude subsets with codimension 0, and regions near rank deficiency.
6. **Breaking.** Hybrid or twin-star EOSs as a known breaking case: Bozzola et al. (2019) give ℛ = 1.15–1.31, and Demircik et al. (2021) give 1.227. The score should flag them and localise the breaking at high x near the critical line. *Decision 2026-11-09: no dedicated twin-star family. Twin stars are strongly disfavoured by ab-initio constraints plus observations (Blomqvist, Ecker, Gorda & Vuorinen, arXiv:2512.19477, PRD 113, L111504 (2026)); only the branch-switch EOSs that the samplers produce anyway are checked (PHASE7 §21.4).*
7. **No model in the loop for any claim** (plan, Phase 7.5). Every candidate is confirmed directly on RNS data, including the classic EOSs, before it is reported.

---

## 4. Open questions and suggested reading order

### 4.1 Open questions

1. **Which metric in observable space?** The score depends on how observables are scaled. The literature quotes QURs as the relative error in one variable predicted from the others, so use log-observables and measure the normal displacement along the dependent variable. This choice can change the ranking and should be fixed before the search, not after.
2. **EOS-dependent boundaries.** A surface can be shared while its edges are not: the Kepler edge, the critical line and the ends of the x range. R = M_crit(j_Kep)/M_TOV and χ_Kep ≈ 0.7 are *boundary* relations. They need their own 1-D score along the boundary curves, which the interior projection does not provide.
3. **The quadrupole.** Until Φ₂ is extracted from the converged potentials and corrected à la Pappas & Apostolatos (2012), the I-Q positives and the Doneva/Chakrabarti test are blocked (`VERIFICATION.md` §4). For Phase 7 this is the most valuable data fix.
4. **Population dependence.** "Universal" means "insensitive over this EOS population" (Godzieba et al. 2021; Krüger & Celato 2025, who cap each parametrisation to avoid bias; the cuts in Musolino et al. 2023). The 1000 `EOS/106` tables are one piecewise-c_s² parametrisation. A second family (CompOSE tables as in Papigkiotis et al., or spectral/piecewise-polytrope EOSs) is needed before claiming anything new.
5. **Which region counts?** Should the score cover only stable stars (below the critical line), or also the unstable branch the frames contain (x up to 1.3)? Published relations mostly use stable models.
6. **How many latent dimensions matter at the QUR level?** The capacity sweep needs z = 16 for nMSE 5 × 10⁻⁷, but at 1 % precision the effective dimension may be 2–3 (Ross, Zhao & Reddy 2026 find two supervised observables plus one free variable for Skyrme EOSs). Report the spectrum of the projected Fisher matrix, not just its trace.
7. **The slow-rotation gap.** Rotating nodes start at u = 0.2 (`GRID.md`), so the u → 0 limit, where I-Love-Q lives, is extrapolated by the decoder. Hartle–Thorne data for 0 < u < 0.2 would close the gap.
8. **Local against global.** The score is infinitesimal in z. Two EOSs can be far apart in z while each local derivative is small. Finite surface distances between actual EOSs (§3.5, baseline 2) are the global check.
9. **Phase transitions and twins** break the assumption that every EOS fills the same (x, u) rectangle with one connected stable region (Bejger et al. 2017; Bozzola et al. 2019). Decide early whether such EOSs are in-distribution tests or out-of-family probes.

### 4.2 Suggested reading order

1. **Yagi & Yunes 2017** (arXiv:1608.02582): the review. Skim the static relations, then read the sections on rapid rotation and on why universality emerges.
2. **Breu & Rezzolla 2016** (arXiv:1601.06083), then **Musolino, Ecker & Rezzolla 2023** (arXiv:2307.03225), the baseline. Then **Krüger & Celato 2025** (arXiv:2509.11882), the closest data set.
3. **Doneva et al. 2014** (arXiv:1310.7436) with **Chakrabarti et al. 2014** (arXiv:1311.6509) and **Pappas & Apostolatos 2012/2014** (arXiv:1201.6067, 1311.5508): what is held fixed decides universality, plus the quadrupole correction the data need.
4. **Bozzola et al. 2019** (arXiv:1905.00028) and **Tan et al. 2022** (arXiv:2111.10260): how and where universality breaks.
5. The competitors: **Papigkiotis, Vardakas & Stergioulas 2025** (arXiv:2508.05850), **Krüger & Völkel 2026** (arXiv:2601.03945), **Di Clemente, Scialpi & Bejger 2025** (arXiv:2501.15222), **Liu, Wang & Zhu 2026** (arXiv:2604.05428).
6. The architecture: **DeepSDF** (arXiv:1901.05103), **Tancik et al. 2020** (arXiv:2006.10739), **FiLM** (arXiv:1709.07871), then **functa** (arXiv:2201.12204) and **DINo** (arXiv:2209.14855).
7. Interpreting z: **Locatello et al. 2019** (arXiv:1811.12359) and **Arvanitidis et al. 2018** (arXiv:1710.11379).
8. The theory behind the score: **Constantine et al. 2014** (arXiv:1304.2070), **Machta et al. 2013** (arXiv:1303.6738), and for the Jacobian-orthogonality analogues **Forestano et al. 2023** (arXiv:2301.05638) and **LieGG** (arXiv:2210.04345).
