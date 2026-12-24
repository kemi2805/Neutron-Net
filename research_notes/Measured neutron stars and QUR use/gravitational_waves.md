# Neutron stars measured with gravitational waves (status 24 December 2026)

## 1. Events with at least one likely neutron star: masses, spins, tidal deformability, radii

### Takeaway
Only GW170817 constrains the tidal deformability from both sides and therefore gives a radius; GW190425 gives upper limits, and no neutron star-black hole (NSBH) event constrains Lambda or the neutron-star spin. The LVK catalogues for O4b and O4c (GWTC-5.0, GWTC-6.0) add no significant new neutron-star event, so the list of confident events still ends with GW230518 and GW230529 (O4a).

### Cited Findings

**Catalogue status**
- GWTC-6.0 (submitted 15 December 2026) covers O4c, 28 January to 18 November 2025: 100 new candidates with p_astro >= 0.5 and 490 in total. No new BNS or NSBH candidate in O4c passes the offline threshold FAR < 1/yr. The marginal NSBH candidate GW250206_212530 is analysed separately. [GWTC-6.0, arXiv:2612.23563](https://arxiv.org/abs/2612.23563)
- The LIGO science summary states that O4c brought no new events involving neutron stars. This is only an apparent conflict with GW250206_212530, which is a marginal candidate. [LIGO science summary](https://ligo.org/science-summaries/o4c_catalog_omnibus/)
- GWTC-5.0 (O4b, 10 April 2024 to 28 January 2025) finds no probable new BNS or NSBH candidate; all 104 candidates with parameter estimation are consistent with BBHs. [GWTC-5.0, arXiv:2605.27225](https://arxiv.org/abs/2605.27225)
- GWTC-4.0 (O4a) adds two NSBH events, GW230518_125908 and GW230529_181500, and no BNS (abstract and GWOSC pages read, not the full text). [GWTC-4.0, arXiv:2508.18082](https://arxiv.org/abs/2508.18082)
- The GWTC-6.0 population set (FAR < 1/yr) holds 2 most likely BNSs and 3 most likely NSBHs. Merger rates are 3.9-107.7 (BNS) and 5.0-31.8 (NSBH) Gpc^-3 yr^-1 (90%). [GWTC-6.0 populations, arXiv:2612.23189](https://arxiv.org/abs/2612.23189)

**Confident events** (90% credible; masses in Msun)

| Event | Prior on NS spin | m1 | m2 | chi_eff | Component spin | Tides | Source |
|---|---|---|---|---|---|---|---|
| GW170817 (BNS) | chi <= 0.05 | 1.36-1.60 | 1.16-1.36 | 0.00 +0.02 -0.01 | chi_1, chi_2 in (0.00, 0.04), prior-limited | Lambda-tilde = 300 +500 -190 (symmetric), 300 +420 -230 (HPD) | [arXiv:1805.11579](https://arxiv.org/abs/1805.11579) |
| GW170817 | chi <= 0.89 | 1.36-1.89 | 1.00-1.36 | 0.02 +0.08 -0.02 | chi_1 <= 0.50, chi_2 <= 0.61 | Lambda-tilde in (0, 630) | [arXiv:1805.11579](https://arxiv.org/abs/1805.11579) |
| GW190425 (BNS) | chi < 0.05 | 1.60-1.87 | 1.46-1.69 | 0.012 +0.01 -0.01 | not measured | Lambda-tilde <= 600 | [arXiv:2001.01761](https://arxiv.org/abs/2001.01761) |
| GW190425 | chi < 0.89 | 1.61-2.52 | 1.12-1.68 | 0.058 +0.11 -0.05 | not measured | Lambda-tilde <= 1100 | [arXiv:2001.01761](https://arxiv.org/abs/2001.01761) |
| GW200105 (NSBH) | chi_2 < 0.05 | 8.9 +1.1 -1.3 | 1.9 +0.2 -0.2 | -0.01 +0.08 -0.12 | chi_2 unconstrained | Lambda_2 unconstrained | [arXiv:2106.15163](https://arxiv.org/abs/2106.15163) |
| GW200105 | chi_2 < 0.99 | 8.9 +1.2 -1.5 | 1.9 +0.3 -0.2 | -0.01 +0.11 -0.15 | chi_2 unconstrained | Lambda_2 unconstrained | [arXiv:2106.15163](https://arxiv.org/abs/2106.15163) |
| GW200115 (NSBH) | chi_2 < 0.05 | 5.9 +1.4 -2.1 | 1.4 +0.6 -0.2 | -0.14 +0.17 -0.34 | chi_2 unconstrained | Lambda_2 unconstrained | [arXiv:2106.15163](https://arxiv.org/abs/2106.15163) |
| GW200115 | chi_2 < 0.99 | 5.7 +1.8 -2.1 | 1.5 +0.7 -0.3 | -0.19 +0.23 -0.35 | chi_2 unconstrained | Lambda_2 unconstrained | [arXiv:2106.15163](https://arxiv.org/abs/2106.15163) |
| GW230529 (NSBH) | chi_2 < 0.99 | 3.6 +0.8 -1.2 | 1.4 +0.6 -0.2 | -0.10 +0.12 -0.17 | chi_2z = -0.03 +0.43 -0.52 | Lambda_2 unconstrained; Lambda_1 <= 1462 (with chi_2 < 0.05) | [arXiv:2404.04248](https://arxiv.org/abs/2404.04248) |
| GW230518 (NSBH) | default set | 8.17 +0.84 -0.92 | 1.45 +0.13 -0.10 | -0.01 +0.09 -0.11 | not listed | not listed | [GWOSC](https://gwosc.org/eventapi/html/GWTC-4.0/GW230518_125908/v1/) |

- For the two BNSs the papers give one-sided mass ranges bounded by the equal-mass line, not medians. Catalogue medians exist: GW170817 1.46 +0.12 -0.10 and 1.27 +/- 0.09 [GWOSC GWTC-1](https://gwosc.org/eventapi/html/GWTC-1-confident/GW170817/v3/); GW190425 2.1 +0.5 -0.4 and 1.3 +0.3 -0.2 [GWOSC GWTC-2.1](https://gwosc.org/eventapi/html/GWTC-2.1-confident/GW190425/v3/).
- GW200105 is on the marginal list of GWTC-3 with p_astro = 0.36. [GWTC-3, arXiv:2111.03606](https://arxiv.org/abs/2111.03606)
- Conflict on GW200105: with an eccentric, precessing model the masses become 11.5 +0.6 -1.6 and 1.5 +0.2 -0.1 Msun, with e(20 Hz) = 0.145 +0.007 -0.063. The neutron-star mass drops from 1.9 to 1.5 Msun. [Morras, Pratten & Schmidt, arXiv:2503.15393](https://arxiv.org/abs/2503.15393)
- For GW230529 the secondary is a neutron star with 96.1% probability, the primary with 2.9% (8.8% with a population prior). Only one detector observed it. [arXiv:2404.04248](https://arxiv.org/abs/2404.04248)

**Uncertain or marginal cases** (90%)

| Event | m1 | m2 | chi_eff | Why uncertain | Source |
|---|---|---|---|---|---|
| GW190814 | 23.2 +1.1 -1.0 | 2.59 +0.08 -0.09 | -0.002 +0.060 -0.061 | heaviest NS or lightest BH; chi_2 and Lambda_2 uninformative | [arXiv:2006.12611](https://arxiv.org/abs/2006.12611) |
| GW190917_114630 | 9.7 +3.4 -3.9 | 2.1 +1.1 -0.4 | -0.08 +0.21 -0.43 | FAR 0.66/yr; found by a BBH search | [arXiv:2108.01045](https://arxiv.org/abs/2108.01045) |
| GW190426_152155 | 5.7 +3.9 -2.3 | 1.5 +0.8 -0.5 | -0.03 +0.32 -0.30 | FAR 1.44/yr; demoted in GWTC-2.1 (p_NSBH = 0.14) | [GWOSC GWTC-2](https://gwosc.org/eventapi/html/GWTC-2/GW190426_152155/v1/) |
| GW191219_163120 | 31.1 +2.2 -2.8 | 1.17 +0.07 -0.06 | 0.00 +0.07 -0.09 | FAR 4.0/yr; p_astro = 0.82 with large systematics | [arXiv:2111.03606](https://arxiv.org/abs/2111.03606) |
| GW200210_092254 | 24.1 +7.5 -4.6 | 2.83 +0.47 -0.42 | 0.02 +0.22 -0.21 | NSBH or low-mass BBH; p_astro = 0.54 | [arXiv:2111.03606](https://arxiv.org/abs/2111.03606) |
| GW250206_212530 | 3.06 +1.16 -0.83 | 1.50 +0.47 -0.35 | -0.09 +0.19 -0.10 | online FAR 0.04/yr, offline 2.7/yr; p_astro = 0.75; P(m1 is NS) about 10% | [arXiv:2612.23563](https://arxiv.org/abs/2612.23563), [GWOSC](https://gwosc.org/eventapi/html/GWTC-6.0/GW250206_212530/v1/) |

- GW231109_235456 is a sub-threshold BNS candidate found by an independent group in public O4a data. Its FAR is 1 per 60 yr, or about 1 per 12 yr with trials. Low-spin masses are 1.40-1.65 and 1.27-1.49 Msun, with the combined tidal parameter anywhere in 0-2700. [Niu et al., arXiv:2509.09741](https://arxiv.org/abs/2509.09741)
- GW230920_064709 is a near-threshold candidate with chirp mass 3.88 +0.15 -0.21 Msun and m2 in 1.7-2.8 Msun. [Williams & Williams, arXiv:2611.16985](https://arxiv.org/abs/2611.16985)
- S250818k was a low-latency alert with 71% terrestrial and 29% BNS probability, chirp mass most likely in 0.1-0.87 Msun, and FAR of about 1 per 5 months. [GCN 41437](https://gcn.nasa.gov/circulars/41437)
- S251112cm was a sub-solar-mass alert: P(component < 1 Msun) > 99%, P(a component in 1-3 Msun) = 8%, FAR updated to about 1 per 4 yr. [GCN 42650](https://gcn.nasa.gov/circulars/42650), [GCN 42690](https://gcn.nasa.gov/circulars/42690)
- The O4a sub-solar search found no significant candidate (abstract only). [LVK, arXiv:2605.05444](https://arxiv.org/abs/2605.05444)

**Radii and multimessenger results for GW170817** (90%)

| R (km) | Quantity | Method | Source |
|---|---|---|---|
| 10.8 +2.0 -1.7; 10.7 +2.1 -1.5 | R1; R2 | QURs (binary Love + Lambda-C) | [arXiv:1805.11581](https://arxiv.org/abs/1805.11581) |
| 11.9 +/- 1.4 | R1 = R2 | spectral EOS, M_TOV > 1.97 Msun | [arXiv:1805.11581](https://arxiv.org/abs/1805.11581) |
| 10.7 +2.1 -1.6 (+/- 0.2 syst.) | common R | Lambda-tilde scaling relation | [De et al., arXiv:1804.08583](https://arxiv.org/abs/1804.08583) |
| 12.2 +1.0 -0.8 (+/- 0.2 syst.) | R_1.4 | GW + kilonova disk mass (abstract only) | [Radice & Dai, arXiv:1810.12917](https://arxiv.org/abs/1810.12917) |
| > 10.68 +0.15 -0.04 | R_1.6 | no prompt collapse (abstract only) | [Bauswein et al., arXiv:1710.06843](https://arxiv.org/abs/1710.06843) |
| 11.75 +0.86 -0.81 | R_1.4 | chiral EFT + GW + kilonova + NICER | [Dietrich et al., arXiv:2002.11355](https://arxiv.org/abs/2002.11355) |
| 11.98 +0.35 -0.40 | R_1.4 | GW + kilonova + GRB, joint fit | [Pang et al., arXiv:2205.08513](https://arxiv.org/abs/2205.08513) |
| 12.19 +0.71 -0.63 | R_1.4 | GW + kilonova + GRB, broader EOS prior | [Koehn et al., arXiv:2402.04172](https://arxiv.org/abs/2402.04172) |

- For GW190425 the EOS-insensitive relations give only rough upper limits: R < 15 km (low spin) and R < 16 km (high spin). [arXiv:2001.01761](https://arxiv.org/abs/2001.01761)

### Inferences
- No gravitational-wave event measures a neutron-star spin. The GW170817 limits are the prior (low-spin case) or chi up to 0.5-0.6 (high-spin case). A relation that needs chi must take it from radio timing or marginalise over a prior.
- GW170817 is the only event worth feeding through a tidal QUR now. GW190425 can serve as a one-sided consistency check.
- The GW200105 shift shows that waveform assumptions can move a neutron-star mass by more than its quoted error.

### Gaps
- The full text of GWTC-4.0 was not opened (no HTML version; PDF above the fetch limit). GW230518 values come from GWOSC, which lists no Lambda.
- Two extra candidates of an independent O3a search on GWOSC (GW190920_113516, GW190704_104834) have secondaries near 3 Msun with very wide errors. Their papers were not opened, so they are not in the table.
- No LVK paper on S251112cm was found. The classification of the transient near S250818k as a supernova was seen in search snippets only.

## 2. Radii, moments of inertia, quadrupoles and spins from Lambda with universal relations

### Takeaway
The standard chain is Lambda_1.4 to Lambda(M) by binary Love, then to I by I-Love and to R by Lambda-C or I-C. Relation errors (0.6% for I-Love, 3% for I-C, up to 6.5% for Lambda-C) are far below the error of GW170817's Lambda, except for binary Love at high mass (about 50%). No published measurement of a neutron star's spin-induced quadrupole was found; Q enters only as an assumed function of Lambda.

### Cited Findings

| Relation | Quoted error and treatment | Used for | Source |
|---|---|---|---|
| Binary Love Lambda_a(Lambda_s, q) | intrinsic error marginalised as a function of Lambda_s and q | Lambda_1, Lambda_2 of GW170817 | [arXiv:1805.11581](https://arxiv.org/abs/1805.11581) |
| Lambda-C | max. 6.5%; Gaussian with sigma = (6.5/3)%; not established for Lambda < 20 | R1, R2 | [arXiv:1805.11581](https://arxiv.org/abs/1805.11581) |
| Lambda-Q | assumed in the waveform; no relation error given in the passage read | spin-induced quadrupole phase | [arXiv:1805.11579](https://arxiv.org/abs/1805.11579) |
| Lambda_1 = q^6 Lambda_2 and Lambda-tilde = a'(R c^2 / G Mchirp)^6 | a' = 0.0042 +/- 0.0004 | common radius | [arXiv:1804.08583](https://arxiv.org/abs/1804.08583) |
| log Lambda_star = a0 + a1 log Lambda_1.4 (1.338 Msun) | <= 3% over 53 EOSs | PSR J0737-3039A | [arXiv:1807.04727](https://arxiv.org/abs/1807.04727) |
| I-Love, quartic in log Lambda | <= 0.6%; 90% half-width of a Gaussian | I | [arXiv:1807.04727](https://arxiv.org/abs/1807.04727) |
| Lambda(M; Lambda_1.4) | about 1% near 1.4 Msun, about 50% at the high-mass edge (<= 1.93 Msun) | pulsars of any mass | [arXiv:1902.04557](https://arxiv.org/abs/1902.04557) |
| I-C | 3% (90% half-width) | R | [arXiv:1902.04557](https://arxiv.org/abs/1902.04557) |

- LVK result: Lambda_1.4 = 190 +390 -120 (90%), low-spin prior, one common EOS. [arXiv:1805.11581](https://arxiv.org/abs/1805.11581)
- PSR J0737-3039A from GW170817: I = 1.15 +0.38 -0.24 x 10^45 g cm^2, chi = 0.020 +0.007 -0.004 (90%); chi <= 0.034 without the low-spin assumption. [Landry & Kumar 2018, arXiv:1807.04727](https://arxiv.org/abs/1807.04727)
- Kumar & Landry apply the chain to 15 pulsars and find R_1.4 = 10.9 +1.9 -1.5 km. Double neutron stars have chi up to about 0.04 and the millisecond pulsars chi < 0.20 (90%). The fastest one listed, PSR J1909-3744, has chi = 0.147 +0.043 -0.031. All 15 are in the CSV. [arXiv:1902.04557](https://arxiv.org/abs/1902.04557)
- Restricting the EOS prior with GW170817 reduces the EOS scatter of the binary-Love, I-Love-Q and C-Love relations by more than 50% (abstract only). [Carson et al., arXiv:1903.03909](https://arxiv.org/abs/1903.03909)
- A 2025 study of Love-Q inference states that Q has not yet been measured directly. [Zheng et al., arXiv:2510.22137](https://arxiv.org/abs/2510.22137)

### Inferences
- With GW170817 alone, relations at the 0.01-1% level do not tighten R or I: the error on Lambda (+205%/-63%) dominates. The gain from better relations lies in high masses, where the published Lambda(M; Lambda_1.4) map loses accuracy, and in relations that include rotation.
- The published chain uses slow-rotation or non-rotating relations. For pulsars with chi of about 0.1-0.15, relations in (C, chi) or (C, sigma) can test how much that matters.
- Landry & Kumar print the rotation of J0737-3039A as 276.8 Hz, but the table of Kumar & Landry shows it is an angular frequency in rad/s. The CSV holds Omega/2pi = 44.05 Hz.

### Gaps
- The values in Kumar & Landry's tables rest on 2019 pulsar masses. Newer timing masses should replace them before reuse.
- No published chain was found that propagates GW170817's posterior through relations for rapidly rotating stars. This is absence in my searches, not proof.

## 3. Bounds on M_TOV from GW170817's remnant, GW190814 and later work

### Takeaway
The published upper limits from GW170817 lie between about 2.16 and 2.33 Msun and all assume that the remnant collapsed to a black hole. The tightest ones rest on the ratio M_max/M_TOV of maximally rotating to static stars, whose value rose from 1.20 to 1.255 when more than 10^6 EOSs were used.

### Cited Findings

| M_TOV (Msun) | Relation or method | Source |
|---|---|---|
| <= 2.17 (90%) | energy budget with rotating models for each EOS; no universal baryon-mass relation in the main analysis | [Margalit & Metzger 2017, arXiv:1710.05938](https://arxiv.org/abs/1710.05938) |
| 2.01 +/- 0.04 <= M_TOV <= 2.16 +0.17 -0.15 | M_max = (1.20 +0.02 -0.05) M_TOV; M_b/M_max = 1.171; collapse near mass shedding | [Rezzolla, Most & Weih 2018, arXiv:1711.00314](https://arxiv.org/abs/1711.00314) |
| <= 2.16 to 2.28 | 2.74/beta with beta = 1.27 (causal limit) to 1.2 (realistic EOSs) | [Ruiz, Shapiro & Tsokaros 2018, arXiv:1711.00473](https://arxiv.org/abs/1711.00473) |
| <= 2.3 | energy and angular-momentum conservation for individual EOSs; no universal ratio | [Shibata et al. 2019, arXiv:1905.03656](https://arxiv.org/abs/1905.03656) |
| 2.210 +0.116 -0.123 (2 sigma), limit about 2.33 | M_crit/M_TOV(j/j_Kep), M_b,max/M_max = 1.171 +/- 0.014, genetic algorithm | [Nathanail, Most & Rezzolla 2021, arXiv:2101.01735](https://arxiv.org/abs/2101.01735) |
| <= 2.24 +0.07 -0.11 | M_max/M_TOV = 1.255 +0.047 -0.040, > 10^6 EOSs with pQCD imposed | [Musolino, Ecker & Rezzolla, arXiv:2307.03225](https://arxiv.org/abs/2307.03225) |
| 2.20 +0.19 -0.16 or 2.04 +/- 0.06 | EOS set; collapse threshold M_TOV or Kepler limit (from the RNS code) | [Koehn et al. 2025, arXiv:2402.04172](https://arxiv.org/abs/2402.04172) |
| <= 2.3 | helium in AT2017gfo implies a remnant lifetime of 20-30 ms (abstract only) | [Sneppen et al., arXiv:2411.03427](https://arxiv.org/abs/2411.03427) |
| baryonic mass <= 3.05, or <= 2.67 if hypermassive | LVK model comparison (abstract only) | [arXiv:1908.01012](https://arxiv.org/abs/1908.01012) |

- GW190814: if the 2.59 Msun object was ever a uniformly rotating neutron star, then M_TOV > 2.08 +/- 0.04 Msun (from the lower mass bound 2.51) and its spin lay in 0.49 +0.08 -0.05 to 0.68 +0.11 -0.05. [Most et al. 2020, arXiv:2006.14601](https://arxiv.org/abs/2006.14601)
- The updated ratio shifts that spin range to 0.52-0.72. [arXiv:2307.03225](https://arxiv.org/abs/2307.03225)
- Musolino et al. find that the ratio is about 4% above the Breu-Rezzolla value 1.203 +/- 0.022, that it grows with the assumed lower bound on M_TOV, and that medians with and without pQCD differ by about 1% but are clearly separated. [arXiv:2307.03225](https://arxiv.org/abs/2307.03225)
- Nathanail et al. disfavour M_TOV above about 2.5 Msun, so the GW190814 secondary would have been a black hole at merger. [arXiv:2101.01735](https://arxiv.org/abs/2101.01735)
- Under the slow-rotation neutron-star hypothesis for GW190814, the LVK obtained R_1.4 = 12.9 +0.8 -0.7 km and Lambda_1.4 = 616 +273 -158. [arXiv:2006.12611](https://arxiv.org/abs/2006.12611)
- Population maximum mass of neutron stars in NSBHs: 2.10 +0.46 -0.12 Msun with GW200105 and 2.15 +0.47 -0.16 without. This is a population cut-off, not M_TOV. [Morras et al., arXiv:2603.22461](https://arxiv.org/abs/2603.22461)

### Inferences
- This is the most direct use for relations of rotating stars: the ratio M_max/M_TOV and M_crit(j/j_Kep) enter the result directly, and their dependence on the EOS family (about 4%) is comparable to the quoted error of the limit.
- Limits from different papers are not independent: they use the same event and mostly the same collapse assumption.

### Gaps
- Credible levels are not stated in the passages read for Rezzolla et al. and Musolino et al. (limits). The CSV leaves them empty.
- The alternative of a long-lived remnant, which would remove these upper limits, was seen only as a search snippet (arXiv:1711.01898).
- The journal reference of arXiv:2307.03225 was not confirmed.

## 4. Post-merger searches and continuous waves

### Takeaway
No post-merger signal and no continuous wave from a neutron star has been detected. The most stringent ellipticity limits for known pulsars are about 5 x 10^-9 (J0711-6830, O3) and 9 x 10^-9 (J0437-4715, O4a).

### Cited Findings
- GW170817, short and intermediate post-merger signals: 50% upper limits on the strain amplitude down to 2.1 x 10^-22 Hz^-1/2 (1-4 kHz), more than ten times above most models (abstract only). [arXiv:1710.09320](https://arxiv.org/abs/1710.09320)
- GW170817, long-lived remnant over 8.5 days: the search reaches less than 1 Mpc, against 40 Mpc for the source (abstract only). [arXiv:1810.02581](https://arxiv.org/abs/1810.02581)

| Pulsar | Spin (Hz) | h0 (95%) | Ellipticity | Q22 (kg m^2) | Ratio to spin-down limit | Source |
|---|---|---|---|---|---|---|
| J0711-6830 | 182.1 | 7.0e-27 | 5.3e-9 | 4.1e29 | 0.57 | [O2+O3, arXiv:2111.13106](https://arxiv.org/abs/2111.13106) |
| J0437-4715 | 173.69 | 7.2e-27 | 8.8e-9 | 6.8e29 | 0.90 | [O4a, arXiv:2501.01495](https://arxiv.org/abs/2501.01495) |
| J0537-6910 | 62.03 | 6.4e-27 | 2.0e-5 | 1.5e33 | 0.22 | [O4a, arXiv:2501.01495](https://arxiv.org/abs/2501.01495) |
| Crab | 29.95 | 1.1e-26 | 5.9e-6 | 4.6e32 | 0.0078 | [O4a, arXiv:2501.01495](https://arxiv.org/abs/2501.01495) |

- The O4a search covered 45 pulsars and beat the spin-down limit for 29 targets; O2+O3 covered 236 pulsars and 23 beat it. [arXiv:2501.01495](https://arxiv.org/abs/2501.01495), [arXiv:2111.13106](https://arxiv.org/abs/2111.13106)
- The O4a+O4b narrowband search of 34 pulsars found nothing; the Crab emits at most 0.04% of its spin-down power in continuous waves (abstract only). [doi:10.3847/1538-4357/ae77fc](https://doi.org/10.3847/1538-4357/ae77fc)
- An independent search for PSR J0435+3233 gives ellipticity < 1.6 x 10^-8 at an assumed 1.2 kpc (abstract only). [arXiv:2607.18219](https://arxiv.org/abs/2607.18219)

### Inferences
- These limits assume a fixed moment of inertia, 10^38 kg m^2. The direct observable is Q22, so I(M, R) from a QUR changes the ellipticity limits by the ratio of the moments of inertia.
- Q22 measures non-axisymmetric deformation. It is a different quantity from the rotational quadrupole in I-Love-Q and does not test a Love-Q or Q(C, chi) relation.

### Gaps
- No targeted known-pulsar paper for the whole of O4 was found.
- No O4 post-merger paper was found, which is consistent with the absence of a significant O4 BNS event.

## 5. Public posterior samples

### Takeaway
Posterior samples are public for all confident and uncertain catalogue events of section 1 (not checked for the sub-threshold candidates and alerts). For QUR work the key files are the GW170817 source-property samples (P1800061) and the GW170817 radius and Lambda samples (P1800115). No data file was downloaded.

### Cited Findings

| Data | Where |
|---|---|
| GW170817 source properties, low- and high-spin priors | [LIGO-P1800061](https://dcc.ligo.org/LIGO-P1800061/public) |
| GW170817 radii and tides: EOS-insensitive and parametrised EOS | [LIGO-P1800115](https://dcc.ligo.org/LIGO-P1800115/public) |
| GWTC-1 parameter estimation | [LIGO-P1800370](https://dcc.ligo.org/LIGO-P1800370/public) |
| GWTC-2, includes GW190426_152155 | [LIGO-P2000223](https://dcc.ligo.org/LIGO-P2000223/public) |
| GWTC-2.1: GW190425, GW190814, GW190917 | [Zenodo 6513631](https://doi.org/10.5281/zenodo.6513631) |
| GWTC-3: GW200105, GW200115, GW191219, GW200210 | [Zenodo 5546663](https://doi.org/10.5281/zenodo.5546663) |
| GWTC-4.1: GW230518, GW230529 | [Zenodo 20275769](https://doi.org/10.5281/zenodo.20275769) |
| GWTC-6.0: GW250206_212530 | [Zenodo 24406113](https://doi.org/10.5281/zenodo.24406113) |
| Event portal with all versions | [GWOSC](https://gwosc.org/eventapi/html/GWTC/) |

### Inferences
- The P1800115 samples already contain a QUR (binary Love and Lambda-C). To test a new QUR, start from P1800061 and apply the relation once, instead of applying it on top of P1800115.

### Gaps
- The links were read on GWOSC, DCC and article pages; file contents and formats were not inspected.

## 6. Next-generation detectors: spin, spin-induced quadrupole, Lambda

### Takeaway
Einstein Telescope (ET) and Cosmic Explorer (CE) should measure Lambda-tilde to below 10% for hundreds to thousands of BNSs per year and the radius to about 100-200 m. Spins of chi = 0.04-0.1 become measurable for nearby NSBHs, and Love-Q becomes testable with the loudest, fastest-spinning systems, so errors of the relations start to matter.

### Cited Findings
- **Radius:** one year of CE + ET detects more than about 3 x 10^5 BNSs. The 75 loudest constrain R to about 200 m over 1-1.97 Msun and about 75 m near 1.4-1.6 Msun (90%; abstract only). [Walker et al., arXiv:2401.02604](https://arxiv.org/abs/2401.02604)
- **Lambda:** ET in the triangular design measures Lambda-tilde to better than 10% for about 100 BNSs per year, and two L-shaped detectors for about 1000. [ET Blue Book, arXiv:2503.12263](https://arxiv.org/abs/2503.12263)
- **Radius from CE:** radii better than 1% with at least one next-generation detector; up to 10% of BNSs with a radius error below 100 m, using binary Love and C-Love. [Gupta et al., arXiv:2307.10421](https://arxiv.org/abs/2307.10421)
- **Spin:** NSBH mergers let CE and ET distinguish chi = 0.04 (0.1) from zero at 1 sigma within about 350 (1000) Mpc (abstract only). [Gupta, arXiv:2402.07075](https://arxiv.org/abs/2402.07075)
- **Quadrupole:** at design sensitivity, Advanced LIGO and Virgo could find Love-Q deviations only for highly spinning stars, while third-generation detectors can measure the relation (abstract only). [Samajdar & Dietrich, arXiv:2002.07918](https://arxiv.org/abs/2002.07918)
- **Love-Q from a population:** with the 20 loudest and fastest-spinning events of 1000 (SNR about 1500-2500; two CE + ET), a linear ln Lambda-ln Q relation describes the data sufficiently. [Zheng et al., arXiv:2510.22137](https://arxiv.org/abs/2510.22137)
- **Bias from QURs:** for chi = 0.15 at SNR of about 218, imposing the quadrupole QUR biases masses, spins and Lambda. Leaving the quadrupole coefficient free reduces this. Over a population the bias is negligible compared with waveform systematics. [Williams et al. 2026, arXiv:2602.14659](https://arxiv.org/abs/2602.14659)

### Inferences
- The published bias study supports the case for quadrupole relations that include rotation and carry an error budget per EOS family: single loud events with chi of about 0.15 are where the present relation fails first.
- The forecast that chi = 0.04 can be told from zero sits just at the largest chi values inferred for Galactic double neutron stars (section 2), so most BNS spins will stay hard to measure.

### Gaps
- No forecast of component-spin errors for typical BNSs (chi of about 0.01-0.03) in ET or CE was opened.
- A conference abstract quotes 200 and 900 Mpc instead of 350 and 1000 Mpc for the NSBH spin reach (snippet only).
- Forecasts depend on assumed merger rates. Several were made before the lower BNS rate of GWTC-6.0 (section 1), so detection counts may be too high.
