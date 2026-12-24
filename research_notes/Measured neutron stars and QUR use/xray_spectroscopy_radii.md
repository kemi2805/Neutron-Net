# Neutron-star radii from X-ray (and UV) spectroscopy, status December 2026

## Which stars have a spectroscopic radius, mass–radius or redshift constraint, and what are the values?

### Takeaway
The table `xray_spectroscopy_radii.csv` holds 131 rows for 72 stars. 57 of them have thermal-spectrum, burst or line constraints; the other 15 have only disc-reflection or QPO limits. Most central values published after 2016 lie between 10 and 13 km, but many single-star values move by 1–4 km when distance, composition or method is changed. The tightest quoted values are 4U 1702-429 (12.4 ± 0.4 km), 47 Tuc X7 (12.9 ± 0.4 km at 1.4 M☉) and PSR J0437-4715 (13.6 +0.9/−0.8 km).

### Cited Findings
Counts by method (stars, from the CSV; a star can appear under several methods):

| Method | Stars | Stars with a central R value |
|---|---|---|
| PRE bursts, touchdown | 10 | 9 |
| Burst cooling tail / direct atmosphere fit | 9 | 5 |
| Burst light-curve and recurrence models | 5 | 4 |
| Quiescent H/He atmosphere (LMXBs in quiescence) | 14 | 13 |
| CCO carbon atmosphere | 2 | 2 |
| Surface lines (redshift, gravity) | 4 | 2 |
| Nearby isolated neutron stars (XDINS) | 5 | 3 |
| Pulsars, thermal X-ray and far-UV | 14 | 9 (mostly blackbody emission radii) |
| Disc reflection (upper limit R ≤ R_in) | 22 | 0 |
| kHz QPO limit | 6 | 0 |

**PRE bursts, touchdown (68 %)**
- [Özel et al. 2016](https://arxiv.org/abs/1505.05155) is the reference set: 4U 1820-30 11.1 ± 1.8 km, SAX J1748.9-2021 11.7 ± 1.7, EXO 1745-248 10.5 ± 1.6, KS 1731-260 10.0 ± 2.2, 4U 1724-307 12.2 ± 1.4, 4U 1608-52 9.8 ± 1.8. No separate masses are quoted: each radius is marginalised over the observed mass distribution. It replaces the single-star papers of 2009–2013.
- Rapid Burster: M = 1.1 ± 0.3 M☉, R = 9.6 ± 1.5 km for 5.8–10 kpc ([Sala et al. 2012](https://arxiv.org/abs/1204.3627)).
- 4U 1746-37: M = 0.41 ± 0.14 M☉, R = 8.73 ± 1.54 km ([Li et al. 2015](https://arxiv.org/abs/1405.3438)). A 2026 re-analysis obtains 1.59 ± 0.69 M☉ and 13.0 ± 5.45 km if at least about 80 % of the burst flux is blocked ([Sung et al. 2026](https://arxiv.org/abs/2605.14264)).

**Burst cooling**
- 4U 1702-429: R = 12.4 ± 0.4 km, M = 1.9 ± 0.3 M☉ (68 %), 5.1–6.2 kpc, hydrogen fraction below 0.09 ([Nättilä et al. 2017](https://arxiv.org/abs/1709.09120)).
- 4U 1702-429, 4U 1724-307 and SAX J1810.8-2609 fitted together with one EoS: 11.9 +0.4/−0.6, 12.0 ± 0.5 and 12.0 +0.4/−0.5 km ([Nättilä et al. 2016](https://arxiv.org/abs/1509.06561)).
- SAX J1810.8-2609 with rapid rotation (532 Hz): 11.8 ± 0.5 km (inclination 60°) or 11.2 ± 0.5 km (0°) for the equivalent non-rotating star of 1.5 M☉ ([Suleimanov et al. 2020](https://arxiv.org/abs/2005.09759)).
- 4U 1820-30: 10–12 km if M < 1.7 M☉ ([Suleimanov et al. 2017](https://arxiv.org/abs/1708.09168)).
- New in 2026: 2S 0918-549, R = 9.7–11.9 km for 1–2 M☉ (99 %) ([Fan et al. 2026](https://arxiv.org/abs/2602.09400)); XTE J1810-189, where R is below 8 km, 7–13 km or above 14 km depending on composition ([Ban et al. 2026](https://arxiv.org/abs/2603.12962)).

**Burst models**
- GS 1826-24: R = 11.3 ± 1.3 km, z = 0.39 ± 0.07 ([Johnston et al. 2020](https://arxiv.org/abs/1909.07977)); an earlier analysis gives 1+z = 1.19–1.28 ([Zamfir et al. 2012](https://arxiv.org/abs/1111.0347)).
- SAX J1808.4-3658: 1.5 +0.6/−0.3 M☉, 11.8 +1.3/−0.9 km ([Goodwin et al. 2019](https://arxiv.org/abs/1907.00996)); updated to 1.8 +0.5/−0.4 M☉, 12.2 ± 1.2 km ([Galloway et al. 2026](https://arxiv.org/abs/2608.21196)).
- IGR J17498-2921: 2.1 +0.3/−0.5 M☉, 12.1 +1.1/−0.8 km; SRGA J144459.2-604207: 1.91 +0.41/−0.43 M☉, 11.8 +2.2/−1.9 km (both [Galloway et al. 2026](https://arxiv.org/abs/2608.21196)).

**Quiescent LMXBs**
- Six globular-cluster sources in [Özel et al. 2016](https://arxiv.org/abs/1505.05155) (68 %): M13 10.9 ± 2.3, M28 8.5 ± 1.3, M30 11.6 ± 2.1, ω Cen 9.4 ± 1.8, NGC 6304 10.7 ± 3.1, NGC 6397 9.2 ± 1.8 km.
- 47 Tuc X7 at 1.4 M☉: 11.1 +0.8/−0.7 km ([Bogdanov et al. 2016](https://arxiv.org/abs/1603.01630)), raised to 12.9 ± 0.4 km with ray tracing and new data ([Kazantsev et al. 2026](https://arxiv.org/abs/2605.28411)). X5: 9.6 +0.9/−1.1 km ([Bogdanov et al. 2016](https://arxiv.org/abs/1603.01630)).
- M13 at 1.4 M☉: 12.3 +1.9/−1.7 km with hydrogen, 15.3 +2.4/−2.2 km with helium ([Shaw et al. 2018](https://arxiv.org/abs/1803.00029)). M30: 7.9 +0.8/−1.2 km with hydrogen, 10.5 +2.9/−2.0 km with helium (90 %) ([Echiburú et al. 2020](https://arxiv.org/abs/2005.11345)).
- Joint fits: R(1.4 M☉) = 11.40–13.11 km (68 %) from eight sources ([Steiner et al. 2018](https://arxiv.org/abs/1709.05013)); 11.1 ± 0.4 km for a common radius and about 12 km with a nuclear EoS from seven sources ([Baillot d'Etivaux et al. 2019](https://arxiv.org/abs/1905.01081)); 9.1 +1.3/−1.5 km (90 %) from five sources in the older work ([Guillot et al. 2013](https://arxiv.org/abs/1302.0023)).
- EXO 0748-676 (field source, 552 Hz): 1.77 +0.17/−0.22 M☉, 12.6 +0.6/−0.7 km at 7.1 kpc, but 10.7 km at 5.9 kpc and 14.6 km at 8.3 kpc ([Wang et al. 2026](https://arxiv.org/abs/2606.23466)).

**Isolated stars**
- HESS J1731-347: 0.77 +0.20/−0.17 M☉, 10.4 +0.86/−0.78 km ([Doroshenko et al. 2022](https://doi.org/10.1038/s41550-022-01800-1), read as the [preprint](https://www.researchsquare.com/article/rs-1509469/v1)). The same star gave 1.55 +0.28/−0.24 M☉ and 12.4 +0.9/−2.2 km for 3.2 kpc ([Klochkov et al. 2015](https://arxiv.org/abs/1410.1055)).
- Cas A: 1.55 ± 0.25 M☉, 13.5 ± 1.5 km ([Shternin et al. 2023](https://arxiv.org/abs/2211.02526)).
- Puppis A (RX J0822.0-4300): z = 0.29 ± 0.02 and log g = 14.4 ± 0.3 from oxygen and neon lines, weighted average 1.19 M☉ and 8.8 km ([Groger et al. 2026](https://arxiv.org/abs/2603.14146)).
- XDINS: RX J0720.4-3125 z = 0.205 +0.006/−0.003 ([Hambaryan et al. 2017](https://arxiv.org/abs/1702.07635)); RBS 1223 z = 0.16 +0.03/−0.01 ([Hambaryan et al. 2011](https://arxiv.org/abs/1108.3897)); RX J1856.5-3754 R = 12.1 +1.3/−1.6 km, M = 1.48 +0.16/−0.19 M☉ (quoted in [Potekhin et al. 2020](https://arxiv.org/abs/2006.15004)).
- PSR J0437-4715, far-UV and soft X-ray: 13.6 +0.9/−0.8 km (68 %) with the radio mass 1.44 ± 0.07 M☉ ([González-Caniulef et al. 2019](https://arxiv.org/abs/1904.12114)).
- PSR J2124-3358 and PSR B0950+08 give temperatures for an assumed radius, not radii ([Rangelov et al. 2017](https://arxiv.org/abs/1701.00002); [Pavlov et al. 2017](https://arxiv.org/abs/1710.06448)).

**Reflection and QPO limits (only upper limits)**
- Tightest: 4U 1636-536 R_in = 10.8 ± 0.6 km for spin parameter 0.3, or 12.4 ± 0.4 km for 0 ([Ludlam et al. 2017](https://arxiv.org/abs/1701.01774)); 4U 1543-624 R ≤ 12.1 km ([Ludlam et al. 2021](https://arxiv.org/abs/2012.10461)); GX 3+1 R ≤ 13.5 km ([Mondal et al. 2019](https://arxiv.org/abs/1902.02190)); Serpens X-1 R_in = 13.6 ± 1.2 km with XRISM ([Hall et al. 2026](https://arxiv.org/abs/2609.08904)). All for 1.4 M☉.
- 4U 0614+09: QPO above 1267 Hz (3σ), hence M < 2.1 M☉ ([van Doesburgh et al. 2018](https://arxiv.org/abs/1805.11361)).

### Inferences
- Independent single-star values with a central M and R, a known spin above 300 Hz and no strong prior from other stars are few: 4U 1702-429 (329 Hz), EXO 0748-676 (552 Hz) and a very broad fit for Aql X-1 (550 Hz, [Marino et al. 2018](https://arxiv.org/abs/1806.04557)). SAX J1810.8-2609 (532 Hz), 4U 1608-52 (620 Hz), KS 1731-260 (524 Hz) and SAX J1748.9-2021 (410 Hz) have a radius at an assumed or marginalised mass.
- The three accreting millisecond pulsars with burst-model radii should not be treated as independent data: for SAX J1808.4-3658 and IGR J17498-2921 the M–R prior is the qLMXB posterior of Steiner et al. 2018, and for SRGA J144459.2-604207 the authors call the constraint weak ([Galloway et al. 2026](https://arxiv.org/abs/2608.21196)).
- Emission radii of ordinary pulsars and XDINS from blackbody fits are not stellar radii. They are in the CSV for completeness only.

### Gaps
- 34 rows rest on an abstract and 15 on a compilation (column `source_checked`). For the abstract-only rows the rotation treatment was not checked.
- Kim et al. 2021 and van Doesburgh et al. 2018 show per-source radii only in figures or per EoS; no numbers were extracted. Servillat et al. 2012 (M28) gives contours only.
- Some credible levels were not stated in the text read; the field is then empty.
- The search was broad but cannot prove completeness, especially for reflection limits, where many sources have several papers. Unlisted neighbours: Vela Jr, 1WGA J1713.4-3949, CXOU J160103.1-513353, Kes 79 and new eROSITA sources have thermal fits with fixed or poorly constrained radii.

## What are the main systematics, and which results are disputed or superseded?

### Takeaway
Distance and atmosphere composition dominate; each can shift R by several km. The low mass of HESS J1731-347, the z = 0.35 redshift of EXO 0748-676, the 1E 1207.4-5209 line redshift and the 2025 redshift of 4U 1820-30 should not be used as firm data.

### Cited Findings
- **Distance.** EXO 0748-676: R changes from 10.7 to 14.6 km for 5.9 to 8.3 kpc ([Wang et al. 2026](https://arxiv.org/abs/2606.23466)). HESS J1731-347: 12.4 km and 1.55 M☉ at 3.2 kpc, 15.7 km and 2.19 M☉ at 4.5 kpc ([Klochkov et al. 2015](https://arxiv.org/abs/1410.1055)).
- **Composition.** Helium instead of hydrogen raises qLMXB radii by about 20–50 % ([Steiner et al. 2018](https://arxiv.org/abs/1709.05013)); 47 Tuc X7 goes from 11.1 to 14.7 km ([Bogdanov et al. 2016](https://arxiv.org/abs/1603.01630)). NGC 6397: the companion lacks hydrogen, so helium is preferred ([Heinke et al. 2014](https://arxiv.org/abs/1406.1497)).
- **Pile-up.** Uncorrected pile-up explains part of the very small NGC 6397 radius ([Baillot d'Etivaux et al. 2019](https://arxiv.org/abs/1905.01081)).
- **Hot spots (anisotropic emission).** Undetected spots can bias qLMXB radii low by up to 28 % (47 Tuc X5, X7) and 10 % (Cen X-4) ([Elshamouty et al. 2016](https://arxiv.org/abs/1605.09400)).
- **Touchdown assumption.** Özel et al. set the photosphere equal to the stellar surface at touchdown. Steiner et al. find this strongly disfavoured ([2010](https://arxiv.org/abs/1005.0811)), and Kim et al. find that the posterior prefers a larger photosphere in all six sources, with R most likely below 12.5 km ([2021](https://arxiv.org/abs/2104.00263)). Özel et al. reply that this would need colour corrections of 3 or more ([2016](https://arxiv.org/abs/1505.05155)).
- **Which bursts.** For 4U 1608-52 the cooling-tail method gives R > 13 km from hard-state bursts ([Poutanen et al. 2014](https://arxiv.org/abs/1405.2663)), against 9.8 ± 1.8 km from touchdown ([Özel et al. 2016](https://arxiv.org/abs/1505.05155)). Özel et al. criticise the burst selection of the former; the disagreement is open.
- **Flux calibration.** XMM-Newton EPIC-pn fluxes are 14.0 ± 0.3 % lower than RXTE/PCA ([Güver et al. 2016](https://arxiv.org/abs/1501.05330)).
- **HESS J1731-347, disputed.** The longest XMM-Newton observation, not used by Doroshenko et al., is inconsistent with a uniform carbon atmosphere at 3.2 kpc for 0.6–2.0 M☉; at 2.5 kpc and 0.77 M☉ the fit probability is 0.03. At 3.2 kpc a 1.4 M☉ star is within 1σ ([Alford & Halpern 2023](https://arxiv.org/abs/2302.05893)). Carbon fits also describe pulsed CCOs that clearly have hot spots, so a good fit is weak evidence.
- **EXO 0748-676 redshift, refuted.** z = 0.35 was not seen again in a 600 ks observation ([Cottam et al. 2008](https://arxiv.org/abs/0709.4062)), and the 552 Hz spin does not fit the narrow lines ([Galloway et al. 2010](https://arxiv.org/abs/0910.5546); [Lin et al. 2010](https://arxiv.org/abs/1007.1451)). The M = 2.1 M☉, R = 13.8 km of [Özel 2006](https://arxiv.org/abs/astro-ph/0605106) falls with it.
- **4U 1820-30 redshift, disputed.** A 3.8 keV line read as 1+z = 1.72 gives R/M = 4.46 ± 0.13 km/M☉ ([Iaria et al. 2025](https://arxiv.org/abs/2511.20499)); this is in tension with touchdown values and most EoSs ([de Avellar et al. 2026](https://arxiv.org/abs/2606.02828)). Other burst lines of this source are explained by winds ([Yu et al. 2025](https://arxiv.org/abs/2503.07987)).
- **1E 1207.4-5209, superseded.** z = 0.12–0.23 from atomic lines ([Sanwal et al. 2002](https://arxiv.org/abs/astro-ph/0206195)); the lines are now read as electron-cyclotron features ([Leon et al. 2026](https://arxiv.org/abs/2611.17430)).
- **GS 1826-24, conflicting numbers.** [Xie & Li 2024](https://arxiv.org/abs/2404.01989) state a compactness of 0.183–0.259 in the PDF, but the arXiv listing shows 0.244–0.342. Their input, Zhou et al. 2023, stresses the model dependence ([Nature Physics](https://doi.org/10.1038/s41567-023-02034-2)).
- **47 Tuc X7, moved.** 11.1 km (2016) against 12.9 km (2026) for the same star; with the 2016 data set the new pipeline returns 9.9–11.6 km (68 %), so the shift comes mainly from the added data, calibration and models, not from rotation ([Kazantsev et al. 2026](https://arxiv.org/abs/2605.28411)).
- **PSR J0437-4715, methods disagree.** 13.6 km (UV and X-ray), against pulse-profile values of 11.35 ± 0.40 km ([Stammler et al. 2026](https://arxiv.org/abs/2610.41846)), 13.25 ± 0.35 km ([Qi et al. 2026](https://arxiv.org/abs/2605.05429)) and 11.8–15.1 km ([Miller et al. 2026](https://arxiv.org/abs/2512.08790)).

### Inferences
- A safe selection for EoS or universal-relation work is 4U 1702-429, SAX J1810.8-2609 (2020 version), 47 Tuc X7 (2026), the joint qLMXB radius, and PSR J0437-4715, each with an added systematic error of at least 1 km.
- HESS J1731-347 should be shown separately, with and without its Doroshenko et al. values.

### Gaps
- No re-measurement of HESS J1731-347 from 2025–2026 was found; the recent papers discuss formation or EoS.
- The journal version of Xie & Li 2024 was not opened, so the compactness conflict is unresolved.
- The three pulse-profile values for J0437 come from abstracts only; that method is covered elsewhere.

## How is rapid rotation (400–620 Hz) treated?

### Takeaway
Most analyses use a non-rotating, spherical star. The main exceptions are Özel et al. 2016 (Bauböck formula), Suleimanov et al. 2020 (rotating burst model) and Kazantsev et al. 2026 (oblate ray tracing). At 600–700 Hz the size is 3–5 % in R for apparent-area methods and up to 3–3.5 km for the cooling-tail method at 700 Hz, **and the two have opposite signs**.

### Cited Findings
- **Bauböck et al. 2015** ([paper](https://arxiv.org/abs/1407.3277)) use the Hartle–Thorne metric with empirical relations for moment of inertia, quadrupole and ellipticity from [Bauböck et al. 2013](https://arxiv.org/abs/1306.0569), that is, quasi-universal relations. Their inclination-averaged correction, valid to 0.5 % for 10–15 km, 1.1–2.0 M☉ and below 800 Hz, is

  `R∞(f)/R∞(0) = 1 + [0.108 − 0.096 M + (−0.061 + 0.114 M) r − 0.128 r²] (f / 1000 Hz)²`, with M in M☉ and r = R/10 km.

  For 1.4 M☉, 12 km and 600 Hz the true radius is about 4 % larger than inferred without spin. The flux correction is 1–4 % for 10 km and 2 % (pole-on) to 12 % (edge-on) for 15 km.
- **Özel et al. 2016** apply this formula to the burst apparent area, with the known spin or a flat 250–650 Hz prior ([paper](https://arxiv.org/abs/1505.05155)). Li et al. 2017 do the same for Aql X-1 at 550 Hz ([paper](https://arxiv.org/abs/1706.09931)).
- **Suleimanov et al. 2020** ([paper](https://arxiv.org/abs/2005.09759)) relate the rotating star to the non-rotating star of the same baryonic mass:

  - `R_eq/R = 0.9766 + 0.025/(1.07 − ν̄) + 0.07 m^(3/2) ν̄²`
  - `M'/M = a₀ + a₁/(1.1 − ν̄) + a₂ ν̄²`, with `a₁ = 0.001 m^(3/2)`, `a₂ = 10 a₁`, `a₀ = 1 − a₁/1.1`
  - `ν̄ = f/ν_cr`, `ν_cr = 1278 m^(1/2) (10 km/R)^(3/2) Hz`, `m = M/1.4 M☉`

  The fit is based on the models of Cook et al. 1994; errors are at most 5 % for R and typically below 1 % for M. For SAX J1810.8-2609 (532 Hz) the radius drops by 0.6 km (60°) or 1.2 km (0°). For a face-on 11 km star at 700 Hz the neglect of rotation overestimates R by 3–3.5 km.
- Nättilä et al. 2016 neglect rotation, call this fine up to about 400 Hz, and expect 1–2 km smaller radii for fast rotators ([paper](https://arxiv.org/abs/1509.06561)). Poutanen et al. 2014 expect their 13 km limit for 4U 1608-52 (620 Hz) to fall by about 10 % ([paper](https://arxiv.org/abs/1405.2663)).
- **qLMXBs.** No globular-cluster qLMXB has a measured spin. Kazantsev et al. leave the spin free up to 700 Hz in an oblate Schwarzschild model: R shifts by 0.7–0.8 %, and the Bauböck bound is about 5 % in R∞ at 700 Hz ([paper](https://arxiv.org/abs/2605.28411)).
- **EXO 0748-676** (552 Hz) was fitted with a non-rotating model, also in 2026 ([Wang et al. 2026](https://arxiv.org/abs/2606.23466)).
- Candidate high spins: 716 Hz for 4U 1820-30 (2.9σ, [Jaisawal et al. 2024](https://arxiv.org/abs/2504.07328)) and 774 Hz for 2S 0918-549 ([Fan et al. 2026](https://arxiv.org/abs/2602.09400)). New detections: 459 Hz for XTE J1810-189 ([Varun et al. 2025](https://doi.org/10.3847/1538-4357/ae21d3)) and 447.7–448.0 Hz burst oscillations in SRGA J144459.2-604207 ([2026 paper](https://arxiv.org/abs/2602.18783)).

### Inferences
- Own evaluation of the two published formulas for 1.4 M☉ and 12 km:

| Spin (Hz) | R∞(f)/R∞(0), Bauböck | R_eq/R at fixed baryonic mass, Suleimanov |
|---|---|---|
| 329 | 0.990 | 1.019 |
| 401 | 0.985 | 1.027 |
| 532–552 | 0.974–0.972 | 1.045–1.049 |
| 620 | 0.965 | 1.063 |
| 716 | 0.953 | 1.090 |

- The signs differ because the quantities differ. Bauböck compares stars of the same M and R_eq: spin lowers the apparent area, so ignoring it gives R too small. Suleimanov infers the non-rotating partner star from the Eddington flux and cooling curve: ignoring spin gives R too large. Any use of rotating models must state which radius is meant: R_eq, or R of the non-rotating star with the same baryonic mass.
- This is where new relations for rapid rotation help. The Cook-based formula carries up to 5 % error in R, which is as large as the correction itself. A better R_eq/R(M, f) or oblateness relation could replace it directly for 4U 1608-52, EXO 0748-676, KS 1731-260, Aql X-1 and SAX J1810.8-2609.
- At today's precision (0.4–2 km) rotation matters for burst sources above about 500 Hz. It hardly matters for 4U 1702-429 (329 Hz), the CCOs and the XDINS.

### Gaps
- No rapid-rotation re-analysis of 4U 1608-52, KS 1731-260, Aql X-1 or EXO 0748-676 was found.
- Özel et al. 2016 write that rotation gives "larger angular sizes", while the formula they print gives a factor below 1 for 1.4 M☉ and 10–12 km. I follow the formula and the Bauböck text.
- Whether the Bauböck formula holds for hydrogen atmospheres instead of blackbodies was not checked here.

## Which compilations exist, and how many stars do they list?

### Takeaway
The standard set is Özel et al. 2016 with 12 radii (6 bursters, 6 qLMXBs). No later compilation covers all spectroscopic methods with uniform assumptions, so the CSV here is assembled from single papers.

### Cited Findings
| Compilation | Content | Stars |
|---|---|---|
| [Özel et al. 2016](https://arxiv.org/abs/1505.05155) | PRE bursters + qLMXBs, M–R likelihoods | 12 (6 + 6) |
| [Steiner et al. 2010](https://arxiv.org/abs/1005.0811) | PRE bursters + qLMXBs | 6 (3 + 3) |
| [Lattimer & Steiner 2014](https://arxiv.org/abs/1305.3242) | qLMXBs | 5 |
| [Steiner et al. 2018](https://arxiv.org/abs/1709.05013) | qLMXBs | 8 |
| [Baillot d'Etivaux et al. 2019](https://arxiv.org/abs/1905.01081) | qLMXBs | 7 |
| [Kim et al. 2021](https://arxiv.org/abs/2104.00263) | PRE bursters, re-analysis of the Özel set | 6 |
| [Marino et al. 2018](https://arxiv.org/abs/1806.04557) | field LMXBs in quiescence | 7 (2 with useful M–R) |
| [Degenaar & Suleimanov 2018](https://arxiv.org/abs/1806.02833), Table 1 | most constraining sources, references only | 20 (9 bursters, 9 qLMXBs, 2 radio pulsars) |
| [Potekhin et al. 2020](https://arxiv.org/abs/2006.15004) | cooling neutron stars: age, distance, luminosity, temperature | 55 (45 thermal, 5 upper limits, 5 hot spots) |
| [Cackett et al. 2010](https://arxiv.org/abs/0908.1098) | Fe lines, inner disc radii 6–15 GM/c² | 10 |
| [MINBAR 2020](https://arxiv.org/abs/2003.00685) | burst catalogue, 7083 bursts | 115 known bursters, 85 with bursts |
| [Alford & Halpern 2023](https://arxiv.org/abs/2302.05893) | CCO spectra and distances | 10 (8 established, 2 candidates) |

- Gaia parallaxes exist for only four type-I bursters ([Ding et al. 2021](https://arxiv.org/abs/2105.05164)), so most burster distances remain model-based.
- [Ludlam 2024](https://arxiv.org/abs/2401.15787) reviews reflection modelling but contains no table of radii in the version read.

### Inferences
- For a likelihood analysis the usable public inputs are the M–R posteriors of Özel et al. 2016, Steiner et al. 2018 and Nättilä et al. 2017, not the one-dimensional errors in the CSV: M and R are strongly correlated along R∞ or compactness curves.
- Because the Özel, Steiner and Baillot sets share the same qLMXBs, only one of them may be used at a time.

### Gaps
- The availability of machine-readable posteriors was not checked for each paper.
- Özel & Freire 2016 ([review](https://arxiv.org/abs/1603.02698)) and Al-Mamun et al. 2021 ([paper](https://arxiv.org/abs/2008.12817)) use such data as well; their star counts were not verified.
