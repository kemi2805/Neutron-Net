# Neutron-star masses from radio pulsar timing (literature up to 24 December 2026)

## 1. For each star: gravitational mass, credible level, spin, companion, timing effects, telescope, reference?

### Takeaway
The table `radio_timing_masses.csv` (same folder) has 126 neutron stars or neutron-star candidates: 91 with an individual mass (76 of them to better than 15 %) and 35 systems with only a total mass. The best-measured masses reach 1e-5 relative precision (double pulsar); the well-established heavy end is J0740+6620 (2.08 +/- 0.07) and J1614-2230 (1.908 +/- 0.016), while J0348+0432 (2.01 or 1.81) is now disputed.

### Cited Findings
Conventions: masses in solar masses; errors 68 % unless stated; numbers in brackets are errors on the last digits; Mp pulsar, Mc companion, Mt total. All values are gravitational masses. The full list with spin, telescope and DOI is in the CSV; the stars below are those that matter most.

**Double neutron stars (both masses)**
- J0737-3039A/B: 1.338185 +0.000012 -0.000014 and 1.248868 +0.000013 -0.000011, spins 44.05 and 0.360 Hz; mass ratio, periastron advance, Einstein delay, Shapiro delay and orbital decay; six telescopes ([Kramer et al. 2021](https://arxiv.org/abs/2112.06795)).
- B1913+16: 1.438(1) and 1.390(1), 16.94 Hz, Arecibo ([Weisberg & Huang 2016](https://arxiv.org/abs/1606.02744)). B1534+12: 1.3330(2) and 1.3455(2), 26.38 Hz, Arecibo ([Fonseca et al. 2014](https://arxiv.org/abs/1402.4836)).
- J1757-1854: 1.3384(2) and 1.3945(2), 46.52 Hz, six post-Keplerian parameters including the orbital deformation, MeerKAT + GBT + Parkes ([Singha et al. 2026](https://arxiv.org/abs/2606.23926)).
- J1946+2052: 1.2842(21) and 1.2476(20), 58.96 Hz, the fastest-spinning pulsar in a confirmed double neutron star in this table; Arecibo + GBT + FAST ([Meng et al. 2025](https://arxiv.org/abs/2510.12506)).
- J1913+1102: 1.599(8) and 1.291(8), 36.65 Hz, the most massive pulsar in a double neutron star; Arecibo + FAST ([Miao et al. 2026](https://arxiv.org/abs/2606.19276)).
- J0453+1559: 1.559(5) and 1.174(4), 21.84 Hz, Arecibo; the companion is the lightest precisely weighed neutron star ([Martinez et al. 2015](https://arxiv.org/abs/1509.08805)).
- J1856-0039: 1.304(22) and 1.185(22), 42.75 Hz, FAST; total mass 2.48841(15), the lowest known ([Yang et al. 2026](https://arxiv.org/abs/2607.27333)).
- New FAST systems: J0641+0448 with 1.319 +0.021 -0.035 and 1.269 +0.022 -0.016 ([Yang et al. 2026](https://arxiv.org/abs/2603.10788)); J0653+0443 with 1.38 +0.06 -0.10 and 1.44 +0.08 -0.06, eccentricity 0.992 ([Yang et al. 2026](https://arxiv.org/abs/2610.29838)).
- Others in the table: J0509+3801 1.399(6)/1.412(6) ([McEwen et al. 2024](https://arxiv.org/abs/2312.07471)); J1518+4904 1.470/1.248 ([Tan et al. 2024](https://arxiv.org/abs/2402.08188)); J1756-2251 1.341(7)/1.230(7) ([Ferdman et al. 2014](https://arxiv.org/abs/1406.5507)); J1829+2456 1.306(7)/1.299(7), where the errors are 95 % ([Haniewicz et al. 2021](https://arxiv.org/abs/2007.07565)); B2127+11C in M15 1.358(10)/1.354(10) ([Jacoby et al. 2006](https://arxiv.org/abs/astro-ph/0605375)).

**Massive pulsars (above about 1.8)**
- J0740+6620: 2.08 +/- 0.07 (68.3 %), 346.53 Hz, He white dwarf, Shapiro delay, GBT + CHIME ([Fonseca et al. 2021](https://arxiv.org/abs/2104.00880)).
- J1614-2230: 1.908 +/- 0.016, 317.38 Hz, CO white dwarf, Shapiro delay, NANOGrav 11 yr ([Arzoumanian et al. 2018](https://arxiv.org/abs/1801.01837)).
- J2222-0137: 1.831(10), 30.47 Hz, massive white dwarf of 1.319(4), Shapiro delay + periastron advance + orbital decay ([Guo et al. 2021](https://arxiv.org/abs/2107.09474)).
- J1943+2210: 1.84 +0.11 -0.09, 77.70 Hz, Shapiro delay, FAST ([Yang et al. 2025](https://arxiv.org/abs/2412.03063)).
- J1946+3417: 1.828(22), 315.4 Hz, eccentric millisecond pulsar, periastron advance + Shapiro delay ([Barr et al. 2017](https://arxiv.org/abs/1611.03658)).
- J0348+0432: 1.806(37) from the mass ratio and the orbital decay ([Saffer et al. 2025](https://arxiv.org/abs/2412.02850)) or 2.01(4) from the mass ratio and white-dwarf spectroscopy ([Antoniadis et al. 2013](https://arxiv.org/abs/1304.6875)); 25.56 Hz.
- J2032+4127: 1.94 +0.29 -0.19 with a Be star, from timing + Gaia DR4 ([Mueller-Horn et al. 2026](https://arxiv.org/abs/2612.35671)). J2108+4516: about 2.5 with a 3-sigma range of 1.5 to 3.0 ([Shen et al. 2026](https://arxiv.org/abs/2612.20889)).

**Triple, eccentric and fast-spinning millisecond pulsars**
- J0337+1715 (triple): 1.4380 +0.0012 -0.0011 (68 %), 365.95 Hz, three-body timing at Nancay ([Voisin et al. 2025](https://arxiv.org/abs/2411.10066)).
- J0437-4715: 1.418(44), 173.69 Hz, Parkes ([Reardon et al. 2024](https://arxiv.org/abs/2407.07132)); it is also a NICER radius target, so mass and radius can be combined.
- J0614-3329: a timing prior of 1.44 +/- 0.07 from MeerKAT is quoted in the NICER analysis ([Mauviard et al. 2025](https://arxiv.org/abs/2506.14883)); spin 317.59 Hz ([ATNF catalogue](https://www.atnf.csiro.au/research/pulsar/psrcat/)).
- Eccentric systems: J0955-6150 1.71(3), 500.2 Hz ([Serylak et al. 2022](https://arxiv.org/abs/2203.00607)); J1950+2414 1.496(23), 232.3 Hz ([Zhu et al. 2019](https://arxiv.org/abs/1907.05046)); J2234+0611 1.353 +0.014 -0.017, 279.6 Hz ([Stovall et al. 2019](https://arxiv.org/abs/1809.05064)); J1748-2446ap 1.700 +0.015 -0.045, 267.0 Hz ([Padmanabh et al. 2024](https://arxiv.org/abs/2403.17799)).
- Fastest spins with a mass better than 15 %: J0955-6150 (500 Hz), J1543-5149 with 1.349 +0.043 -0.061 at 486 Hz ([Chisabi et al. 2025](https://arxiv.org/abs/2501.07728)), and J1903+0327 with 1.667(21) at 99.7 % and 465 Hz, whose companion is a main-sequence star ([Freire et al. 2011](https://arxiv.org/abs/1011.5809)).

**Mass gap and total mass only**
- J0514-4002E (NGC 1851): Mt = 3.8870(45), Mc = 2.09 to 2.71 at 95 %, Mp below 1.79, 178.7 Hz, MeerKAT; the companion is a very massive neutron star or a light black hole ([Barr et al. 2024](https://arxiv.org/abs/2401.09872)).
- J1748-2446ao (Terzan 5): Mt = 3.166(24), companion a massive white dwarf or a neutron star ([Padmanabh et al. 2024](https://arxiv.org/abs/2403.17799)).
- J1748-2021B (NGC 6440): Mt = 2.92(20); the often quoted pulsar mass of 2.74(21) is a statistical median for random inclinations, not a measurement ([Freire et al. 2008](https://arxiv.org/abs/0711.0925)).
- B1516+02B (M5): Mt = 2.157(28) and a statistical Mp of 1.981 +0.038 -0.088, with a 2-sigma lower error of 0.409 ([Zhang et al. 2023](https://arxiv.org/abs/2312.05835)).
- The online table lists 31 systems of this kind with better than 15 % precision ([Freire's table](https://www3.mpifr-bonn.mpg.de/staff/pfreire/NS_masses.html)).

### Inferences
- The table separates measured masses (`M_Msun` filled) from total-mass systems (`M_Msun` empty, `other_quantity` filled). Fifteen of the 91 individual masses have errors above 15 %; most are marked as low precision and should not be used as point values.
- Timing gives no radius, so the three radius columns are empty. For relations in compactness and spin, useful stars are those with a mass and also an X-ray radius: J0740+6620, J0437-4715, J0614-3329 and J1231-1411 (the last with a weak mass).
- Timing masses exist up to about 500 Hz. No star in this table spins faster; the fastest known pulsars are in "spider" binaries whose masses come from optical light curves, outside this method.

### Gaps
- Primary text opened and value found: 118 rows. Not opened: J0621+1002 and J1824-2452C (theses, values from Freire's table), J1846-0513, J2150+3427 and J1439-5501 (abstracts only; the site of the J1439-5501 article refused access). For B2303+46 the total mass is from the primary, the individual masses from Freire's table.
- J1930-1852: the arXiv text gives Mt = 2.59(4), Freire's table 2.54(3); the published version was not checked.
- J0614-3329: the value was not found in the MeerKAT data-release paper (arXiv:2412.01148), only as quoted by the NICER paper.
- Spin values: Freire's table disagrees with the ATNF catalogue for J0641+0448, J2053+4650 and J1824-2452C (ATNF adopted; the papers support it for the first two) and for J1943+2210 (Freire and the paper agree; ATNF differs).
- "1 sigma" in the CSV means that the paper or Freire's table quotes a standard error without a stated percentage.
- Double neutron stars (or candidates) without a mass measurement are not in the CSV: J1155-6529, J1753-2240, J1755-2550 and J1835-3259A.

## 2. Which published compilations exist, and how many stars do they list?

### Takeaway
The best living source is Paulo Freire's online table (last change 23 December 2026: 58 systems with individual masses and 31 with total masses). Published samples range from 18 millisecond pulsars (2016) to 136 entries of all methods (2024), and most of them now contain outdated values.

### Cited Findings
- Freire's online table: 58 systems with individual masses, 31 with only a total mass, and a list of 28 confirmed and 11 candidate pulsar - neutron star systems ([Freire's table](https://www3.mpifr-bonn.mpg.de/staff/pfreire/NS_masses.html)).
- Oezel & Freire 2016: precise masses for about 35 neutron stars, from 1.17 to 2.0 ([ARA&A 54, 401](https://arxiv.org/abs/1603.02698)).
- Antoniadis et al. 2016: 18 millisecond pulsars with precise masses and a second table with total masses ([preprint](https://arxiv.org/abs/1605.01665)).
- Alsing et al. 2018: 74 masses, including X-ray and optical ones ([MNRAS 478, 1377](https://arxiv.org/abs/1709.07889)).
- Fan et al. 2024: 136 entries up to April 2023, of which 113 individual masses, 17 total masses and 6 mass ratios; maximum mass 2.25 +0.08 -0.07 ([PRD 109, 043052](https://arxiv.org/abs/2309.12644)).
- You et al. 2025: 90 neutron stars, used for the birth-mass function ([Nature Astronomy 9, 552](https://arxiv.org/abs/2412.05524)).
- Drummond et al. 2026: start from Freire's catalogue of August 2026 with 54 systems and 55 pulsars ([preprint](https://arxiv.org/abs/2609.03157)). Chattopadhyay et al. 2026: about 50 binary pulsars ([preprint](https://arxiv.org/abs/2606.29146)).
- Pulsar-timing-array papers: NANOGrav 9 yr has 14 Shapiro-delay systems ([Fonseca et al. 2016](https://arxiv.org/abs/1603.00545)); NANOGrav 15 yr lists 17 ([Agazie et al. 2023](https://arxiv.org/abs/2306.16217)); MeerKAT searched seven systems and obtained three useful masses ([Shamohammadi et al. 2023](https://arxiv.org/abs/2212.04051)).
- Fonseca et al. 2021 is a paper on J0740+6620 alone, not a compilation ([ApJL 915, L12](https://arxiv.org/abs/2104.00880)).

### Inferences
- Counts differ because the papers count different things: Fan et al. include X-ray binaries, spiders and total masses; Freire's table lists only timing (and timing + spectroscopy or astrometry).
- For any analysis, take Freire's table as the index and the primary papers for the numbers. Fan et al. still use J1757-1854 as 1.3406(5)/1.3922(5), J0509+3801 as 1.34(8)/1.46(8) and J0514-4002A as a double neutron star with 1.25/1.22; all three were revised.

### Gaps
- A search summary says that a later paper (arXiv:2608.18198) lowers the mean mass of You et al. from 1.55 to 1.44 after a correction; I could not confirm this in the abstract and did not open the full text.
- One preprint (arXiv:2612.15999) cites Fan et al. as having 123 entries; the arXiv text itself says 136.

## 3. Which values were revised recently (2023-2026), and which are disputed?

### Takeaway
The most important open question is J0348+0432, whose mass fell from 2.01 to 1.81 when the orbital decay was used instead of white-dwarf spectroscopy. J1906+0746, B1259-63, B1855+09 and J1909-3744 also have values that do not agree within their errors.

### Cited Findings
**Disputed**
- J0348+0432: 1.806(37) and a companion of 0.154(3), against 2.01(4) and 0.172(3); the measured orbital decay differs by about 4 sigma from the one expected for the older masses ([Saffer et al. 2025](https://arxiv.org/abs/2412.02850)). Freire's table lists both ([Freire's table](https://www3.mpifr-bonn.mpg.de/staff/pfreire/NS_masses.html)).
- J1906+0746: 1.316(5) and 1.297(5), but 1.42(3) and 1.19(3) if a change of the projected orbit is fitted; the companion may be a fast-spinning massive white dwarf rather than a neutron star ([Vleeschower et al. 2026](https://arxiv.org/abs/2602.05947)).
- B1259-63: 2.01 +0.42 -0.36 ([Li et al. 2026](https://arxiv.org/abs/2612.15999)), against 1.37 +0.15 -0.14 ([Moldon et al. 2026](https://arxiv.org/abs/2612.24397)) and 1.46 +0.16 -0.15 ([Mueller-Horn et al. 2026](https://arxiv.org/abs/2612.35671)). Both later papers attribute most of the difference to the missing Gaia parallax zero-point correction.
- B1855+09: 1.37 +0.13 -0.10 (NANOGrav 11 yr) ([Arzoumanian et al. 2018](https://arxiv.org/abs/1801.01837)), 1.563 +0.095 -0.089 (15 yr) ([Agazie et al. 2023](https://arxiv.org/abs/2306.16217)), 1.54(13) (Parkes) ([Reardon et al. 2021](https://arxiv.org/abs/2107.04609)).
- J1909-3744: 1.492(14) ([Liu et al. 2020](https://arxiv.org/abs/2009.12544)) against 1.57 +0.020 -0.019 ([Agazie et al. 2023](https://arxiv.org/abs/2306.16217)).
- J1600-3053: 2.06 +0.44 -0.41 ([Reardon et al. 2021](https://arxiv.org/abs/2107.04609)) against 1.20 +0.54 -0.36 ([Agazie et al. 2023](https://arxiv.org/abs/2306.16217)). J1741+1351 is similarly inconsistent: 1.14 +0.43 -0.25 ([Arzoumanian et al. 2018](https://arxiv.org/abs/1801.01837)) and 1.926 +0.981 -0.611 ([Liu et al. 2026](https://arxiv.org/abs/2611.07363)).
- J0435+3233 (triple): two solutions, 1.34(15) or 1.16(5), depending on the orientation of the outer orbit ([Yang et al. 2026](https://arxiv.org/abs/2608.01227)); a formation study favours the first ([Wang et al. 2026](https://arxiv.org/abs/2612.07174)).
- Nature of light companions: the 1.174 companion of J0453+1559 ([Tauris & Janka 2019](https://arxiv.org/abs/1909.12318)) and the 1.185 companion of J1856-0039 ([Zhu et al. 2026](https://arxiv.org/abs/2612.09616)) might be white dwarfs (the first of these two papers was read only as an abstract).

**Revised**
- J0514-4002A: from 1.25 +0.05 -0.06 and 1.22 +0.06 -0.05 ([Ridolfi et al. 2019](https://arxiv.org/abs/1909.06163)) to 1.39(3) and 1.08(3); the companion is now very probably a massive white dwarf ([Dutta et al. 2025](https://arxiv.org/abs/2503.05466)).
- J1757-1854: from 1.3412(4)/1.3917(4) ([Cameron et al. 2023](https://arxiv.org/abs/2305.14733)) to 1.3384(2)/1.3945(2) once the orbital deformation is included ([Singha et al. 2026](https://arxiv.org/abs/2606.23926)).
- J0509+3801: from 1.34(8)/1.46(8) ([Lynch et al. 2018](https://arxiv.org/abs/1805.04951)) to 1.399(6)/1.412(6) ([McEwen et al. 2024](https://arxiv.org/abs/2312.07471)).
- J1913+1102: from 1.62(3)/1.27(3) ([Ferdman et al. 2020](https://arxiv.org/abs/2007.04175)) to 1.599(8)/1.291(8) ([Miao et al. 2026](https://arxiv.org/abs/2606.19276)).
- J1614-2230: 1.908(16) (11 yr) ([Arzoumanian et al. 2018](https://arxiv.org/abs/1801.01837)) to 1.937(14) (15 yr) ([Agazie et al. 2023](https://arxiv.org/abs/2306.16217)).
- J2043+1711: from 1.38 +0.12 -0.13 ([Arzoumanian et al. 2018](https://arxiv.org/abs/1801.01837)) to 1.6(1) ([Kaiser et al. 2026](https://arxiv.org/abs/2608.18047)).
- J0740+6620: 2.14 +0.10 -0.09 ([Cromartie et al. 2020](https://arxiv.org/abs/1904.06759)), 2.08(7) ([Fonseca et al. 2021](https://arxiv.org/abs/2104.00880)), 2.06(6) with a fully Bayesian timing model of the same data ([Kaiser et al. 2026](https://arxiv.org/abs/2608.18047)); stable within errors.
- J1748-2446ap, J1012-4235, J1543-5149, J1946+2052 and all timing + Gaia DR4 masses are new since 2023 ([Freire's table](https://www3.mpifr-bonn.mpg.de/staff/pfreire/NS_masses.html)).

### Inferences
- If J0348+0432 is dropped, the maximum-mass constraint from timing rests on J0740+6620 (2.08 +/- 0.07) and, less strongly, on J1614-2230. An equation-of-state cut at 2.01 +/- 0.04 should be replaced.
- The CSV gives the newest value for each disputed star and puts the alternative in `other_quantity` or `notes`; this is a choice, not a judgement that the newest is right.

### Gaps
- No paper was found that settles J0348+0432. Saffer et al. suspect the white-dwarf modelling; an extra contribution to the orbital decay is not excluded.
- The three Gaia DR4 papers (December 2026) are preprints.

## 4. What are the systematic limits of each timing method?

### Takeaway
Methods based on two or more relativistic effects in eccentric, compact orbits are the most reliable (errors below 1 %). Shapiro-delay masses depend on the noise model and priors at the 5-15 % level unless the orbit is nearly edge-on, and spectroscopic white-dwarf masses can be off by about 10 %.

### Cited Findings
- **Periastron advance (gives the total mass).** Higher-order terms now matter: for J1757-1854 the second post-Newtonian term shifts the total mass by 1.3e-4 and the Lense-Thirring term takes back most of it; both are far above the statistical error of 4e-6 ([Singha et al. 2026](https://arxiv.org/abs/2606.23926)). A nearby third star can add about 1e-3 of the advance, as in J0514-4002A ([Dutta et al. 2025](https://arxiv.org/abs/2503.05466)). A rotating white dwarf adds a classical term ([Ransom et al. 2005](https://arxiv.org/abs/astro-ph/0501230)).
- **Einstein delay.** It is degenerate with a change of the projected orbit; in J1906+0746 fitting the latter shifts the masses by several sigma ([Vleeschower et al. 2026](https://arxiv.org/abs/2602.05947)). Neglecting the orbital deformation biases it in J1757-1854 ([Singha et al. 2026](https://arxiv.org/abs/2606.23926)).
- **Shapiro delay.** Results depend on the noise model: for J1227-6208 the allowed pulsar mass runs from 1.16 to 1.69 across models ([Colom i Bernadich et al. 2024](https://arxiv.org/abs/2407.13593)). For weak detections the prior decides: J1640+2224 gives 2.2(5) only when masses above 3 are excluded ([Kaiser et al. 2026](https://arxiv.org/abs/2608.18047)).
- **Orbital decay.** The measured value contains the acceleration in the Galaxy or cluster and the proper-motion (Shklovskii) term, so a distance is needed; this limits B1534+12 ([Fonseca et al. 2014](https://arxiv.org/abs/1402.4836)). In J0348+0432 the orbital decay and the spectroscopic mass disagree ([Saffer et al. 2025](https://arxiv.org/abs/2412.02850)).
- **White-dwarf spectroscopy + mass ratio.** The method needs atmosphere models and a mass-radius relation ([Antoniadis et al. 2013](https://arxiv.org/abs/1304.6875)). For J1910-5959A it gave 1.40 +0.16 -0.10 ([Bassa et al. 2006](https://arxiv.org/abs/astro-ph/0603267)), against 1.556 +0.067 -0.076 from the Shapiro delay ([Corongiu et al. 2023](https://arxiv.org/abs/2301.04055)).
- **Astrometry + timing (Be systems).** The Gaia DR4 parallax zero point changes the masses; leaving it out raises B1259-63 from about 1.4 to 2.0 ([Mueller-Horn et al. 2026](https://arxiv.org/abs/2612.35671)). For J2032+4127 the published orbital periods range from 16000 to 19110 days, which shifts the inclination ([Shen et al. 2026](https://arxiv.org/abs/2612.20889)).
- **Three-body timing.** J0337+1715 needs a red-noise term or a small planet; both models give the same pulsar mass within 0.0002 ([Voisin et al. 2025](https://arxiv.org/abs/2411.10066)).
- **Selection.** Observational selection has little effect on the mass distribution but a clear one on orbits and spins ([Drummond et al. 2026](https://arxiv.org/abs/2609.03157)).

### Inferences
- Suggested order of trust: (a) three or more relativistic effects, or three-body timing; (b) periastron advance + Einstein delay, or + Shapiro delay; (c) Shapiro delay alone with inclination above about 85 degrees; (d) mass ratio + white-dwarf spectroscopy; (e) astrometric Be systems; (f) statistical masses from random inclinations, which should not be used.
- All masses assume general relativity. Lense-Thirring terms depend on the moment of inertia, so J0737-3039A and J1757-1854 are the timing systems in which a moment-of-inertia relation could be tested directly.

### Gaps
- No paper was found that gives a common systematic error budget for all Shapiro-delay masses; the 5-15 % above is my estimate from the spread between data releases.
- The moment-of-inertia constraint for J0737-3039A was not researched here.
