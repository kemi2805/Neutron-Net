# Neutron-star masses from optical, infrared and X-ray dynamics

## 1. Mass, spin, method and reference for each star

### Takeaway

The table `dynamical_masses.csv` holds 147 objects: 76 accreting neutron stars or pulsars, 5 X-ray or gamma-ray binaries whose neutron-star nature is not proven, and 66 dark companions in detached binaries that are only candidates. 120 rows have a mass with an error bar; 46 rows have a spin frequency, and 30 stars have a mass with an error bar and spin faster than 100 Hz (29 spider pulsars and SAX J1808.4-3658).

### Cited Findings

**High-mass X-ray binaries**

- Falanga et al. measured ten eclipsing systems in one analysis, from X-ray eclipses (INTEGRAL, RXTE), pulse timing and donor velocities from the literature: Vela X-1 2.12 ± 0.16, 4U 1700-377 1.96 ± 0.19, EXO 1722-363 1.91 ± 0.45, OAO 1657-415 1.74 ± 0.30, LMC X-4 1.57 ± 0.11, Cen X-3 1.57 ± 0.16, SAX J1802.7-2017 1.57 ± 0.25, XTE J1855-026 1.41 ± 0.24, SMC X-1 1.21 ± 0.12, 4U 1538-522 1.02 ± 0.17 solar masses. [Falanga et al. 2015](https://arxiv.org/abs/1502.07126)
- The same paper lists the spin periods, from 0.71 s (SMC X-1) to 526.8 s (4U 1538-522), and says that the period of 4U 1700-377 is unknown. [Falanga et al. 2015](https://arxiv.org/abs/1502.07126)
- Her X-1 has 1.07 ± 0.36 in the six-star analysis of Rawls et al. [Rawls et al. 2011](https://arxiv.org/abs/1101.2465)
- XMMU J013236.7+303228 in M33 has 2.0 ± 0.4. [Bhalerao et al. 2012](https://arxiv.org/abs/1207.0008)
- GX 301-2 has 1.85 ± 0.6. [Kaper et al. 2006](https://arxiv.org/abs/astro-ph/0607613)

**Wide accreting binaries and young pulsars with Gaia DR4 (December 2026)**

- Astrometric orbits give X Per 1.43 +0.15/-0.14, GX 304-1 1.2 ± 0.3, IGR J16194-2810 1.28 ± 0.12 and 4U 1954+319 1.33 +0.33/-0.24. [Bhattacharya & Bhattacharyya 2026](https://arxiv.org/abs/2612.35582)
- 4U 1700+24 (V934 Her) has 1.36 +0.15/-0.11. [Stefanov et al. 2026](https://arxiv.org/abs/2612.35229)
- PSR B1259-63 has 1.37 +0.15/-0.14 from Gaia DR4, VLBI and timing. [Moldón et al. 2026](https://arxiv.org/abs/2612.24397)
- PSR J2032+4127 has 1.94 +0.29/-0.19. [Müller-Horn et al. 2026](https://arxiv.org/abs/2612.35671)
- PSR J2108+4516 has 2.53 +0.30/-0.37, with a 3-sigma range of 1.5-3.0. [Shen et al. 2026](https://arxiv.org/abs/2612.20889)

**Low-mass X-ray binaries**

- Cyg X-2: 1.71 ± 0.21 for i = 62.5 ± 4 degrees. [Casares et al. 2010](https://arxiv.org/abs/0910.4496)
- 2S 0921-630: 1.44 ± 0.10. [Steeghs & Jonker 2007](https://arxiv.org/abs/0707.2067)
- Cen X-4: 1.94 +0.37/-0.85. [Shahbaz et al. 2014](https://arxiv.org/abs/1402.1639)
- 4U 1822-371: 1.61-2.32. [Muñoz-Darias et al. 2005](https://arxiv.org/abs/astro-ph/0508547)
- XTE J2123-058: 1.04-1.56 (68 %). [Shahbaz et al. 2003](https://arxiv.org/abs/astro-ph/0211154)
- EXO 0748-676 (552 Hz): about 2, from X-ray eclipse mapping with i = 76.5 +1.4/-1.1 degrees. [Knight et al. 2022](https://arxiv.org/abs/2201.02188)
- SAX J1808.4-3658 (401 Hz): 0.97 +0.31/-0.22. [Wang et al. 2013](https://arxiv.org/abs/1108.4745)
- XTE J1814-338: 1.1-3.1 (95 %). [Wang et al. 2017](https://arxiv.org/abs/1612.06430)
- GR Mus: 1.20-2.64. [Barnes et al. 2007](https://arxiv.org/abs/0707.0624)
- Sco X-1: below 1.73. [Mata Sánchez et al. 2015](https://arxiv.org/abs/1501.02269)
- 4U 1636-536 and 4U 1735-444 have only mass functions, 0.76 ± 0.47 and 0.53 ± 0.44. [Casares et al. 2006](https://arxiv.org/abs/astro-ph/0610086)

**Black widows**

- PSR J0952-0607 (707 Hz): 2.35 ± 0.11 with Keck spectra. [Romani et al. 2025](https://arxiv.org/abs/2512.05099)
- PSR J1311-3430 2.22 ± 0.10, PSR J1653-0158 2.15 ± 0.16, PSR J1810+1744 2.11 ± 0.04, PSR J1301+0833 1.60 +0.22/-0.25. [Kandel & Romani 2022](https://arxiv.org/abs/2211.16990)
- PSR B1957+20 (622 Hz): 1.81 ± 0.07 from its gamma-ray eclipse. [Clark et al. 2023](https://arxiv.org/abs/2301.10995)
- PSR J1555-2908 (559 Hz): 1.67 +0.15/-0.09. [Kennedy et al. 2022](https://arxiv.org/abs/2202.05111)
- Four more have masses from the light curve alone: PSR J2017-1614 2.4 ± 0.6 and PSR J1513-2550 1.7 +1.0/-0.6 [Bobakov et al. 2024](https://arxiv.org/abs/2407.17187); PSR J0312-0921 2.6 +0.4/-0.9 and PSR J1627+3219 2.7 +0.3/-1.0 [Bobakov et al. 2025](https://arxiv.org/abs/2509.01488).

**Redbacks, huntsman systems and transitional pulsars**

- PSR J1023+0038 (592 Hz): 1.89 +0.10/-0.09 in the hot-spot model. PSR J1227-4853 (593 Hz): 1.09-2.0. [Stringer et al. 2021](https://arxiv.org/abs/2107.11306)
- PSR J2215+5135 (383 Hz): 1.98 ± 0.08, total range 1.85-2.3. [Sullivan & Romani 2024](https://arxiv.org/abs/2405.13889)
- PSR J2339-0533 (347 Hz): 1.47 ± 0.09. [Kandel et al. 2020](https://arxiv.org/abs/2009.04105)
- PSR J1048+2339 (214 Hz): 1.79 +0.09/-0.08 from eclipses of optical flares. [Li et al. 2026](https://arxiv.org/abs/2609.08456)
- PSR J2129-0429 (131 Hz): 1.74 ± 0.18. [Bellm et al. 2016](https://arxiv.org/abs/1510.00721)
- PSR J1622-0315 (260 Hz): 2.3 ± 0.4. [Sen et al. 2024](https://arxiv.org/abs/2407.10800)
- PSR J2053+6905 (595 Hz): 2.12 ± 0.11. [Karpova et al. 2026](https://arxiv.org/abs/2611.07668)
- PSR J1036-4353: 1.4 ± 0.1 and PSR J1803-6707: 1.7 ± 0.2. [Phosrisom et al. 2025](https://arxiv.org/abs/2512.06503)
- PSR J2333-5526 2.06 ± 0.13, PSR J0955-3947 1.33 ± 0.05, PSR J0838-2827 0.93 ± 0.14, all without centre-of-light correction. [Thongmeearkom et al. 2024](https://arxiv.org/abs/2403.09553)
- The remaining systems are in the table; most spin periods of the redbacks come from Table 8 of [Strader et al. 2019](https://arxiv.org/abs/1812.04626) or the [SpiderCat catalogue](https://arxiv.org/abs/2505.11691).

**Pulsars with white-dwarf companions (optical spectroscopy plus timing)**

- PSR J0348+0432: 1.806 ± 0.037. [Saffer et al. 2024](https://arxiv.org/abs/2412.02850)
- PSR J1012+5307: 1.72 ± 0.16. [Mata Sánchez et al. 2020](https://arxiv.org/abs/2004.02901)
- PSR J1738+0333: 1.47 +0.07/-0.06. [Antoniadis et al. 2012](https://arxiv.org/abs/1204.3948)
- PSR J1911-5958A: 1.40 +0.16/-0.10. [Bassa et al. 2006](https://arxiv.org/abs/astro-ph/0603267)

**Detached binaries (candidates)**

- El-Badry et al. list 21 dark companions with 1.258-1.898 solar masses, from Gaia DR3 orbits and radial velocities. Gaia NS1 (J1432-1021) has 1.898 ± 0.030. [El-Badry et al. 2024](https://arxiv.org/abs/2405.00089)
- A 2026 follow-up keeps 20 of these and adds seven, 27 in total. [El-Badry et al. 2026](https://arxiv.org/abs/2608.06453)
- HD 165353 at 77 pc has a dark companion of 1.43 ± 0.04. [Shariat et al. 2026](https://arxiv.org/abs/2612.20262)
- Gaia DR4 870745967190617344 has 2.217 +0.189/-0.155. [Zhang et al. 2026](https://arxiv.org/abs/2612.25937)
- Nelemans et al. give 27 white dwarfs with neutron-star candidates, 25 of them with a mass (0.88-1.64). [Nelemans et al. 2026](https://arxiv.org/abs/2612.22381)

### Inferences

- For work that needs mass and spin of the same star, the spiders are the main source; the X-ray pulsars in high-mass binaries rotate so slowly (below 1.5 Hz) that they count as non-rotating.
- No star in this catalogue has a radius from the dynamical method. EXO 0748-676 is the one entry for which I noted a radius from another method (12.62 +0.56/-0.74 km at an assumed distance of 7.1 kpc, [Wang et al. 2026](https://arxiv.org/abs/2606.23466)).
- Preferred value in the table: the newest measurement that treats the known systematic error; older and competing values are in `notes`. For nine high-mass systems I kept Falanga et al. because it treats all systems alike.

### Gaps

- Many values were checked in the abstract only; the column `source_checked` says which (`primary (table)`, `primary (text)`, `primary (abstract)`, `compilation (table)`).
- Spins are blank where I did not open a source for them, for example Her X-1, 4U 1822-371, PSR B1259-63 and the pulsars with white dwarfs. Spins in Hz were computed from the quoted periods.
- Credible level: the table says 68 for every error bar. This was seen in the text for Falanga et al., Bhattacharya & Bhattacharyya and El-Badry et al. 2026; for the others it is assumed.
- The seven new candidates of El-Badry et al. 2026 have only the approximate selection mass without error; the final masses are in a machine-readable table that I did not open.
- Systems studied optically without a neutron-star mass are not rows: MXB 1659-298, Swift J1858.6-0814, Swift J1749.4-2807, PSR J1740-5340 (mass ratio 5.85 ± 0.13 only, [Ferraro et al. 2003](https://arxiv.org/abs/astro-ph/0301244)), PSR J1908+2105, PSR J2051-0827, Aql X-1 and PSR J0045-7319.

## 2. Inclination and centre-of-light corrections, and reliability

### Takeaway

The inclination and the shift between the centre of light and the centre of mass dominate the error of nearly every spider mass above 2 solar masses. Gamma-ray eclipses fix the inclination geometrically, but the well-known pulsars above 2 solar masses (J0952-0607, J1311-3430, J1653-0158, J1810+1744) show none; the only eclipsing one near 2 is J2333-5526, with 1.70 or 2.06 depending on the velocity correction.

### Cited Findings

- Eclipsing X-ray binaries: the inclination follows from the eclipse duration and the Roche geometry. Values for ten systems have errors of 0.4-2 degrees. [Falanga et al. 2015](https://arxiv.org/abs/1502.07126)
- Vela X-1: tidal motion on the donor surface distorts the velocity curve, so that about 1.5 solar masses cannot be excluded. [Koenigsberger et al. 2012](https://arxiv.org/abs/1201.4619)
- SMC X-1: X-ray heating shifts the emission centre and lowers the measured donor velocity by about 20 %; the mass moves from 1.11 ± 0.07 to 1.35 ± 0.10. [Niwano et al. 2026](https://arxiv.org/abs/2605.21294)
- Low-mass X-ray binaries: Bowen lines come from the heated side of the donor and need a "K-correction". [Muñoz-Darias et al. 2005](https://arxiv.org/abs/astro-ph/0508547)
- Gamma-ray eclipses were found in five spiders. They give, at 95 %: B1957+20 1.67-1.94, J1048+2339 1.44-1.72, J1555-2908 1.58-1.71, J1816+4510 1.64-2.17, J2129-0429 1.48-1.93. [Clark et al. 2023](https://arxiv.org/abs/2301.10995)
- Missing eclipses give only lower limits (95 %): J1653-0158 1.76, J1311-3430 1.66, J1810+1744 1.59, J2215+5135 1.58, J0952-0607 1.40, J1622-0315 1.33, J2339-0533 1.21. [Clark et al. 2023](https://arxiv.org/abs/2301.10995)
- PSR J1810+1744: a model without gravity darkening near the inner Lagrange point gives more than 3 solar masses; with it, 2.13 ± 0.04. [Romani et al. 2021](https://arxiv.org/abs/2101.09822)
- PSR J1653-0158: 1.99 +0.18/-0.08 with a veiling flux, 2.17 +0.21/-0.15 with an extra hot spot. [Nieder et al. 2020](https://arxiv.org/abs/2009.01513)
- PSR J1311-3430: 2.68 ± 0.14 statistical, but possibly as low as 1.8 for another heating model. [Romani et al. 2015](https://arxiv.org/abs/1503.05247)
- Heat transport by winds on the companion raises the fitted inclination and lowers the velocity amplitude; both lower the neutron-star mass. [Kandel & Romani 2020](https://arxiv.org/abs/2002.12483)
- PSR J2333-5526: 2.06 ± 0.13 without and 1.70 ± 0.06 with an approximate centre-of-light correction; the authors state a systematic error of 0.2-0.3. For J0838-2827 and J0955-3947 the true mass could be up to 60 % larger. [Thongmeearkom et al. 2024](https://arxiv.org/abs/2403.09553)
- PSR J1910-5320: 1.6 ± 0.2 or 1.4 ± 0.2, depending on the gravity-darkening rule. [Dodge et al. 2024](https://arxiv.org/abs/2401.09928)
- PSR J1417-4402: 1.62 +0.43/-0.17 with free filling factor, 2.13 +0.08/-0.06 if the companion fills its Roche lobe. [Swihart et al. 2018](https://arxiv.org/abs/1808.07101)
- Gaia orbits give the inclination directly. Among DR3 candidates above 2 solar masses, a radial-velocity check found wrong orbits for all but Gaia BH1, BH2 and NS1. [Simon et al. 2026](https://arxiv.org/abs/2603.20371)

### Inferences

- Reliability, best first: (a) spiders with gamma-ray eclipse and pulsars with white dwarfs; (b) Gaia orbits with full velocity curves (good masses, but the nature of the companion is open); (c) spiders with radial velocities and light-curve model; (d) light-curve-only masses and low-mass X-ray binaries without eclipses.
- For spiders of class (c) an extra systematic error of about 0.2 solar masses is a sensible allowance; it is my estimate from the spreads above, not a published number.
- LMC X-4 and Cen X-3 are also strongly irradiated, so a correction like that for SMC X-1 may raise their masses. I found no paper that does this.

### Gaps

- I found no independent (other group) light-curve and velocity analysis of PSR J0952-0607.
- No blind comparison of the light-curve codes on one common data set turned up in the searches.

## 3. Revised or disputed values

### Takeaway

Several well-known high masses have come down (B1957+20, J2215+5135, J0348+0432, J2039-5617, J0427.8-6704), while J0952-0607 stays at 2.35 but rests on the removal of outlying velocities. Among the detached candidates, J0008+0128 and J2354 are openly disputed.

### Cited Findings

- **B1957+20:** 2.40 ± 0.12 for i = 65 ± 2 degrees [van Kerkwijk et al. 2011](https://arxiv.org/abs/1009.5427); 2.18 ± 0.09 [Kandel & Romani 2020](https://arxiv.org/abs/2002.12483); the gamma-ray eclipse requires i > 84.1 degrees and gives 1.81 ± 0.07 [Clark et al. 2023](https://arxiv.org/abs/2301.10995); a light-curve fit at i = 85.3 degrees gives 1.55 +0.06/-0.05 [Kandel & Romani 2022](https://arxiv.org/abs/2211.16990). The last two still disagree.
- **J0952-0607:** 2.35 ± 0.17 [Romani et al. 2022](https://arxiv.org/abs/2207.05124); 2.35 ± 0.11 after rejecting outlying velocities, 2.549 ± 0.157 with chi-squared per degree of freedom 6.0 when all are used [Romani et al. 2025](https://arxiv.org/abs/2512.05099).
- **J2215+5135:** 2.27 +0.17/-0.15 [Linares et al. 2018](https://arxiv.org/abs/1805.08799); 1.98 ± 0.08 [Sullivan & Romani 2024](https://arxiv.org/abs/2405.13889); 2.13 +0.16/-0.13 from 2014 data and 1.95 +0.11/-0.07 from 2024 data [Farhang et al. 2026](https://arxiv.org/abs/2611.34325).
- **J0348+0432:** 2.01 ± 0.04 [Antoniadis et al. 2013](https://arxiv.org/abs/1304.6875), now 1.806 ± 0.037 from CHIME timing [Saffer et al. 2024](https://arxiv.org/abs/2412.02850).
- **J2039-5617:** 2.04 +0.37/-0.25 [Strader et al. 2019](https://arxiv.org/abs/1812.04626), now 1.1-1.6 [Clark et al. 2021](https://arxiv.org/abs/2007.14849).
- **4FGL J0427.8-6704:** 1.86 ± 0.11 [Strader et al. 2019](https://arxiv.org/abs/1812.04626), now 1.43 +0.33/-0.19 [Kennedy et al. 2020](https://arxiv.org/abs/2003.13718).
- **J1048+2339:** 1.79 +0.09/-0.08 from flare eclipses [Li et al. 2026](https://arxiv.org/abs/2609.08456) lies slightly above the gamma-ray-eclipse range 1.44-1.72 (95 %), though compatible within its error, [Clark et al. 2023](https://arxiv.org/abs/2301.10995).
- **Vela X-1:** 1.77 ± 0.08 [Rawls et al. 2011](https://arxiv.org/abs/1101.2465) against 2.12 ± 0.16 [Falanga et al. 2015](https://arxiv.org/abs/1502.07126).
- **XTE J1855-026:** 1.41 ± 0.24 [Falanga et al. 2015](https://arxiv.org/abs/1502.07126) against 1.77-1.82 [Coley et al. 2015](https://arxiv.org/abs/1506.03051).
- **Cyg X-2:** 1.71 ± 0.21 [Casares et al. 2010](https://arxiv.org/abs/0910.4496) against 1.5 ± 0.3 from a lower donor velocity [Elebert et al. 2009](https://arxiv.org/abs/0902.3960).
- **SAX J1808.4-3658:** 0.97 +0.31/-0.22 [Wang et al. 2013](https://arxiv.org/abs/1108.4745) against more than 2.2 [Deloye et al. 2008](https://arxiv.org/abs/0810.0489).
- **PSR B1259-63:** 1.37 +0.15/-0.14 [Moldón et al. 2026](https://arxiv.org/abs/2612.24397) and 1.46 +0.16/-0.15 [Müller-Horn et al. 2026](https://arxiv.org/abs/2612.35671) against 2.01 +0.42/-0.36 from geometry alone [Li et al. 2026b](https://arxiv.org/abs/2612.15999).
- **PSR J2032+4127:** the mass runs from 0.77 to 2.93 for different published timing orbits. [Shen et al. 2026](https://arxiv.org/abs/2612.20889)
- **J0008+0128:** 2.20 +0.14/-0.13 [Zhao et al. 2026](https://arxiv.org/abs/2611.14998); disputed because the value follows the adopted giant mass [Stevenson 2026](https://arxiv.org/abs/2612.01367); the reply with DR4 astrometry gives 2.0 ± 0.1 [Zhao et al. 2026b](https://arxiv.org/abs/2612.12685).
- **J2354:** 1.4-1.6 as a neutron star [Zheng et al. 2023](https://arxiv.org/abs/2210.04685); about 1.3 and probably a white dwarf [Tucker et al. 2024](https://arxiv.org/abs/2407.19004); 1.4-1.6 again [Han et al. 2026](https://arxiv.org/abs/2601.01755).
- **HD 165353:** one paper takes the companion as a neutron star [Shariat et al. 2026](https://arxiv.org/abs/2612.20262); another gives a neutron-star probability of 0.48 [Mathur 2026](https://arxiv.org/abs/2612.27051).

### Inferences

- A maximum-mass bound from this catalogue should not rest on J0952-0607 alone; J1810+1744 (2.11 ± 0.04) has the smallest quoted error but the strongest dependence on the gravity-darkening rule.
- J0348+0432 should no longer be used as a 2-solar-mass star without mentioning the revision.

### Gaps

- The revision of J0348+0432 was read in the abstract only; I did not look for a confirmation by another telescope.
- The orbit used by the PSR B1259-63 geometric solution was not compared in detail with the other two.

## 4. Compilations

### Takeaway

No single compilation covers this field. The most useful ones are Falanga et al. (10 high-mass binaries), Strader et al. (24 redbacks), Clark et al. (gamma-ray eclipses), Kandel & Romani (6 black-widow masses), SpiderCat (111 spiders, no mass focus) and El-Badry et al. (21, now 27 detached candidates).

### Cited Findings

- Falanga et al.: 10 eclipsing high-mass X-ray binaries. [arXiv 1502.07126](https://arxiv.org/abs/1502.07126)
- Rawls et al.: 6 eclipsing X-ray pulsars. [arXiv 1101.2465](https://arxiv.org/abs/1101.2465)
- Özel & Freire: 10 X-ray pulsars in high-mass binaries (including Her X-1) and 7 low-mass systems in Table 3, six of the latter from X-ray bursts. [arXiv 1603.02698](https://arxiv.org/abs/1603.02698)
- Strader et al.: 14 confirmed and 10 candidate redbacks; 10 direct masses and 4 lower limits; median neutron-star mass 1.78 ± 0.09. [arXiv 1812.04626](https://arxiv.org/abs/1812.04626)
- Clark et al.: gamma-ray eclipse search in about 49 spiders; 5 eclipses plus 2 in candidates. [arXiv 2301.10995](https://arxiv.org/abs/2301.10995)
- Kandel & Romani: 10 black widows fitted, 6 with masses; maximum mass above 2.19 (1 sigma) or 2.08 (3 sigma). [arXiv 2211.16990](https://arxiv.org/abs/2211.16990)
- Romani et al. 2025: maximum mass above 2.27 (1 sigma) or 2.12 (3 sigma). [arXiv 2512.05099](https://arxiv.org/abs/2512.05099)
- Mata Sánchez et al.: 17 black widows with inclinations and temperatures, no neutron-star masses. [arXiv 2301.07132](https://arxiv.org/abs/2301.07132)
- Swihart et al.: 41 black widows in the Galactic field. [arXiv 2210.16295](https://arxiv.org/abs/2210.16295)
- SpiderCat: 111 entries (30 redbacks, 50 black widows, 2 huntsman systems and 29 candidates) with a web page. [arXiv 2505.11691](https://arxiv.org/abs/2505.11691)
- Nelemans et al.: 27 white-dwarf + neutron-star candidates from Gaia DR4. [arXiv 2612.22381](https://arxiv.org/abs/2612.22381)
- GAMS catalogue: about 300 neutron-star candidates of 1.2-2.5 solar masses from Gaia DR4. [arXiv 2612.15890](https://arxiv.org/abs/2612.15890)
- Shariat et al.: the masses of the Gaia candidates peak near 1.3. [arXiv 2610.00454](https://arxiv.org/abs/2610.00454)

### Inferences

- The Gaia DR4 papers are a few weeks old and mostly preprints; the list of detached candidates will change soon. The GAMS stars are not in the table.

### Gaps

- The review "Super-massive neutron stars and compact binary millisecond pulsars" ([arXiv 1910.09572](https://arxiv.org/abs/1910.09572)) was found but not opened.
- Further candidate lists ([2610.34715](https://arxiv.org/abs/2610.34715), [2612.21716](https://arxiv.org/abs/2612.21716), [2609.30764](https://arxiv.org/abs/2609.30764)) were read only in part; their stars are not in the table.
