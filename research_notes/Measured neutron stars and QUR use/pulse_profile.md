# Neutron stars with mass and radius from X-ray pulse-profile modelling (status: 24 December 2026)

## 1. Which stars have been measured, and with which mass, radius, spin, model and data?

### Takeaway
Seven rotation-powered pulsars have a pulse-profile mass and radius (J0030, J0740, J0437, J1231, J0614, and new in 2026 J1614-2230 and J2124-3358). Accreting and bursting stars (SAX J1808, SRGA J1444, XTE J1814, XTE J1807, 4U 1636) have been fitted too, but none gives a result that its authors call robust. All 103 rows (star x analysis x model) are in `pulse_profile.csv`; the table below holds only the headline results.

### Cited Findings
All intervals are 68 % and all radii are equatorial circumferential radii, unless stated. "Checked" = where the numbers were read.

| Star (spin) | Analysis | M [Msun] | R_eq [km] | GM/(Rc^2) | Spot model; data | Checked |
|---|---|---|---|---|---|---|
| J0030+0451 (205.53 Hz) | [Riley+19](https://arxiv.org/abs/1912.05702) | 1.34 +0.15 -0.16 | 12.71 +1.14 -1.19 | 0.156 +0.008 -0.010 | ST+PST; NICER | full text |
| | [Miller+19](https://arxiv.org/abs/1912.05705) | 1.44 +0.15 -0.14 | 13.02 +1.24 -1.06 | 0.163 (0.154-0.171) | 3 ovals; NICER | full text |
| | [Vinciguerra+24](https://arxiv.org/abs/2308.09469) | 1.40 +0.13 -0.12 or 1.70 +0.18 -0.19 | 11.71 +0.88 -0.83 or 14.44 +0.88 -1.05 | | ST+PDT or PDT-U; NICER+XMM | full text |
| | [Kini+26](https://arxiv.org/abs/2602.23743) | 1.43 +0.20 -0.17 | 12.68 +1.31 -1.04 | | PDT-U; NICER 2017-2023 + XMM | full text |
| J0740+6620 (346 Hz) | [Riley+21](https://arxiv.org/abs/2105.06980) | 2.072 +0.067 -0.066 | 12.39 +1.30 -0.98 | | ST-U; NICER+XMM | full text |
| | [Miller+21](https://arxiv.org/abs/2105.06979) | 2.062 +0.090 -0.091 | 13.7 +2.6 -1.5 | 0.222 (0.187-0.249) | 2 circles; NICER+XMM | full text |
| | [Salmi+24a](https://arxiv.org/abs/2406.14466) | 2.073 +/- 0.069 | 12.49 +1.28 -0.88 | | ST-U; NICER 3.6 yr + XMM | full text |
| | [Dittmann+24](https://arxiv.org/abs/2406.14467) | 2.066 +0.089 -0.090 | 12.92 +2.09 -1.13 | 0.236 (0.204-0.257) | 2 circles; NICER 3.6 yr + XMM | full text |
| | [Huang 26](https://arxiv.org/abs/2612.13835) | 2.07 +/- 0.07 | 11.59 +0.64 -0.57 | 0.264 +0.011 -0.012 | displaced dipole; + radio polarisation | full text |
| J0437-4715 (173.69 Hz) | [Choudhury+24](https://arxiv.org/abs/2407.06789) | 1.418 +/- 0.037 | 11.36 +0.95 -0.63 | | CST+PDT; NICER + background limits | full text |
| | [Miller+26](https://arxiv.org/abs/2512.08790) | 1.431 +/- 0.043 | 13.9 (11.8-15.1) | 0.152 (0.139-0.179) | 3 circles + non-thermal; NICER | full text |
| | [Qi+26](https://arxiv.org/abs/2605.05429) | 1.38 +/- 0.03 | 13.25 +0.34 -0.35 | | ST-U + cold surface + PL; HST+ROSAT+XMM + radio polarisation | full text |
| | [Stammler+26](https://arxiv.org/abs/2610.41846) | 1.377 +0.038 -0.034 | 11.35 +0.40 -0.39 | | ST+PDT+EL+PL; NICER+XMM+NuSTAR+HST | full text |
| J1231-1411 (271.45 Hz) | [Salmi+24b](https://arxiv.org/abs/2409.14923) | 1.04 +0.05 -0.03 | 12.60 +0.31 -0.33 (EOS-informed prior) | | PDT-U; NICER+XMM | full text |
| | [Qi+25](https://arxiv.org/abs/2502.09147) | 1.12 +/- 0.07 | 9.91 +0.88 -0.86 | | elongated + crescent, spherical star; NICER+XMM | full text |
| J0614-3329 (318 Hz) | [Mauviard+25](https://arxiv.org/abs/2506.14883) | 1.44 +0.06 -0.07 | 10.29 +1.01 -0.86 | | ST+PDT; NICER+XMM | full text |
| | [Miller+26b](https://arxiv.org/abs/2609.00965) | 1.436 +0.072 -0.070 | 11.16 (9.88-12.77) | 0.190 (0.166-0.214) | 3 circles; NICER | full text |
| J1614-2230 (317 Hz) | [Mauviard+26](https://arxiv.org/abs/2609.00172) | 1.937 +0.012 -0.013 | 10.06 +1.25 -0.87 | 0.28 +/- 0.03 | ST-U; NICER+XMM+Chandra | full text |
| J2124-3358 (202.79 Hz) | [Gonzalez-Caniulef+26](https://arxiv.org/abs/2607.03721) | 1.8 +/- 0.5 | 11.7 +2.6 -3.0 | median 0.23 | ST+CDT, helium; NICER+Chandra | full text |

Mass priors:
- J0030 and J2124 are isolated, so their mass comes from the profile alone: M ~ U(1,3) in the Amsterdam runs — [Riley+19](https://arxiv.org/abs/1912.05702); 1.0-2.4 Msun and GM/(Rc^2) between 0.125 and 0.3125 in the Illinois-Maryland runs — [Miller+19](https://arxiv.org/abs/1912.05705); M >= 1 Msun for J2124 — [Gonzalez-Caniulef+26](https://arxiv.org/abs/2607.03721).
- J0740: 2.08 +/- 0.07 Msun from radio timing — [Riley+21](https://arxiv.org/abs/2105.06980). J0437: 1.418 +/- 0.044 Msun — [Choudhury+24](https://arxiv.org/abs/2407.06789). J0614: N(1.44, 0.07) — [Miller+26b](https://arxiv.org/abs/2609.00965). J1614: 1.937 +/- 0.014 Msun — [Mauviard+26](https://arxiv.org/abs/2609.00172). J1231: only a broad mass-inclination prior — [Salmi+24b](https://arxiv.org/abs/2409.14923).

Accreting and bursting stars:
- SAX J1808.4-3658 (401 Hz), NICER 2019 and 2022 outbursts: 2.00 +/- 0.06 Msun, 8.7 +/- 0.3 km and 1.93 +0.08 -0.09 Msun, 8.3 +/- 0.4 km; with an EOS-informed prior 1.98 +0.12 -0.14 Msun, 13.0 +0.3 -0.4 km and 1.46 +0.18 -0.17 Msun, 12.4 +/- 0.3 km. The two outbursts of one star disagree in mass, and the authors do not regard the results as robust — [Dorsman+25](https://arxiv.org/abs/2511.07152).
- SAX J1808.4-3658, RXTE: 0.8 < M < 1.7 Msun and 5 < R < 13 km at 3 sigma — [Morsink & Leahy 2011](https://arxiv.org/abs/0911.0887); 11.9 +0.5 -0.4 km if M is fixed at 1.7 Msun, whereas the free fit gives 1.13 Msun and 5.8 km, called unrealistic by its authors — [Salmi+18](https://arxiv.org/abs/1805.01149).
- SRGA J144459.2-604207 (447.87 Hz), NICER and IXPE: medians between 1.4 and 2.17 Msun and between 10.7 and 13.9 km depending on the data combination (one further fit, 1.015 Msun, is bad), partly at the prior bounds — [Dorsman+26](https://arxiv.org/abs/2605.18731).
- XTE J1814-338 (314.4 Hz), burst oscillations: 1.21 +/- 0.05 Msun, 7.0 +/- 0.4 km with a constrained background; 1.36 +/- 0.07 Msun, 9.9 +/- 0.4 km with a free one. The single-spot model does not reproduce the harmonic content — [Kini+24](https://arxiv.org/abs/2405.10717). Earlier limit: GM/(Rc^2) < 0.238 at 90 % — [Bhattacharyya+05](https://arxiv.org/abs/astro-ph/0402534).
- 4U 1636-536 (581.91 Hz), 2001 superburst: six background assumptions give 1.44-2.99 Msun and 8.6-15.9 km — [Kini+25](https://arxiv.org/abs/2506.03033).
- XTE J1807-294 (191 Hz): 3-sigma contours only; best fit 1.47 Msun, 14.7 km — [Leahy+11](https://arxiv.org/abs/1106.3131).
- IXPE alone gives geometry, not mass and radius: SAX J1808 has polarisation degree 2.9 +/- 0.5 %, inclination 60 +/- 1 deg and spot colatitudes of about 6 and 177 deg in a simplified two-point-spot model — [Papitto+26](https://arxiv.org/abs/2610.09477); SRGA J1444 has 2.3 +/- 0.4 % and a magnetic obliquity of about 10 deg — [Papitto+25](https://arxiv.org/abs/2408.00608).

### Inferences
- For tests that need a trustworthy M and R, the usable set is the seven rotation-powered pulsars. J1231 (EOS-informed radius prior) and J2124 (wide, no mass prior) carry little independent weight.
- 4U 1702-429 is left out on purpose: its published mass and radius (Nattila et al. 2017, arXiv:1709.09120; full text not opened here) come from burst cooling-tail spectra, not from pulse profiles.

### Gaps
- Leahy et al. 2008 and 2009 and Poutanen & Gierlinski 2003 give contours or fixed-mass fits, not a joint interval; the CSV holds what their text states.
- No new-target paper was found after the search of December 2026, but the arXiv listing interface was rate-limited; discovery relied on INSPIRE and web search, so a very recent preprint could be missing.

## 2. How do results for the same star differ between spot models, data sets and groups?

### Takeaway
The spot model changes the median radius by up to about 4 km (J0030, J0437), more than the quoted 68 % errors. J0740 is the most stable star; J0437 currently has two incompatible groups of radii near 11 and 13-14 km.

### Cited Findings
- **J0030, NICER 2017-2018 only:** ST-U 10.53, ST+PST 13.11, ST+PDT 11.16, PDT-U 13.12 km (medians) — [Vinciguerra+24, Table 7](https://arxiv.org/abs/2308.09469).
- **J0030, adding XMM-Newton:** PDT-U (14.44 km, 1.70 Msun) has the highest evidence, lnZ = -42677 against -42684 for ST+PDT (11.71 km, 1.40 Msun) and about -42711 or lower for ST+PST and ST-U. ST+PDT is stated to be more consistent with the gamma-ray emission — [Vinciguerra+24](https://arxiv.org/abs/2308.09469).
- **J0030, NICER to 2023 + XMM:** PDT-U moves to 12.68 km and is still mildly bimodal; ST+PDT stays at 11.63 +0.95 -0.89 km — [Kini+26](https://arxiv.org/abs/2602.23743).
- **J0030, all posteriors combined:** eight published posteriors, allowing for unknown correlations and systematics, give 1.53 +0.31 -0.27 Msun, 13.44 +2.95 -2.38 km, GM/(Rc^2) = 0.169 +0.018 -0.021 — [O'Connor+26](https://arxiv.org/abs/2604.11621).
- **J0030, atmosphere:** helium instead of hydrogen moves ST+PST from 13.11 to 15.39 km at equal evidence; for J0740 the shift is only 12.30 to 12.43 km — [Salmi+23](https://arxiv.org/abs/2308.09319).
- **J0740:** NICER-only medians are 11.29 km (Amsterdam) and 11.51 km (Illinois-Maryland); adding XMM raises them to 12.39 and 13.7 km — [Riley+21](https://arxiv.org/abs/2105.06980), [Miller+21](https://arxiv.org/abs/2105.06979). With 3.6 yr of data the groups agree better: 12.49 and 12.92 km — [Salmi+24a](https://arxiv.org/abs/2406.14466), [Dittmann+24](https://arxiv.org/abs/2406.14467). Replacing MultiNest by UltraNest changes nothing significant — [Hoogkamer+25](https://arxiv.org/abs/2502.13682).
- **J0740, field geometry:** a displaced dipole gives 12.55 +1.59 -0.93 km from X-rays alone and 11.59 +0.64 -0.57 km with radio polarisation — [Huang 26](https://arxiv.org/abs/2612.13835); an earlier shifted-dipole fit gave 13.28 +1.47 -1.07 km — [Huang+26](https://arxiv.org/abs/2609.37928).
- **J0030, independent check:** an independent rerun of the ST+PST analysis reproduces the 2019 result — [Afle+23](https://arxiv.org/abs/2304.01035).
- **J0437:** 11.36 km (CST+PDT) becomes 10.04 +0.67 -0.57 km when XMM is added, and 6.5-6.8 km for ST-U with an upper background limit or XMM — [Choudhury+24](https://arxiv.org/abs/2407.06789). With far-UV to hard X-ray data the Amsterdam/Toulouse result is 11.35 +0.40 -0.39 km — [Stammler+26](https://arxiv.org/abs/2610.41846), while the fit with a radio-polarisation prior gives 13.25 +0.34 -0.35 km, and without that prior two modes at 10.74 and 13.12 km — [Qi+26](https://arxiv.org/abs/2605.05429).
- **J0437, conflict in the literature:** [Miller+26](https://arxiv.org/abs/2512.08790) tabulates a median of 13.892 km (11.823-15.142), but [Stammler+26](https://arxiv.org/abs/2610.41846) quotes that paper as 14.12 +1.37 -2.24 km. The CSV uses the original table.
- **J1231, prior dependence:** the EOS-informed radius prior gives 12.60 km, a flat 10-14 km prior 13.52 km, a flat 8-16 km prior 14.74 km (not converged) — [Salmi+24b](https://arxiv.org/abs/2409.14923). A spherical-star analysis gives 9.91 km — [Qi+25](https://arxiv.org/abs/2502.09147).
- **J0614:** ST-U 9.1 +/- 0.7, ST+PDT 10.29, PDT-U 10.9 km — [Mauviard+25](https://arxiv.org/abs/2506.14883); Illinois-Maryland 11.16 km (3 circles), with 2 circles or 2 ovals disfavoured by about 10-11 in lnZ — [Miller+26b](https://arxiv.org/abs/2609.00965).
- **EOS-informed priors move the radius:** J0437 becomes 11.00 +0.49 -0.48 km (CS prior) or 12.81 +0.30 -0.51 km (PP prior) — [Hoogkamer+26](https://arxiv.org/abs/2510.27619).

### Inferences
- Any use with a quasi-universal relation should run over at least two posteriors per star (one per group or mode), not over a single headline value.
- EOS-informed posteriors (J1231 headline; Hoogkamer+26; two SAX J1808 runs) already contain an EOS model. Using them to test or apply an EOS-insensitive relation would be circular.

### Gaps
- In Vinciguerra+24 Table 7 the NICER+XMM radius is identical for ST-U and ST+PST (15.12 +0.64 -1.31 km). It may be a duplication in the paper; this was not checked against the samples.

## 3. How is the oblate shape treated, and which quasi-universal relations are used?

### Takeaway
Practically all analyses use the oblate Schwarzschild approximation with the AlGendy & Morsink (2014) relations for shape and surface gravity, functions of GM/(R_eq c^2) and Omega^2 R_eq^3/(GM) only. For the present pulsars the shape error is below the statistical error, but the J1614 paper found that refitting these relations moves the radius by about 180 m, and two 2026 papers ask for better ones.

### Cited Findings
Notation: C = GM/(R_eq c^2), eps = Omega^2 R_eq^3/(GM), theta = colatitude.
- **Method:** photons leave an oblate surface, travel in the Schwarzschild metric, and Doppler effects are added as for a spherical star — [Morsink+07](https://arxiv.org/abs/astro-ph/0703123). Frame dragging and the quadrupole of the exterior metric are neglected.
- **First shape relation:** R(theta)/R_eq as a Legendre series with coefficients in C and eps; stated error below 1 % — [Morsink+07](https://arxiv.org/abs/astro-ph/0703123).
- **Relation in use (AM14), shape:** R(theta) = R_eq [1 + eps (-0.788 + 1.030 C) cos^2 theta], fit scatter 0.001, fitted for eps <= 0.1 — [AlGendy & Morsink 2014, Eqs. 20-21, Table 1](https://arxiv.org/abs/1404.0609).
- **Relation in use (AM14), gravity, slow rotation:** g/g0 = 1 + eps (-0.791 + 0.776 C) sin^2 theta + eps (1.138 - 1.431 C) cos^2 theta, scatter 0.001; extra eps^2 and eps^3 terms for fast rotation have scatter 0.007-0.016 — [AlGendy & Morsink 2014, Eqs. 48-50, Tables 4-5](https://arxiv.org/abs/1404.0609).
- **Who uses it:** AM14 is used in all NICER analyses of rotation-powered pulsars and also for SAX J1808, SRGA J1444, XTE J1814 and 4U 1636 — [Ngo+26](https://arxiv.org/abs/2608.27744). X-PSI also applies the gravity relation in its prior, 13.7 <= log10 g(theta) <= 15.0 — [Riley+21](https://arxiv.org/abs/2105.06980).
- **Exception:** Qi+25 (J1231) uses a spherical star — [Qi+25](https://arxiv.org/abs/2502.09147).

Accuracy statements:
- At about 200 Hz the spherical approximation is wrong by 1.5 % in the example shown, the oblate one by about 0.1 %, mostly from the shape formula; at 600 Hz the oblate one is off by a few per cent — [Bogdanov+19](https://arxiv.org/abs/1912.05707). Dittmann+24 quote <~ 0.1 % at a few hundred Hz — [Dittmann+24](https://arxiv.org/abs/2406.14467).
- With synthetic one-spot profiles, AM14 with its original coefficients recovers R_eq to 7.6 % or better even for the fastest star tested (1045.7 Hz), and the shape error is below the statistical error — [Silva+21](https://arxiv.org/abs/2008.05565). The same paper gives an elliptical formula with separate slow (eps <= 0.25) and fast (eps >= 0.2) coefficients.
- Comparison of five shape functions with RNS surfaces for 7 EOSs: for a J0740-like star the AM14 error is <= 0.2 % in R and its derivative, but the solid angle of a spot near the limb can be wrong by about 10 % over about 20 % of the phase. A simple correction in colatitude, C and eps brings AM14, the Silva formula and the neural-network formula to within about +/- 0.5 %, with no visible EOS dependence — [Ngo+26](https://arxiv.org/abs/2608.27744).
- For the neural-network shape formula (Papigkiotis+25), using the fitted instead of the true polar radius raises the maximum error from 0.25 % to 2.77 %: the polar radius is the bottleneck — [Ngo+26](https://arxiv.org/abs/2608.27744).
- The oblate approximation also makes the redshift depend slightly on latitude: flux error below 1 % for the NICER pulsars, up to 3 % at 600 Hz; a correction is given — [Jakab & Morsink 25](https://arxiv.org/abs/2507.02234).
- J2124 paper: the X-PSI oblateness formula deviates from realistic EOSs for C <~ 0.15 — [Gonzalez-Caniulef+26](https://arxiv.org/abs/2607.03721).

Refit for one star, the closest precedent for the project — all from [Mauviard+26](https://arxiv.org/abs/2609.00172):
- AM14 rests on "only seven distinct EoS". The authors refit with 1000 CUTER EOSs, LORENE/nrotstar and symbolic regression (PySR), at the spin and mass of J1614.
- New form: R(theta) = R_eq [1 + Rbar cos^2 theta], Rbar = eps (0.615 - 2.0 C - 0.0539/C^2 + 0.00079/C^4); g/g0 = 0.9985 + eps [-0.5454 + (1.504 + 0.2422 C) cos^2 theta - 0.6679 C cos^4 theta].
- AM14 residuals are asymmetric, about 10 % (up to 15 % for the oblateness); the new fit has 2 % (oblateness) and 0.03 % (gravity).
- Effect on J1614: median radius about 180 m larger and the 68 % interval about 180 m wider. If the trend extends to other pulsars, they expect those radii to increase too; they stress that the refit holds only for J1614.

### Inferences
- Own estimate from the headline medians: eps is 0.009-0.017 (J0437), 0.018-0.019 (J0030), 0.023-0.029 (J0614), 0.034-0.037 (J0740), 0.016 (J1614), 0.042 (J1231). AM14 then gives (R_pole - R_eq)/R_eq between -0.6 % and -2.8 %. All lie inside eps <= 0.1; 4U 1636 at 581.91 Hz would be near 0.2 and lies outside.
- Own check of the printed J1614 coefficients: they must not be used outside the J1614 range. For J1231 (C = 0.122) they give +1.4 %, a prolate star, because large terms cancel. The authors say the fit is specific to J1614's mass and spin.
- Entry point for improved relations: R_pole/R_eq (or the eccentricity) and g(theta) as functions of (C, eps), calibrated on many EOSs for eps <= 0.1 and C = 0.10-0.30, plus the derivative dR/dtheta.

### Gaps
- No analysis was found that repeats a full inference with a corrected shape for any star other than J1614.
- The statement that the J1614 shift applies to other stars is an expectation of the authors, not a computed result.

## 4. Are posterior samples public?

### Takeaway
Yes for almost every result, on Zenodo and under CC-BY in most cases. Small mass-radius files exist for most headline runs. Exceptions: Miller+26 on J0437 (on request), J2124 (contours only so far), and Huang, Salmi & Chen (no link found).

### Cited Findings
Record pages, file lists and README previews were read; no data file was downloaded.

| Star | Result | Record | Mass-radius file and columns, as described on the record |
|---|---|---|---|
| J0030 | Riley+19 | [3386449](https://doi.org/10.5281/zenodo.3386449) | one 896 MB archive; columns not described on the page |
| J0030 | Miller+19 | [3473466](https://doi.org/10.5281/zenodo.3473466) | `J0030_2spot_RM.txt`, `J0030_3spot_RM.txt` and `*_full.txt`; the name RM suggests radius, mass |
| J0030 | Vinciguerra+24 | [8239000](https://doi.org/10.5281/zenodo.8239000) | one 6.9 GB archive with "summarised" samples |
| J0030 | Kini+26 | [18741942](https://doi.org/10.5281/zenodo.18741942) | `equal_weight_samples_PDTU.txt`: mass, radius; `weighted_samples_PDTU.txt`: weight, mass, radius; 68 and 95 % contours |
| J0030 | O'Connor+26 | [24514665](https://doi.org/10.5281/zenodo.24514665) | `combined_posterior.txt` (0.5 MB); `datafiles.zip` (33 MB) holds the input posteriors of the various papers |
| J0740 | Riley+21 | [4697625](https://doi.org/10.5281/zenodo.4697625) | 8 GB archive; later version [5735003](https://doi.org/10.5281/zenodo.5735003) adds a 97 MB headline run |
| J0740 | Miller+21 | [4670689](https://doi.org/10.5281/zenodo.4670689) | `*_RM.txt` hold only radius and mass, `*_full.txt` all parameters |
| J0740 | Salmi+22 | [6827537](https://doi.org/10.5281/zenodo.6827537) | 11.6 GB archive |
| J0740, J0030 | Salmi+23 (atmospheres) | [7449786](https://doi.org/10.5281/zenodo.7449786) | 514 MB light and 4.8 GB full archive |
| J0740 | Salmi+24a | [10519473](https://doi.org/10.5281/zenodo.10519473) | `mr_samples_and_contours.tar.gz` (41 MB) |
| J0740 | Dittmann+24 | [10215109](https://doi.org/10.5281/zenodo.10215109) | `J0740_NICERXMM_full_mr.txt` (73 MB) is the primary mass-radius set; also helium and partial-ionisation runs |
| J0740 | Huang 26 | [25031116](https://doi.org/10.5281/zenodo.25031116) | mass, equatorial radius, weight; joint and X-ray-only fits |
| J0740, J0437 | Hoogkamer+26 | [19219643](https://doi.org/10.5281/zenodo.19219643) | 8 GB archive; `*_mr_samples` files: mass, radius (EOS-informed and EOS-agnostic) |
| J0437 | Choudhury+24 | [13766753](https://doi.org/10.5281/zenodo.13766753) | `headline_result_samples_and_contours.tar.gz` (22 MB) |
| J0437 | Qi+26 | [18092208](https://doi.org/10.5281/zenodo.18092208) | posterior files for four data combinations (366 MB) |
| J0437 | Stammler+26 | [23041300](https://doi.org/10.5281/zenodo.23041300) | `J0437_MR_headline_samples_and_contours.tar.gz` (2.5 MB), equally weighted |
| J1231 | Salmi+24b | [13358349](https://doi.org/10.5281/zenodo.13358349) | `mr_samples_and_contours.tar.gz` (80 MB) |
| J0614 | Mauviard+25 | [17380576](https://doi.org/10.5281/zenodo.17380576) | `Headline_Contours_and_Samples.tar.gz` (3.4 MB): samples mass, radius; contours radius, mass |
| J0614 | Miller+26b | [22131748](https://doi.org/10.5281/zenodo.22131748) | `J0614_NICER_rm.txt` (188 MB): weighted radius and mass; contours |
| J1614 | Mauviard+26 | [22163155](https://doi.org/10.5281/zenodo.22163155) | `MR_samples_and_contours_J1614.tar.gz` (8.6 MB): samples mass, radius; contours radius, mass |
| J2124 | Gonzalez-Caniulef+26 | [20640366](https://doi.org/10.5281/zenodo.20640366) | contours (radius, mass) and corner plots only; the rest is promised upon acceptance |
| SAX J1808 | Dorsman+25 | [17232362](https://doi.org/10.5281/zenodo.17232362) | full package (2.9 GB) with sampler outputs |
| SRGA J1444 | Dorsman+26 | [18376256](https://doi.org/10.5281/zenodo.18376256) | 1.9 GB data archive with equally weighted samples |
| XTE J1814 | Kini+24 | [8365643](https://doi.org/10.5281/zenodo.8365643) | one 27 GB archive |
| 4U 1636 | Kini+25 | [14850910](https://doi.org/10.5281/zenodo.14850910) | one 15 GB archive |

- Miller+26 (J0437): samples "available upon request to the corresponding author" — [arXiv:2512.08790](https://arxiv.org/abs/2512.08790).

### Inferences
- No record describes a separate compactness column in its mass-radius file. GM/(R_eq c^2) and eps can be computed sample by sample from mass, radius and the known spin, which keeps the M-R correlation. This is better than combining the quoted medians.
- Column order differs between records (mass first in X-PSI samples, radius first in contours and probably in the Illinois-Maryland files). Check that masses are 1-3 and radii 6-20 when reading.
- The small files (J0614, J1614, J0437 Stammler and Choudhury, J0740 Salmi+24a and Huang, J0030 Kini+26) cover six of the seven pulsars with about 100 MB in total; J1231 adds 80 MB.

### Gaps
- Columns inside the large archives (Riley+19, Vinciguerra+24, Salmi+22, Kini+24, Kini+25) could not be verified without a download.
- The column order of the Illinois-Maryland `RM` and `rm` files is inferred from names and descriptions, not from a header.

## 5. What accuracy is expected from future instruments, as of 2026?

### Takeaway
eXTP (approved, launch planned for 2030) expects +/- 5-10 % in radius for pulsars. NewAthena studies quote about +/- 300 m, but only from a workshop abstract. STROBE-X was not chosen in NASA's probe competition.

### Cited Findings
- **eXTP status:** fully approved for launch in 2030; the Large Area Detector is not in the adopted baseline; the Spectroscopy Focusing Array should exceed about 3300 cm^2 at 1.5 keV — [Zhang+25](https://arxiv.org/abs/2506.08101).
- **eXTP, rotation-powered pulsars:** radius +/- 5-10 %, mass +/- 5-10 %, for 1-2 Ms per source — [Li+25, Table 1](https://arxiv.org/abs/2506.08104).
- **eXTP, accreting pulsars:** radius +/- 5-10 %, mass +/- 10-15 %, for 100-600 ks per source. In one 100 ks simulation with polarimetric geometry the 68 % interval shrinks from about 0.20 to 0.13 Msun and from 0.19 to 0.11 km relative to NICER — [Li+25](https://arxiv.org/abs/2506.08104).
- **NICER reference:** tightest radius at that time about +/- 7 % (J0437) — [Li+25](https://arxiv.org/abs/2506.08104); Stammler+26 has since reached about +/- 3.5 % with multi-wavelength data — [Stammler+26](https://arxiv.org/abs/2610.41846).
- **NewAthena:** projected +/- 300 m per pulsar in about 200 ks, against about +/- 1 km today — [Mauviard & Guillot, workshop abstract, June 2026](https://workshops.ice.csic.es/event/10/contributions/249/).
- **STROBE-X:** proposed as a NASA probe in 2023 — [arXiv:2410.12015](https://arxiv.org/abs/2410.12015). NASA selected AXIS and PRIMA for study in October 2024 — [NASA](https://science.nasa.gov/astrophysics/programs/physics-of-the-cosmos/community/nasa-selects-axis-and-prima-for-studies/) — and advanced PRIMA, a far-infrared mission, on 23 September 2026 — [NASA](https://nasa.gov/news-release/nasa-selects-far-infrared-telescope-as-first-in-new-mission-class).
- **Spin dependence:** in simulations at 25-700 Hz with one spot configuration, the radius interval stops improving above about 200 Hz — [Bootsma+25](https://arxiv.org/abs/2502.07471).

### Inferences
- At +/- 300 m (about 2.5 %), a 180 m shift from the shape and gravity relations would no longer be negligible. That is the strongest practical argument for better relations.
- eXTP targets include accreting pulsars at 300-600 Hz, where eps leaves the AM14 calibration range for large radii.

### Gaps
- No peer-reviewed NewAthena pulse-profile forecast was found.
- NASA's pages do not mention STROBE-X; that it was not selected follows from the list of selected missions. No successor proposal was found.
