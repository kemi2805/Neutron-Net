| metric | N = 50 | N = 100 | N = 200 | N = 400 | N = 800 |
|---|---|---|---|---|---|
| held-out nMSE (Phase 6), test EOS | 1.5e-05 | 3.3e-06 (2.5e-06–4e-06) | 1.8e-06 (1.7e-06–1.9e-06) | 1.3e-06 (7.6e-07–1.8e-06) | 5.3e-07 (4.8e-07–5.7e-07) |
| median over channels of the median relative error | 0.00016 | 0.00011 (9.8e-05–0.00011) | 7.2e-05 (7e-05–7.5e-05) | 6.7e-05 (6.6e-05–6.8e-05) | 6.4e-05 (6.1e-05–6.7e-05) |
| worst channel's p99 relative error, rotating stars | 0.019 | 0.0076 (0.0066–0.0086) | 0.0053 (0.0049–0.0057) | 0.0048 (0.004–0.0055) | 0.0035 (0.0032–0.0038) |
| static row, largest absolute error | 0.026 | 0.0092 (0.0079–0.011) | 0.0064 (0.0057–0.007) | 0.0053 (0.0041–0.0066) | 0.003 (0.0028–0.0033) |
| PCA-16 on the same N EOS, held-out nMSE | 6.7e-05 | 3.3e-05 (3.2e-05–3.5e-05) | 2.7e-05 (2.6e-05–2.8e-05) | 2.5e-05 (2.5e-05–2.5e-05) | 2.4e-05 (2.4e-05–2.4e-05) |
| train EOS, learned codes (fit) | 9.1e-08 | 1.9e-07 (1.7e-07–2.1e-07) | 2.4e-07 (2.3e-07–2.6e-07) | 3.2e-07 (2.7e-07–3.7e-07) | 3.7e-07 (3.4e-07–4.4e-07) |
| generalisation gap: held-out minus train-fit nMSE | 1.4e-05 | 3.1e-06 (2.3e-06–3.8e-06) | 1.6e-06 (1.4e-06–1.7e-06) | 9.8e-07 (3.9e-07–1.6e-06) | 1.6e-07 (1.3e-07–2e-07) |
| train EOS, codes re-fitted from z = 0 | 6.8e-07 | 2.3e-07 (2.2e-07–2.4e-07) | 3.3e-07 (3.2e-07–3.5e-07) | 1e-06 (4.3e-07–1.6e-06) | 4.1e-07 (3.1e-07–4.9e-07) |
| decoder critical line: median |R - R_RNS| | 0.00021 | 0.00016 (0.00014–0.00017) | 0.0001 (8.7e-05–0.00012) | 9e-05 (6.3e-05–0.00012) | 8.1e-05 (6e-05–0.00011) |
| decoder floor of ln T/W, 2-D domain | 0.011 | 0.0035 (0.002–0.0051) | 0.0023 (0.0018–0.0028) | 0.0019 (0.0014–0.0023) | 0.0012 (0.00098–0.0015) |
| decoder floor of ln chi | 0.0019 | 0.00055 (0.00053–0.00057) | 0.00035 (0.00034–0.00037) | 0.00027 (0.00026–0.00028) | 0.00027 (0.00026–0.00027) |
| decoder floor of ln Ibar | 0.0044 | 0.0018 (0.0015–0.002) | 0.0013 (0.0013–0.0014) | 0.00088 (0.00088–0.00088) | 0.0007 (0.00068–0.00073) |
| decoder floor of ln C (includes the C_TOV head) | 0.1 | 0.042 (0.034–0.05) | 0.0021 (0.0014–0.0029) | 0.0016 (0.0015–0.0018) | 0.00097 (0.00067–0.0013) |
| decoder floor of ln M/M_TOV | 0.0049 | 0.0015 (0.0014–0.0016) | 0.0017 (0.0009–0.0025) | 0.00069 (0.00058–0.00081) | 0.0005 (0.00045–0.00055) |
| median decoder floor over observables | 0.0046 | 0.0016 (0.0015–0.0018) | 0.0013 (0.0011–0.0015) | 0.00078 (0.00073–0.00084) | 0.00059 (0.00057–0.00061) |
| 1 - R^2 of the C_TOV(z) head on test EOS | 3.9 | 0.74 (0.48–1) | 0.00084 (0.00059–0.0011) | 0.00099 (0.00069–0.0013) | 0.00029 (5.8e-05–0.00055) |
| 1 - Spearman, triples, own control | 0.3 | 0.15 (0.11–0.19) | 0.048 (0.047–0.048) | 0.048 (0.047–0.05) | 0.046 (0.044–0.047) |
| 1 - Spearman, triples, 800-EOS control | 0.3 | 0.15 (0.11–0.19) | 0.048 (0.047–0.049) | 0.049 (0.047–0.05) | 0.046 (0.044–0.047) |
| 1 - Spearman, Kepler pairs, 800-EOS control | 0.9 | 0.83 (0.82–0.83) | 0.21 (0.2–0.21) | 0.2 (0.2–0.2) | 0.21 (0.2–0.22) |
| 1 - Spearman, triples without C/sigma, 800-EOS control | 0.065 | 0.061 (0.055–0.068) | 0.058 (0.056–0.06) | 0.063 (0.058–0.068) | 0.064 (0.062–0.066) |
| 1 - Spearman, Kepler pairs without C/sigma, 800-EOS control | 0.33 | 0.34 (0.33–0.35) | 0.33 (0.32–0.34) | 0.33 (0.32–0.34) | 0.35 (0.34–0.36) |
| latent / model-free (800 EOS), triples without C/sigma, median | 1.261 | 1.372 (1.322–1.422) | 1.362 (1.309–1.415) | 1.377 (1.368–1.387) | 1.352 (1.344–1.366) |
| latent / model-free (800 EOS), Kepler pairs without C/sigma, median | 1.024 | 1.083 (1.055–1.111) | 1.054 (1.027–1.082) | 1.118 (1.067–1.169) | 1.096 (1.086–1.102) |
| model-free control fitted on N EOS: median excess scatter over the 800-EOS fit, triples | 0.0006 | 0.0038 (0.0003–0.0072) | 0.0036 (0.00022–0.0071) | 0.00074 (-6.7e-06–0.0015) | — |
| ... 95th percentile over triples | 0.031 | 0.02 (0.016–0.024) | 0.031 (0.014–0.048) | 0.012 (0.0092–0.014) | — |
| latent / model-free (800 EOS), triples, median | 1.552 | 1.552 (1.514–1.589) | 1.310 (1.299–1.322) | 1.352 (1.343–1.361) | 1.329 (1.313–1.341) |
| latent / model-free (800 EOS), Kepler, median | 1.244 | 1.295 (1.276–1.315) | 1.116 (1.066–1.167) | 1.183 (1.121–1.246) | 1.179 (1.171–1.187) |
| top-12 triples: median |ln latent(N)/latent(800)| | 1.1 | 0.66 (0.44–0.88) | 0.011 (0.0085–0.013) | 0.031 (0.0081–0.054) | 0.012 (0–0.027) |
| top-12 triples without C/sigma: median |ln latent(N)/latent(800, s0)| | 0.015 | 0.024 (0.022–0.026) | 0.017 (0.01–0.024) | 0.031 (0.012–0.051) | 0.0079 (0–0.015) |
| 1 - Spearman of latent(N) vs latent(800, s0), triples without C/sigma | 0.0038 | 0.003 (0.0023–0.0036) | 0.0027 (0.0016–0.0039) | 0.0014 (0.0014–0.0014) | 0.00077 (0–0.002) |
| population scatter of R = M_crit(y=1)/M_TOV: latent / RNS lines | 0.852 | 0.969 (0.964–0.975) | 0.990 (0.961–1.019) | 1.033 (0.873–1.192) | 1.075 (1.004–1.139) |
| latent scatter of chi at fixed (Ibar, T/W) | 0.002 | 0.0018 (0.0017–0.0018) | 0.0018 (0.0018–0.0019) | 0.0018 (0.0018–0.0019) | 0.0017 (0.0016–0.0018) |
| chi(Ibar, T/W), latent / model-free at the slow-rotation edge u = 0.2 | 15 | 12 (11–13) | 11 (9.1–14) | 12 (9.8–14) | 7.2 (6.2–8) |
| chi(Ibar, T/W), latent / model-free in the interior 0.3 <= u <= 0.95 | 1.3 | 1.2 (1.2–1.3) | 1.3 (1.2–1.3) | 1.3 (1.3–1.3) | 1.2 (1.2–1.2) |
| chi(Ibar, T/W), latent / model-free over the whole 2-D domain (search) | 1.955 | 1.742 (1.688–1.795) | 1.791 (1.747–1.835) | 1.809 (1.792–1.826) | 1.690 (1.615–1.735) |
| chi(Ibar, T/W), latent scatter at u = 0.2 (median over x) | 0.0065 | 0.0049 (0.0043–0.0055) | 0.0045 (0.0036–0.0054) | 0.0046 (0.0037–0.0055) | 0.003 (0.0026–0.0033) |
| chi(Ibar, T/W), model-free (degree 12) spread at u = 0.2 | 0.00042 | 0.00042 (0.00039–0.00044) | 0.00039 (0.00039–0.0004) | 0.00038 (0.00038–0.00038) | 0.00041 (0.00041–0.00041) |
| latent scatter of Ibar at fixed (C, chi) | 0.088 | 0.065 (0.057–0.073) | 0.024 (0.023–0.024) | 0.027 (0.026–0.027) | 0.025 (0.024–0.026) |

| metric | b (y ∝ N^-b) | y(1e4) | y(1e5) | y(1e6) | with a constant: c | b | y(1e6) |
|---|---|---|---|---|---|---|---|
| held-out nMSE (Phase 6), test EOS | 1.02 ± 0.12 | 3.9e-08 | 3.8e-09 | 3.7e-10 | 3.9e-07 | 1.43 | 3.9e-07 |
| median over channels of the median relative error | 0.28 ± 0.05 | 2.9e-05 | 1.5e-05 | 7.9e-06 | 6.1e-05 | 1.36 | 6.1e-05 |
| worst channel's p99 relative error, rotating stars | 0.48 ± 0.08 | 0.00097 | 0.00032 | 0.00011 | 0.0036 | 1.71 | 0.0036 |
| static row, largest absolute error | 0.64 ± 0.08 | 0.00058 | 0.00013 | 3e-05 | 0.0027 | 1.26 | 0.0027 |
| PCA-16 on the same N EOS, held-out nMSE | 0.26 ± 0.06 | 1.1e-05 | 6.2e-06 | 3.4e-06 | 2.4e-05 | 2.25 | 2.4e-05 |
| train EOS, learned codes (fit) | -0.42 ± 0.06 | 1.2e-06 | 3.1e-06 | 8.3e-06 | 1.7e-07 | 0.05 | 1.7e-07 |
| generalisation gap: held-out minus train-fit nMSE | 1.50 ± 0.16 | 4.2e-09 | 1.3e-10 | 4.3e-12 | 0 | 1.49 | 3.7e-12 |
| decoder critical line: median |R - R_RNS| | 0.34 ± 0.09 | 3.1e-05 | 1.4e-05 | 6.5e-06 | 6e-05 | 1.00 | 6e-05 |
| decoder floor of ln T/W, 2-D domain | 0.64 ± 0.14 | 0.00022 | 5.1e-05 | 1.2e-05 | 0.0013 | 2.72 | 0.0013 |
| decoder floor of ln chi | 0.54 ± 0.11 | 5.5e-05 | 1.6e-05 | 4.5e-06 | 0.00027 | 2.35 | 0.00027 |
| decoder floor of ln Ibar | 0.57 ± 0.06 | 0.00015 | 4e-05 | 1.1e-05 | 0.00062 | 1.27 | 0.00062 |
| decoder floor of ln C (includes the C_TOV head) | 1.71 ± 0.26 | 8.3e-06 | 1.6e-07 | 3.2e-09 | 0.00085 | 3.00 | 0.00085 |
| decoder floor of ln M/M_TOV | 0.70 ± 0.12 | 8e-05 | 1.6e-05 | 3.1e-06 | 0.00047 | 1.54 | 0.00047 |
| median decoder floor over observables | 0.63 ± 0.07 | 0.00011 | 2.6e-05 | 6e-06 | 0.00053 | 1.32 | 0.00053 |
| 1 - R^2 of the C_TOV(z) head on test EOS | 3.58 ± 0.61 | 1.1e-08 | 2.9e-12 | 7.5e-16 | 0 | 1.64 | 6.7e-10 |
| 1 - Spearman, triples, 800-EOS control | 0.60 ± 0.13 | 0.008 | 0.002 | 0.0005 | 0.043 | 2.21 | 0.043 |
| 1 - Spearman, Kepler pairs, 800-EOS control | 0.58 ± 0.13 | 0.038 | 0.01 | 0.0026 | 0.18 | 1.81 | 0.18 |
| 1 - Spearman, triples without C/sigma, 800-EOS control | -0.01 ± 0.03 | 0.065 | 0.067 | 0.069 | 0.061 | 3.00 | 0.061 |
| 1 - Spearman, Kepler pairs without C/sigma, 800-EOS control | -0.01 ± 0.01 | 0.36 | 0.37 | 0.38 | 0.34 | 0.05 | 0.34 |
| model-free control fitted on N EOS: median excess scatter over the 800-EOS fit, triples | -0.31 ± 1.04 | 0.0045 | 0.0092 | 0.019 | 0.00025 | 2.87 | 0.00025 |
| ... 95th percentile over triples | 0.38 ± 0.28 | 0.004 | 0.0017 | 0.00068 | 0.0067 | 0.78 | 0.0067 |
| top-12 triples: median |ln latent(N)/latent(800)| | 1.64 ± 0.51 | 0.00012 | 2.7e-06 | 6.1e-08 | 0.0074 | 3.00 | 0.0074 |
| top-12 triples without C/sigma: median |ln latent(N)/latent(800, s0)| | 0.13 ± 0.21 | 0.011 | 0.0081 | 0.006 | 0 | 0.19 | 0.0028 |
| 1 - Spearman of latent(N) vs latent(800, s0), triples without C/sigma | 0.59 ± 0.22 | 0.0002 | 5e-05 | 1.3e-05 | 0 | 0.87 | 8.7e-07 |
| chi(Ibar, T/W), latent / model-free at the slow-rotation edge u = 0.2 | 0.23 ± 0.07 | 4.5 | 2.7 | 1.6 | 0 | 0.24 | 1.4 |
| chi(Ibar, T/W), latent / model-free in the interior 0.3 <= u <= 0.95 | 0.02 ± 0.01 | 1.2 | 1.1 | 1.1 | 1.3 | 3.00 | 1.3 |
| chi(Ibar, T/W), latent scatter at u = 0.2 (median over x) | 0.24 ± 0.07 | 0.0017 | 0.001 | 0.00058 | 2.6e-05 | 0.25 | 0.00054 |
