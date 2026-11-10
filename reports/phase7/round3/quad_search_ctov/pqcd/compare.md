# Latent prediction against measurement: sets of four observables, `frames_pqcd_v1v2_64x32.h5`, u ≥ 0.45

Latent: median over resolvable test stars of the decoder's tightest scatter (no fit). Measured: robust σ of a degree-8 polynomial (triples: 12) fitted on the train EOSs, on the test EOSs. In %.

| decoder | pairs (subset, dependent) | Spearman, all pairs | Spearman, latent's dependent per subset | Spearman, tightest member per subset | Spearman of the gain over the best triple | latent / measured, median |
|---|---|---|---|---|---|---|
| decoder z=16 (M_z16_ms4) | 434 (126 subsets) | 0.976 | 0.994 | 0.995 | 0.783 | 1.50 |
| decoder z=16 (M_z16_s1_ms4) | 437 (126 subsets) | 0.977 | 0.993 | 0.994 | 0.758 | 1.46 |
| decoder z=16 (M_z16_s2_ms4) | 432 (126 subsets) | 0.976 | 0.994 | 0.995 | 0.791 | 1.47 |

## decoder z=16 (M_z16_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | M0_M(Ibar, C, Qbar) | 0.024 | 0.021 | 11 | 0.01 | 0.006 | 0.375 → 15.5× | 0.230 → 11.2× |
| 2 | M0_M(Rp_Re, Ibar, C) | 0.030 | 0.015 | 3 | 0.01 | 0.006 | 0.273 → 9.0× | 0.158 → 10.5× |
| 3 | M0_M(Ibar, TW, C) | 0.034 | 0.017 | 4 | 0.01 | 0.006 | 0.383 → 11.4× | 0.180 → 10.7× |
| 4 | Rp_Re(TW, C, Qbar) | 0.036 | 0.014 | 2 | 0.01 | 0.012 | 0.997 → 28.0× | 0.714 → 50.2× |
| 5 | M0_M(Rp_Re, TW, C) | 0.038 | 0.020 | 9 | 0.02 | 0.006 | 0.273 → 7.2× | 0.158 → 7.9× |
| 6 | M0_M(chi, Ibar, C) | 0.039 | 0.019 | 7 | 0.02 | 0.006 | 0.400 → 10.4× | 0.199 → 10.2× |
| 7 | M0_M(Rp_Re, chi, TW) | 0.040 | 0.059 | 18 | 0.03 | 0.006 | 0.386 → 9.7× | 0.297 → 5.1× |
| 8 | M0_M(Rp_Re, TW, Qbar) | 0.040 | 0.019 | 6 | 0.02 | 0.006 | 0.512 → 12.9× | 0.317 → 16.4× |
| 9 | M0_M(TW, C, Qbar) | 0.041 | 0.020 | 10 | 0.01 | 0.006 | 0.375 → 9.2× | 0.180 → 8.8× |
| 10 | M0_M(Rp_Re, C, Qbar) | 0.041 | 0.020 | 8 | 0.02 | 0.006 | 0.273 → 6.7× | 0.158 → 8.1× |
| 11 | Rp_Re(Ibar, TW, C) | 0.043 | 0.013 | 1 | 0.01 | 0.012 | 0.997 → 23.4× | 0.714 → 56.3× |
| 12 | M0_M(Rp_Re, Ibar, TW) | 0.045 | 0.022 | 12 | 0.02 | 0.006 | 0.512 → 11.3× | 0.317 → 14.4× |
| 13 | M0_M(chi, C, Qbar) | 0.049 | 0.025 | 13 | 0.02 | 0.006 | 0.375 → 7.7× | 0.199 → 8.1× |
| 14 | M0_M(Rp_Re, chi, C) | 0.058 | 0.035 | 16 | 0.04 | 0.006 | 0.273 → 4.7× | 0.158 → 4.5× |
| 15 | chi(Ibar, TW, Qbar) | 0.064 | 0.019 | 5 | 0.12 | 0.027 | 0.248 → 3.9× | 0.120 → 6.3× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rp_Re(C, Ibar, TW) | 0.013 | 0.043 | 11 |
| 2 | Rp_Re(C, Qbar, TW) | 0.014 | 0.036 | 4 |
| 3 | M0_M(C, Ibar, Rp_Re) | 0.015 | 0.030 | 2 |
| 4 | M0_M(C, Ibar, TW) | 0.017 | 0.034 | 3 |
| 5 | chi(Ibar, Qbar, TW) | 0.019 | 0.064 | 15 |
| 6 | M0_M(Qbar, Rp_Re, TW) | 0.019 | 0.040 | 8 |
| 7 | M0_M(C, Ibar, chi) | 0.019 | 0.039 | 6 |
| 8 | M0_M(C, Qbar, Rp_Re) | 0.020 | 0.041 | 10 |
| 9 | M0_M(C, Rp_Re, TW) | 0.020 | 0.038 | 5 |
| 10 | M0_M(C, Qbar, TW) | 0.020 | 0.041 | 9 |
| 11 | M0_M(C, Ibar, Qbar) | 0.021 | 0.024 | 1 |
| 12 | M0_M(Ibar, Rp_Re, TW) | 0.022 | 0.045 | 12 |
| 13 | M0_M(C, Qbar, chi) | 0.025 | 0.049 | 13 |
| 14 | Rp_Re(C, Qbar, chi) | 0.027 | 0.073 | 16 |
| 15 | M0_M(Ibar, Qbar, Rp_Re) | 0.028 | 0.075 | 17 |

Which fourth member tightens chi(Ibar, TW) (latent 0.267, measured 0.140)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| Qbar | 0.064 | 0.019 | 4.2× | 7.4× |
| M0_M | 0.111 | 0.057 | 2.4× | 2.5× |
| OmK | 0.118 | 0.060 | 2.3× | 2.4× |
| C | 0.122 | 0.061 | 2.2× | 2.3× |
| Rp_Re | 0.126 | 0.063 | 2.1× | 2.2× |
| eta | 0.127 | 0.063 | 2.1× | 2.2× |
| R | 0.139 | 0.096 | 1.9× | 1.5× |
| M | 0.210 | 0.133 | 1.3× | 1.1× |
| lnCTOV | 0.213 | 0.130 | 1.3× | 1.1× |

Which fourth member tightens Ibar(chi, Qbar) (latent 0.437, measured 0.239)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.103 | 0.031 | 4.3× | 7.7× |
| M0_M | 0.168 | 0.081 | 2.6× | 2.9× |
| OmK | 0.186 | 0.088 | 2.4× | 2.7× |
| eta | 0.200 | 0.093 | 2.2× | 2.6× |
| C | 0.200 | 0.093 | 2.2× | 2.6× |
| Rp_Re | 0.218 | 0.101 | 2.0× | 2.4× |
| R | 0.246 | 0.162 | 1.8× | 1.5× |
| M | 0.356 | 0.226 | 1.2× | 1.1× |
| lnCTOV | 0.366 | 0.223 | 1.2× | 1.1× |

Which fourth member tightens Qbar(chi, Ibar) (latent 0.513, measured 0.277)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.104 | 0.030 | 4.9× | 9.4× |
| M0_M | 0.187 | 0.089 | 2.7× | 3.1× |
| C | 0.215 | 0.101 | 2.4× | 2.8× |
| OmK | 0.220 | 0.102 | 2.3× | 2.7× |
| eta | 0.234 | 0.107 | 2.2× | 2.6× |
| Rp_Re | 0.250 | 0.116 | 2.0× | 2.4× |
| R | 0.286 | 0.186 | 1.8× | 1.5× |
| M | 0.418 | 0.265 | 1.2× | 1.0× |
| lnCTOV | 0.423 | 0.256 | 1.2× | 1.1× |

## decoder z=16 (M_z16_s1_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | M0_M(Ibar, C, Qbar) | 0.028 | 0.021 | 11 | 0.02 | 0.008 | 0.325 → 11.4× | 0.230 → 11.2× |
| 2 | M0_M(Rp_Re, Ibar, C) | 0.036 | 0.015 | 3 | 0.02 | 0.008 | 0.246 → 6.9× | 0.158 → 10.5× |
| 3 | M0_M(Ibar, TW, C) | 0.039 | 0.017 | 4 | 0.01 | 0.008 | 0.340 → 8.8× | 0.180 → 10.7× |
| 4 | M0_M(Rp_Re, TW, C) | 0.042 | 0.020 | 9 | 0.03 | 0.008 | 0.246 → 5.8× | 0.158 → 7.9× |
| 5 | M0_M(Rp_Re, chi, TW) | 0.043 | 0.059 | 18 | 0.03 | 0.008 | 0.391 → 9.0× | 0.297 → 5.1× |
| 6 | M0_M(chi, Ibar, C) | 0.044 | 0.019 | 7 | 0.02 | 0.008 | 0.369 → 8.3× | 0.199 → 10.2× |
| 7 | M0_M(Rp_Re, TW, Qbar) | 0.045 | 0.019 | 6 | 0.02 | 0.008 | 0.477 → 10.7× | 0.317 → 16.4× |
| 8 | Rp_Re(TW, C, Qbar) | 0.047 | 0.014 | 2 | 0.01 | 0.018 | 0.942 → 20.2× | 0.714 → 50.2× |
| 9 | M0_M(TW, C, Qbar) | 0.047 | 0.020 | 10 | 0.02 | 0.008 | 0.325 → 7.0× | 0.180 → 8.8× |
| 10 | M0_M(Rp_Re, C, Qbar) | 0.047 | 0.020 | 8 | 0.03 | 0.008 | 0.246 → 5.3× | 0.158 → 8.1× |
| 11 | Rp_Re(Ibar, TW, C) | 0.047 | 0.013 | 1 | 0.01 | 0.018 | 0.942 → 20.1× | 0.714 → 56.3× |
| 12 | M0_M(Rp_Re, Ibar, TW) | 0.050 | 0.022 | 12 | 0.02 | 0.008 | 0.530 → 10.6× | 0.317 → 14.4× |
| 13 | M0_M(chi, C, Qbar) | 0.056 | 0.025 | 13 | 0.03 | 0.008 | 0.325 → 5.8× | 0.199 → 8.1× |
| 14 | M0_M(Rp_Re, chi, C) | 0.066 | 0.035 | 16 | 0.05 | 0.008 | 0.246 → 3.7× | 0.158 → 4.5× |
| 15 | chi(Ibar, TW, Qbar) | 0.071 | 0.019 | 5 | 0.14 | 0.040 | 0.221 → 3.1× | 0.120 → 6.3× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rp_Re(C, Ibar, TW) | 0.013 | 0.047 | 11 |
| 2 | Rp_Re(C, Qbar, TW) | 0.014 | 0.047 | 8 |
| 3 | M0_M(C, Ibar, Rp_Re) | 0.015 | 0.036 | 2 |
| 4 | M0_M(C, Ibar, TW) | 0.017 | 0.039 | 3 |
| 5 | chi(Ibar, Qbar, TW) | 0.019 | 0.071 | 15 |
| 6 | M0_M(Qbar, Rp_Re, TW) | 0.019 | 0.045 | 7 |
| 7 | M0_M(C, Ibar, chi) | 0.019 | 0.044 | 6 |
| 8 | M0_M(C, Qbar, Rp_Re) | 0.020 | 0.047 | 10 |
| 9 | M0_M(C, Rp_Re, TW) | 0.020 | 0.042 | 4 |
| 10 | M0_M(C, Qbar, TW) | 0.020 | 0.047 | 9 |
| 11 | M0_M(C, Ibar, Qbar) | 0.021 | 0.028 | 1 |
| 12 | M0_M(Ibar, Rp_Re, TW) | 0.022 | 0.050 | 12 |
| 13 | M0_M(C, Qbar, chi) | 0.025 | 0.056 | 13 |
| 14 | Rp_Re(C, Qbar, chi) | 0.027 | 0.082 | 16 |
| 15 | M0_M(Ibar, Qbar, Rp_Re) | 0.028 | 0.084 | 17 |

Which fourth member tightens chi(Ibar, TW) (latent 0.240, measured 0.140)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| Qbar | 0.071 | 0.019 | 3.4× | 7.4× |
| M0_M | 0.125 | 0.057 | 1.9× | 2.5× |
| OmK | 0.132 | 0.060 | 1.8× | 2.4× |
| C | 0.137 | 0.061 | 1.8× | 2.3× |
| Rp_Re | 0.141 | 0.063 | 1.7× | 2.2× |
| eta | 0.142 | 0.063 | 1.7× | 2.2× |
| R | 0.151 | 0.096 | 1.6× | 1.5× |
| M | 0.189 | 0.133 | 1.3× | 1.1× |
| lnCTOV | 0.192 | 0.130 | 1.3× | 1.1× |

Which fourth member tightens Ibar(chi, Qbar) (latent 0.401, measured 0.239)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.111 | 0.031 | 3.6× | 7.7× |
| M0_M | 0.183 | 0.081 | 2.2× | 2.9× |
| OmK | 0.201 | 0.088 | 2.0× | 2.7× |
| C | 0.217 | 0.093 | 1.8× | 2.6× |
| eta | 0.218 | 0.093 | 1.8× | 2.6× |
| Rp_Re | 0.236 | 0.101 | 1.7× | 2.4× |
| R | 0.258 | 0.162 | 1.6× | 1.5× |
| M | 0.333 | 0.226 | 1.2× | 1.1× |
| lnCTOV | 0.336 | 0.223 | 1.2× | 1.1× |

Which fourth member tightens Qbar(chi, Ibar) (latent 0.467, measured 0.277)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.112 | 0.030 | 4.2× | 9.4× |
| M0_M | 0.204 | 0.089 | 2.3× | 3.1× |
| C | 0.235 | 0.101 | 2.0× | 2.8× |
| OmK | 0.240 | 0.102 | 1.9× | 2.7× |
| eta | 0.256 | 0.107 | 1.8× | 2.6× |
| Rp_Re | 0.272 | 0.116 | 1.7× | 2.4× |
| R | 0.298 | 0.186 | 1.6× | 1.5× |
| M | 0.386 | 0.265 | 1.2× | 1.0× |
| lnCTOV | 0.386 | 0.256 | 1.2× | 1.1× |

## decoder z=16 (M_z16_s2_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | M0_M(Ibar, C, Qbar) | 0.024 | 0.021 | 11 | 0.01 | 0.009 | 0.351 → 14.6× | 0.230 → 11.2× |
| 2 | M0_M(Rp_Re, Ibar, C) | 0.031 | 0.015 | 3 | 0.02 | 0.009 | 0.257 → 8.4× | 0.158 → 10.5× |
| 3 | M0_M(Ibar, TW, C) | 0.033 | 0.017 | 4 | 0.01 | 0.009 | 0.364 → 10.9× | 0.180 → 10.7× |
| 4 | M0_M(Rp_Re, TW, C) | 0.037 | 0.020 | 9 | 0.02 | 0.009 | 0.257 → 6.8× | 0.158 → 7.9× |
| 5 | M0_M(chi, Ibar, C) | 0.038 | 0.019 | 7 | 0.02 | 0.009 | 0.379 → 9.9× | 0.199 → 10.2× |
| 6 | Rp_Re(TW, C, Qbar) | 0.039 | 0.014 | 2 | 0.01 | 0.020 | 0.961 → 24.6× | 0.714 → 50.2× |
| 7 | M0_M(Rp_Re, TW, Qbar) | 0.040 | 0.019 | 6 | 0.02 | 0.009 | 0.500 → 12.5× | 0.317 → 16.4× |
| 8 | M0_M(Rp_Re, chi, TW) | 0.040 | 0.059 | 18 | 0.03 | 0.009 | 0.367 → 9.2× | 0.297 → 5.1× |
| 9 | M0_M(Rp_Re, C, Qbar) | 0.040 | 0.020 | 8 | 0.02 | 0.009 | 0.257 → 6.4× | 0.158 → 8.1× |
| 10 | M0_M(TW, C, Qbar) | 0.041 | 0.020 | 10 | 0.01 | 0.009 | 0.351 → 8.7× | 0.180 → 8.8× |
| 11 | Rp_Re(Ibar, TW, C) | 0.042 | 0.013 | 1 | 0.01 | 0.020 | 0.961 → 22.9× | 0.714 → 56.3× |
| 12 | M0_M(Rp_Re, Ibar, TW) | 0.044 | 0.022 | 12 | 0.02 | 0.009 | 0.500 → 11.3× | 0.317 → 14.4× |
| 13 | M0_M(chi, C, Qbar) | 0.049 | 0.025 | 13 | 0.02 | 0.009 | 0.351 → 7.2× | 0.199 → 8.1× |
| 14 | M0_M(Rp_Re, chi, C) | 0.057 | 0.035 | 16 | 0.04 | 0.009 | 0.257 → 4.5× | 0.158 → 4.5× |
| 15 | chi(Ibar, TW, Qbar) | 0.066 | 0.019 | 5 | 0.13 | 0.039 | 0.234 → 3.5× | 0.120 → 6.3× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rp_Re(C, Ibar, TW) | 0.013 | 0.042 | 11 |
| 2 | Rp_Re(C, Qbar, TW) | 0.014 | 0.039 | 6 |
| 3 | M0_M(C, Ibar, Rp_Re) | 0.015 | 0.031 | 2 |
| 4 | M0_M(C, Ibar, TW) | 0.017 | 0.033 | 3 |
| 5 | chi(Ibar, Qbar, TW) | 0.019 | 0.066 | 15 |
| 6 | M0_M(Qbar, Rp_Re, TW) | 0.019 | 0.040 | 7 |
| 7 | M0_M(C, Ibar, chi) | 0.019 | 0.038 | 5 |
| 8 | M0_M(C, Qbar, Rp_Re) | 0.020 | 0.040 | 9 |
| 9 | M0_M(C, Rp_Re, TW) | 0.020 | 0.037 | 4 |
| 10 | M0_M(C, Qbar, TW) | 0.020 | 0.041 | 10 |
| 11 | M0_M(C, Ibar, Qbar) | 0.021 | 0.024 | 1 |
| 12 | M0_M(Ibar, Rp_Re, TW) | 0.022 | 0.044 | 12 |
| 13 | M0_M(C, Qbar, chi) | 0.025 | 0.049 | 13 |
| 14 | Rp_Re(C, Qbar, chi) | 0.027 | 0.077 | 17 |
| 15 | M0_M(Ibar, Qbar, Rp_Re) | 0.028 | 0.069 | 16 |

Which fourth member tightens chi(Ibar, TW) (latent 0.253, measured 0.140)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| Qbar | 0.066 | 0.019 | 3.8× | 7.4× |
| M0_M | 0.111 | 0.057 | 2.3× | 2.5× |
| OmK | 0.118 | 0.060 | 2.1× | 2.4× |
| C | 0.122 | 0.061 | 2.1× | 2.3× |
| Rp_Re | 0.126 | 0.063 | 2.0× | 2.2× |
| eta | 0.126 | 0.063 | 2.0× | 2.2× |
| R | 0.138 | 0.096 | 1.8× | 1.5× |
| M | 0.197 | 0.133 | 1.3× | 1.1× |
| lnCTOV | 0.201 | 0.130 | 1.3× | 1.1× |

Which fourth member tightens Ibar(chi, Qbar) (latent 0.405, measured 0.239)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.105 | 0.031 | 3.9× | 7.7× |
| M0_M | 0.158 | 0.081 | 2.6× | 2.9× |
| OmK | 0.174 | 0.088 | 2.3× | 2.7× |
| eta | 0.188 | 0.093 | 2.2× | 2.6× |
| C | 0.189 | 0.093 | 2.1× | 2.6× |
| Rp_Re | 0.205 | 0.101 | 2.0× | 2.4× |
| R | 0.236 | 0.162 | 1.7× | 1.5× |
| M | 0.333 | 0.226 | 1.2× | 1.1× |
| lnCTOV | 0.338 | 0.223 | 1.2× | 1.1× |

Which fourth member tightens Qbar(chi, Ibar) (latent 0.472, measured 0.277)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.106 | 0.030 | 4.4× | 9.4× |
| M0_M | 0.174 | 0.089 | 2.7× | 3.1× |
| C | 0.202 | 0.101 | 2.3× | 2.8× |
| OmK | 0.206 | 0.102 | 2.3× | 2.7× |
| eta | 0.220 | 0.107 | 2.1× | 2.6× |
| Rp_Re | 0.235 | 0.116 | 2.0× | 2.4× |
| R | 0.273 | 0.186 | 1.7× | 1.5× |
| M | 0.391 | 0.265 | 1.2× | 1.0× |
| lnCTOV | 0.392 | 0.256 | 1.2× | 1.1× |
