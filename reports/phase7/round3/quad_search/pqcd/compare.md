# Latent prediction against measurement: sets of four observables, `frames_pqcd_v1v2_64x32.h5`, u ≥ 0.45

Latent: median over resolvable test stars of the decoder's tightest scatter (no fit). Measured: robust σ of a degree-8 polynomial (triples: 12) fitted on the train EOSs, on the test EOSs. In %.

| decoder | pairs (subset, dependent) | Spearman, all pairs | Spearman, latent's dependent per subset | Spearman, tightest member per subset | Spearman of the gain over the best triple | latent / measured, median |
|---|---|---|---|---|---|---|
| decoder z=16 (M_z16_ms4) | 431 (126 subsets) | 0.949 | 0.945 | 0.946 | 0.786 | 1.56 |
| decoder z=16 (M_z16_s1_ms4) | 430 (126 subsets) | 0.955 | 0.965 | 0.966 | 0.764 | 1.55 |
| decoder z=16 (M_z16_s2_ms4) | 437 (126 subsets) | 0.951 | 0.950 | 0.951 | 0.760 | 1.50 |

## decoder z=16 (M_z16_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | M0_M(Rp_Re, TW, Qbar) | 0.035 | 0.019 | 6 | 0.02 | 0.006 | 0.463 → 13.1× | 0.317 → 16.4× |
| 2 | M0_M(Rp_Re, chi, TW) | 0.038 | 0.059 | 18 | 0.03 | 0.006 | 0.361 → 9.5× | 0.297 → 5.1× |
| 3 | M0_M(Rp_Re, Ibar, TW) | 0.039 | 0.022 | 12 | 0.02 | 0.006 | 0.463 → 11.7× | 0.317 → 14.4× |
| 4 | chi(Ibar, TW, Qbar) | 0.066 | 0.019 | 5 | 0.14 | 0.025 | 0.217 → 3.3× | 0.120 → 6.3× |
| 5 | M0_M(Rp_Re, chi, Qbar) | 0.067 | 0.038 | 17 | 0.04 | 0.006 | 0.507 → 7.5× | 0.370 → 9.8× |
| 6 | M0_M(Rp_Re, Ibar, Qbar) | 0.071 | 0.028 | 15 | 0.06 | 0.006 | 0.507 → 7.1× | 0.375 → 13.5× |
| 7 | M0_M(Rp_Re, TW, C) | 0.078 | 0.020 | 9 | 0.05 | 0.006 | 0.285 → 3.7× | 0.158 → 7.9× |
| 8 | M0_M(Rp_Re, chi, Ibar) | 0.078 | 0.045 | 19 | 0.05 | 0.006 | 0.582 → 7.4× | 0.388 → 8.6× |
| 9 | chi(TW, M0_M, Qbar) | 0.094 | 0.052 | 21 | 0.14 | 0.025 | 0.217 → 2.3× | 0.120 → 2.3× |
| 10 | chi(Ibar, TW, M0_M) | 0.096 | 0.057 | 23 | 0.13 | 0.025 | 0.235 → 2.4× | 0.140 → 2.5× |
| 11 | chi(Rp_Re, TW, Qbar) | 0.104 | 0.057 | 24 | 0.08 | 0.025 | 0.217 → 2.1× | 0.120 → 2.1× |
| 12 | chi(TW, C, Qbar) | 0.105 | 0.056 | 22 | 0.04 | 0.025 | 0.217 → 2.1× | 0.120 → 2.1× |
| 13 | chi(Ibar, TW, C) | 0.106 | 0.061 | 25 | 0.04 | 0.025 | 0.235 → 2.2× | 0.140 → 2.3× |
| 14 | chi(Rp_Re, Ibar, TW) | 0.108 | 0.063 | 27 | 0.08 | 0.025 | 0.235 → 2.2× | 0.140 → 2.2× |
| 15 | M0_M(Rp_Re, chi, C) | 0.109 | 0.035 | 16 | 0.09 | 0.006 | 0.285 → 2.6× | 0.158 → 4.5× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rp_Re(C, Ibar, TW) | 0.013 | 0.354 | 64 |
| 2 | Rp_Re(C, Qbar, TW) | 0.014 | 0.369 | 65 |
| 3 | M0_M(C, Ibar, Rp_Re) | 0.015 | 0.165 | 27 |
| 4 | M0_M(C, Ibar, TW) | 0.017 | 0.139 | 20 |
| 5 | chi(Ibar, Qbar, TW) | 0.019 | 0.066 | 4 |
| 6 | M0_M(Qbar, Rp_Re, TW) | 0.019 | 0.035 | 1 |
| 7 | M0_M(C, Ibar, chi) | 0.019 | 0.147 | 22 |
| 8 | M0_M(C, Qbar, Rp_Re) | 0.020 | 0.178 | 30 |
| 9 | M0_M(C, Rp_Re, TW) | 0.020 | 0.078 | 7 |
| 10 | M0_M(C, Qbar, TW) | 0.020 | 0.144 | 21 |
| 11 | M0_M(C, Ibar, Qbar) | 0.021 | 0.132 | 19 |
| 12 | M0_M(Ibar, Rp_Re, TW) | 0.022 | 0.039 | 3 |
| 13 | M0_M(C, Qbar, chi) | 0.025 | 0.151 | 24 |
| 14 | Rp_Re(C, Qbar, chi) | 0.027 | 0.349 | 62 |
| 15 | M0_M(Ibar, Qbar, Rp_Re) | 0.028 | 0.071 | 6 |

Which fourth member tightens chi(Ibar, TW) (latent 0.235, measured 0.140)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| Qbar | 0.066 | 0.019 | 3.5× | 7.4× |
| M0_M | 0.096 | 0.057 | 2.4× | 2.5× |
| OmK | 0.102 | 0.060 | 2.3× | 2.4× |
| C | 0.106 | 0.061 | 2.2× | 2.3× |
| Rp_Re | 0.108 | 0.063 | 2.2× | 2.2× |
| eta | 0.108 | 0.063 | 2.2× | 2.2× |
| R | 0.126 | 0.096 | 1.9× | 1.5× |
| lnCTOV | 0.181 | 0.130 | 1.3× | 1.1× |
| M | 0.189 | 0.133 | 1.2× | 1.1× |

Which fourth member tightens Ibar(chi, Qbar) (latent 0.384, measured 0.239)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.108 | 0.031 | 3.5× | 7.7× |
| M0_M | 0.152 | 0.081 | 2.5× | 2.9× |
| OmK | 0.166 | 0.088 | 2.3× | 2.7× |
| eta | 0.178 | 0.093 | 2.2× | 2.6× |
| C | 0.189 | 0.093 | 2.0× | 2.6× |
| Rp_Re | 0.192 | 0.101 | 2.0× | 2.4× |
| R | 0.227 | 0.162 | 1.7× | 1.5× |
| lnCTOV | 0.308 | 0.223 | 1.2× | 1.1× |
| M | 0.321 | 0.226 | 1.2× | 1.1× |

Which fourth member tightens Qbar(chi, Ibar) (latent 0.450, measured 0.277)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.110 | 0.030 | 4.1× | 9.4× |
| M0_M | 0.168 | 0.089 | 2.7× | 3.1× |
| OmK | 0.196 | 0.102 | 2.3× | 2.7× |
| C | 0.205 | 0.101 | 2.2× | 2.8× |
| eta | 0.208 | 0.107 | 2.2× | 2.6× |
| Rp_Re | 0.220 | 0.116 | 2.0× | 2.4× |
| R | 0.264 | 0.186 | 1.7× | 1.5× |
| lnCTOV | 0.360 | 0.256 | 1.3× | 1.1× |
| M | 0.376 | 0.265 | 1.2× | 1.0× |

## decoder z=16 (M_z16_s1_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | M0_M(Rp_Re, TW, Qbar) | 0.037 | 0.019 | 6 | 0.02 | 0.006 | 0.478 → 12.8× | 0.317 → 16.4× |
| 2 | M0_M(Rp_Re, chi, TW) | 0.040 | 0.059 | 18 | 0.03 | 0.006 | 0.355 → 8.8× | 0.297 → 5.1× |
| 3 | M0_M(Rp_Re, Ibar, TW) | 0.041 | 0.022 | 12 | 0.02 | 0.006 | 0.478 → 11.6× | 0.317 → 14.4× |
| 4 | M0_M(Rp_Re, TW, C) | 0.068 | 0.020 | 9 | 0.05 | 0.006 | 0.268 → 3.9× | 0.158 → 7.9× |
| 5 | chi(Ibar, TW, Qbar) | 0.070 | 0.019 | 5 | 0.15 | 0.027 | 0.213 → 3.0× | 0.120 → 6.3× |
| 6 | M0_M(Rp_Re, chi, Qbar) | 0.071 | 0.038 | 17 | 0.04 | 0.006 | 0.485 → 6.8× | 0.370 → 9.8× |
| 7 | M0_M(Rp_Re, Ibar, Qbar) | 0.072 | 0.028 | 15 | 0.06 | 0.006 | 0.485 → 6.7× | 0.375 → 13.5× |
| 8 | M0_M(Rp_Re, chi, Ibar) | 0.082 | 0.045 | 19 | 0.05 | 0.006 | 0.556 → 6.8× | 0.388 → 8.6× |
| 9 | M0_M(Rp_Re, chi, C) | 0.099 | 0.035 | 16 | 0.09 | 0.006 | 0.268 → 2.7× | 0.158 → 4.5× |
| 10 | chi(TW, M0_M, Qbar) | 0.103 | 0.052 | 21 | 0.15 | 0.027 | 0.213 → 2.1× | 0.120 → 2.3× |
| 11 | chi(Ibar, TW, M0_M) | 0.105 | 0.057 | 23 | 0.14 | 0.027 | 0.231 → 2.2× | 0.140 → 2.5× |
| 12 | M0_M(Ibar, C, Qbar) | 0.109 | 0.021 | 11 | 0.07 | 0.006 | 0.339 → 3.1× | 0.230 → 11.2× |
| 13 | chi(TW, C, Qbar) | 0.111 | 0.056 | 22 | 0.04 | 0.027 | 0.213 → 1.9× | 0.120 → 2.1× |
| 14 | chi(Ibar, TW, C) | 0.112 | 0.061 | 25 | 0.04 | 0.027 | 0.231 → 2.1× | 0.140 → 2.3× |
| 15 | chi(Rp_Re, TW, Qbar) | 0.114 | 0.057 | 24 | 0.08 | 0.027 | 0.213 → 1.9× | 0.120 → 2.1× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rp_Re(C, Ibar, TW) | 0.013 | 0.283 | 47 |
| 2 | Rp_Re(C, Qbar, TW) | 0.014 | 0.294 | 52 |
| 3 | M0_M(C, Ibar, Rp_Re) | 0.015 | 0.136 | 23 |
| 4 | M0_M(C, Ibar, TW) | 0.017 | 0.115 | 16 |
| 5 | chi(Ibar, Qbar, TW) | 0.019 | 0.070 | 5 |
| 6 | M0_M(Qbar, Rp_Re, TW) | 0.019 | 0.037 | 1 |
| 7 | M0_M(C, Ibar, chi) | 0.019 | 0.123 | 19 |
| 8 | M0_M(C, Qbar, Rp_Re) | 0.020 | 0.150 | 26 |
| 9 | M0_M(C, Rp_Re, TW) | 0.020 | 0.068 | 4 |
| 10 | M0_M(C, Qbar, TW) | 0.020 | 0.120 | 18 |
| 11 | M0_M(C, Ibar, Qbar) | 0.021 | 0.109 | 12 |
| 12 | M0_M(Ibar, Rp_Re, TW) | 0.022 | 0.041 | 3 |
| 13 | M0_M(C, Qbar, chi) | 0.025 | 0.128 | 20 |
| 14 | Rp_Re(C, Qbar, chi) | 0.027 | 0.285 | 48 |
| 15 | M0_M(Ibar, Qbar, Rp_Re) | 0.028 | 0.072 | 7 |

Which fourth member tightens chi(Ibar, TW) (latent 0.231, measured 0.140)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| Qbar | 0.070 | 0.019 | 3.3× | 7.4× |
| M0_M | 0.105 | 0.057 | 2.2× | 2.5× |
| OmK | 0.111 | 0.060 | 2.1× | 2.4× |
| C | 0.112 | 0.061 | 2.1× | 2.3× |
| Rp_Re | 0.118 | 0.063 | 2.0× | 2.2× |
| eta | 0.118 | 0.063 | 2.0× | 2.2× |
| R | 0.141 | 0.096 | 1.6× | 1.5× |
| lnCTOV | 0.186 | 0.130 | 1.2× | 1.1× |
| M | 0.191 | 0.133 | 1.2× | 1.1× |

Which fourth member tightens Ibar(chi, Qbar) (latent 0.383, measured 0.239)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.110 | 0.031 | 3.5× | 7.7× |
| M0_M | 0.154 | 0.081 | 2.5× | 2.9× |
| OmK | 0.169 | 0.088 | 2.3× | 2.7× |
| C | 0.180 | 0.093 | 2.1× | 2.6× |
| eta | 0.181 | 0.093 | 2.1× | 2.6× |
| Rp_Re | 0.196 | 0.101 | 2.0× | 2.4× |
| R | 0.241 | 0.162 | 1.6× | 1.5× |
| lnCTOV | 0.312 | 0.223 | 1.2× | 1.1× |
| M | 0.323 | 0.226 | 1.2× | 1.1× |

Which fourth member tightens Qbar(chi, Ibar) (latent 0.450, measured 0.277)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.111 | 0.030 | 4.0× | 9.4× |
| M0_M | 0.170 | 0.089 | 2.7× | 3.1× |
| C | 0.195 | 0.101 | 2.3× | 2.8× |
| OmK | 0.199 | 0.102 | 2.3× | 2.7× |
| eta | 0.211 | 0.107 | 2.1× | 2.6× |
| Rp_Re | 0.224 | 0.116 | 2.0× | 2.4× |
| R | 0.280 | 0.186 | 1.6× | 1.5× |
| lnCTOV | 0.363 | 0.256 | 1.2× | 1.1× |
| M | 0.379 | 0.265 | 1.2× | 1.0× |

## decoder z=16 (M_z16_s2_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | M0_M(Rp_Re, TW, Qbar) | 0.039 | 0.019 | 6 | 0.02 | 0.009 | 0.499 → 12.9× | 0.317 → 16.4× |
| 2 | M0_M(Rp_Re, chi, TW) | 0.041 | 0.059 | 18 | 0.03 | 0.009 | 0.377 → 9.3× | 0.297 → 5.1× |
| 3 | M0_M(Rp_Re, Ibar, TW) | 0.043 | 0.022 | 12 | 0.02 | 0.009 | 0.499 → 11.7× | 0.317 → 14.4× |
| 4 | M0_M(Rp_Re, chi, Qbar) | 0.075 | 0.038 | 17 | 0.05 | 0.009 | 0.505 → 6.8× | 0.370 → 9.8× |
| 5 | M0_M(Rp_Re, Ibar, Qbar) | 0.079 | 0.028 | 15 | 0.06 | 0.009 | 0.505 → 6.4× | 0.375 → 13.5× |
| 6 | chi(Ibar, TW, Qbar) | 0.080 | 0.019 | 5 | 0.16 | 0.037 | 0.223 → 2.8× | 0.120 → 6.3× |
| 7 | M0_M(Rp_Re, TW, C) | 0.083 | 0.020 | 9 | 0.06 | 0.009 | 0.278 → 3.3× | 0.158 → 7.9× |
| 8 | M0_M(Rp_Re, chi, Ibar) | 0.086 | 0.045 | 19 | 0.05 | 0.009 | 0.581 → 6.7× | 0.388 → 8.6× |
| 9 | chi(TW, M0_M, Qbar) | 0.109 | 0.052 | 21 | 0.15 | 0.037 | 0.223 → 2.1× | 0.120 → 2.3× |
| 10 | chi(Ibar, TW, M0_M) | 0.110 | 0.057 | 23 | 0.14 | 0.037 | 0.241 → 2.2× | 0.140 → 2.5× |
| 11 | chi(TW, C, Qbar) | 0.115 | 0.056 | 22 | 0.04 | 0.037 | 0.223 → 1.9× | 0.120 → 2.1× |
| 12 | chi(Ibar, TW, C) | 0.116 | 0.061 | 25 | 0.04 | 0.037 | 0.241 → 2.1× | 0.140 → 2.3× |
| 13 | chi(Rp_Re, TW, Qbar) | 0.120 | 0.057 | 24 | 0.08 | 0.037 | 0.223 → 1.9× | 0.120 → 2.1× |
| 14 | chi(Rp_Re, Ibar, TW) | 0.123 | 0.063 | 27 | 0.08 | 0.037 | 0.241 → 2.0× | 0.140 → 2.2× |
| 15 | M0_M(Rp_Re, chi, C) | 0.126 | 0.035 | 16 | 0.10 | 0.009 | 0.278 → 2.2× | 0.158 → 4.5× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rp_Re(C, Ibar, TW) | 0.013 | 0.355 | 59 |
| 2 | Rp_Re(C, Qbar, TW) | 0.014 | 0.366 | 61 |
| 3 | M0_M(C, Ibar, Rp_Re) | 0.015 | 0.175 | 28 |
| 4 | M0_M(C, Ibar, TW) | 0.017 | 0.147 | 20 |
| 5 | chi(Ibar, Qbar, TW) | 0.019 | 0.080 | 6 |
| 6 | M0_M(Qbar, Rp_Re, TW) | 0.019 | 0.039 | 1 |
| 7 | M0_M(C, Ibar, chi) | 0.019 | 0.154 | 22 |
| 8 | M0_M(C, Qbar, Rp_Re) | 0.020 | 0.186 | 31 |
| 9 | M0_M(C, Rp_Re, TW) | 0.020 | 0.083 | 7 |
| 10 | M0_M(C, Qbar, TW) | 0.020 | 0.151 | 21 |
| 11 | M0_M(C, Ibar, Qbar) | 0.021 | 0.142 | 17 |
| 12 | M0_M(Ibar, Rp_Re, TW) | 0.022 | 0.043 | 3 |
| 13 | M0_M(C, Qbar, chi) | 0.025 | 0.158 | 23 |
| 14 | Rp_Re(C, Qbar, chi) | 0.027 | 0.347 | 57 |
| 15 | M0_M(Ibar, Qbar, Rp_Re) | 0.028 | 0.079 | 5 |

Which fourth member tightens chi(Ibar, TW) (latent 0.241, measured 0.140)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| Qbar | 0.080 | 0.019 | 3.0× | 7.4× |
| M0_M | 0.110 | 0.057 | 2.2× | 2.5× |
| OmK | 0.116 | 0.060 | 2.1× | 2.4× |
| C | 0.116 | 0.061 | 2.1× | 2.3× |
| Rp_Re | 0.123 | 0.063 | 2.0× | 2.2× |
| eta | 0.124 | 0.063 | 2.0× | 2.2× |
| R | 0.144 | 0.096 | 1.7× | 1.5× |
| lnCTOV | 0.191 | 0.130 | 1.3× | 1.1× |
| M | 0.196 | 0.133 | 1.2× | 1.1× |

Which fourth member tightens Ibar(chi, Qbar) (latent 0.401, measured 0.239)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.125 | 0.031 | 3.2× | 7.7× |
| M0_M | 0.165 | 0.081 | 2.4× | 2.9× |
| OmK | 0.180 | 0.088 | 2.2× | 2.7× |
| C | 0.191 | 0.093 | 2.1× | 2.6× |
| eta | 0.193 | 0.093 | 2.1× | 2.6× |
| Rp_Re | 0.208 | 0.101 | 1.9× | 2.4× |
| R | 0.255 | 0.162 | 1.6× | 1.5× |
| lnCTOV | 0.327 | 0.223 | 1.2× | 1.1× |
| M | 0.339 | 0.226 | 1.2× | 1.1× |

Which fourth member tightens Qbar(chi, Ibar) (latent 0.470, measured 0.277)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.127 | 0.030 | 3.7× | 9.4× |
| M0_M | 0.183 | 0.089 | 2.6× | 3.1× |
| C | 0.207 | 0.101 | 2.3× | 2.8× |
| OmK | 0.213 | 0.102 | 2.2× | 2.7× |
| eta | 0.226 | 0.107 | 2.1× | 2.6× |
| Rp_Re | 0.238 | 0.116 | 2.0× | 2.4× |
| R | 0.297 | 0.186 | 1.6× | 1.5× |
| lnCTOV | 0.380 | 0.256 | 1.2× | 1.1× |
| M | 0.396 | 0.265 | 1.2× | 1.0× |
