# Latent prediction against measurement: sets of four observables, `frames_pqcd_v1v2_rpcirc_64x32_ctov.h5`, u ≥ 0.45

Latent: median over resolvable test stars of the decoder's tightest scatter (no fit). Measured: robust σ of a degree-8 polynomial (triples: 12) fitted on the train EOSs, on the test EOSs. In %.

| decoder | pairs (subset, dependent) | Spearman, all pairs | Spearman, latent's dependent per subset | Spearman, tightest member per subset | Spearman of the gain over the best triple | latent / measured, median |
|---|---|---|---|---|---|---|
| decoder z=16 (M_z16_s0_ms4) | 712 (210 subsets) | 0.975 | 0.988 | 0.989 | 0.761 | 1.39 |
| decoder z=16 (M_z16_s1_ms4) | 701 (210 subsets) | 0.973 | 0.989 | 0.990 | 0.797 | 1.44 |
| decoder z=16 (M_z16_s2_ms4) | 702 (210 subsets) | 0.974 | 0.989 | 0.990 | 0.797 | 1.44 |

## decoder z=16 (M_z16_s0_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | M0_M(TW, Qbar, Rpc) | 0.021 | 0.011 | 2 | 0.01 | 0.008 | 0.410 → 19.4× | 0.263 → 24.7× |
| 2 | M0_M(Ibar, TW, Rpc) | 0.024 | 0.012 | 4 | 0.01 | 0.008 | 0.410 → 16.9× | 0.263 → 21.7× |
| 3 | M0_M(TW, C, Rpc) | 0.026 | 0.016 | 8 | 0.02 | 0.008 | 0.229 → 8.9× | 0.159 → 10.1× |
| 4 | M0_M(Ibar, C, Qbar) | 0.027 | 0.021 | 18 | 0.02 | 0.008 | 0.298 → 10.9× | 0.230 → 11.2× |
| 5 | M0_M(Rp_Re, Ibar, C) | 0.035 | 0.015 | 7 | 0.02 | 0.008 | 0.228 → 6.5× | 0.158 → 10.5× |
| 6 | Rpc(chi, Ibar, C) | 0.036 | 0.009 | 1 | 0.01 | 0.015 | 0.789 → 22.0× | 0.662 → 71.4× |
| 7 | M0_M(chi, C, Rpc) | 0.037 | 0.029 | 26 | 0.03 | 0.008 | 0.229 → 6.1× | 0.159 → 5.4× |
| 8 | M0_M(Ibar, TW, C) | 0.038 | 0.017 | 9 | 0.02 | 0.008 | 0.316 → 8.3× | 0.180 → 10.7× |
| 9 | Rpc(chi, C, Qbar) | 0.038 | 0.011 | 3 | 0.02 | 0.015 | 0.789 → 20.6× | 0.662 → 58.3× |
| 10 | M0_M(chi, Qbar, Rpc) | 0.039 | 0.019 | 11 | 0.02 | 0.008 | 0.437 → 11.1× | 0.370 → 19.9× |
| 11 | M0_M(Ibar, C, Rpc) | 0.040 | 0.018 | 10 | 0.02 | 0.008 | 0.229 → 5.7× | 0.159 → 8.9× |
| 12 | M0_M(Rp_Re, TW, C) | 0.041 | 0.020 | 16 | 0.03 | 0.008 | 0.228 → 5.5× | 0.158 → 7.9× |
| 13 | M0_M(Rp_Re, TW, Qbar) | 0.042 | 0.019 | 13 | 0.02 | 0.008 | 0.438 → 10.4× | 0.317 → 16.4× |
| 14 | M0_M(Rp_Re, chi, TW) | 0.043 | 0.059 | 49 | 0.04 | 0.008 | 0.355 → 8.4× | 0.297 → 5.1× |
| 15 | Rpc(Rp_Re, chi, TW) | 0.043 | 0.051 | 55 | 0.05 | 0.015 | 0.170 → 4.0× | 0.113 → 2.2× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rpc(C, Ibar, chi) | 0.009 | 0.036 | 6 |
| 2 | M0_M(Qbar, Rpc, TW) | 0.011 | 0.021 | 1 |
| 3 | Rpc(C, Qbar, chi) | 0.011 | 0.038 | 9 |
| 4 | M0_M(Ibar, Rpc, TW) | 0.012 | 0.024 | 2 |
| 5 | Rp_Re(C, Ibar, TW) | 0.013 | 0.045 | 18 |
| 6 | Rp_Re(C, Qbar, TW) | 0.014 | 0.045 | 17 |
| 7 | M0_M(C, Ibar, Rp_Re) | 0.015 | 0.035 | 5 |
| 8 | M0_M(C, Rpc, TW) | 0.016 | 0.026 | 3 |
| 9 | M0_M(C, Ibar, TW) | 0.017 | 0.038 | 8 |
| 10 | M0_M(C, Ibar, Rpc) | 0.018 | 0.040 | 11 |
| 11 | M0_M(Qbar, Rpc, chi) | 0.019 | 0.039 | 10 |
| 12 | chi(Ibar, Qbar, TW) | 0.019 | 0.069 | 40 |
| 13 | M0_M(Qbar, Rp_Re, TW) | 0.019 | 0.042 | 13 |
| 14 | M0_M(C, Ibar, chi) | 0.019 | 0.043 | 16 |
| 15 | M0_M(C, Qbar, Rp_Re) | 0.020 | 0.048 | 22 |

Which fourth member tightens chi(Ibar, TW) (latent 0.231, measured 0.140)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| Qbar | 0.069 | 0.019 | 3.3× | 7.4× |
| Rpc | 0.119 | 0.057 | 1.9× | 2.4× |
| M0_M | 0.121 | 0.057 | 1.9× | 2.5× |
| OmK | 0.128 | 0.060 | 1.8× | 2.4× |
| C | 0.132 | 0.061 | 1.7× | 2.3× |
| Rp_Re | 0.136 | 0.063 | 1.7× | 2.2× |
| eta | 0.137 | 0.063 | 1.7× | 2.2× |
| R | 0.155 | 0.096 | 1.5× | 1.5× |
| M | 0.176 | 0.133 | 1.3× | 1.1× |
| lnCTOV | 0.177 | 0.130 | 1.3× | 1.1× |

Which fourth member tightens Ibar(chi, Qbar) (latent 0.384, measured 0.239)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.111 | 0.031 | 3.4× | 7.7× |
| M0_M | 0.176 | 0.081 | 2.2× | 2.9× |
| OmK | 0.196 | 0.088 | 2.0× | 2.7× |
| Rpc | 0.201 | 0.090 | 1.9× | 2.6× |
| C | 0.213 | 0.093 | 1.8× | 2.6× |
| eta | 0.213 | 0.093 | 1.8× | 2.6× |
| Rp_Re | 0.232 | 0.101 | 1.7× | 2.4× |
| R | 0.262 | 0.162 | 1.5× | 1.5× |
| M | 0.307 | 0.226 | 1.2× | 1.1× |
| lnCTOV | 0.308 | 0.223 | 1.2× | 1.1× |

Which fourth member tightens Qbar(chi, Ibar) (latent 0.447, measured 0.277)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.111 | 0.030 | 4.0× | 9.4× |
| M0_M | 0.197 | 0.089 | 2.3× | 3.1× |
| C | 0.229 | 0.101 | 2.0× | 2.8× |
| Rpc | 0.231 | 0.104 | 1.9× | 2.7× |
| OmK | 0.233 | 0.102 | 1.9× | 2.7× |
| eta | 0.249 | 0.107 | 1.8× | 2.6× |
| Rp_Re | 0.265 | 0.116 | 1.7× | 2.4× |
| R | 0.304 | 0.186 | 1.5× | 1.5× |
| lnCTOV | 0.354 | 0.256 | 1.3× | 1.1× |
| M | 0.356 | 0.265 | 1.3× | 1.0× |

## decoder z=16 (M_z16_s1_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | M0_M(TW, Qbar, Rpc) | 0.019 | 0.011 | 2 | 0.01 | 0.007 | 0.399 → 20.5× | 0.263 → 24.7× |
| 2 | M0_M(Ibar, TW, Rpc) | 0.022 | 0.012 | 4 | 0.01 | 0.007 | 0.399 → 18.3× | 0.263 → 21.7× |
| 3 | M0_M(TW, C, Rpc) | 0.023 | 0.016 | 8 | 0.01 | 0.007 | 0.252 → 10.9× | 0.159 → 10.1× |
| 4 | M0_M(Ibar, C, Qbar) | 0.024 | 0.021 | 18 | 0.01 | 0.007 | 0.345 → 14.2× | 0.230 → 11.2× |
| 5 | M0_M(Rp_Re, Ibar, C) | 0.030 | 0.015 | 7 | 0.01 | 0.007 | 0.251 → 8.4× | 0.158 → 10.5× |
| 6 | M0_M(Ibar, TW, C) | 0.032 | 0.017 | 9 | 0.01 | 0.007 | 0.359 → 11.1× | 0.180 → 10.7× |
| 7 | M0_M(chi, C, Rpc) | 0.032 | 0.029 | 26 | 0.02 | 0.007 | 0.252 → 7.8× | 0.159 → 5.4× |
| 8 | Rpc(chi, Ibar, C) | 0.033 | 0.009 | 1 | 0.01 | 0.012 | 0.838 → 25.1× | 0.662 → 71.4× |
| 9 | M0_M(chi, Qbar, Rpc) | 0.034 | 0.019 | 11 | 0.02 | 0.007 | 0.498 → 14.5× | 0.370 → 19.9× |
| 10 | M0_M(Ibar, C, Rpc) | 0.035 | 0.018 | 10 | 0.02 | 0.007 | 0.252 → 7.3× | 0.159 → 8.9× |
| 11 | M0_M(Rp_Re, TW, C) | 0.036 | 0.020 | 16 | 0.02 | 0.007 | 0.251 → 7.0× | 0.158 → 7.9× |
| 12 | Rpc(chi, C, Qbar) | 0.036 | 0.011 | 3 | 0.01 | 0.012 | 0.838 → 23.1× | 0.662 → 58.3× |
| 13 | M0_M(chi, Ibar, C) | 0.037 | 0.019 | 14 | 0.02 | 0.007 | 0.365 → 9.9× | 0.199 → 10.2× |
| 14 | M0_M(Rp_Re, TW, Qbar) | 0.037 | 0.019 | 13 | 0.02 | 0.007 | 0.478 → 12.8× | 0.317 → 16.4× |
| 15 | M0_M(TW, C, Qbar) | 0.039 | 0.020 | 17 | 0.01 | 0.007 | 0.345 → 8.9× | 0.180 → 8.8× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rpc(C, Ibar, chi) | 0.009 | 0.033 | 8 |
| 2 | M0_M(Qbar, Rpc, TW) | 0.011 | 0.019 | 1 |
| 3 | Rpc(C, Qbar, chi) | 0.011 | 0.036 | 12 |
| 4 | M0_M(Ibar, Rpc, TW) | 0.012 | 0.022 | 2 |
| 5 | Rp_Re(C, Ibar, TW) | 0.013 | 0.041 | 20 |
| 6 | Rp_Re(C, Qbar, TW) | 0.014 | 0.039 | 18 |
| 7 | M0_M(C, Ibar, Rp_Re) | 0.015 | 0.030 | 5 |
| 8 | M0_M(C, Rpc, TW) | 0.016 | 0.023 | 3 |
| 9 | M0_M(C, Ibar, TW) | 0.017 | 0.032 | 6 |
| 10 | M0_M(C, Ibar, Rpc) | 0.018 | 0.035 | 10 |
| 11 | M0_M(Qbar, Rpc, chi) | 0.019 | 0.034 | 9 |
| 12 | chi(Ibar, Qbar, TW) | 0.019 | 0.068 | 48 |
| 13 | M0_M(Qbar, Rp_Re, TW) | 0.019 | 0.037 | 14 |
| 14 | M0_M(C, Ibar, chi) | 0.019 | 0.037 | 13 |
| 15 | M0_M(C, Qbar, Rp_Re) | 0.020 | 0.039 | 17 |

Which fourth member tightens chi(Ibar, TW) (latent 0.257, measured 0.140)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| Qbar | 0.068 | 0.019 | 3.8× | 7.4× |
| Rpc | 0.107 | 0.057 | 2.4× | 2.4× |
| M0_M | 0.108 | 0.057 | 2.4× | 2.5× |
| OmK | 0.115 | 0.060 | 2.2× | 2.4× |
| C | 0.119 | 0.061 | 2.2× | 2.3× |
| Rp_Re | 0.122 | 0.063 | 2.1× | 2.2× |
| eta | 0.123 | 0.063 | 2.1× | 2.2× |
| R | 0.130 | 0.096 | 2.0× | 1.5× |
| M | 0.201 | 0.133 | 1.3× | 1.1× |
| lnCTOV | 0.203 | 0.130 | 1.3× | 1.1× |

Which fourth member tightens Ibar(chi, Qbar) (latent 0.389, measured 0.239)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.106 | 0.031 | 3.7× | 7.7× |
| M0_M | 0.148 | 0.081 | 2.6× | 2.9× |
| OmK | 0.164 | 0.088 | 2.4× | 2.7× |
| Rpc | 0.168 | 0.090 | 2.3× | 2.6× |
| eta | 0.178 | 0.093 | 2.2× | 2.6× |
| C | 0.178 | 0.093 | 2.2× | 2.6× |
| Rp_Re | 0.194 | 0.101 | 2.0× | 2.4× |
| R | 0.218 | 0.162 | 1.8× | 1.5× |
| M | 0.318 | 0.226 | 1.2× | 1.1× |
| lnCTOV | 0.320 | 0.223 | 1.2× | 1.1× |

Which fourth member tightens Qbar(chi, Ibar) (latent 0.457, measured 0.277)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.106 | 0.030 | 4.3× | 9.4× |
| M0_M | 0.165 | 0.089 | 2.8× | 3.1× |
| C | 0.191 | 0.101 | 2.4× | 2.8× |
| Rpc | 0.193 | 0.104 | 2.4× | 2.7× |
| OmK | 0.194 | 0.102 | 2.4× | 2.7× |
| eta | 0.208 | 0.107 | 2.2× | 2.6× |
| Rp_Re | 0.222 | 0.116 | 2.1× | 2.4× |
| R | 0.253 | 0.186 | 1.8× | 1.5× |
| lnCTOV | 0.369 | 0.256 | 1.2× | 1.1× |
| M | 0.374 | 0.265 | 1.2× | 1.0× |

## decoder z=16 (M_z16_s2_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | M0_M(TW, Qbar, Rpc) | 0.019 | 0.011 | 2 | 0.01 | 0.008 | 0.398 → 21.4× | 0.263 → 24.7× |
| 2 | M0_M(Ibar, TW, Rpc) | 0.021 | 0.012 | 4 | 0.01 | 0.008 | 0.398 → 19.1× | 0.263 → 21.7× |
| 3 | M0_M(TW, C, Rpc) | 0.022 | 0.016 | 8 | 0.01 | 0.008 | 0.254 → 11.6× | 0.159 → 10.1× |
| 4 | M0_M(Ibar, C, Qbar) | 0.024 | 0.021 | 18 | 0.01 | 0.008 | 0.350 → 14.8× | 0.230 → 11.2× |
| 5 | M0_M(Rp_Re, Ibar, C) | 0.029 | 0.015 | 7 | 0.01 | 0.008 | 0.252 → 8.8× | 0.158 → 10.5× |
| 6 | M0_M(chi, C, Rpc) | 0.030 | 0.029 | 26 | 0.02 | 0.008 | 0.254 → 8.3× | 0.159 → 5.4× |
| 7 | M0_M(Ibar, TW, C) | 0.031 | 0.017 | 9 | 0.01 | 0.008 | 0.362 → 11.7× | 0.180 → 10.7× |
| 8 | M0_M(chi, Qbar, Rpc) | 0.032 | 0.019 | 11 | 0.02 | 0.008 | 0.505 → 15.5× | 0.370 → 19.9× |
| 9 | M0_M(Ibar, C, Rpc) | 0.033 | 0.018 | 10 | 0.02 | 0.008 | 0.254 → 7.6× | 0.159 → 8.9× |
| 10 | Rpc(chi, Ibar, C) | 0.033 | 0.009 | 1 | 0.01 | 0.012 | 0.844 → 25.3× | 0.662 → 71.4× |
| 11 | Rpc(chi, C, Qbar) | 0.034 | 0.011 | 3 | 0.01 | 0.012 | 0.844 → 24.8× | 0.662 → 58.3× |
| 12 | M0_M(Rp_Re, TW, C) | 0.035 | 0.020 | 16 | 0.02 | 0.008 | 0.252 → 7.2× | 0.158 → 7.9× |
| 13 | M0_M(chi, Ibar, C) | 0.035 | 0.019 | 14 | 0.02 | 0.008 | 0.365 → 10.3× | 0.199 → 10.2× |
| 14 | M0_M(chi, Ibar, Rpc) | 0.037 | 0.023 | 20 | 0.02 | 0.008 | 0.581 → 15.8× | 0.388 → 17.1× |
| 15 | M0_M(TW, C, Qbar) | 0.037 | 0.020 | 17 | 0.01 | 0.008 | 0.350 → 9.4× | 0.180 → 8.8× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rpc(C, Ibar, chi) | 0.009 | 0.033 | 10 |
| 2 | M0_M(Qbar, Rpc, TW) | 0.011 | 0.019 | 1 |
| 3 | Rpc(C, Qbar, chi) | 0.011 | 0.034 | 11 |
| 4 | M0_M(Ibar, Rpc, TW) | 0.012 | 0.021 | 2 |
| 5 | Rp_Re(C, Ibar, TW) | 0.013 | 0.042 | 22 |
| 6 | Rp_Re(C, Qbar, TW) | 0.014 | 0.038 | 18 |
| 7 | M0_M(C, Ibar, Rp_Re) | 0.015 | 0.029 | 5 |
| 8 | M0_M(C, Rpc, TW) | 0.016 | 0.022 | 3 |
| 9 | M0_M(C, Ibar, TW) | 0.017 | 0.031 | 7 |
| 10 | M0_M(C, Ibar, Rpc) | 0.018 | 0.033 | 9 |
| 11 | M0_M(Qbar, Rpc, chi) | 0.019 | 0.032 | 8 |
| 12 | chi(Ibar, Qbar, TW) | 0.019 | 0.067 | 50 |
| 13 | M0_M(Qbar, Rp_Re, TW) | 0.019 | 0.037 | 16 |
| 14 | M0_M(C, Ibar, chi) | 0.019 | 0.035 | 13 |
| 15 | M0_M(C, Qbar, Rp_Re) | 0.020 | 0.038 | 17 |

Which fourth member tightens chi(Ibar, TW) (latent 0.256, measured 0.140)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| Qbar | 0.067 | 0.019 | 3.8× | 7.4× |
| Rpc | 0.103 | 0.057 | 2.5× | 2.4× |
| M0_M | 0.104 | 0.057 | 2.4× | 2.5× |
| OmK | 0.110 | 0.060 | 2.3× | 2.4× |
| C | 0.115 | 0.061 | 2.2× | 2.3× |
| Rp_Re | 0.118 | 0.063 | 2.2× | 2.2× |
| eta | 0.118 | 0.063 | 2.2× | 2.2× |
| R | 0.133 | 0.096 | 1.9× | 1.5× |
| M | 0.199 | 0.133 | 1.3× | 1.1× |
| lnCTOV | 0.200 | 0.130 | 1.3× | 1.1× |

Which fourth member tightens Ibar(chi, Qbar) (latent 0.400, measured 0.239)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.106 | 0.031 | 3.8× | 7.7× |
| M0_M | 0.151 | 0.081 | 2.7× | 2.9× |
| OmK | 0.165 | 0.088 | 2.4× | 2.7× |
| Rpc | 0.170 | 0.090 | 2.4× | 2.6× |
| eta | 0.179 | 0.093 | 2.2× | 2.6× |
| C | 0.179 | 0.093 | 2.2× | 2.6× |
| Rp_Re | 0.196 | 0.101 | 2.0× | 2.4× |
| R | 0.230 | 0.162 | 1.7× | 1.5× |
| M | 0.331 | 0.226 | 1.2× | 1.1× |
| lnCTOV | 0.331 | 0.223 | 1.2× | 1.1× |

Which fourth member tightens Qbar(chi, Ibar) (latent 0.469, measured 0.277)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.107 | 0.030 | 4.4× | 9.4× |
| M0_M | 0.167 | 0.089 | 2.8× | 3.1× |
| C | 0.192 | 0.101 | 2.4× | 2.8× |
| Rpc | 0.195 | 0.104 | 2.4× | 2.7× |
| OmK | 0.196 | 0.102 | 2.4× | 2.7× |
| eta | 0.209 | 0.107 | 2.2× | 2.6× |
| Rp_Re | 0.224 | 0.116 | 2.1× | 2.4× |
| R | 0.266 | 0.186 | 1.8× | 1.5× |
| lnCTOV | 0.383 | 0.256 | 1.2× | 1.1× |
| M | 0.389 | 0.265 | 1.2× | 1.0× |
