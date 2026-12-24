# Latent prediction against measurement: sets of four observables, `frames_eos106_rpcirc_64x32_ctov.h5`, u ≥ 0.45

Latent: median over resolvable test stars of the decoder's tightest scatter (no fit). Measured: robust σ of a degree-8 polynomial (triples: 12) fitted on the train EOSs, on the test EOSs. In %.

| decoder | pairs (subset, dependent) | Spearman, all pairs | Spearman, latent's dependent per subset | Spearman, tightest member per subset | Spearman of the gain over the best triple | latent / measured, median |
|---|---|---|---|---|---|---|
| decoder z=16 (M_z16_s0_ms4) | 708 (210 subsets) | 0.976 | 0.988 | 0.989 | 0.785 | 1.39 |
| decoder z=16 (M_z16_s1_ms4) | 707 (210 subsets) | 0.976 | 0.988 | 0.989 | 0.784 | 1.38 |
| decoder z=16 (M_z16_s2_ms4) | 707 (210 subsets) | 0.976 | 0.989 | 0.990 | 0.779 | 1.38 |

## decoder z=16 (M_z16_s0_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | M0_M(TW, Qbar, Rpc) | 0.024 | 0.013 | 4 | 0.01 | 0.005 | 0.275 → 11.6× | 0.219 → 17.0× |
| 2 | Rpc(chi, Ibar, C) | 0.024 | 0.006 | 1 | 0.01 | 0.006 | 0.605 → 24.8× | 0.525 → 86.5× |
| 3 | M0_M(Ibar, TW, Rpc) | 0.025 | 0.014 | 7 | 0.02 | 0.005 | 0.275 → 11.1× | 0.219 → 15.9× |
| 4 | M0_M(TW, C, Rpc) | 0.026 | 0.018 | 9 | 0.02 | 0.005 | 0.219 → 8.5× | 0.153 → 8.6× |
| 5 | Rpc(chi, C, Qbar) | 0.026 | 0.010 | 2 | 0.01 | 0.006 | 0.605 → 23.2× | 0.525 → 53.0× |
| 6 | M0_M(Ibar, C, Qbar) | 0.027 | 0.026 | 29 | 0.02 | 0.005 | 0.287 → 10.8× | 0.223 → 8.7× |
| 7 | M0_M(Rp_Re, Ibar, C) | 0.028 | 0.017 | 8 | 0.02 | 0.005 | 0.218 → 7.7× | 0.154 → 9.2× |
| 8 | Rpc(Rp_Re, chi, TW) | 0.030 | 0.042 | 59 | 0.04 | 0.006 | 0.114 → 3.8× | 0.086 → 2.1× |
| 9 | Rp_Re(TW, C, Qbar) | 0.030 | 0.014 | 6 | 0.01 | 0.007 | 0.690 → 22.9× | 0.588 → 42.9× |
| 10 | M0_M(Ibar, TW, C) | 0.030 | 0.018 | 10 | 0.02 | 0.005 | 0.286 → 9.4× | 0.161 → 8.9× |
| 11 | M0_M(chi, C, Rpc) | 0.031 | 0.032 | 42 | 0.03 | 0.005 | 0.219 → 7.0× | 0.153 → 4.8× |
| 12 | M0_M(Ibar, C, Rpc) | 0.031 | 0.019 | 13 | 0.02 | 0.005 | 0.219 → 7.0× | 0.153 → 8.0× |
| 13 | Rp_Re(Ibar, TW, C) | 0.032 | 0.010 | 3 | 0.01 | 0.007 | 0.690 → 21.5× | 0.588 → 57.9× |
| 14 | M0_M(chi, Ibar, C) | 0.033 | 0.020 | 16 | 0.02 | 0.005 | 0.287 → 8.7× | 0.176 → 8.7× |
| 15 | M0_M(chi, Qbar, Rpc) | 0.034 | 0.018 | 11 | 0.02 | 0.005 | 0.422 → 12.5× | 0.348 → 18.9× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rpc(C, Ibar, chi) | 0.006 | 0.024 | 2 |
| 2 | Rpc(C, Qbar, chi) | 0.010 | 0.026 | 5 |
| 3 | Rp_Re(C, Ibar, TW) | 0.010 | 0.032 | 13 |
| 4 | M0_M(Qbar, Rpc, TW) | 0.013 | 0.024 | 1 |
| 5 | chi(Ibar, Qbar, TW) | 0.013 | 0.048 | 47 |
| 6 | Rp_Re(C, Qbar, TW) | 0.014 | 0.030 | 9 |
| 7 | M0_M(Ibar, Rpc, TW) | 0.014 | 0.025 | 3 |
| 8 | M0_M(C, Ibar, Rp_Re) | 0.017 | 0.028 | 7 |
| 9 | M0_M(C, Rpc, TW) | 0.018 | 0.026 | 4 |
| 10 | M0_M(C, Ibar, TW) | 0.018 | 0.030 | 10 |
| 11 | M0_M(Qbar, Rpc, chi) | 0.018 | 0.034 | 15 |
| 12 | M0_M(Qbar, Rp_Re, TW) | 0.019 | 0.036 | 21 |
| 13 | M0_M(C, Ibar, Rpc) | 0.019 | 0.031 | 12 |
| 14 | Rpc(C, Ibar, TW) | 0.020 | 0.041 | 29 |
| 15 | M0_M(C, Qbar, Rp_Re) | 0.020 | 0.034 | 17 |

Which fourth member tightens chi(Ibar, TW) (latent 0.175, measured 0.105)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| Qbar | 0.048 | 0.013 | 3.7× | 8.1× |
| M0_M | 0.069 | 0.041 | 2.5× | 2.6× |
| Rpc | 0.070 | 0.045 | 2.5× | 2.3× |
| OmK | 0.073 | 0.047 | 2.4× | 2.3× |
| C | 0.075 | 0.047 | 2.3× | 2.2× |
| eta | 0.078 | 0.048 | 2.3× | 2.2× |
| Rp_Re | 0.078 | 0.049 | 2.2× | 2.1× |
| R | 0.101 | 0.066 | 1.7× | 1.6× |
| lnCTOV | 0.143 | 0.101 | 1.2× | 1.0× |
| M | 0.147 | 0.101 | 1.2× | 1.0× |

Which fourth member tightens Ibar(chi, Qbar) (latent 0.277, measured 0.185)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.079 | 0.021 | 3.5× | 8.8× |
| M0_M | 0.099 | 0.058 | 2.8× | 3.2× |
| OmK | 0.110 | 0.069 | 2.5× | 2.7× |
| Rpc | 0.112 | 0.071 | 2.5× | 2.6× |
| C | 0.116 | 0.073 | 2.4× | 2.5× |
| eta | 0.116 | 0.072 | 2.4× | 2.6× |
| Rp_Re | 0.126 | 0.079 | 2.2× | 2.4× |
| R | 0.171 | 0.111 | 1.6× | 1.7× |
| lnCTOV | 0.231 | 0.176 | 1.2× | 1.0× |
| M | 0.238 | 0.180 | 1.2× | 1.0× |

Which fourth member tightens Qbar(chi, Ibar) (latent 0.321, measured 0.212)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.080 | 0.020 | 4.0× | 10.4× |
| M0_M | 0.109 | 0.063 | 2.9× | 3.4× |
| C | 0.125 | 0.078 | 2.6× | 2.7× |
| Rpc | 0.128 | 0.079 | 2.5× | 2.7× |
| OmK | 0.128 | 0.078 | 2.5× | 2.7× |
| eta | 0.135 | 0.081 | 2.4× | 2.6× |
| Rp_Re | 0.143 | 0.089 | 2.2× | 2.4× |
| R | 0.199 | 0.127 | 1.6× | 1.7× |
| lnCTOV | 0.265 | 0.203 | 1.2× | 1.0× |
| M | 0.275 | 0.208 | 1.2× | 1.0× |

## decoder z=16 (M_z16_s1_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | Rpc(chi, Ibar, C) | 0.022 | 0.006 | 1 | 0.01 | 0.006 | 0.608 → 28.2× | 0.525 → 86.5× |
| 2 | M0_M(TW, Qbar, Rpc) | 0.022 | 0.013 | 4 | 0.01 | 0.005 | 0.278 → 12.8× | 0.219 → 17.0× |
| 3 | M0_M(Ibar, TW, Rpc) | 0.023 | 0.014 | 7 | 0.01 | 0.005 | 0.278 → 12.2× | 0.219 → 15.9× |
| 4 | Rpc(chi, C, Qbar) | 0.023 | 0.010 | 2 | 0.01 | 0.006 | 0.608 → 26.1× | 0.525 → 53.0× |
| 5 | M0_M(Ibar, C, Qbar) | 0.024 | 0.026 | 29 | 0.02 | 0.005 | 0.287 → 12.2× | 0.223 → 8.7× |
| 6 | M0_M(TW, C, Rpc) | 0.024 | 0.018 | 9 | 0.02 | 0.005 | 0.218 → 9.1× | 0.153 → 8.6× |
| 7 | M0_M(Rp_Re, Ibar, C) | 0.027 | 0.017 | 8 | 0.02 | 0.005 | 0.218 → 8.0× | 0.154 → 9.2× |
| 8 | Rp_Re(TW, C, Qbar) | 0.028 | 0.014 | 6 | 0.01 | 0.006 | 0.692 → 25.0× | 0.588 → 42.9× |
| 9 | M0_M(Ibar, TW, C) | 0.029 | 0.018 | 10 | 0.01 | 0.005 | 0.286 → 10.0× | 0.161 → 8.9× |
| 10 | M0_M(chi, C, Rpc) | 0.029 | 0.032 | 42 | 0.03 | 0.005 | 0.218 → 7.5× | 0.153 → 4.8× |
| 11 | Rpc(Rp_Re, chi, TW) | 0.030 | 0.042 | 59 | 0.04 | 0.006 | 0.113 → 3.8× | 0.086 → 2.1× |
| 12 | Rp_Re(Ibar, TW, C) | 0.030 | 0.010 | 3 | 0.01 | 0.006 | 0.692 → 22.9× | 0.588 → 57.9× |
| 13 | M0_M(Ibar, C, Rpc) | 0.031 | 0.019 | 13 | 0.02 | 0.005 | 0.218 → 7.2× | 0.153 → 8.0× |
| 14 | M0_M(chi, Qbar, Rpc) | 0.031 | 0.018 | 11 | 0.02 | 0.005 | 0.418 → 13.4× | 0.348 → 18.9× |
| 15 | M0_M(chi, Ibar, C) | 0.032 | 0.020 | 16 | 0.02 | 0.005 | 0.287 → 9.0× | 0.176 → 8.7× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rpc(C, Ibar, chi) | 0.006 | 0.022 | 1 |
| 2 | Rpc(C, Qbar, chi) | 0.010 | 0.023 | 4 |
| 3 | Rp_Re(C, Ibar, TW) | 0.010 | 0.030 | 12 |
| 4 | M0_M(Qbar, Rpc, TW) | 0.013 | 0.022 | 2 |
| 5 | chi(Ibar, Qbar, TW) | 0.013 | 0.046 | 36 |
| 6 | Rp_Re(C, Qbar, TW) | 0.014 | 0.028 | 8 |
| 7 | M0_M(Ibar, Rpc, TW) | 0.014 | 0.023 | 3 |
| 8 | M0_M(C, Ibar, Rp_Re) | 0.017 | 0.027 | 7 |
| 9 | M0_M(C, Rpc, TW) | 0.018 | 0.024 | 6 |
| 10 | M0_M(C, Ibar, TW) | 0.018 | 0.029 | 9 |
| 11 | M0_M(Qbar, Rpc, chi) | 0.018 | 0.031 | 14 |
| 12 | M0_M(Qbar, Rp_Re, TW) | 0.019 | 0.033 | 18 |
| 13 | M0_M(C, Ibar, Rpc) | 0.019 | 0.031 | 13 |
| 14 | Rpc(C, Ibar, TW) | 0.020 | 0.041 | 29 |
| 15 | M0_M(C, Qbar, Rp_Re) | 0.020 | 0.033 | 20 |

Which fourth member tightens chi(Ibar, TW) (latent 0.178, measured 0.105)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| Qbar | 0.046 | 0.013 | 3.9× | 8.1× |
| Rpc | 0.073 | 0.045 | 2.5× | 2.3× |
| M0_M | 0.073 | 0.041 | 2.5× | 2.6× |
| OmK | 0.076 | 0.047 | 2.3× | 2.3× |
| C | 0.080 | 0.047 | 2.2× | 2.2× |
| eta | 0.081 | 0.048 | 2.2× | 2.2× |
| Rp_Re | 0.082 | 0.049 | 2.2× | 2.1× |
| R | 0.101 | 0.066 | 1.8× | 1.6× |
| lnCTOV | 0.143 | 0.101 | 1.2× | 1.0× |
| M | 0.147 | 0.101 | 1.2× | 1.0× |

Which fourth member tightens Ibar(chi, Qbar) (latent 0.281, measured 0.185)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.073 | 0.021 | 3.8× | 8.8× |
| M0_M | 0.097 | 0.058 | 2.9× | 3.2× |
| OmK | 0.108 | 0.069 | 2.6× | 2.7× |
| Rpc | 0.111 | 0.071 | 2.5× | 2.6× |
| eta | 0.115 | 0.072 | 2.4× | 2.6× |
| C | 0.116 | 0.073 | 2.4× | 2.5× |
| Rp_Re | 0.126 | 0.079 | 2.2× | 2.4× |
| R | 0.168 | 0.111 | 1.7× | 1.7× |
| lnCTOV | 0.238 | 0.176 | 1.2× | 1.0× |
| M | 0.244 | 0.180 | 1.2× | 1.0× |

Which fourth member tightens Qbar(chi, Ibar) (latent 0.332, measured 0.212)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.074 | 0.020 | 4.5× | 10.4× |
| M0_M | 0.107 | 0.063 | 3.1× | 3.4× |
| C | 0.126 | 0.078 | 2.6× | 2.7× |
| Rpc | 0.127 | 0.079 | 2.6× | 2.7× |
| OmK | 0.128 | 0.078 | 2.6× | 2.7× |
| eta | 0.135 | 0.081 | 2.5× | 2.6× |
| Rp_Re | 0.146 | 0.089 | 2.3× | 2.4× |
| R | 0.197 | 0.127 | 1.7× | 1.7× |
| lnCTOV | 0.278 | 0.203 | 1.2× | 1.0× |
| M | 0.287 | 0.208 | 1.2× | 1.0× |

## decoder z=16 (M_z16_s2_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | Rpc(chi, Ibar, C) | 0.023 | 0.006 | 1 | 0.01 | 0.006 | 0.593 → 25.3× | 0.525 → 86.5× |
| 2 | Rpc(chi, C, Qbar) | 0.024 | 0.010 | 2 | 0.01 | 0.006 | 0.593 → 25.1× | 0.525 → 53.0× |
| 3 | Rp_Re(TW, C, Qbar) | 0.028 | 0.014 | 6 | 0.01 | 0.007 | 0.675 → 24.4× | 0.588 → 42.9× |
| 4 | M0_M(Rp_Re, Ibar, C) | 0.029 | 0.017 | 8 | 0.02 | 0.005 | 0.208 → 7.2× | 0.154 → 9.2× |
| 5 | M0_M(Ibar, TW, C) | 0.030 | 0.018 | 10 | 0.02 | 0.005 | 0.274 → 9.3× | 0.161 → 8.9× |
| 6 | M0_M(Ibar, C, Qbar) | 0.030 | 0.026 | 29 | 0.03 | 0.005 | 0.275 → 9.2× | 0.223 → 8.7× |
| 7 | M0_M(Ibar, C, Rpc) | 0.031 | 0.019 | 13 | 0.02 | 0.005 | 0.209 → 6.8× | 0.153 → 8.0× |
| 8 | Rpc(Rp_Re, chi, TW) | 0.031 | 0.042 | 59 | 0.04 | 0.006 | 0.113 → 3.7× | 0.086 → 2.1× |
| 9 | M0_M(TW, Qbar, Rpc) | 0.031 | 0.013 | 4 | 0.02 | 0.005 | 0.272 → 8.8× | 0.219 → 17.0× |
| 10 | M0_M(Ibar, TW, Rpc) | 0.031 | 0.014 | 7 | 0.02 | 0.005 | 0.272 → 8.7× | 0.219 → 15.9× |
| 11 | M0_M(chi, Ibar, C) | 0.032 | 0.020 | 16 | 0.02 | 0.005 | 0.275 → 8.7× | 0.176 → 8.7× |
| 12 | M0_M(chi, C, Rpc) | 0.032 | 0.032 | 42 | 0.03 | 0.005 | 0.209 → 6.6× | 0.153 → 4.8× |
| 13 | M0_M(TW, C, Rpc) | 0.032 | 0.018 | 9 | 0.03 | 0.005 | 0.209 → 6.6× | 0.153 → 8.6× |
| 14 | M0_M(Rp_Re, TW, C) | 0.032 | 0.021 | 19 | 0.03 | 0.005 | 0.208 → 6.5× | 0.154 → 7.3× |
| 15 | Rp_Re(Ibar, TW, C) | 0.033 | 0.010 | 3 | 0.01 | 0.007 | 0.675 → 20.6× | 0.588 → 57.9× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rpc(C, Ibar, chi) | 0.006 | 0.023 | 1 |
| 2 | Rpc(C, Qbar, chi) | 0.010 | 0.024 | 2 |
| 3 | Rp_Re(C, Ibar, TW) | 0.010 | 0.033 | 15 |
| 4 | M0_M(Qbar, Rpc, TW) | 0.013 | 0.031 | 9 |
| 5 | chi(Ibar, Qbar, TW) | 0.013 | 0.046 | 32 |
| 6 | Rp_Re(C, Qbar, TW) | 0.014 | 0.028 | 3 |
| 7 | M0_M(Ibar, Rpc, TW) | 0.014 | 0.031 | 10 |
| 8 | M0_M(C, Ibar, Rp_Re) | 0.017 | 0.029 | 4 |
| 9 | M0_M(C, Rpc, TW) | 0.018 | 0.032 | 13 |
| 10 | M0_M(C, Ibar, TW) | 0.018 | 0.030 | 5 |
| 11 | M0_M(Qbar, Rpc, chi) | 0.018 | 0.033 | 19 |
| 12 | M0_M(Qbar, Rp_Re, TW) | 0.019 | 0.033 | 18 |
| 13 | M0_M(C, Ibar, Rpc) | 0.019 | 0.031 | 7 |
| 14 | Rpc(C, Ibar, TW) | 0.020 | 0.040 | 25 |
| 15 | M0_M(C, Qbar, Rp_Re) | 0.020 | 0.033 | 17 |

Which fourth member tightens chi(Ibar, TW) (latent 0.174, measured 0.105)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| Qbar | 0.046 | 0.013 | 3.8× | 8.1× |
| Rpc | 0.075 | 0.045 | 2.3× | 2.3× |
| M0_M | 0.078 | 0.041 | 2.2× | 2.6× |
| OmK | 0.080 | 0.047 | 2.2× | 2.3× |
| C | 0.082 | 0.047 | 2.1× | 2.2× |
| Rp_Re | 0.084 | 0.049 | 2.1× | 2.1× |
| eta | 0.085 | 0.048 | 2.1× | 2.2× |
| R | 0.106 | 0.066 | 1.6× | 1.6× |
| lnCTOV | 0.143 | 0.101 | 1.2× | 1.0× |
| M | 0.147 | 0.101 | 1.2× | 1.0× |

Which fourth member tightens Ibar(chi, Qbar) (latent 0.282, measured 0.185)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.075 | 0.021 | 3.7× | 8.8× |
| M0_M | 0.107 | 0.058 | 2.6× | 3.2× |
| OmK | 0.114 | 0.069 | 2.5× | 2.7× |
| Rpc | 0.117 | 0.071 | 2.4× | 2.6× |
| eta | 0.122 | 0.072 | 2.3× | 2.6× |
| C | 0.123 | 0.073 | 2.3× | 2.5× |
| Rp_Re | 0.133 | 0.079 | 2.1× | 2.4× |
| R | 0.176 | 0.111 | 1.6× | 1.7× |
| lnCTOV | 0.240 | 0.176 | 1.2× | 1.0× |
| M | 0.247 | 0.180 | 1.1× | 1.0× |

Which fourth member tightens Qbar(chi, Ibar) (latent 0.333, measured 0.212)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| TW | 0.075 | 0.020 | 4.4× | 10.4× |
| M0_M | 0.118 | 0.063 | 2.8× | 3.4× |
| C | 0.132 | 0.078 | 2.5× | 2.7× |
| Rpc | 0.134 | 0.079 | 2.5× | 2.7× |
| OmK | 0.135 | 0.078 | 2.5× | 2.7× |
| eta | 0.143 | 0.081 | 2.3× | 2.6× |
| Rp_Re | 0.152 | 0.089 | 2.2× | 2.4× |
| R | 0.205 | 0.127 | 1.6× | 1.7× |
| lnCTOV | 0.278 | 0.203 | 1.2× | 1.0× |
| M | 0.290 | 0.208 | 1.1× | 1.0× |
