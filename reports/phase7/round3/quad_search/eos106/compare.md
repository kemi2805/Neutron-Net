# Latent prediction against measurement: sets of four observables, `frames_eos106_64x32.h5`, u ≥ 0.45

Latent: median over resolvable test stars of the decoder's tightest scatter (no fit). Measured: robust σ of a degree-8 polynomial (triples: 12) fitted on the train EOSs, on the test EOSs. In %.

| decoder | pairs (subset, dependent) | Spearman, all pairs | Spearman, latent's dependent per subset | Spearman, tightest member per subset | Spearman of the gain over the best triple | latent / measured, median |
|---|---|---|---|---|---|---|
| decoder z=16 (M_z16_ms4) | 244 (70 subsets) | 0.966 | 0.979 | 0.982 | 0.679 | 1.40 |
| decoder z=16 (M_z16_s1_ms4) | 244 (70 subsets) | 0.969 | 0.988 | 0.990 | 0.692 | 1.36 |
| decoder z=16 (M_z16_s2_ms4) | 244 (70 subsets) | 0.968 | 0.983 | 0.986 | 0.686 | 1.39 |

## decoder z=16 (M_z16_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | M0_M(Rp_Re, Ibar, TW) | 0.042 | 0.021 | 5 | 0.03 | 0.005 | 0.327 → 7.8× | 0.250 → 12.0× |
| 2 | M0_M(Rp_Re, chi, TW) | 0.046 | 0.052 | 11 | 0.05 | 0.005 | 0.280 → 6.1× | 0.250 → 4.8× |
| 3 | M0_M(Rp_Re, TW, C) | 0.057 | 0.021 | 6 | 0.05 | 0.005 | 0.216 → 3.8× | 0.154 → 7.3× |
| 4 | M0_M(Rp_Re, chi, Ibar) | 0.063 | 0.037 | 9 | 0.05 | 0.005 | 0.481 → 7.7× | 0.366 → 9.8× |
| 5 | chi(Ibar, TW, M0_M) | 0.069 | 0.041 | 10 | 0.12 | 0.014 | 0.169 → 2.5× | 0.105 → 2.6× |
| 6 | M0_M(Rp_Re, chi, C) | 0.072 | 0.036 | 8 | 0.08 | 0.005 | 0.216 → 3.0× | 0.154 → 4.3× |
| 7 | chi(Ibar, TW, C) | 0.075 | 0.047 | 12 | 0.04 | 0.014 | 0.169 → 2.2× | 0.105 → 2.2× |
| 8 | chi(Rp_Re, Ibar, TW) | 0.076 | 0.049 | 13 | 0.07 | 0.014 | 0.169 → 2.2× | 0.105 → 2.1× |
| 9 | M0_M(Ibar, TW, C) | 0.081 | 0.018 | 3 | 0.04 | 0.005 | 0.282 → 3.5× | 0.161 → 8.9× |
| 10 | M0_M(chi, Ibar, C) | 0.086 | 0.020 | 4 | 0.05 | 0.005 | 0.282 → 3.3× | 0.176 → 8.7× |
| 11 | M0_M(Rp_Re, Ibar, C) | 0.090 | 0.017 | 2 | 0.06 | 0.005 | 0.216 → 2.4× | 0.154 → 9.2× |
| 12 | chi(R, Ibar, TW) | 0.098 | 0.066 | 15 | 0.03 | 0.014 | 0.169 → 1.7× | 0.105 → 1.6× |
| 13 | chi(Rp_Re, TW, C) | 0.099 | 0.049 | 14 | 0.12 | 0.014 | 0.298 → 3.0× | 0.183 → 3.7× |
| 14 | chi(TW, M0_M, C) | 0.107 | 0.089 | 16 | 0.14 | 0.014 | 0.298 → 2.8× | 0.183 → 2.1× |
| 15 | Rp_Re(Ibar, TW, C) | 0.129 | 0.010 | 1 | 0.05 | 0.007 | 0.663 → 5.1× | 0.588 → 57.9× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rp_Re(C, Ibar, TW) | 0.010 | 0.129 | 15 |
| 2 | M0_M(C, Ibar, Rp_Re) | 0.017 | 0.090 | 11 |
| 3 | M0_M(C, Ibar, TW) | 0.018 | 0.081 | 9 |
| 4 | M0_M(C, Ibar, chi) | 0.020 | 0.086 | 10 |
| 5 | M0_M(Ibar, Rp_Re, TW) | 0.021 | 0.042 | 1 |
| 6 | M0_M(C, Rp_Re, TW) | 0.021 | 0.057 | 3 |
| 7 | Rp_Re(C, Ibar, chi) | 0.036 | 0.142 | 16 |
| 8 | M0_M(C, Rp_Re, chi) | 0.036 | 0.072 | 6 |
| 9 | M0_M(Ibar, Rp_Re, chi) | 0.037 | 0.063 | 4 |
| 10 | chi(Ibar, M0_M, TW) | 0.041 | 0.069 | 5 |
| 11 | chi(M0_M, Rp_Re, TW) | 0.041 | 0.046 | 2 |
| 12 | chi(C, Ibar, TW) | 0.047 | 0.075 | 7 |
| 13 | chi(Ibar, Rp_Re, TW) | 0.049 | 0.076 | 8 |
| 14 | chi(C, Rp_Re, TW) | 0.049 | 0.099 | 13 |
| 15 | chi(Ibar, R, TW) | 0.066 | 0.098 | 12 |

Which fourth member tightens chi(Ibar, TW) (latent 0.169, measured 0.105)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| M0_M | 0.069 | 0.041 | 2.5× | 2.6× |
| OmK | 0.072 | 0.046 | 2.4× | 2.3× |
| eta | 0.075 | 0.048 | 2.2× | 2.2× |
| C | 0.075 | 0.047 | 2.2× | 2.2× |
| Rp_Re | 0.076 | 0.049 | 2.2× | 2.1× |
| R | 0.098 | 0.066 | 1.7× | 1.6× |
| lnCTOV | 0.141 | 0.101 | 1.2× | 1.0× |
| M | 0.146 | 0.101 | 1.2× | 1.0× |

## decoder z=16 (M_z16_s1_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | M0_M(Rp_Re, TW, C) | 0.047 | 0.021 | 6 | 0.04 | 0.005 | 0.218 → 4.6× | 0.154 → 7.3× |
| 2 | M0_M(Rp_Re, Ibar, C) | 0.048 | 0.017 | 2 | 0.03 | 0.005 | 0.218 → 4.5× | 0.154 → 9.2× |
| 3 | M0_M(Ibar, TW, C) | 0.050 | 0.018 | 3 | 0.02 | 0.005 | 0.285 → 5.7× | 0.161 → 8.9× |
| 4 | M0_M(Rp_Re, Ibar, TW) | 0.051 | 0.021 | 5 | 0.03 | 0.005 | 0.326 → 6.4× | 0.250 → 12.0× |
| 5 | M0_M(Rp_Re, chi, TW) | 0.051 | 0.052 | 11 | 0.05 | 0.005 | 0.297 → 5.8× | 0.250 → 4.8× |
| 6 | M0_M(chi, Ibar, C) | 0.053 | 0.020 | 4 | 0.03 | 0.005 | 0.289 → 5.5× | 0.176 → 8.7× |
| 7 | M0_M(Rp_Re, chi, C) | 0.057 | 0.036 | 8 | 0.06 | 0.005 | 0.218 → 3.8× | 0.154 → 4.3× |
| 8 | chi(Ibar, TW, M0_M) | 0.068 | 0.041 | 10 | 0.12 | 0.013 | 0.161 → 2.4× | 0.105 → 2.6× |
| 9 | M0_M(Rp_Re, chi, Ibar) | 0.068 | 0.037 | 9 | 0.05 | 0.005 | 0.487 → 7.1× | 0.366 → 9.8× |
| 10 | Rp_Re(Ibar, TW, C) | 0.070 | 0.010 | 1 | 0.03 | 0.007 | 0.657 → 9.3× | 0.588 → 57.9× |
| 11 | chi(Ibar, TW, C) | 0.073 | 0.047 | 12 | 0.04 | 0.013 | 0.161 → 2.2× | 0.105 → 2.2× |
| 12 | chi(Rp_Re, Ibar, TW) | 0.074 | 0.049 | 13 | 0.07 | 0.013 | 0.161 → 2.2× | 0.105 → 2.1× |
| 13 | chi(Rp_Re, TW, C) | 0.088 | 0.049 | 14 | 0.09 | 0.013 | 0.291 → 3.3× | 0.183 → 3.7× |
| 14 | chi(TW, M0_M, C) | 0.094 | 0.089 | 16 | 0.13 | 0.013 | 0.291 → 3.1× | 0.183 → 2.1× |
| 15 | chi(R, Ibar, TW) | 0.097 | 0.066 | 15 | 0.03 | 0.013 | 0.161 → 1.7× | 0.105 → 1.6× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rp_Re(C, Ibar, TW) | 0.010 | 0.070 | 10 |
| 2 | M0_M(C, Ibar, Rp_Re) | 0.017 | 0.048 | 2 |
| 3 | M0_M(C, Ibar, TW) | 0.018 | 0.050 | 3 |
| 4 | M0_M(C, Ibar, chi) | 0.020 | 0.053 | 6 |
| 5 | M0_M(Ibar, Rp_Re, TW) | 0.021 | 0.051 | 4 |
| 6 | M0_M(C, Rp_Re, TW) | 0.021 | 0.047 | 1 |
| 7 | Rp_Re(C, Ibar, chi) | 0.036 | 0.102 | 16 |
| 8 | M0_M(C, Rp_Re, chi) | 0.036 | 0.057 | 7 |
| 9 | M0_M(Ibar, Rp_Re, chi) | 0.037 | 0.068 | 9 |
| 10 | chi(Ibar, M0_M, TW) | 0.041 | 0.068 | 8 |
| 11 | chi(M0_M, Rp_Re, TW) | 0.041 | 0.051 | 5 |
| 12 | chi(C, Ibar, TW) | 0.047 | 0.073 | 11 |
| 13 | chi(Ibar, Rp_Re, TW) | 0.049 | 0.074 | 12 |
| 14 | chi(C, Rp_Re, TW) | 0.049 | 0.088 | 13 |
| 15 | chi(Ibar, R, TW) | 0.066 | 0.097 | 15 |

Which fourth member tightens chi(Ibar, TW) (latent 0.161, measured 0.105)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| M0_M | 0.068 | 0.041 | 2.4× | 2.6× |
| OmK | 0.071 | 0.046 | 2.3× | 2.3× |
| C | 0.073 | 0.047 | 2.2× | 2.2× |
| eta | 0.074 | 0.048 | 2.2× | 2.2× |
| Rp_Re | 0.074 | 0.049 | 2.2× | 2.1× |
| R | 0.097 | 0.066 | 1.7× | 1.6× |
| lnCTOV | 0.135 | 0.101 | 1.2× | 1.0× |
| M | 0.142 | 0.101 | 1.1× | 1.0× |

## decoder z=16 (M_z16_s2_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | M0_M(Rp_Re, chi, TW) | 0.034 | 0.052 | 11 | 0.04 | 0.005 | 0.282 → 8.3× | 0.250 → 4.8× |
| 2 | M0_M(Rp_Re, Ibar, TW) | 0.036 | 0.021 | 5 | 0.02 | 0.005 | 0.328 → 9.1× | 0.250 → 12.0× |
| 3 | M0_M(Rp_Re, TW, C) | 0.044 | 0.021 | 6 | 0.04 | 0.005 | 0.216 → 4.9× | 0.154 → 7.3× |
| 4 | M0_M(Ibar, TW, C) | 0.058 | 0.018 | 3 | 0.03 | 0.005 | 0.284 → 4.9× | 0.161 → 8.9× |
| 5 | M0_M(Rp_Re, chi, C) | 0.059 | 0.036 | 8 | 0.07 | 0.005 | 0.216 → 3.6× | 0.154 → 4.3× |
| 6 | M0_M(Rp_Re, chi, Ibar) | 0.061 | 0.037 | 9 | 0.04 | 0.005 | 0.485 → 7.9× | 0.366 → 9.8× |
| 7 | M0_M(Rp_Re, Ibar, C) | 0.062 | 0.017 | 2 | 0.04 | 0.005 | 0.216 → 3.5× | 0.154 → 9.2× |
| 8 | M0_M(chi, Ibar, C) | 0.063 | 0.020 | 4 | 0.04 | 0.005 | 0.285 → 4.5× | 0.176 → 8.7× |
| 9 | chi(Ibar, TW, M0_M) | 0.068 | 0.041 | 10 | 0.12 | 0.014 | 0.173 → 2.5× | 0.105 → 2.6× |
| 10 | chi(Ibar, TW, C) | 0.075 | 0.047 | 12 | 0.03 | 0.014 | 0.173 → 2.3× | 0.105 → 2.2× |
| 11 | chi(Rp_Re, Ibar, TW) | 0.076 | 0.049 | 13 | 0.07 | 0.014 | 0.173 → 2.3× | 0.105 → 2.1× |
| 12 | chi(Rp_Re, TW, C) | 0.096 | 0.049 | 14 | 0.11 | 0.014 | 0.300 → 3.1× | 0.183 → 3.7× |
| 13 | chi(TW, M0_M, C) | 0.097 | 0.089 | 16 | 0.12 | 0.014 | 0.300 → 3.1× | 0.183 → 2.1× |
| 14 | chi(R, Ibar, TW) | 0.098 | 0.066 | 15 | 0.02 | 0.014 | 0.173 → 1.8× | 0.105 → 1.6× |
| 15 | Rp_Re(Ibar, TW, C) | 0.104 | 0.010 | 1 | 0.04 | 0.007 | 0.661 → 6.4× | 0.588 → 57.9× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rp_Re(C, Ibar, TW) | 0.010 | 0.104 | 15 |
| 2 | M0_M(C, Ibar, Rp_Re) | 0.017 | 0.062 | 7 |
| 3 | M0_M(C, Ibar, TW) | 0.018 | 0.058 | 4 |
| 4 | M0_M(C, Ibar, chi) | 0.020 | 0.063 | 8 |
| 5 | M0_M(Ibar, Rp_Re, TW) | 0.021 | 0.036 | 2 |
| 6 | M0_M(C, Rp_Re, TW) | 0.021 | 0.044 | 3 |
| 7 | Rp_Re(C, Ibar, chi) | 0.036 | 0.123 | 16 |
| 8 | M0_M(C, Rp_Re, chi) | 0.036 | 0.059 | 5 |
| 9 | M0_M(Ibar, Rp_Re, chi) | 0.037 | 0.061 | 6 |
| 10 | chi(Ibar, M0_M, TW) | 0.041 | 0.068 | 9 |
| 11 | chi(M0_M, Rp_Re, TW) | 0.041 | 0.034 | 1 |
| 12 | chi(C, Ibar, TW) | 0.047 | 0.075 | 10 |
| 13 | chi(Ibar, Rp_Re, TW) | 0.049 | 0.076 | 11 |
| 14 | chi(C, Rp_Re, TW) | 0.049 | 0.096 | 12 |
| 15 | chi(Ibar, R, TW) | 0.066 | 0.098 | 14 |

Which fourth member tightens chi(Ibar, TW) (latent 0.173, measured 0.105)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| M0_M | 0.068 | 0.041 | 2.5× | 2.6× |
| OmK | 0.072 | 0.046 | 2.4× | 2.3× |
| eta | 0.075 | 0.048 | 2.3× | 2.2× |
| C | 0.075 | 0.047 | 2.3× | 2.2× |
| Rp_Re | 0.076 | 0.049 | 2.3× | 2.1× |
| R | 0.098 | 0.066 | 1.8× | 1.6× |
| lnCTOV | 0.140 | 0.101 | 1.2× | 1.0× |
| M | 0.146 | 0.101 | 1.2× | 1.0× |
