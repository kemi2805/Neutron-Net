# Latent prediction against measurement: sets of four observables, `frames_eos106_64x32.h5`, u ≥ 0.45

Latent: median over resolvable test stars of the decoder's tightest scatter (no fit). Measured: robust σ of a degree-8 polynomial (triples: 12) fitted on the train EOSs, on the test EOSs. In %.

| decoder | pairs (subset, dependent) | Spearman, all pairs | Spearman, latent's dependent per subset | Spearman, tightest member per subset | Spearman of the gain over the best triple | latent / measured, median |
|---|---|---|---|---|---|---|
| decoder z=16 (M_z16_ms4) | 242 (70 subsets) | 0.970 | 0.990 | 0.993 | 0.688 | 1.35 |
| decoder z=16 (M_z16_s1_ms4) | 242 (70 subsets) | 0.970 | 0.991 | 0.994 | 0.684 | 1.37 |
| decoder z=16 (M_z16_s2_ms4) | 242 (70 subsets) | 0.970 | 0.990 | 0.993 | 0.682 | 1.36 |

## decoder z=16 (M_z16_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | M0_M(Rp_Re, Ibar, C) | 0.026 | 0.017 | 2 | 0.02 | 0.005 | 0.213 → 8.1× | 0.154 → 9.2× |
| 2 | M0_M(Ibar, TW, C) | 0.027 | 0.018 | 3 | 0.01 | 0.005 | 0.280 → 10.2× | 0.161 → 8.9× |
| 3 | M0_M(chi, Ibar, C) | 0.030 | 0.020 | 4 | 0.02 | 0.005 | 0.280 → 9.4× | 0.176 → 8.7× |
| 4 | M0_M(Rp_Re, TW, C) | 0.030 | 0.021 | 6 | 0.03 | 0.005 | 0.213 → 7.1× | 0.154 → 7.3× |
| 5 | Rp_Re(Ibar, TW, C) | 0.031 | 0.010 | 1 | 0.01 | 0.007 | 0.677 → 21.7× | 0.588 → 57.9× |
| 6 | M0_M(Rp_Re, Ibar, TW) | 0.034 | 0.021 | 5 | 0.02 | 0.005 | 0.323 → 9.6× | 0.250 → 12.0× |
| 7 | M0_M(Rp_Re, chi, TW) | 0.038 | 0.052 | 11 | 0.04 | 0.005 | 0.275 → 7.3× | 0.250 → 4.8× |
| 8 | M0_M(Rp_Re, chi, C) | 0.041 | 0.036 | 8 | 0.05 | 0.005 | 0.213 → 5.3× | 0.154 → 4.3× |
| 9 | M0_M(Rp_Re, chi, Ibar) | 0.057 | 0.037 | 9 | 0.04 | 0.005 | 0.476 → 8.4× | 0.366 → 9.8× |
| 10 | Rp_Re(chi, Ibar, C) | 0.069 | 0.036 | 7 | 0.03 | 0.007 | 0.652 → 9.4× | 0.624 → 17.4× |
| 11 | chi(Ibar, TW, M0_M) | 0.069 | 0.041 | 10 | 0.12 | 0.013 | 0.173 → 2.5× | 0.105 → 2.6× |
| 12 | chi(Ibar, TW, C) | 0.074 | 0.047 | 12 | 0.04 | 0.013 | 0.173 → 2.3× | 0.105 → 2.2× |
| 13 | chi(Rp_Re, Ibar, TW) | 0.076 | 0.049 | 13 | 0.07 | 0.013 | 0.173 → 2.3× | 0.105 → 2.1× |
| 14 | chi(Rp_Re, TW, C) | 0.077 | 0.049 | 14 | 0.08 | 0.013 | 0.292 → 3.8× | 0.183 → 3.7× |
| 15 | chi(TW, M0_M, C) | 0.082 | 0.089 | 16 | 0.11 | 0.013 | 0.292 → 3.5× | 0.183 → 2.1× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rp_Re(C, Ibar, TW) | 0.010 | 0.031 | 5 |
| 2 | M0_M(C, Ibar, Rp_Re) | 0.017 | 0.026 | 1 |
| 3 | M0_M(C, Ibar, TW) | 0.018 | 0.027 | 2 |
| 4 | M0_M(C, Ibar, chi) | 0.020 | 0.030 | 3 |
| 5 | M0_M(Ibar, Rp_Re, TW) | 0.021 | 0.034 | 6 |
| 6 | M0_M(C, Rp_Re, TW) | 0.021 | 0.030 | 4 |
| 7 | Rp_Re(C, Ibar, chi) | 0.036 | 0.069 | 10 |
| 8 | M0_M(C, Rp_Re, chi) | 0.036 | 0.041 | 8 |
| 9 | M0_M(Ibar, Rp_Re, chi) | 0.037 | 0.057 | 9 |
| 10 | chi(Ibar, M0_M, TW) | 0.041 | 0.069 | 11 |
| 11 | chi(M0_M, Rp_Re, TW) | 0.041 | 0.038 | 7 |
| 12 | chi(C, Ibar, TW) | 0.047 | 0.074 | 12 |
| 13 | chi(Ibar, Rp_Re, TW) | 0.049 | 0.076 | 13 |
| 14 | chi(C, Rp_Re, TW) | 0.049 | 0.077 | 14 |
| 15 | chi(Ibar, R, TW) | 0.066 | 0.099 | 16 |

Which fourth member tightens chi(Ibar, TW) (latent 0.173, measured 0.105)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| M0_M | 0.069 | 0.041 | 2.5× | 2.6× |
| OmK | 0.072 | 0.046 | 2.4× | 2.3× |
| C | 0.074 | 0.047 | 2.3× | 2.2× |
| eta | 0.076 | 0.048 | 2.3× | 2.2× |
| Rp_Re | 0.076 | 0.049 | 2.3× | 2.1× |
| R | 0.099 | 0.066 | 1.7× | 1.6× |
| lnCTOV | 0.142 | 0.101 | 1.2× | 1.0× |
| M | 0.148 | 0.101 | 1.2× | 1.0× |

## decoder z=16 (M_z16_s1_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | M0_M(Rp_Re, Ibar, C) | 0.028 | 0.017 | 2 | 0.02 | 0.005 | 0.217 → 7.9× | 0.154 → 9.2× |
| 2 | M0_M(Ibar, TW, C) | 0.029 | 0.018 | 3 | 0.02 | 0.005 | 0.283 → 9.9× | 0.161 → 8.9× |
| 3 | M0_M(chi, Ibar, C) | 0.031 | 0.020 | 4 | 0.02 | 0.005 | 0.283 → 9.2× | 0.176 → 8.7× |
| 4 | M0_M(Rp_Re, TW, C) | 0.032 | 0.021 | 6 | 0.03 | 0.005 | 0.217 → 6.9× | 0.154 → 7.3× |
| 5 | Rp_Re(Ibar, TW, C) | 0.033 | 0.010 | 1 | 0.01 | 0.007 | 0.680 → 20.8× | 0.588 → 57.9× |
| 6 | M0_M(Rp_Re, Ibar, TW) | 0.035 | 0.021 | 5 | 0.02 | 0.005 | 0.325 → 9.3× | 0.250 → 12.0× |
| 7 | M0_M(Rp_Re, chi, TW) | 0.036 | 0.052 | 11 | 0.04 | 0.005 | 0.278 → 7.7× | 0.250 → 4.8× |
| 8 | M0_M(Rp_Re, chi, C) | 0.043 | 0.036 | 8 | 0.05 | 0.005 | 0.217 → 5.0× | 0.154 → 4.3× |
| 9 | M0_M(Rp_Re, chi, Ibar) | 0.059 | 0.037 | 9 | 0.04 | 0.005 | 0.480 → 8.1× | 0.366 → 9.8× |
| 10 | chi(Ibar, TW, M0_M) | 0.071 | 0.041 | 10 | 0.12 | 0.014 | 0.171 → 2.4× | 0.105 → 2.6× |
| 11 | Rp_Re(chi, Ibar, C) | 0.071 | 0.036 | 7 | 0.03 | 0.007 | 0.653 → 9.2× | 0.624 → 17.4× |
| 12 | chi(Ibar, TW, C) | 0.076 | 0.047 | 12 | 0.04 | 0.014 | 0.171 → 2.3× | 0.105 → 2.2× |
| 13 | chi(Rp_Re, Ibar, TW) | 0.078 | 0.049 | 13 | 0.07 | 0.014 | 0.171 → 2.2× | 0.105 → 2.1× |
| 14 | chi(Rp_Re, TW, C) | 0.080 | 0.049 | 14 | 0.08 | 0.014 | 0.292 → 3.7× | 0.183 → 3.7× |
| 15 | chi(TW, M0_M, C) | 0.083 | 0.089 | 16 | 0.11 | 0.014 | 0.292 → 3.5× | 0.183 → 2.1× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rp_Re(C, Ibar, TW) | 0.010 | 0.033 | 5 |
| 2 | M0_M(C, Ibar, Rp_Re) | 0.017 | 0.028 | 1 |
| 3 | M0_M(C, Ibar, TW) | 0.018 | 0.029 | 2 |
| 4 | M0_M(C, Ibar, chi) | 0.020 | 0.031 | 3 |
| 5 | M0_M(Ibar, Rp_Re, TW) | 0.021 | 0.035 | 6 |
| 6 | M0_M(C, Rp_Re, TW) | 0.021 | 0.032 | 4 |
| 7 | Rp_Re(C, Ibar, chi) | 0.036 | 0.071 | 11 |
| 8 | M0_M(C, Rp_Re, chi) | 0.036 | 0.043 | 8 |
| 9 | M0_M(Ibar, Rp_Re, chi) | 0.037 | 0.059 | 9 |
| 10 | chi(Ibar, M0_M, TW) | 0.041 | 0.071 | 10 |
| 11 | chi(M0_M, Rp_Re, TW) | 0.041 | 0.036 | 7 |
| 12 | chi(C, Ibar, TW) | 0.047 | 0.076 | 12 |
| 13 | chi(Ibar, Rp_Re, TW) | 0.049 | 0.078 | 13 |
| 14 | chi(C, Rp_Re, TW) | 0.049 | 0.080 | 14 |
| 15 | chi(Ibar, R, TW) | 0.066 | 0.097 | 16 |

Which fourth member tightens chi(Ibar, TW) (latent 0.171, measured 0.105)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| M0_M | 0.071 | 0.041 | 2.4× | 2.6× |
| OmK | 0.074 | 0.046 | 2.3× | 2.3× |
| C | 0.076 | 0.047 | 2.3× | 2.2× |
| eta | 0.078 | 0.048 | 2.2× | 2.2× |
| Rp_Re | 0.078 | 0.049 | 2.2× | 2.1× |
| R | 0.097 | 0.066 | 1.8× | 1.6× |
| lnCTOV | 0.141 | 0.101 | 1.2× | 1.0× |
| M | 0.144 | 0.101 | 1.2× | 1.0× |

## decoder z=16 (M_z16_s2_ms4): the latent's 15 tightest quadruples

| latent rank | relation | latent | measured (same dependent) | measured rank of the subset | normal-plane ratio | decoder error of the dependent | best triple → gain: latent | measured |
|---|---|---|---|---|---|---|---|---|
| 1 | M0_M(Rp_Re, Ibar, C) | 0.027 | 0.017 | 2 | 0.02 | 0.005 | 0.212 → 7.7× | 0.154 → 9.2× |
| 2 | M0_M(Ibar, TW, C) | 0.029 | 0.018 | 3 | 0.01 | 0.005 | 0.276 → 9.6× | 0.161 → 8.9× |
| 3 | Rp_Re(Ibar, TW, C) | 0.031 | 0.010 | 1 | 0.01 | 0.007 | 0.668 → 21.6× | 0.588 → 57.9× |
| 4 | M0_M(chi, Ibar, C) | 0.032 | 0.020 | 4 | 0.02 | 0.005 | 0.276 → 8.7× | 0.176 → 8.7× |
| 5 | M0_M(Rp_Re, TW, C) | 0.032 | 0.021 | 6 | 0.03 | 0.005 | 0.212 → 6.7× | 0.154 → 7.3× |
| 6 | M0_M(Rp_Re, chi, TW) | 0.033 | 0.052 | 11 | 0.04 | 0.005 | 0.271 → 8.2× | 0.250 → 4.8× |
| 7 | M0_M(Rp_Re, Ibar, TW) | 0.035 | 0.021 | 5 | 0.02 | 0.005 | 0.320 → 9.1× | 0.250 → 12.0× |
| 8 | M0_M(Rp_Re, chi, C) | 0.045 | 0.036 | 8 | 0.05 | 0.005 | 0.212 → 4.7× | 0.154 → 4.3× |
| 9 | M0_M(Rp_Re, chi, Ibar) | 0.062 | 0.037 | 9 | 0.04 | 0.005 | 0.467 → 7.5× | 0.366 → 9.8× |
| 10 | Rp_Re(chi, Ibar, C) | 0.067 | 0.036 | 7 | 0.03 | 0.007 | 0.642 → 9.5× | 0.624 → 17.4× |
| 11 | chi(Ibar, TW, M0_M) | 0.070 | 0.041 | 10 | 0.12 | 0.013 | 0.170 → 2.4× | 0.105 → 2.6× |
| 12 | chi(Ibar, TW, C) | 0.076 | 0.047 | 12 | 0.04 | 0.013 | 0.170 → 2.2× | 0.105 → 2.2× |
| 13 | chi(Rp_Re, Ibar, TW) | 0.078 | 0.049 | 13 | 0.07 | 0.013 | 0.170 → 2.2× | 0.105 → 2.1× |
| 14 | chi(Rp_Re, TW, C) | 0.079 | 0.049 | 14 | 0.08 | 0.013 | 0.293 → 3.7× | 0.183 → 3.7× |
| 15 | chi(TW, M0_M, C) | 0.082 | 0.089 | 16 | 0.11 | 0.013 | 0.293 → 3.6× | 0.183 → 2.1× |

The measurement's 15 tightest quadruples:

| measured rank | relation | measured | latent | latent rank |
|---|---|---|---|---|
| 1 | Rp_Re(C, Ibar, TW) | 0.010 | 0.031 | 3 |
| 2 | M0_M(C, Ibar, Rp_Re) | 0.017 | 0.027 | 1 |
| 3 | M0_M(C, Ibar, TW) | 0.018 | 0.029 | 2 |
| 4 | M0_M(C, Ibar, chi) | 0.020 | 0.032 | 4 |
| 5 | M0_M(Ibar, Rp_Re, TW) | 0.021 | 0.035 | 7 |
| 6 | M0_M(C, Rp_Re, TW) | 0.021 | 0.032 | 5 |
| 7 | Rp_Re(C, Ibar, chi) | 0.036 | 0.067 | 10 |
| 8 | M0_M(C, Rp_Re, chi) | 0.036 | 0.045 | 8 |
| 9 | M0_M(Ibar, Rp_Re, chi) | 0.037 | 0.062 | 9 |
| 10 | chi(Ibar, M0_M, TW) | 0.041 | 0.070 | 11 |
| 11 | chi(M0_M, Rp_Re, TW) | 0.041 | 0.033 | 6 |
| 12 | chi(C, Ibar, TW) | 0.047 | 0.076 | 12 |
| 13 | chi(Ibar, Rp_Re, TW) | 0.049 | 0.078 | 13 |
| 14 | chi(C, Rp_Re, TW) | 0.049 | 0.079 | 14 |
| 15 | chi(Ibar, R, TW) | 0.066 | 0.100 | 16 |

Which fourth member tightens chi(Ibar, TW) (latent 0.170, measured 0.105)? In the latent's order:

| fourth member | latent | measured | gain over the triple: latent | measured |
|---|---|---|---|---|
| M0_M | 0.070 | 0.041 | 2.4× | 2.6× |
| OmK | 0.074 | 0.046 | 2.3× | 2.3× |
| C | 0.076 | 0.047 | 2.2× | 2.2× |
| eta | 0.078 | 0.048 | 2.2× | 2.2× |
| Rp_Re | 0.078 | 0.049 | 2.2× | 2.1× |
| R | 0.100 | 0.066 | 1.7× | 1.6× |
| lnCTOV | 0.139 | 0.101 | 1.2× | 1.0× |
| M | 0.143 | 0.101 | 1.2× | 1.0× |
