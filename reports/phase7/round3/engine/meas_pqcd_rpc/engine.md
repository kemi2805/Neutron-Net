# QUR engine: `frames_pqcd_v1v2_rpcirc_64x32.h5`, u ≥ 0.45

190 relations (dependent and inputs) from 911 subsets of M, R, Rp_Re, chi, Ibar, TW, M0_M, C, Qbar, Rpc, sigma; 8 exact identities and 38 subsets that are exact given C_TOV left out. Robust σ of the relative error of the dependent, test EOSs, %. m = number of EOS numbers; m ≥ 1 'measured': read off from the other half of the same EOS's stars.

## How many relations reach a given scatter (best dependent per subset)

| scatter below | m = 0 | m = 1 | m = 2 | floor |
|---|---|---|---|---|
| 1 % | 87 | 134 | 151 | 156 |
| 0.1 % | 44 | 60 | 89 | 133 |
| 0.01 % | 12 | 27 | 41 | 109 |

## The 25 tightest subsets at m = 0

| relation | members | m = 0 | m = 1 | m = 2 | floor | m = 1 from features | EOS number 1: most correlated features | transfer (fit → eval: m0, m1) |
|---|---|---|---|---|---|---|---|---|
| Rpc(chi, Ibar, C, Qbar) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.003 | C_TOV +0.44, log10_p_n3.5 +0.32, M_TOV +0.32 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| Rpc(chi, Ibar, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.002 | log10_e_TOV -0.25, n_c_TOV_over_nsat -0.24, cs2_n1 -0.24 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| Rpc(Ibar, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.002 | cs2_n1 -0.25, R_1p1 -0.23, R_1p4 -0.18 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| Rpc(chi, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.003 | log10_e_TOV -0.32, n_c_TOV_over_nsat -0.32, cs2_n1 -0.27 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| M0_M(chi, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.003 | cs2_n2 +0.13, R_1p1 -0.11, cs2_n2.5 +0.11 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.003 |
| M0_M(chi, Ibar, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.002 | log10_p_n3.5 -0.48, log10_p_n4 -0.47, cs2_n1 -0.43 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| M0_M(chi, Ibar, C, Qbar) | 5 | 0.003 | 0.003 | 0.002 | 0.000 | 0.003 | R_1p1 +0.22, log10_p_n1.5 +0.22, log10_Lambda_1p4 +0.21 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.003 |
| M0_M(Ibar, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.002 | log10_p_n3.5 -0.55, log10_p_n4 -0.54, C_TOV -0.53 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| Rpc(chi, Ibar, C) | 4 | 0.009 | 0.004 | 0.003 | 0.000 | 0.004 | log10_Lambda_1p4 +0.90, log10_p_n1.5 +0.88, R_1p4 +0.87 | pqcd_v1→pqcd_v2: 0.009, 0.003; pqcd_v2→pqcd_v1: 0.010, 0.004 |
| Rpc(Ibar, C, sigma) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | 0.004 | log10_Lambda_1p4 -0.94, R_2p0 -0.93, log10_p_n1.5 -0.91 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004 |
| Rpc(chi, Ibar, sigma) | 4 | 0.009 | 0.004 | 0.002 | 0.000 | 0.004 | log10_Lambda_1p4 -0.91, log10_p_n1.5 -0.89, R_1p4 -0.87 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004 |
| Rpc(chi, C, sigma) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | 0.004 | log10_Lambda_1p4 -0.91, log10_p_n1.5 -0.89, R_1p4 -0.88 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004 |
| Rpc(chi, C, Qbar) | 4 | 0.011 | 0.006 | 0.003 | 0.000 | 0.007 | log10_Lambda_1p4 +0.79, R_1p4 +0.78, R_1p1 +0.76 | pqcd_v1→pqcd_v2: 0.011, 0.005; pqcd_v2→pqcd_v1: 0.012, 0.006 |
| M0_M(chi, Qbar, sigma) | 4 | 0.012 | 0.005 | 0.004 | 0.000 | 0.005 | log10_Lambda_1p4 +0.78, R_2p0 +0.76, R_1p4 +0.74 | pqcd_v1→pqcd_v2: 0.012, 0.005; pqcd_v2→pqcd_v1: 0.012, 0.005 |
| Rp_Re(chi, Ibar, C, Qbar) | 5 | 0.012 | 0.008 | 0.006 | 0.000 | 0.009 | cs2_n1 +0.47, log10_p_n4 +0.44, log10_p_n4.5 +0.44 | pqcd_v1→pqcd_v2: 0.012, 0.008; pqcd_v2→pqcd_v1: 0.012, 0.008 |
| Rp_Re(chi, Ibar, Qbar, sigma) | 5 | 0.012 | 0.008 | 0.006 | 0.000 | 0.009 | log10_p_n4 -0.48, log10_p_n3.5 -0.46, C_TOV -0.45 | pqcd_v1→pqcd_v2: 0.012, 0.007; pqcd_v2→pqcd_v1: 0.012, 0.008 |
| Rp_Re(chi, C, Qbar, sigma) | 5 | 0.012 | 0.008 | 0.006 | 0.000 | 0.009 | log10_p_n4 -0.48, log10_p_n3.5 -0.46, log10_p_n4.5 -0.44 | pqcd_v1→pqcd_v2: 0.012, 0.007; pqcd_v2→pqcd_v1: 0.012, 0.008 |
| Rp_Re(Ibar, C, Qbar, sigma) | 5 | 0.012 | 0.008 | 0.006 | 0.000 | 0.009 | log10_p_n4 +0.48, log10_p_n4.5 +0.47, cs2_n1 +0.44 | pqcd_v1→pqcd_v2: 0.012, 0.008; pqcd_v2→pqcd_v1: 0.012, 0.008 |
| Rpc(chi, Qbar, sigma) | 4 | 0.012 | 0.005 | 0.003 | 0.000 | 0.005 | log10_Lambda_1p4 +0.90, log10_p_n1.5 +0.88, R_2p0 +0.87 | pqcd_v1→pqcd_v2: 0.012, 0.005; pqcd_v2→pqcd_v1: 0.013, 0.005 |
| TW(chi, Ibar, C, Qbar) | 5 | 0.016 | 0.010 | 0.008 | 0.001 | 0.012 | log10_p_n4 +0.45, cs2_n1 +0.44, C_TOV +0.43 | pqcd_v1→pqcd_v2: 0.017, 0.010; pqcd_v2→pqcd_v1: 0.016, 0.010 |
| TW(chi, C, Qbar, sigma) | 5 | 0.016 | 0.010 | 0.008 | 0.001 | 0.012 | log10_p_n4 +0.45, cs2_n1 +0.44, log10_p_n3.5 +0.42 | pqcd_v1→pqcd_v2: 0.017, 0.010; pqcd_v2→pqcd_v1: 0.016, 0.013 |
| TW(Ibar, C, Qbar, sigma) | 5 | 0.016 | 0.010 | 0.008 | 0.001 | 0.012 | log10_p_n4 -0.46, cs2_n1 -0.44, C_TOV -0.43 | pqcd_v1→pqcd_v2: 0.017, 0.010; pqcd_v2→pqcd_v1: 0.016, 0.010 |
| TW(chi, Ibar, Qbar, sigma) | 5 | 0.016 | 0.010 | 0.008 | 0.001 | 0.013 | cs2_n1 +0.53, cs2_n3 +0.37, log10_e_TOV +0.37 | pqcd_v1→pqcd_v2: 0.017, 0.011; pqcd_v2→pqcd_v1: 0.016, 0.013 |
| M0_M(chi, Ibar, sigma) | 4 | 0.019 | 0.006 | 0.004 | 0.000 | 0.007 | log10_Lambda_1p4 +0.85, R_2p0 +0.83, log10_p_n1.5 +0.81 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007 |
| M0_M(chi, C, sigma) | 4 | 0.019 | 0.007 | 0.004 | 0.000 | 0.008 | log10_Lambda_1p4 +0.84, R_2p0 +0.82, log10_p_n1.5 +0.80 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007 |

## The 25 tightest subsets at m = 1

| relation | members | m = 0 | m = 1 | m = 2 | floor | m = 1 from features | EOS number 1: most correlated features | transfer (fit → eval: m0, m1) |
|---|---|---|---|---|---|---|---|---|
| M0_M(chi, Ibar, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.002 | log10_p_n3.5 -0.48, log10_p_n4 -0.47, cs2_n1 -0.43 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| Rpc(chi, Ibar, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.002 | log10_e_TOV -0.25, n_c_TOV_over_nsat -0.24, cs2_n1 -0.24 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| Rpc(chi, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.003 | log10_e_TOV -0.32, n_c_TOV_over_nsat -0.32, cs2_n1 -0.27 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| Rpc(Ibar, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.002 | cs2_n1 -0.25, R_1p1 -0.23, R_1p4 -0.18 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| M0_M(Ibar, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.002 | log10_p_n3.5 -0.55, log10_p_n4 -0.54, C_TOV -0.53 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| Rpc(chi, Ibar, C, Qbar) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.003 | C_TOV +0.44, log10_p_n3.5 +0.32, M_TOV +0.32 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| M0_M(chi, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.003 | cs2_n2 +0.13, R_1p1 -0.11, cs2_n2.5 +0.11 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.003 |
| M0_M(chi, Ibar, C, Qbar) | 5 | 0.003 | 0.003 | 0.002 | 0.000 | 0.003 | R_1p1 +0.22, log10_p_n1.5 +0.22, log10_Lambda_1p4 +0.21 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.003 |
| Rpc(Ibar, C, sigma) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | 0.004 | log10_Lambda_1p4 -0.94, R_2p0 -0.93, log10_p_n1.5 -0.91 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004 |
| Rpc(chi, C, sigma) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | 0.004 | log10_Lambda_1p4 -0.91, log10_p_n1.5 -0.89, R_1p4 -0.88 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004 |
| Rpc(chi, Ibar, sigma) | 4 | 0.009 | 0.004 | 0.002 | 0.000 | 0.004 | log10_Lambda_1p4 -0.91, log10_p_n1.5 -0.89, R_1p4 -0.87 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004 |
| Rpc(chi, Ibar, C) | 4 | 0.009 | 0.004 | 0.003 | 0.000 | 0.004 | log10_Lambda_1p4 +0.90, log10_p_n1.5 +0.88, R_1p4 +0.87 | pqcd_v1→pqcd_v2: 0.009, 0.003; pqcd_v2→pqcd_v1: 0.010, 0.004 |
| Rpc(chi, Qbar, sigma) | 4 | 0.012 | 0.005 | 0.003 | 0.000 | 0.005 | log10_Lambda_1p4 +0.90, log10_p_n1.5 +0.88, R_2p0 +0.87 | pqcd_v1→pqcd_v2: 0.012, 0.005; pqcd_v2→pqcd_v1: 0.013, 0.005 |
| M0_M(chi, Qbar, sigma) | 4 | 0.012 | 0.005 | 0.004 | 0.000 | 0.005 | log10_Lambda_1p4 +0.78, R_2p0 +0.76, R_1p4 +0.74 | pqcd_v1→pqcd_v2: 0.012, 0.005; pqcd_v2→pqcd_v1: 0.012, 0.005 |
| Rpc(chi, C, Qbar) | 4 | 0.011 | 0.006 | 0.003 | 0.000 | 0.007 | log10_Lambda_1p4 +0.79, R_1p4 +0.78, R_1p1 +0.76 | pqcd_v1→pqcd_v2: 0.011, 0.005; pqcd_v2→pqcd_v1: 0.012, 0.006 |
| M0_M(chi, Ibar, C) | 4 | 0.019 | 0.006 | 0.005 | 0.000 | 0.007 | R_2p0 +0.89, log10_Lambda_1p4 +0.88, log10_p_n1.5 +0.84 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007 |
| M0_M(chi, Ibar, sigma) | 4 | 0.019 | 0.006 | 0.004 | 0.000 | 0.007 | log10_Lambda_1p4 +0.85, R_2p0 +0.83, log10_p_n1.5 +0.81 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007 |
| M0_M(Ibar, C, sigma) | 4 | 0.019 | 0.007 | 0.004 | 0.000 | 0.007 | log10_Lambda_1p4 -0.85, R_2p0 -0.84, log10_p_n1.5 -0.81 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007 |
| M0_M(chi, C, sigma) | 4 | 0.019 | 0.007 | 0.004 | 0.000 | 0.008 | log10_Lambda_1p4 +0.84, R_2p0 +0.82, log10_p_n1.5 +0.80 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007 |
| Rp_Re(chi, Ibar, Qbar, sigma) | 5 | 0.012 | 0.008 | 0.006 | 0.000 | 0.009 | log10_p_n4 -0.48, log10_p_n3.5 -0.46, C_TOV -0.45 | pqcd_v1→pqcd_v2: 0.012, 0.007; pqcd_v2→pqcd_v1: 0.012, 0.008 |
| Rp_Re(chi, C, Qbar, sigma) | 5 | 0.012 | 0.008 | 0.006 | 0.000 | 0.009 | log10_p_n4 -0.48, log10_p_n3.5 -0.46, log10_p_n4.5 -0.44 | pqcd_v1→pqcd_v2: 0.012, 0.007; pqcd_v2→pqcd_v1: 0.012, 0.008 |
| Rp_Re(Ibar, C, Qbar, sigma) | 5 | 0.012 | 0.008 | 0.006 | 0.000 | 0.009 | log10_p_n4 +0.48, log10_p_n4.5 +0.47, cs2_n1 +0.44 | pqcd_v1→pqcd_v2: 0.012, 0.008; pqcd_v2→pqcd_v1: 0.012, 0.008 |
| Rp_Re(chi, Ibar, C, Qbar) | 5 | 0.012 | 0.008 | 0.006 | 0.000 | 0.009 | cs2_n1 +0.47, log10_p_n4 +0.44, log10_p_n4.5 +0.44 | pqcd_v1→pqcd_v2: 0.012, 0.008; pqcd_v2→pqcd_v1: 0.012, 0.008 |
| M0_M(chi, C, Qbar) | 4 | 0.024 | 0.009 | 0.006 | 0.000 | 0.011 | log10_Lambda_1p4 +0.83, R_2p0 +0.81, log10_p_n1.5 +0.80 | pqcd_v1→pqcd_v2: 0.026, 0.009; pqcd_v2→pqcd_v1: 0.024, 0.012 |
| TW(chi, C, Qbar, sigma) | 5 | 0.016 | 0.010 | 0.008 | 0.001 | 0.012 | log10_p_n4 +0.45, cs2_n1 +0.44, log10_p_n3.5 +0.42 | pqcd_v1→pqcd_v2: 0.017, 0.010; pqcd_v2→pqcd_v1: 0.016, 0.013 |

## The 25 tightest subsets at m = 2

| relation | members | m = 0 | m = 1 | m = 2 | floor | m = 1 from features | EOS number 1: most correlated features | transfer (fit → eval: m0, m1) |
|---|---|---|---|---|---|---|---|---|
| Rpc(chi, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.003 | log10_e_TOV -0.32, n_c_TOV_over_nsat -0.32, cs2_n1 -0.27 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| Rpc(chi, Ibar, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.002 | log10_e_TOV -0.25, n_c_TOV_over_nsat -0.24, cs2_n1 -0.24 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| M0_M(chi, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.003 | cs2_n2 +0.13, R_1p1 -0.11, cs2_n2.5 +0.11 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.003 |
| M0_M(chi, Ibar, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.002 | log10_p_n3.5 -0.48, log10_p_n4 -0.47, cs2_n1 -0.43 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| Rpc(Ibar, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.002 | cs2_n1 -0.25, R_1p1 -0.23, R_1p4 -0.18 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| M0_M(chi, Ibar, C, Qbar) | 5 | 0.003 | 0.003 | 0.002 | 0.000 | 0.003 | R_1p1 +0.22, log10_p_n1.5 +0.22, log10_Lambda_1p4 +0.21 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.003 |
| M0_M(Ibar, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.002 | log10_p_n3.5 -0.55, log10_p_n4 -0.54, C_TOV -0.53 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| Rpc(chi, Ibar, C, Qbar) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | 0.003 | C_TOV +0.44, log10_p_n3.5 +0.32, M_TOV +0.32 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002 |
| Rpc(chi, C, sigma) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | 0.004 | log10_Lambda_1p4 -0.91, log10_p_n1.5 -0.89, R_1p4 -0.88 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004 |
| Rpc(chi, Ibar, sigma) | 4 | 0.009 | 0.004 | 0.002 | 0.000 | 0.004 | log10_Lambda_1p4 -0.91, log10_p_n1.5 -0.89, R_1p4 -0.87 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004 |
| Rpc(Ibar, C, sigma) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | 0.004 | log10_Lambda_1p4 -0.94, R_2p0 -0.93, log10_p_n1.5 -0.91 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004 |
| Rpc(chi, Ibar, C) | 4 | 0.009 | 0.004 | 0.003 | 0.000 | 0.004 | log10_Lambda_1p4 +0.90, log10_p_n1.5 +0.88, R_1p4 +0.87 | pqcd_v1→pqcd_v2: 0.009, 0.003; pqcd_v2→pqcd_v1: 0.010, 0.004 |
| Rpc(chi, Qbar, sigma) | 4 | 0.012 | 0.005 | 0.003 | 0.000 | 0.005 | log10_Lambda_1p4 +0.90, log10_p_n1.5 +0.88, R_2p0 +0.87 | pqcd_v1→pqcd_v2: 0.012, 0.005; pqcd_v2→pqcd_v1: 0.013, 0.005 |
| Rpc(chi, C, Qbar) | 4 | 0.011 | 0.006 | 0.003 | 0.000 | 0.007 | log10_Lambda_1p4 +0.79, R_1p4 +0.78, R_1p1 +0.76 | pqcd_v1→pqcd_v2: 0.011, 0.005; pqcd_v2→pqcd_v1: 0.012, 0.006 |
| M0_M(chi, Qbar, sigma) | 4 | 0.012 | 0.005 | 0.004 | 0.000 | 0.005 | log10_Lambda_1p4 +0.78, R_2p0 +0.76, R_1p4 +0.74 | pqcd_v1→pqcd_v2: 0.012, 0.005; pqcd_v2→pqcd_v1: 0.012, 0.005 |
| M0_M(Ibar, C, sigma) | 4 | 0.019 | 0.007 | 0.004 | 0.000 | 0.007 | log10_Lambda_1p4 -0.85, R_2p0 -0.84, log10_p_n1.5 -0.81 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007 |
| M0_M(chi, Ibar, sigma) | 4 | 0.019 | 0.006 | 0.004 | 0.000 | 0.007 | log10_Lambda_1p4 +0.85, R_2p0 +0.83, log10_p_n1.5 +0.81 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007 |
| M0_M(chi, C, sigma) | 4 | 0.019 | 0.007 | 0.004 | 0.000 | 0.008 | log10_Lambda_1p4 +0.84, R_2p0 +0.82, log10_p_n1.5 +0.80 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007 |
| M0_M(chi, Ibar, C) | 4 | 0.019 | 0.006 | 0.005 | 0.000 | 0.007 | R_2p0 +0.89, log10_Lambda_1p4 +0.88, log10_p_n1.5 +0.84 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007 |
| Rp_Re(Ibar, C, Qbar, sigma) | 5 | 0.012 | 0.008 | 0.006 | 0.000 | 0.009 | log10_p_n4 +0.48, log10_p_n4.5 +0.47, cs2_n1 +0.44 | pqcd_v1→pqcd_v2: 0.012, 0.008; pqcd_v2→pqcd_v1: 0.012, 0.008 |
| Rp_Re(chi, Ibar, Qbar, sigma) | 5 | 0.012 | 0.008 | 0.006 | 0.000 | 0.009 | log10_p_n4 -0.48, log10_p_n3.5 -0.46, C_TOV -0.45 | pqcd_v1→pqcd_v2: 0.012, 0.007; pqcd_v2→pqcd_v1: 0.012, 0.008 |
| Rp_Re(chi, Ibar, C, Qbar) | 5 | 0.012 | 0.008 | 0.006 | 0.000 | 0.009 | cs2_n1 +0.47, log10_p_n4 +0.44, log10_p_n4.5 +0.44 | pqcd_v1→pqcd_v2: 0.012, 0.008; pqcd_v2→pqcd_v1: 0.012, 0.008 |
| Rp_Re(chi, C, Qbar, sigma) | 5 | 0.012 | 0.008 | 0.006 | 0.000 | 0.009 | log10_p_n4 -0.48, log10_p_n3.5 -0.46, log10_p_n4.5 -0.44 | pqcd_v1→pqcd_v2: 0.012, 0.007; pqcd_v2→pqcd_v1: 0.012, 0.008 |
| M0_M(C, Qbar, sigma) | 4 | 0.032 | 0.024 | 0.006 | 0.000 | 0.037 | log10_p_n2 +0.45, log10_Lambda_1p4 +0.39, R_2p0 +0.37 | pqcd_v1→pqcd_v2: 0.033, 0.010; pqcd_v2→pqcd_v1: 0.032, 0.009 |
| M0_M(chi, C, Qbar) | 4 | 0.024 | 0.009 | 0.006 | 0.000 | 0.011 | log10_Lambda_1p4 +0.83, R_2p0 +0.81, log10_p_n1.5 +0.80 | pqcd_v1→pqcd_v2: 0.026, 0.009; pqcd_v2→pqcd_v1: 0.024, 0.012 |
