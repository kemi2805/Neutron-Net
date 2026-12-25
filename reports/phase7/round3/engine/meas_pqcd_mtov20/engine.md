# QUR engine: `frames_pqcd_mtov20_rpcirc_64x32.h5`, u ≥ 0.45

190 relations (dependent and inputs) from 911 subsets of M, R, Rp_Re, chi, Ibar, TW, M0_M, C, Qbar, Rpc, sigma; 8 exact identities and 38 subsets that are exact given C_TOV left out. Robust σ of the relative error of the dependent, test EOSs, %. m = number of EOS numbers; m ≥ 1 'measured': read off from the other half of the same EOS's stars.

## How many relations reach a given scatter (best dependent per subset)

| scatter below | m = 0 | m = 1 | m = 2 | floor |
|---|---|---|---|---|
| 1 % | 78 | 127 | 151 | 156 |
| 0.1 % | 42 | 58 | 85 | 134 |
| 0.01 % | 12 | 22 | 39 | 112 |

## The 25 tightest subsets at m = 0

| relation | members | m = 0 | m = 1 | m = 2 | floor | m = 1 from features | EOS number 1: most correlated features | transfer (fit → eval: m0, m1) |
|---|---|---|---|---|---|---|---|---|
| Rpc(chi, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | n_c_TOV_over_nsat +0.32, log10_e_TOV +0.31, cs2_n1 +0.27 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.004, 0.003; pqcd_v2→pqcd_low2: 0.004, 0.003 |
| Rpc(chi, Ibar, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | n_c_TOV_over_nsat +0.32, log10_e_TOV +0.32, cs2_n1 +0.26 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.004, 0.003; pqcd_v2→pqcd_low2: 0.004, 0.003 |
| Rpc(chi, Ibar, C, Qbar) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | cs2_n1 -0.25, log10_e_TOV -0.21, C_TOV -0.21 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.004, 0.003; pqcd_v2→pqcd_low2: 0.004, 0.003 |
| Rpc(Ibar, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | n_c_TOV_over_nsat -0.27, cs2_n1 -0.27, log10_e_TOV -0.27 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.004, 0.003; pqcd_v2→pqcd_low2: 0.004, 0.004 |
| M0_M(chi, Ibar, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | log10_p_n4 +0.49, log10_p_n4.5 +0.49, C_TOV +0.45 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.005, 0.002; pqcd_v2→pqcd_low2: 0.004, 0.002 |
| M0_M(chi, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | log10_p_n4 +0.50, log10_p_n4.5 +0.50, C_TOV +0.46 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.003; pqcd_v1→pqcd_low1: 0.005, 0.002; pqcd_v2→pqcd_low2: 0.004, 0.003 |
| M0_M(Ibar, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | log10_p_n4 +0.54, log10_p_n4.5 +0.52, C_TOV +0.51 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.005, 0.002; pqcd_v2→pqcd_low2: 0.004, 0.002 |
| M0_M(chi, Ibar, C, Qbar) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | cs2_n1 -0.46, cs2_n3.5 -0.37, log10_e_TOV -0.36 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.003; pqcd_v1→pqcd_low1: 0.005, 0.002; pqcd_v2→pqcd_low2: 0.004, 0.003 |
| Rpc(Ibar, C, sigma) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | — | log10_p_n1.5 -0.93, log10_Lambda_1p4 -0.93, R_1p4 -0.91 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004; pqcd_v1→pqcd_low1: 0.012, 0.005; pqcd_v2→pqcd_low2: 0.012, 0.005 |
| Rpc(chi, C, sigma) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | — | log10_p_n1.5 +0.94, log10_Lambda_1p4 +0.93, R_1p4 +0.90 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004; pqcd_v1→pqcd_low1: 0.012, 0.004; pqcd_v2→pqcd_low2: 0.012, 0.005 |
| Rpc(chi, Ibar, sigma) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | — | log10_p_n1.5 -0.94, log10_Lambda_1p4 -0.93, R_1p4 -0.90 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004; pqcd_v1→pqcd_low1: 0.012, 0.005; pqcd_v2→pqcd_low2: 0.012, 0.005 |
| Rpc(chi, Ibar, C) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | — | log10_Lambda_1p4 -0.88, log10_p_n1.5 -0.87, R_1p4 -0.86 | pqcd_v1→pqcd_v2: 0.009, 0.003; pqcd_v2→pqcd_v1: 0.010, 0.004; pqcd_v1→pqcd_low1: 0.012, 0.004; pqcd_v2→pqcd_low2: 0.012, 0.004 |
| Rpc(chi, Qbar, sigma) | 4 | 0.012 | 0.004 | 0.003 | 0.001 | — | log10_p_n1.5 +0.93, log10_Lambda_1p4 +0.92, R_1p4 +0.89 | pqcd_v1→pqcd_v2: 0.012, 0.005; pqcd_v2→pqcd_v1: 0.013, 0.005; pqcd_v1→pqcd_low1: 0.016, 0.006; pqcd_v2→pqcd_low2: 0.017, 0.006 |
| Rp_Re(chi, Ibar, C, Qbar) | 5 | 0.013 | 0.011 | 0.006 | 0.001 | — | cs2_n2.5 -0.29, log10_p_n3.5 -0.23, log10_p_n4 -0.21 | pqcd_v1→pqcd_v2: 0.012, 0.008; pqcd_v2→pqcd_v1: 0.012, 0.008; pqcd_v1→pqcd_low1: 0.020, 0.014; pqcd_v2→pqcd_low2: 0.018, 0.011 |
| Rp_Re(chi, C, Qbar, sigma) | 5 | 0.013 | 0.008 | 0.006 | 0.001 | — | C_TOV -0.54, log10_p_n4.5 -0.53, log10_p_n4 -0.53 | pqcd_v1→pqcd_v2: 0.012, 0.007; pqcd_v2→pqcd_v1: 0.012, 0.008; pqcd_v1→pqcd_low1: 0.020, 0.013; pqcd_v2→pqcd_low2: 0.018, 0.012 |
| Rp_Re(chi, Ibar, Qbar, sigma) | 5 | 0.013 | 0.008 | 0.006 | 0.001 | — | C_TOV -0.56, log10_p_n4 -0.56, log10_p_n4.5 -0.55 | pqcd_v1→pqcd_v2: 0.012, 0.007; pqcd_v2→pqcd_v1: 0.012, 0.008; pqcd_v1→pqcd_low1: 0.020, 0.013; pqcd_v2→pqcd_low2: 0.018, 0.012 |
| Rp_Re(Ibar, C, Qbar, sigma) | 5 | 0.013 | 0.008 | 0.006 | 0.001 | — | log10_p_n4.5 +0.48, C_TOV +0.46, log10_p_n4 +0.46 | pqcd_v1→pqcd_v2: 0.012, 0.008; pqcd_v2→pqcd_v1: 0.012, 0.008; pqcd_v1→pqcd_low1: 0.020, 0.014; pqcd_v2→pqcd_low2: 0.018, 0.012 |
| M0_M(chi, Qbar, sigma) | 4 | 0.013 | 0.005 | 0.003 | 0.000 | — | log10_Lambda_1p4 -0.78, R_1p4 -0.76, log10_p_n1.5 -0.73 | pqcd_v1→pqcd_v2: 0.012, 0.005; pqcd_v2→pqcd_v1: 0.012, 0.005; pqcd_v1→pqcd_low1: 0.018, 0.007; pqcd_v2→pqcd_low2: 0.017, 0.006 |
| Rpc(chi, C, Qbar) | 4 | 0.016 | 0.007 | 0.004 | 0.001 | — | log10_Lambda_1p4 +0.83, R_1p4 +0.82, R_1p1 +0.80 | pqcd_v1→pqcd_v2: 0.011, 0.005; pqcd_v2→pqcd_v1: 0.012, 0.006; pqcd_v1→pqcd_low1: 0.033, 0.010; pqcd_v2→pqcd_low2: 0.031, 0.009 |
| TW(chi, Ibar, Qbar, sigma) | 5 | 0.019 | 0.012 | 0.009 | 0.001 | — | cs2_n1 +0.50, R_1p1 +0.26, log10_e_TOV +0.21 | pqcd_v1→pqcd_v2: 0.017, 0.011; pqcd_v2→pqcd_v1: 0.016, 0.013; pqcd_v1→pqcd_low1: 0.028, 0.020; pqcd_v2→pqcd_low2: 0.022, 0.016 |
| TW(Ibar, C, Qbar, sigma) | 5 | 0.019 | 0.013 | 0.009 | 0.001 | — | cs2_n1 +0.31, R_1p1 +0.30, log10_p_n1.5 +0.24 | pqcd_v1→pqcd_v2: 0.017, 0.010; pqcd_v2→pqcd_v1: 0.016, 0.010; pqcd_v1→pqcd_low1: 0.028, 0.012; pqcd_v2→pqcd_low2: 0.022, 0.011 |
| TW(chi, C, Qbar, sigma) | 5 | 0.019 | 0.012 | 0.009 | 0.001 | — | cs2_n1 +0.41, R_1p1 +0.31, log10_p_n1.5 +0.25 | pqcd_v1→pqcd_v2: 0.017, 0.010; pqcd_v2→pqcd_v1: 0.016, 0.013; pqcd_v1→pqcd_low1: 0.028, 0.013; pqcd_v2→pqcd_low2: 0.022, 0.016 |
| TW(chi, Ibar, C, Qbar) | 5 | 0.019 | 0.013 | 0.009 | 0.001 | — | cs2_n1 +0.36, R_1p1 +0.28, log10_p_n1.5 +0.21 | pqcd_v1→pqcd_v2: 0.017, 0.010; pqcd_v2→pqcd_v1: 0.016, 0.010; pqcd_v1→pqcd_low1: 0.028, 0.012; pqcd_v2→pqcd_low2: 0.022, 0.011 |
| M0_M(Ibar, C, Qbar) | 4 | 0.019 | 0.011 | 0.008 | 0.001 | — | n_c_TOV_over_nsat +0.94, log10_e_TOV +0.92, R_TOV -0.92 | pqcd_v1→pqcd_v2: 0.021, 0.013; pqcd_v2→pqcd_v1: 0.020, 0.012; pqcd_v1→pqcd_low1: 0.019, 0.013; pqcd_v2→pqcd_low2: 0.020, 0.013 |
| M0_M(chi, Ibar, C) | 4 | 0.022 | 0.007 | 0.004 | 0.000 | — | log10_Lambda_1p4 +0.89, R_1p4 +0.85, log10_p_n1.5 +0.81 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007; pqcd_v1→pqcd_low1: 0.031, 0.010; pqcd_v2→pqcd_low2: 0.029, 0.009 |

## The 25 tightest subsets at m = 1

| relation | members | m = 0 | m = 1 | m = 2 | floor | m = 1 from features | EOS number 1: most correlated features | transfer (fit → eval: m0, m1) |
|---|---|---|---|---|---|---|---|---|
| M0_M(chi, Ibar, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | log10_p_n4 +0.49, log10_p_n4.5 +0.49, C_TOV +0.45 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.005, 0.002; pqcd_v2→pqcd_low2: 0.004, 0.002 |
| M0_M(chi, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | log10_p_n4 +0.50, log10_p_n4.5 +0.50, C_TOV +0.46 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.003; pqcd_v1→pqcd_low1: 0.005, 0.002; pqcd_v2→pqcd_low2: 0.004, 0.003 |
| M0_M(Ibar, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | log10_p_n4 +0.54, log10_p_n4.5 +0.52, C_TOV +0.51 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.005, 0.002; pqcd_v2→pqcd_low2: 0.004, 0.002 |
| Rpc(chi, Ibar, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | n_c_TOV_over_nsat +0.32, log10_e_TOV +0.32, cs2_n1 +0.26 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.004, 0.003; pqcd_v2→pqcd_low2: 0.004, 0.003 |
| Rpc(chi, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | n_c_TOV_over_nsat +0.32, log10_e_TOV +0.31, cs2_n1 +0.27 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.004, 0.003; pqcd_v2→pqcd_low2: 0.004, 0.003 |
| Rpc(Ibar, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | n_c_TOV_over_nsat -0.27, cs2_n1 -0.27, log10_e_TOV -0.27 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.004, 0.003; pqcd_v2→pqcd_low2: 0.004, 0.004 |
| M0_M(chi, Ibar, C, Qbar) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | cs2_n1 -0.46, cs2_n3.5 -0.37, log10_e_TOV -0.36 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.003; pqcd_v1→pqcd_low1: 0.005, 0.002; pqcd_v2→pqcd_low2: 0.004, 0.003 |
| Rpc(chi, Ibar, C, Qbar) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | cs2_n1 -0.25, log10_e_TOV -0.21, C_TOV -0.21 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.004, 0.003; pqcd_v2→pqcd_low2: 0.004, 0.003 |
| Rpc(chi, C, sigma) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | — | log10_p_n1.5 +0.94, log10_Lambda_1p4 +0.93, R_1p4 +0.90 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004; pqcd_v1→pqcd_low1: 0.012, 0.004; pqcd_v2→pqcd_low2: 0.012, 0.005 |
| Rpc(chi, Ibar, sigma) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | — | log10_p_n1.5 -0.94, log10_Lambda_1p4 -0.93, R_1p4 -0.90 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004; pqcd_v1→pqcd_low1: 0.012, 0.005; pqcd_v2→pqcd_low2: 0.012, 0.005 |
| Rpc(Ibar, C, sigma) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | — | log10_p_n1.5 -0.93, log10_Lambda_1p4 -0.93, R_1p4 -0.91 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004; pqcd_v1→pqcd_low1: 0.012, 0.005; pqcd_v2→pqcd_low2: 0.012, 0.005 |
| Rpc(chi, Ibar, C) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | — | log10_Lambda_1p4 -0.88, log10_p_n1.5 -0.87, R_1p4 -0.86 | pqcd_v1→pqcd_v2: 0.009, 0.003; pqcd_v2→pqcd_v1: 0.010, 0.004; pqcd_v1→pqcd_low1: 0.012, 0.004; pqcd_v2→pqcd_low2: 0.012, 0.004 |
| Rpc(chi, Qbar, sigma) | 4 | 0.012 | 0.004 | 0.003 | 0.001 | — | log10_p_n1.5 +0.93, log10_Lambda_1p4 +0.92, R_1p4 +0.89 | pqcd_v1→pqcd_v2: 0.012, 0.005; pqcd_v2→pqcd_v1: 0.013, 0.005; pqcd_v1→pqcd_low1: 0.016, 0.006; pqcd_v2→pqcd_low2: 0.017, 0.006 |
| M0_M(chi, Qbar, sigma) | 4 | 0.013 | 0.005 | 0.003 | 0.000 | — | log10_Lambda_1p4 -0.78, R_1p4 -0.76, log10_p_n1.5 -0.73 | pqcd_v1→pqcd_v2: 0.012, 0.005; pqcd_v2→pqcd_v1: 0.012, 0.005; pqcd_v1→pqcd_low1: 0.018, 0.007; pqcd_v2→pqcd_low2: 0.017, 0.006 |
| M0_M(chi, Ibar, C) | 4 | 0.022 | 0.007 | 0.004 | 0.000 | — | log10_Lambda_1p4 +0.89, R_1p4 +0.85, log10_p_n1.5 +0.81 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007; pqcd_v1→pqcd_low1: 0.031, 0.010; pqcd_v2→pqcd_low2: 0.029, 0.009 |
| Rpc(chi, C, Qbar) | 4 | 0.016 | 0.007 | 0.004 | 0.001 | — | log10_Lambda_1p4 +0.83, R_1p4 +0.82, R_1p1 +0.80 | pqcd_v1→pqcd_v2: 0.011, 0.005; pqcd_v2→pqcd_v1: 0.012, 0.006; pqcd_v1→pqcd_low1: 0.033, 0.010; pqcd_v2→pqcd_low2: 0.031, 0.009 |
| M0_M(Ibar, C, sigma) | 4 | 0.022 | 0.008 | 0.004 | 0.000 | — | log10_Lambda_1p4 -0.83, R_1p4 -0.81, log10_p_n1.5 -0.78 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007; pqcd_v1→pqcd_low1: 0.031, 0.010; pqcd_v2→pqcd_low2: 0.029, 0.009 |
| M0_M(chi, C, sigma) | 4 | 0.022 | 0.008 | 0.005 | 0.000 | — | log10_Lambda_1p4 -0.81, R_1p4 -0.79, log10_p_n1.5 -0.76 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007; pqcd_v1→pqcd_low1: 0.031, 0.011; pqcd_v2→pqcd_low2: 0.029, 0.009 |
| M0_M(chi, Ibar, sigma) | 4 | 0.022 | 0.008 | 0.005 | 0.000 | — | log10_Lambda_1p4 -0.81, R_1p4 -0.79, log10_p_n1.5 -0.76 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007; pqcd_v1→pqcd_low1: 0.031, 0.011; pqcd_v2→pqcd_low2: 0.029, 0.009 |
| Rp_Re(chi, Ibar, Qbar, sigma) | 5 | 0.013 | 0.008 | 0.006 | 0.001 | — | C_TOV -0.56, log10_p_n4 -0.56, log10_p_n4.5 -0.55 | pqcd_v1→pqcd_v2: 0.012, 0.007; pqcd_v2→pqcd_v1: 0.012, 0.008; pqcd_v1→pqcd_low1: 0.020, 0.013; pqcd_v2→pqcd_low2: 0.018, 0.012 |
| Rp_Re(chi, C, Qbar, sigma) | 5 | 0.013 | 0.008 | 0.006 | 0.001 | — | C_TOV -0.54, log10_p_n4.5 -0.53, log10_p_n4 -0.53 | pqcd_v1→pqcd_v2: 0.012, 0.007; pqcd_v2→pqcd_v1: 0.012, 0.008; pqcd_v1→pqcd_low1: 0.020, 0.013; pqcd_v2→pqcd_low2: 0.018, 0.012 |
| Rp_Re(Ibar, C, Qbar, sigma) | 5 | 0.013 | 0.008 | 0.006 | 0.001 | — | log10_p_n4.5 +0.48, C_TOV +0.46, log10_p_n4 +0.46 | pqcd_v1→pqcd_v2: 0.012, 0.008; pqcd_v2→pqcd_v1: 0.012, 0.008; pqcd_v1→pqcd_low1: 0.020, 0.014; pqcd_v2→pqcd_low2: 0.018, 0.012 |
| M0_M(chi, C, Qbar) | 4 | 0.027 | 0.010 | 0.006 | 0.001 | — | log10_Lambda_1p4 +0.74, R_1p4 +0.72, C_TOV -0.71 | pqcd_v1→pqcd_v2: 0.026, 0.009; pqcd_v2→pqcd_v1: 0.024, 0.012; pqcd_v1→pqcd_low1: 0.037, 0.012; pqcd_v2→pqcd_low2: 0.037, 0.014 |
| Rp_Re(chi, Ibar, C, Qbar) | 5 | 0.013 | 0.011 | 0.006 | 0.001 | — | cs2_n2.5 -0.29, log10_p_n3.5 -0.23, log10_p_n4 -0.21 | pqcd_v1→pqcd_v2: 0.012, 0.008; pqcd_v2→pqcd_v1: 0.012, 0.008; pqcd_v1→pqcd_low1: 0.020, 0.014; pqcd_v2→pqcd_low2: 0.018, 0.011 |
| M0_M(Ibar, Qbar, sigma) | 4 | 0.028 | 0.011 | 0.009 | 0.002 | — | log10_p_n2 +0.93, R_TOV +0.92, log10_Lambda_1p4 +0.92 | pqcd_v1→pqcd_v2: 0.031, 0.011; pqcd_v2→pqcd_v1: 0.027, 0.010; pqcd_v1→pqcd_low1: 0.037, 0.016; pqcd_v2→pqcd_low2: 0.034, 0.016 |

## The 25 tightest subsets at m = 2

| relation | members | m = 0 | m = 1 | m = 2 | floor | m = 1 from features | EOS number 1: most correlated features | transfer (fit → eval: m0, m1) |
|---|---|---|---|---|---|---|---|---|
| Rpc(chi, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | n_c_TOV_over_nsat +0.32, log10_e_TOV +0.31, cs2_n1 +0.27 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.004, 0.003; pqcd_v2→pqcd_low2: 0.004, 0.003 |
| Rpc(Ibar, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | n_c_TOV_over_nsat -0.27, cs2_n1 -0.27, log10_e_TOV -0.27 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.004, 0.003; pqcd_v2→pqcd_low2: 0.004, 0.004 |
| Rpc(chi, Ibar, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | n_c_TOV_over_nsat +0.32, log10_e_TOV +0.32, cs2_n1 +0.26 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.004, 0.003; pqcd_v2→pqcd_low2: 0.004, 0.003 |
| M0_M(chi, Ibar, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | log10_p_n4 +0.49, log10_p_n4.5 +0.49, C_TOV +0.45 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.005, 0.002; pqcd_v2→pqcd_low2: 0.004, 0.002 |
| Rpc(chi, Ibar, C, Qbar) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | cs2_n1 -0.25, log10_e_TOV -0.21, C_TOV -0.21 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.004, 0.003; pqcd_v2→pqcd_low2: 0.004, 0.003 |
| M0_M(chi, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | log10_p_n4 +0.50, log10_p_n4.5 +0.50, C_TOV +0.46 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.003; pqcd_v1→pqcd_low1: 0.005, 0.002; pqcd_v2→pqcd_low2: 0.004, 0.003 |
| Rpc(chi, Ibar, sigma) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | — | log10_p_n1.5 -0.94, log10_Lambda_1p4 -0.93, R_1p4 -0.90 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004; pqcd_v1→pqcd_low1: 0.012, 0.005; pqcd_v2→pqcd_low2: 0.012, 0.005 |
| Rpc(chi, C, sigma) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | — | log10_p_n1.5 +0.94, log10_Lambda_1p4 +0.93, R_1p4 +0.90 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004; pqcd_v1→pqcd_low1: 0.012, 0.004; pqcd_v2→pqcd_low2: 0.012, 0.005 |
| M0_M(Ibar, C, Qbar, sigma) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | log10_p_n4 +0.54, log10_p_n4.5 +0.52, C_TOV +0.51 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.002; pqcd_v1→pqcd_low1: 0.005, 0.002; pqcd_v2→pqcd_low2: 0.004, 0.002 |
| M0_M(chi, Ibar, C, Qbar) | 5 | 0.003 | 0.002 | 0.002 | 0.000 | — | cs2_n1 -0.46, cs2_n3.5 -0.37, log10_e_TOV -0.36 | pqcd_v1→pqcd_v2: 0.003, 0.002; pqcd_v2→pqcd_v1: 0.003, 0.003; pqcd_v1→pqcd_low1: 0.005, 0.002; pqcd_v2→pqcd_low2: 0.004, 0.003 |
| Rpc(Ibar, C, sigma) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | — | log10_p_n1.5 -0.93, log10_Lambda_1p4 -0.93, R_1p4 -0.91 | pqcd_v1→pqcd_v2: 0.009, 0.004; pqcd_v2→pqcd_v1: 0.010, 0.004; pqcd_v1→pqcd_low1: 0.012, 0.005; pqcd_v2→pqcd_low2: 0.012, 0.005 |
| Rpc(chi, Ibar, C) | 4 | 0.009 | 0.003 | 0.002 | 0.000 | — | log10_Lambda_1p4 -0.88, log10_p_n1.5 -0.87, R_1p4 -0.86 | pqcd_v1→pqcd_v2: 0.009, 0.003; pqcd_v2→pqcd_v1: 0.010, 0.004; pqcd_v1→pqcd_low1: 0.012, 0.004; pqcd_v2→pqcd_low2: 0.012, 0.004 |
| Rpc(chi, Qbar, sigma) | 4 | 0.012 | 0.004 | 0.003 | 0.001 | — | log10_p_n1.5 +0.93, log10_Lambda_1p4 +0.92, R_1p4 +0.89 | pqcd_v1→pqcd_v2: 0.012, 0.005; pqcd_v2→pqcd_v1: 0.013, 0.005; pqcd_v1→pqcd_low1: 0.016, 0.006; pqcd_v2→pqcd_low2: 0.017, 0.006 |
| M0_M(chi, Qbar, sigma) | 4 | 0.013 | 0.005 | 0.003 | 0.000 | — | log10_Lambda_1p4 -0.78, R_1p4 -0.76, log10_p_n1.5 -0.73 | pqcd_v1→pqcd_v2: 0.012, 0.005; pqcd_v2→pqcd_v1: 0.012, 0.005; pqcd_v1→pqcd_low1: 0.018, 0.007; pqcd_v2→pqcd_low2: 0.017, 0.006 |
| Rpc(chi, C, Qbar) | 4 | 0.016 | 0.007 | 0.004 | 0.001 | — | log10_Lambda_1p4 +0.83, R_1p4 +0.82, R_1p1 +0.80 | pqcd_v1→pqcd_v2: 0.011, 0.005; pqcd_v2→pqcd_v1: 0.012, 0.006; pqcd_v1→pqcd_low1: 0.033, 0.010; pqcd_v2→pqcd_low2: 0.031, 0.009 |
| M0_M(Ibar, C, sigma) | 4 | 0.022 | 0.008 | 0.004 | 0.000 | — | log10_Lambda_1p4 -0.83, R_1p4 -0.81, log10_p_n1.5 -0.78 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007; pqcd_v1→pqcd_low1: 0.031, 0.010; pqcd_v2→pqcd_low2: 0.029, 0.009 |
| M0_M(chi, Ibar, C) | 4 | 0.022 | 0.007 | 0.004 | 0.000 | — | log10_Lambda_1p4 +0.89, R_1p4 +0.85, log10_p_n1.5 +0.81 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007; pqcd_v1→pqcd_low1: 0.031, 0.010; pqcd_v2→pqcd_low2: 0.029, 0.009 |
| M0_M(chi, Ibar, sigma) | 4 | 0.022 | 0.008 | 0.005 | 0.000 | — | log10_Lambda_1p4 -0.81, R_1p4 -0.79, log10_p_n1.5 -0.76 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007; pqcd_v1→pqcd_low1: 0.031, 0.011; pqcd_v2→pqcd_low2: 0.029, 0.009 |
| M0_M(chi, C, sigma) | 4 | 0.022 | 0.008 | 0.005 | 0.000 | — | log10_Lambda_1p4 -0.81, R_1p4 -0.79, log10_p_n1.5 -0.76 | pqcd_v1→pqcd_v2: 0.020, 0.007; pqcd_v2→pqcd_v1: 0.019, 0.007; pqcd_v1→pqcd_low1: 0.031, 0.011; pqcd_v2→pqcd_low2: 0.029, 0.009 |
| Rp_Re(chi, C, Qbar, sigma) | 5 | 0.013 | 0.008 | 0.006 | 0.001 | — | C_TOV -0.54, log10_p_n4.5 -0.53, log10_p_n4 -0.53 | pqcd_v1→pqcd_v2: 0.012, 0.007; pqcd_v2→pqcd_v1: 0.012, 0.008; pqcd_v1→pqcd_low1: 0.020, 0.013; pqcd_v2→pqcd_low2: 0.018, 0.012 |
| Rp_Re(chi, Ibar, Qbar, sigma) | 5 | 0.013 | 0.008 | 0.006 | 0.001 | — | C_TOV -0.56, log10_p_n4 -0.56, log10_p_n4.5 -0.55 | pqcd_v1→pqcd_v2: 0.012, 0.007; pqcd_v2→pqcd_v1: 0.012, 0.008; pqcd_v1→pqcd_low1: 0.020, 0.013; pqcd_v2→pqcd_low2: 0.018, 0.012 |
| Rp_Re(Ibar, C, Qbar, sigma) | 5 | 0.013 | 0.008 | 0.006 | 0.001 | — | log10_p_n4.5 +0.48, C_TOV +0.46, log10_p_n4 +0.46 | pqcd_v1→pqcd_v2: 0.012, 0.008; pqcd_v2→pqcd_v1: 0.012, 0.008; pqcd_v1→pqcd_low1: 0.020, 0.014; pqcd_v2→pqcd_low2: 0.018, 0.012 |
| Rp_Re(chi, Ibar, C, Qbar) | 5 | 0.013 | 0.011 | 0.006 | 0.001 | — | cs2_n2.5 -0.29, log10_p_n3.5 -0.23, log10_p_n4 -0.21 | pqcd_v1→pqcd_v2: 0.012, 0.008; pqcd_v2→pqcd_v1: 0.012, 0.008; pqcd_v1→pqcd_low1: 0.020, 0.014; pqcd_v2→pqcd_low2: 0.018, 0.011 |
| M0_M(chi, C, Qbar) | 4 | 0.027 | 0.010 | 0.006 | 0.001 | — | log10_Lambda_1p4 +0.74, R_1p4 +0.72, C_TOV -0.71 | pqcd_v1→pqcd_v2: 0.026, 0.009; pqcd_v2→pqcd_v1: 0.024, 0.012; pqcd_v1→pqcd_low1: 0.037, 0.012; pqcd_v2→pqcd_low2: 0.037, 0.014 |
| M0_M(C, Qbar, sigma) | 4 | 0.038 | 0.013 | 0.007 | 0.001 | — | log10_Lambda_1p4 +0.74, R_1p4 +0.72, C_TOV -0.70 | pqcd_v1→pqcd_v2: 0.033, 0.010; pqcd_v2→pqcd_v1: 0.032, 0.009; pqcd_v1→pqcd_low1: 0.049, 0.018; pqcd_v2→pqcd_low2: 0.048, 0.013 |
