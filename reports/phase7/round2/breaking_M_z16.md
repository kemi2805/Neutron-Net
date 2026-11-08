# Breaking of the top relations: `decoder z=16 (M_z16)`

Latent: median scatter of the dependent at fixed others; model-free: robust σ of the polynomial residual on test EOS. Spectrum: variance fraction of the first three EOS directions (whitened). Span: R² of each EOS feature explained by the projections on the leading two directions (stable across seeds; the directions themselves rotate within it). Direction 1: Pearson r with the features.

| relation | latent | model-free poly 6 / 12 | variance fractions | span of directions 1-2: features by R² | R²(C_TOV) | direction 1: top features (r) |
|---|---|---|---|---|---|---|
| MOmega(Ibar, TW) | 1.77e-03 | 1.14e-03 / 1.02e-03 | 0.63, 0.31, 0.03 | C_TOV 0.96, log10_p_n4.5 0.84, log10_p_n4 0.82 | 0.96 | log10_e_TOV -0.81, log10_p_n4.5 -0.80, log10_p_n5 -0.80 |
| chi(Ibar, TW) | 1.77e-03 | 1.14e-03 / 1.02e-03 | 0.64, 0.30, 0.03 | C_TOV 0.96, log10_p_n4.5 0.85, log10_p_n4 0.82 | 0.96 | log10_p_n4.5 -0.82, log10_p_n5 -0.81, log10_e_TOV -0.81 |
| chi(TW, MOmega) | 1.85e-03 | 1.17e-03 / 1.09e-03 | 0.71, 0.24, 0.02 | C_TOV 0.97, log10_p_n4.5 0.88, log10_p_n4 0.84 | 0.97 | log10_p_n4.5 +0.89, log10_p_n5 +0.87, log10_p_n5.5 +0.83 |
| Rp_Re(TW, M0_M) | 2.23e-03 | 4.31e-03 / 2.18e-03 | 0.82, 0.12, 0.05 | log10_e_TOV 0.81, n_c_TOV_over_nsat 0.79, R_TOV 0.77 | 0.71 | M_TOV -0.79, n_c_TOV_over_nsat +0.76, R_TOV -0.74 |
| M0_M(Ibar, C) | 2.53e-03 | 1.86e-03 / 2.20e-03 | 0.69, 0.23, 0.05 | C_TOV 0.86, log10_e_TOV 0.83, n_c_TOV_over_nsat 0.78 | 0.86 | M_TOV -0.86, log10_p_n3 -0.69, log10_p_n3.5 -0.67 |
| M0_M(Rp_Re, C) | 2.60e-03 | 2.03e-03 / 2.02e-03 | 0.82, 0.14, 0.03 | C_TOV 0.93, log10_e_TOV 0.84, log10_p_n4 0.78 | 0.93 | M_TOV +0.86, log10_p_n3.5 +0.75, log10_p_n3 +0.65 |
| Ibar(C, chi) | 2.59e-02 | 2.39e-02 / 2.30e-02 | 0.71, 0.21, 0.07 | log10_p_n2 0.81, n_c_TOV_over_nsat 0.79, R_2p0 0.79 | 0.50 | n_c_TOV_over_nsat +0.84, R_TOV -0.83, cs2_n2 -0.82 |
| Rp_Re(C, sigma) | 6.08e-03 | 4.14e-03 / 4.09e-03 | 0.71, 0.23, 0.05 | C_TOV 0.87, log10_e_TOV 0.81, n_c_TOV_over_nsat 0.75 | 0.87 | M_TOV +0.80, n_c_TOV_over_nsat -0.68, log10_p_n3 +0.68 |
