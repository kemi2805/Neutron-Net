# Breaking of the top relations: `decoder z=16 (M_z16)`

Latent: median scatter of the dependent at fixed others; model-free: robust σ of the polynomial residual on test EOS. Spectrum: variance fraction of the first three EOS directions (whitened). Span: R² of each EOS feature explained by the projections on the leading two directions (stable across seeds; the directions themselves rotate within it). Direction 1: Pearson r with the features.

| relation | latent | model-free poly 6 / 12 | variance fractions | span of directions 1-2: features by R² | R²(C_TOV) | direction 1: top features (r) |
|---|---|---|---|---|---|---|
| MOmega(Ibar, TW) | 1.79e-03 | 1.14e-03 / 1.01e-03 | 0.62, 0.31, 0.03 | C_TOV 0.96, log10_p_n4.5 0.84, log10_p_n4 0.82 | 0.96 | log10_e_TOV -0.81, log10_p_n4.5 -0.80, log10_p_n5 -0.80 |
| chi(Ibar, TW) | 1.79e-03 | 1.14e-03 / 1.01e-03 | 0.63, 0.30, 0.03 | C_TOV 0.96, log10_p_n4.5 0.84, log10_p_n4 0.82 | 0.96 | log10_p_n4.5 -0.82, log10_p_n5 -0.81, log10_e_TOV -0.81 |
| chi(TW, MOmega) | 1.87e-03 | 1.17e-03 / 1.08e-03 | 0.70, 0.24, 0.03 | C_TOV 0.97, log10_p_n4.5 0.88, log10_p_n4 0.84 | 0.97 | log10_p_n4.5 +0.89, log10_p_n5 +0.87, log10_p_n5.5 +0.83 |
| Rp_Re(TW, M0_M) | 2.24e-03 | 4.86e-03 / 2.53e-03 | 0.86, 0.09, 0.05 | log10_e_TOV 0.79, n_c_TOV_over_nsat 0.78, R_TOV 0.76 | 0.63 | M_TOV -0.79, n_c_TOV_over_nsat +0.75, R_TOV -0.73 |
| M0_M(Rp_Re, C) | 2.51e-03 | 1.93e-03 / 1.92e-03 | 0.82, 0.14, 0.03 | C_TOV 0.93, log10_e_TOV 0.84, log10_p_n4 0.78 | 0.93 | M_TOV +0.86, log10_p_n3.5 +0.75, log10_p_n3 +0.65 |
| M0_M(Ibar, C) | 2.56e-03 | 1.88e-03 / 1.75e-03 | 0.69, 0.23, 0.05 | C_TOV 0.86, log10_e_TOV 0.83, n_c_TOV_over_nsat 0.78 | 0.86 | M_TOV -0.86, log10_p_n3 -0.69, log10_p_n3.5 -0.67 |
| Ibar(C, chi) | 2.60e-02 | 2.44e-02 / 2.35e-02 | 0.72, 0.20, 0.07 | log10_p_n2 0.80, n_c_TOV_over_nsat 0.80, R_TOV 0.78 | 0.54 | n_c_TOV_over_nsat +0.84, R_TOV -0.83, cs2_n2 -0.82 |
| Rp_Re(C, sigma) | 6.34e-03 | 4.31e-03 / 4.26e-03 | 0.71, 0.23, 0.05 | C_TOV 0.87, log10_e_TOV 0.81, n_c_TOV_over_nsat 0.76 | 0.87 | M_TOV +0.81, log10_p_n3 +0.68, n_c_TOV_over_nsat -0.68 |
