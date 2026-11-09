# Breaking of the top relations: `decoder z=16 (M_z16_s2_ms4)`

Latent: median scatter of the dependent at fixed others; model-free: robust σ of the polynomial residual on test EOS. Spectrum: variance fraction of the first three EOS directions (whitened). Span: R² of each EOS feature explained by the projections on the leading two directions (stable across seeds; the directions themselves rotate within it). Direction 1: Pearson r with the features.

| relation | latent | model-free poly 6 / 12 | variance fractions | span of directions 1-2: features by R² | R²(C_TOV) | direction 1: top features (r) |
|---|---|---|---|---|---|---|
| chi(TW, Qbar) | 2.23e-03 | 1.23e-03 / 1.18e-03 | 0.65, 0.31, 0.02 | C_TOV 0.94, log10_p_n4 0.82, log10_p_n3.5 0.80 | 0.94 | log10_e_TOV +0.80, log10_p_n4.5 +0.78, cs2_n3 +0.76 |
| chi(Ibar, TW) | 2.53e-03 | 1.46e-03 / 1.33e-03 | 0.79, 0.18, 0.02 | C_TOV 0.95, log10_p_n4 0.84, log10_p_n3.5 0.80 | 0.95 | log10_e_TOV -0.81, n_c_TOV_over_nsat -0.74, R_TOV +0.74 |
| MOmega(Ibar, TW) | 2.53e-03 | 1.46e-03 / 1.33e-03 | 0.79, 0.18, 0.02 | C_TOV 0.95, log10_p_n4 0.84, log10_p_n3.5 0.80 | 0.95 | log10_e_TOV -0.81, n_c_TOV_over_nsat -0.74, cs2_n3 -0.74 |
| Rp_Re(TW, M0_M) | 2.68e-03 | 5.17e-03 / 2.58e-03 | 0.81, 0.13, 0.06 | M_TOV 0.71, log10_p_n2 0.64, R_TOV 0.64 | 0.12 | M_TOV +0.83, R_TOV +0.79, n_c_TOV_over_nsat -0.78 |
| chi(TW, MOmega) | 2.69e-03 | 1.54e-03 / 1.45e-03 | 0.73, 0.21, 0.04 | C_TOV 0.94, log10_p_n4 0.83, log10_p_n3.5 0.82 | 0.94 | log10_e_TOV -0.80, n_c_TOV_over_nsat -0.73, R_TOV +0.73 |
| M0_M(Rp_Re, C) | 3.13e-03 | 2.04e-03 / 2.02e-03 | 0.75, 0.17, 0.06 | C_TOV 0.93, log10_e_TOV 0.82, log10_p_n3.5 0.81 | 0.93 | M_TOV +0.85, log10_p_n3 +0.82, C_TOV +0.79 |
| Ibar(C, chi) | 4.29e-02 | 3.05e-02 / 2.88e-02 | 0.65, 0.21, 0.12 | R_TOV 0.71, n_c_TOV_over_nsat 0.69, log10_p_n2 0.69 | 0.06 | R_TOV -0.83, n_c_TOV_over_nsat +0.82, log10_e_TOV +0.80 |
| Rp_Re(C, sigma) | 1.14e-02 | 5.50e-03 / 5.40e-03 | 0.78, 0.14, 0.06 | C_TOV 0.86, log10_p_n3.5 0.83, M_TOV 0.80 | 0.86 | log10_e_TOV -0.78, R_TOV +0.76, n_c_TOV_over_nsat -0.75 |
