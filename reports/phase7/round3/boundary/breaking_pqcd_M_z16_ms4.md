# Breaking of the top relations: `decoder z=16 (M_z16_ms4)`

Latent: median scatter of the dependent at fixed others; model-free: robust σ of the polynomial residual on test EOS. Spectrum: variance fraction of the first three EOS directions (whitened). Span: R² of each EOS feature explained by the projections on the leading two directions (stable across seeds; the directions themselves rotate within it). Direction 1: Pearson r with the features.

| relation | latent | model-free poly 6 / 12 | variance fractions | span of directions 1-2: features by R² | R²(C_TOV) | direction 1: top features (r) |
|---|---|---|---|---|---|---|
| chi(TW, Qbar) | 2.17e-03 | 1.23e-03 / 1.18e-03 | 0.55, 0.42, 0.02 | C_TOV 0.82, log10_p_n3.5 0.73, log10_p_n4 0.69 | 0.82 | log10_p_n4 +0.82, C_TOV +0.80, log10_p_n3.5 +0.79 |
| chi(Ibar, TW) | 2.42e-03 | 1.46e-03 / 1.33e-03 | 0.87, 0.11, 0.01 | C_TOV 0.84, log10_p_n3.5 0.74, log10_p_n4 0.72 | 0.84 | log10_e_TOV +0.77, log10_p_n4.5 +0.71, cs2_n3 +0.70 |
| MOmega(Ibar, TW) | 2.42e-03 | 1.46e-03 / 1.33e-03 | 0.87, 0.11, 0.01 | C_TOV 0.84, log10_p_n3.5 0.74, log10_p_n4 0.72 | 0.84 | log10_e_TOV +0.77, log10_p_n4.5 +0.71, cs2_n3 +0.71 |
| Rp_Re(TW, M0_M) | 2.56e-03 | 5.17e-03 / 2.58e-03 | 0.83, 0.10, 0.06 | R_TOV 0.77, R_2p0 0.76, n_c_TOV_over_nsat 0.73 | 0.34 | M_TOV +0.83, R_TOV +0.83, n_c_TOV_over_nsat -0.81 |
| chi(TW, MOmega) | 2.58e-03 | 1.54e-03 / 1.45e-03 | 0.82, 0.15, 0.01 | C_TOV 0.83, log10_p_n3.5 0.73, log10_p_n4 0.69 | 0.83 | log10_e_TOV +0.74, R_TOV -0.68, n_c_TOV_over_nsat +0.68 |
| M0_M(Rp_Re, C) | 3.23e-03 | 2.04e-03 / 2.02e-03 | 0.74, 0.21, 0.04 | M_TOV 0.82, C_TOV 0.80, log10_p_n3.5 0.74 | 0.80 | M_TOV +0.87, log10_p_n3 +0.81, C_TOV +0.72 |
| Ibar(C, chi) | 3.99e-02 | 3.05e-02 / 2.88e-02 | 0.69, 0.18, 0.11 | R_TOV 0.84, log10_e_TOV 0.82, M_TOV 0.81 | 0.74 | R_TOV -0.85, n_c_TOV_over_nsat +0.83, M_TOV -0.82 |
| Rp_Re(C, sigma) | 1.06e-02 | 5.50e-03 / 5.40e-03 | 0.65, 0.26, 0.05 | M_TOV 0.82, C_TOV 0.75, log10_p_n3.5 0.74 | 0.75 | log10_e_TOV -0.83, R_TOV +0.83, n_c_TOV_over_nsat -0.82 |
