# Breaking of the top relations: `decoder z=16 (M_z16_s2)`

Latent: median scatter of the dependent at fixed others; model-free: robust σ of the polynomial residual on test EOS. Spectrum: variance fraction of the first three EOS directions (whitened). Span: R² of each EOS feature explained by the projections on the leading two directions (stable across seeds; the directions themselves rotate within it). Direction 1: Pearson r with the features.

| relation | latent | model-free poly 6 / 12 | variance fractions | span of directions 1-2: features by R² | R²(C_TOV) | direction 1: top features (r) |
|---|---|---|---|---|---|---|
| chi(Ibar, TW) | 1.77e-03 | 1.14e-03 / 1.01e-03 | 0.70, 0.24, 0.04 | C_TOV 0.98, log10_p_n4.5 0.88, log10_p_n4 0.85 | 0.98 | C_TOV +0.98, log10_p_n4 +0.90, log10_p_n4.5 +0.87 |
| MOmega(Ibar, TW) | 1.77e-03 | 1.14e-03 / 1.01e-03 | 0.66, 0.27, 0.04 | C_TOV 0.98, log10_p_n4.5 0.87, log10_p_n4 0.85 | 0.98 | C_TOV +0.98, log10_p_n4 +0.90, log10_p_n4.5 +0.87 |
| chi(TW, MOmega) | 1.85e-03 | 1.17e-03 / 1.08e-03 | 0.65, 0.28, 0.04 | C_TOV 0.98, log10_p_n4.5 0.88, log10_p_n4 0.86 | 0.98 | C_TOV +0.99, log10_p_n4 +0.92, log10_p_n4.5 +0.90 |
| Rp_Re(TW, M0_M) | 2.22e-03 | 4.86e-03 / 2.53e-03 | 0.86, 0.09, 0.05 | n_c_TOV_over_nsat 0.77, log10_e_TOV 0.77, R_TOV 0.75 | 0.58 | M_TOV +0.79, n_c_TOV_over_nsat -0.75, R_TOV +0.73 |
| M0_M(Rp_Re, C) | 2.52e-03 | 1.93e-03 / 1.92e-03 | 0.81, 0.16, 0.02 | C_TOV 0.94, log10_e_TOV 0.82, log10_p_n4 0.78 | 0.94 | M_TOV -0.86, log10_p_n3.5 -0.71, log10_p_n3 -0.65 |
| M0_M(Ibar, C) | 2.54e-03 | 1.88e-03 / 1.75e-03 | 0.72, 0.22, 0.04 | C_TOV 0.90, log10_e_TOV 0.83, n_c_TOV_over_nsat 0.78 | 0.90 | M_TOV +0.87, log10_p_n3 +0.69, log10_p_n3.5 +0.67 |
| Ibar(C, chi) | 2.60e-02 | 2.44e-02 / 2.35e-02 | 0.72, 0.19, 0.07 | log10_p_n2 0.80, n_c_TOV_over_nsat 0.80, R_TOV 0.79 | 0.53 | n_c_TOV_over_nsat +0.85, R_TOV -0.83, cs2_n2 -0.83 |
| Rp_Re(C, sigma) | 6.30e-03 | 4.31e-03 / 4.26e-03 | 0.72, 0.22, 0.04 | C_TOV 0.87, log10_e_TOV 0.83, n_c_TOV_over_nsat 0.78 | 0.87 | M_TOV +0.82, log10_p_n3 +0.71, n_c_TOV_over_nsat -0.70 |
