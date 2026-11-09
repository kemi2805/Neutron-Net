# Breaking of the top relations: `decoder z=16 (M_z16_s1)`

Latent: median scatter of the dependent at fixed others; model-free: robust σ of the polynomial residual on test EOS. Spectrum: variance fraction of the first three EOS directions (whitened). Span: R² of each EOS feature explained by the projections on the leading two directions (stable across seeds; the directions themselves rotate within it). Direction 1: Pearson r with the features.

| relation | latent | model-free poly 6 / 12 | variance fractions | span of directions 1-2: features by R² | R²(C_TOV) | direction 1: top features (r) |
|---|---|---|---|---|---|---|
| chi(Ibar, TW) | 1.66e-03 | 1.14e-03 / 1.01e-03 | 0.72, 0.18, 0.04 | C_TOV 0.98, log10_p_n4.5 0.88, log10_p_n4 0.85 | 0.98 | C_TOV +0.98, log10_p_n4 +0.90, log10_p_n4.5 +0.87 |
| MOmega(Ibar, TW) | 1.66e-03 | 1.14e-03 / 1.01e-03 | 0.73, 0.18, 0.04 | C_TOV 0.98, log10_p_n4.5 0.88, log10_p_n4 0.85 | 0.98 | C_TOV +0.98, log10_p_n4 +0.90, log10_p_n4.5 +0.87 |
| chi(TW, MOmega) | 1.75e-03 | 1.17e-03 / 1.08e-03 | 0.56, 0.30, 0.06 | C_TOV 0.96, log10_p_n4.5 0.85, log10_p_n4 0.84 | 0.96 | C_TOV +0.98, log10_p_n4 +0.91, log10_p_n4.5 +0.88 |
| Rp_Re(TW, M0_M) | 2.27e-03 | 4.86e-03 / 2.53e-03 | 0.85, 0.10, 0.05 | n_c_TOV_over_nsat 0.76, cs2_n2 0.74, R_TOV 0.74 | 0.50 | M_TOV -0.82, log10_p_n3 -0.75, n_c_TOV_over_nsat +0.74 |
| M0_M(Ibar, C) | 2.47e-03 | 1.88e-03 / 1.75e-03 | 0.75, 0.20, 0.03 | C_TOV 0.90, log10_e_TOV 0.85, n_c_TOV_over_nsat 0.80 | 0.90 | M_TOV +0.86, log10_p_n3 +0.69, log10_p_n3.5 +0.67 |
| M0_M(Rp_Re, C) | 2.53e-03 | 1.93e-03 / 1.92e-03 | 0.81, 0.17, 0.02 | C_TOV 0.92, log10_e_TOV 0.84, n_c_TOV_over_nsat 0.77 | 0.92 | M_TOV -0.86, log10_p_n3.5 -0.70, log10_p_n3 -0.65 |
| Ibar(C, chi) | 2.43e-02 | 2.44e-02 / 2.35e-02 | 0.72, 0.21, 0.06 | log10_p_n2 0.81, n_c_TOV_over_nsat 0.80, R_TOV 0.79 | 0.60 | n_c_TOV_over_nsat -0.84, R_TOV +0.83, cs2_n2 +0.82 |
| Rp_Re(C, sigma) | 6.06e-03 | 4.31e-03 / 4.26e-03 | 0.73, 0.22, 0.04 | log10_e_TOV 0.83, C_TOV 0.82, n_c_TOV_over_nsat 0.80 | 0.82 | M_TOV -0.86, log10_p_n3 -0.72, log10_p_n3.5 -0.63 |
