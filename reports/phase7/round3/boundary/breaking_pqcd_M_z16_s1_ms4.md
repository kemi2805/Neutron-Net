# Breaking of the top relations: `decoder z=16 (M_z16_s1_ms4)`

Latent: median scatter of the dependent at fixed others; model-free: robust σ of the polynomial residual on test EOS. Spectrum: variance fraction of the first three EOS directions (whitened). Span: R² of each EOS feature explained by the projections on the leading two directions (stable across seeds; the directions themselves rotate within it). Direction 1: Pearson r with the features.

| relation | latent | model-free poly 6 / 12 | variance fractions | span of directions 1-2: features by R² | R²(C_TOV) | direction 1: top features (r) |
|---|---|---|---|---|---|---|
| chi(TW, Qbar) | 2.13e-03 | 1.23e-03 / 1.18e-03 | 0.62, 0.33, 0.03 | C_TOV 0.87, log10_p_n3.5 0.77, log10_p_n4 0.74 | 0.87 | C_TOV +0.91, log10_p_n3.5 +0.84, log10_p_n3 +0.78 |
| chi(Ibar, TW) | 2.41e-03 | 1.46e-03 / 1.33e-03 | 0.87, 0.10, 0.02 | C_TOV 0.90, log10_p_n4 0.77, log10_p_n3.5 0.75 | 0.90 | log10_e_TOV -0.79, log10_p_n4.5 -0.73, cs2_n3 -0.73 |
| MOmega(Ibar, TW) | 2.41e-03 | 1.46e-03 / 1.33e-03 | 0.85, 0.11, 0.02 | C_TOV 0.90, log10_p_n4 0.77, log10_p_n3.5 0.75 | 0.90 | log10_e_TOV -0.79, log10_p_n4.5 -0.72, cs2_n3 -0.72 |
| chi(TW, MOmega) | 2.57e-03 | 1.54e-03 / 1.45e-03 | 0.68, 0.21, 0.09 | C_TOV 0.88, log10_p_n3.5 0.78, log10_p_n4 0.76 | 0.88 | log10_e_TOV +0.83, R_TOV -0.77, n_c_TOV_over_nsat +0.77 |
| Rp_Re(TW, M0_M) | 2.60e-03 | 5.17e-03 / 2.58e-03 | 0.78, 0.14, 0.07 | M_TOV 0.74, log10_p_n2.5 0.64, log10_p_n2 0.61 | 0.11 | M_TOV +0.84, log10_p_n2.5 +0.80, R_TOV +0.77 |
| M0_M(Rp_Re, C) | 3.05e-03 | 2.04e-03 / 2.02e-03 | 0.78, 0.15, 0.06 | C_TOV 0.82, log10_e_TOV 0.81, M_TOV 0.79 | 0.82 | log10_p_n3 +0.83, M_TOV +0.82, C_TOV +0.76 |
| Ibar(C, chi) | 3.80e-02 | 3.05e-02 / 2.88e-02 | 0.63, 0.21, 0.14 | M_TOV 0.76, log10_p_n2 0.67, log10_p_n2.5 0.65 | 0.25 | M_TOV -0.84, log10_p_n2.5 -0.81, R_TOV -0.79 |
| Rp_Re(C, sigma) | 1.02e-02 | 5.50e-03 / 5.40e-03 | 0.64, 0.24, 0.09 | M_TOV 0.83, log10_p_n3.5 0.77, log10_e_TOV 0.74 | 0.74 | R_TOV +0.81, n_c_TOV_over_nsat -0.80, log10_e_TOV -0.80 |
