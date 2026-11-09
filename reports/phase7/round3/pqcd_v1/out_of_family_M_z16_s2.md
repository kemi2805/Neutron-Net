# Out of family: `frames_pqcd_v1_64x32.h5` with the decoder of `M_z16_s2`

- 1000 EOS, all unseen; codes inferred like the run's test EOS ({'steps': 1000, 'lr': 0.02, 'latent_reg': 1e-05, 'batch': 100})

| score | NMSE (normalised) | median rel. error (median over channels) | worst channel p99 (rotating) |
|---|---|---|---|
| in family: unseen | 5.02e-07 | 6.4e-05 | T_W: 3.3e-03 |
| **out of family: unseen** | 3.33e-04 | 1.7e-04 | I_bar: 7.4e-02 |
| in family: heldout | 4.85e-07 | 6.4e-05 | T_W: 3.2e-03 |
| **out of family: heldout** | 3.27e-04 | 1.7e-04 | I_bar: 7.6e-02 |
| in family: pca_unseen | 2.39e-05 | 3.3e-04 | I_bar: 1.8e-02 |
| **out of family: pca_unseen** | 7.23e-04 | 7.3e-04 | I_bar: 5.8e-02 |
| in family: pca_heldout | 2.43e-05 | 3.3e-04 | I_bar: 1.8e-02 |
| **out of family: pca_heldout** | 7.33e-04 | 7.3e-04 | I_bar: 5.7e-02 |

Codes, squared Mahalanobis distance in the training-code covariance (median / p90 / p99 / max; its mean is dim z = 16 for the training codes):

| codes | median | p90 | p99 | max |
|---|---|---|---|---|
| train | 12.0 | 31.6 | 63.2 | 108.0 |
| in_family_test | 11.4 | 26.2 | 46.0 | 82.0 |
| out_of_family | 32.2 | 134.5 | 2503.9 | 6237.6 |

- beyond the training maximum: 11.6 %; beyond its p99: 18.2 %
- mean offset along the training codes' principal directions (in training s.d.): -0.10, +0.58, +1.31, -0.61, +0.26, +0.72, -0.67, -0.88
- spread along them (ratio to training s.d.): 1.60, 1.56, 1.12, 1.40, 1.50, 2.27, 1.55, 1.77

Which EOS carry the error (held-out NMSE pooled per group; in family 4.85e-07; Spearman of code distance vs per-EOS NMSE 0.85):

| group | EOS | mean NMSE | median NMSE |
|---|---|---|---|
| code within train p99 | 818 | 2.61e-06 | 2.14e-06 |
| code beyond train p99 | 182 | 1.79e-03 | 1.69e-05 |
| M_TOV within train range | 993 | 3.12e-04 | 2.44e-06 |
| M_TOV outside | 7 | 2.53e-03 | 6.83e-06 |
| R_1p4 within train range | 226 | 2.30e-06 | 1.69e-06 |
| R_1p4 outside | 774 | 4.22e-04 | 2.88e-06 |
| C_TOV within train range | 957 | 3.02e-04 | 2.38e-06 |
| C_TOV outside | 43 | 8.93e-04 | 9.64e-06 |
| log10_Lambda_1p4 within train range | 320 | 2.32e-06 | 1.72e-06 |
| log10_Lambda_1p4 outside | 680 | 4.81e-04 | 3.07e-06 |
| all four features within train range | 226 | 2.30e-06 | 1.69e-06 |
| any feature outside | 774 | 4.22e-04 | 2.88e-06 |

Per channel, out of family heldout (median / rotating p99 relative error):

M_over_MTOV 2.3e-04/1.6e-02, R_e_over_RTOV 8.6e-05/5.7e-03, Rp_over_Re 5.8e-05/4.1e-03, chi 2.0e-04/1.1e-02, eta 1.4e-04/8.0e-03, I_bar 1.3e-03/7.6e-02, Omega_over_OmegaK 1.7e-04/8.6e-03, T_W 5.4e-04/2.8e-02, M0_over_M 7.3e-05/1.9e-03

