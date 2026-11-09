# Out of family: `frames_pqcd_v1_64x32.h5` with the decoder of `M_z16_s1`

- 1000 EOS, all unseen; codes inferred like the run's test EOS ({'steps': 1000, 'lr': 0.02, 'latent_reg': 1e-05, 'batch': 100})

| score | NMSE (normalised) | median rel. error (median over channels) | worst channel p99 (rotating) |
|---|---|---|---|
| in family: unseen | 5.35e-07 | 6.7e-05 | T_W: 3.7e-03 |
| **out of family: unseen** | 4.43e-04 | 1.8e-04 | I_bar: 5.3e-02 |
| in family: heldout | 5.70e-07 | 6.7e-05 | T_W: 3.7e-03 |
| **out of family: heldout** | 4.35e-04 | 1.8e-04 | I_bar: 5.3e-02 |
| in family: pca_unseen | 2.39e-05 | 3.3e-04 | I_bar: 1.8e-02 |
| **out of family: pca_unseen** | 7.23e-04 | 7.3e-04 | I_bar: 5.8e-02 |
| in family: pca_heldout | 2.43e-05 | 3.3e-04 | I_bar: 1.8e-02 |
| **out of family: pca_heldout** | 7.33e-04 | 7.3e-04 | I_bar: 5.7e-02 |

Codes, squared Mahalanobis distance in the training-code covariance (median / p90 / p99 / max; its mean is dim z = 16 for the training codes):

| codes | median | p90 | p99 | max |
|---|---|---|---|---|
| train | 11.9 | 32.0 | 69.1 | 162.5 |
| in_family_test | 10.7 | 28.4 | 56.8 | 106.2 |
| out_of_family | 32.1 | 112.6 | 5356.6 | 11982.9 |

- beyond the training maximum: 7.9 %; beyond its p99: 16.0 %
- mean offset along the training codes' principal directions (in training s.d.): +0.07, +0.49, -1.33, +0.54, -0.40, +0.70, -0.99, -1.18
- spread along them (ratio to training s.d.): 1.67, 1.51, 1.28, 1.99, 1.64, 1.62, 1.62, 1.99

Which EOS carry the error (held-out NMSE pooled per group; in family 5.70e-07; Spearman of code distance vs per-EOS NMSE 0.82):

| group | EOS | mean NMSE | median NMSE |
|---|---|---|---|
| code within train p99 | 840 | 2.88e-06 | 2.43e-06 |
| code beyond train p99 | 160 | 2.70e-03 | 2.32e-05 |
| M_TOV within train range | 993 | 4.24e-04 | 2.76e-06 |
| M_TOV outside | 7 | 2.01e-03 | 7.73e-06 |
| R_1p4 within train range | 226 | 2.55e-06 | 1.68e-06 |
| R_1p4 outside | 774 | 5.61e-04 | 3.20e-06 |
| C_TOV within train range | 957 | 4.08e-04 | 2.69e-06 |
| C_TOV outside | 43 | 1.05e-03 | 1.10e-05 |
| log10_Lambda_1p4 within train range | 320 | 2.55e-06 | 1.79e-06 |
| log10_Lambda_1p4 outside | 680 | 6.39e-04 | 3.51e-06 |
| all four features within train range | 226 | 2.55e-06 | 1.68e-06 |
| any feature outside | 774 | 5.61e-04 | 3.20e-06 |

Per channel, out of family heldout (median / rotating p99 relative error):

M_over_MTOV 2.4e-04/2.1e-02, R_e_over_RTOV 8.4e-05/6.7e-03, Rp_over_Re 5.7e-05/7.1e-03, chi 2.0e-04/1.4e-02, eta 1.3e-04/1.1e-02, I_bar 1.5e-03/5.3e-02, Omega_over_OmegaK 1.8e-04/1.3e-02, T_W 5.5e-04/3.9e-02, M0_over_M 8.4e-05/2.7e-03

