# Krüger–Celato sequences: `decoder z=16 (M_z16_s2)`

- test EOS 100, stars 139758 (x ≤ 1, stable, 0.2 ≤ u ≤ 0.9956); spread of ln x over the columns 0.349; floor of ln Ω_n 5.4e-04

Relative error of Q at fixed Ω_n given its column's end points (δ ln Q_n · |1 − Q_*/Q|). Latent: median over stars; model-free: robust σ of pooled polynomial residuals on the test EOS. Last column: the published Krüger & Celato f(Ω_n) on our test stars (robust σ / p99 / max; their own p99 / max in the lit review).

| Q | latent EOS (fixed x) | data EOS (fixed x) | latent within EOS | data within EOS | latent total | data total | data total p99 / max | decoder floor | K&C published |
|---|---|---|---|---|---|---|---|---|---|
| M | 1.07e-03 | 8.15e-04 | 7.54e-04 | 1.11e-03 | 1.47e-03 | 1.30e-03 | 9.1e-03 / 1.2e-02 | 2.9e-04 | 1.6e-03 / 1.3e-02 / 1.5e-02 |
| M0 | 1.05e-03 | 8.08e-04 | 8.44e-04 | 1.17e-03 | 1.46e-03 | 1.31e-03 | 9.5e-03 / 1.2e-02 | 3.1e-04 | 1.6e-03 / 1.3e-02 / 1.6e-02 |
| R_e | 1.52e-03 | 2.21e-03 | 1.20e-03 | 2.54e-03 | 2.30e-03 | 2.07e-03 | 1.2e-02 / 2.3e-02 | 6.1e-05 | 1.4e-03 / 9.8e-03 / 2.2e-02 |
| T_W | 5.80e-03 | 4.26e-03 | 3.89e-03 | 4.37e-03 | 8.31e-03 | 5.90e-03 | 5.8e-02 / 1.7e-01 | 9.7e-04 | 1.3e-02 / 8.7e-02 / 2.2e-01 |
| Rp_Re | 2.36e-03 | 3.05e-03 | 2.49e-03 | 3.43e-03 | 3.92e-03 | 3.21e-03 | 1.6e-02 / 3.7e-02 | 4.6e-05 | — |

Same in ln Q_n (relative error of the normalised quantity itself, dominated by slow rotation):

| Q | latent EOS (fixed x) | data EOS (fixed x) | latent within | data within | latent total | data total | decoder floor |
|---|---|---|---|---|---|---|---|
| M | 1.57e-02 | 1.11e-02 | 9.02e-03 | 1.35e-02 | 2.16e-02 | 1.72e-02 | 1.5e-02 |
| M0 | 1.56e-02 | 1.14e-02 | 9.86e-03 | 1.48e-02 | 2.16e-02 | 1.75e-02 | 1.6e-02 |
| R_e | 1.58e-02 | 2.67e-02 | 1.45e-02 | 2.96e-02 | 2.51e-02 | 2.68e-02 | 2.7e-03 |
| T_W | 5.80e-03 | 4.26e-03 | 3.89e-03 | 4.37e-03 | 8.31e-03 | 5.90e-03 | 9.7e-04 |
| Rp_Re | 1.05e-02 | 1.47e-02 | 1.09e-02 | 1.68e-02 | 1.68e-02 | 1.52e-02 | 7.1e-04 |
