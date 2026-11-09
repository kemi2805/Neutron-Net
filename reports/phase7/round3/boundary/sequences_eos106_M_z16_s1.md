# Krüger–Celato sequences: `decoder z=16 (M_z16_s1)`

- test EOS 100, stars 139758 (x ≤ 1, stable, 0.2 ≤ u ≤ 0.9956); spread of ln x over the columns 0.349; floor of ln Ω_n 4.9e-04

Relative error of Q at fixed Ω_n given its column's end points (δ ln Q_n · |1 − Q_*/Q|). Latent: median over stars; model-free: robust σ of pooled polynomial residuals on the test EOS. Last column: the published Krüger & Celato f(Ω_n) on our test stars (robust σ / p99 / max; their own p99 / max in the lit review).

| Q | latent EOS (fixed x) | data EOS (fixed x) | latent within EOS | data within EOS | latent total | data total | data total p99 / max | decoder floor | K&C published |
|---|---|---|---|---|---|---|---|---|---|
| M | 1.10e-03 | 8.15e-04 | 6.76e-04 | 1.11e-03 | 1.43e-03 | 1.30e-03 | 9.1e-03 / 1.2e-02 | 2.9e-04 | 1.6e-03 / 1.3e-02 / 1.5e-02 |
| M0 | 1.07e-03 | 8.08e-04 | 7.67e-04 | 1.17e-03 | 1.43e-03 | 1.31e-03 | 9.5e-03 / 1.2e-02 | 3.0e-04 | 1.6e-03 / 1.3e-02 / 1.6e-02 |
| R_e | 1.53e-03 | 2.21e-03 | 1.20e-03 | 2.54e-03 | 2.36e-03 | 2.07e-03 | 1.2e-02 / 2.3e-02 | 6.3e-05 | 1.4e-03 / 9.8e-03 / 2.2e-02 |
| T_W | 5.99e-03 | 4.26e-03 | 3.92e-03 | 4.37e-03 | 8.56e-03 | 5.90e-03 | 5.8e-02 / 1.7e-01 | 1.1e-03 | 1.3e-02 / 8.7e-02 / 2.2e-01 |
| Rp_Re | 2.35e-03 | 3.05e-03 | 2.47e-03 | 3.43e-03 | 3.94e-03 | 3.21e-03 | 1.6e-02 / 3.7e-02 | 5.0e-05 | — |

Same in ln Q_n (relative error of the normalised quantity itself, dominated by slow rotation):

| Q | latent EOS (fixed x) | data EOS (fixed x) | latent within | data within | latent total | data total | decoder floor |
|---|---|---|---|---|---|---|---|
| M | 1.59e-02 | 1.11e-02 | 8.21e-03 | 1.35e-02 | 2.10e-02 | 1.72e-02 | 1.7e-02 |
| M0 | 1.57e-02 | 1.14e-02 | 9.26e-03 | 1.48e-02 | 2.11e-02 | 1.75e-02 | 1.8e-02 |
| R_e | 1.62e-02 | 2.67e-02 | 1.43e-02 | 2.96e-02 | 2.57e-02 | 2.68e-02 | 2.7e-03 |
| T_W | 5.99e-03 | 4.26e-03 | 3.92e-03 | 4.37e-03 | 8.56e-03 | 5.90e-03 | 1.1e-03 |
| Rp_Re | 1.09e-02 | 1.47e-02 | 1.07e-02 | 1.68e-02 | 1.67e-02 | 1.52e-02 | 6.4e-04 |
