# Krüger–Celato sequences: `decoder z=16 (M_z16_s1_ms4)`

- test EOS 200, stars 280300 (x ≤ 1, stable, 0.2 ≤ u ≤ 0.9956); spread of ln x over the columns 0.349; floor of ln Ω_n 7.5e-04

Relative error of Q at fixed Ω_n given its column's end points (δ ln Q_n · |1 − Q_*/Q|). Latent: median over stars; model-free: robust σ of pooled polynomial residuals on the test EOS. Last column: the published Krüger & Celato f(Ω_n) on our test stars (robust σ / p99 / max; their own p99 / max in the lit review).

| Q | latent EOS (fixed x) | data EOS (fixed x) | latent within EOS | data within EOS | latent total | data total | data total p99 / max | decoder floor | K&C published |
|---|---|---|---|---|---|---|---|---|---|
| M | 1.42e-03 | 1.05e-03 | 5.92e-04 | 8.52e-04 | 1.74e-03 | 1.32e-03 | 9.1e-03 / 1.3e-02 | 4.4e-04 | 1.2e-03 / 1.1e-02 / 1.6e-02 |
| M0 | 1.39e-03 | 1.06e-03 | 5.84e-04 | 8.57e-04 | 1.70e-03 | 1.33e-03 | 9.4e-03 / 1.4e-02 | 4.5e-04 | 1.3e-03 / 1.2e-02 / 1.6e-02 |
| R_e | 1.70e-03 | 2.37e-03 | 1.21e-03 | 2.29e-03 | 2.41e-03 | 1.97e-03 | 1.2e-02 / 2.6e-02 | 8.8e-05 | 1.3e-03 / 8.4e-03 / 2.4e-02 |
| T_W | 7.61e-03 | 5.31e-03 | 3.38e-03 | 3.38e-03 | 9.80e-03 | 6.34e-03 | 6.1e-02 / 2.1e-01 | 3.7e-03 | 5.6e-03 / 7.5e-02 / 2.6e-01 |
| Rp_Re | 2.67e-03 | 3.20e-03 | 2.54e-03 | 3.26e-03 | 4.13e-03 | 3.14e-03 | 1.5e-02 / 4.4e-02 | 8.0e-05 | — |

Same in ln Q_n (relative error of the normalised quantity itself, dominated by slow rotation):

| Q | latent EOS (fixed x) | data EOS (fixed x) | latent within | data within | latent total | data total | decoder floor |
|---|---|---|---|---|---|---|---|
| M | 1.98e-02 | 1.43e-02 | 7.63e-03 | 9.45e-03 | 2.43e-02 | 1.64e-02 | 2.4e-02 |
| M0 | 1.97e-02 | 1.47e-02 | 7.14e-03 | 9.50e-03 | 2.39e-02 | 1.64e-02 | 2.4e-02 |
| R_e | 1.76e-02 | 2.75e-02 | 1.38e-02 | 2.60e-02 | 2.49e-02 | 2.45e-02 | 3.2e-03 |
| T_W | 7.61e-03 | 5.31e-03 | 3.38e-03 | 3.38e-03 | 9.80e-03 | 6.34e-03 | 3.7e-03 |
| Rp_Re | 1.23e-02 | 1.57e-02 | 1.11e-02 | 1.55e-02 | 1.80e-02 | 1.48e-02 | 1.1e-03 |
