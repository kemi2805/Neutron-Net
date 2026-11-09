# I-Q tests: `decoder z=16 (M_z16_s2_ms4) [pqcd]`

- 200 test EOS, 217419 stable rotating stars with u >= 0.45; model-free degree 12; f = 143–1682 Hz (median 960)
- how much the code fixes each EOS constant (quadratic head, R² on test EOS): ln C_TOV 0.9892, ln M_TOV 0.9085; s = ln M_TOV enters as a coordinate

Scatter of the dependent member at fixed other two (relative, %); decoder floor RMS / robust:

| triple | dependent | latent | latent p90 | resolvable | model-free | model-free p95 | decoder floor |
|---|---|---|---|---|---|---|---|
| Ibar, Qbar, chi | Ibar | 0.421 | 0.823 | 1.00 | 0.239 | 0.561 | 0.118 / 0.033 |
| Ibar, Qbar, chi | Qbar | 0.492 | 0.925 | 1.00 | 0.277 | 0.671 | 0.143 / 0.049 |
| Ibar, Qbar, chi | chi | 1.350 | 3.665 | 0.92 | 0.841 | 3.059 | 0.029 / 0.007 |
| Ibar, Qbar, MOmega | Ibar | 0.612 | 1.146 | 1.00 | 0.361 | 0.784 | 0.118 / 0.033 |
| Ibar, Qbar, MOmega | Qbar | 0.492 | 0.925 | 1.00 | 0.277 | 0.670 | 0.143 / 0.049 |
| Ibar, Qbar, MOmega | MOmega | 1.380 | 3.800 | 0.94 | 0.841 | 3.059 | 0.122 / 0.033 |
| Ibar, Qbar, f | Ibar | 4.372 | 8.656 | 1.00 | 2.197 | 5.207 | 0.118 / 0.033 |
| Ibar, Qbar, f | Qbar | 3.889 | 6.447 | 1.00 | 2.352 | 5.272 | 0.143 / 0.049 |
| Ibar, Qbar, f | f | 7.995 | 10.779 | 0.96 | 6.084 | 13.937 | 0.168 / 0.028 |

Ibar at fixed (Qbar, f), model-free on RNS stars, by f (robust σ / p95 / max, %):

| f Hz | stars | robust σ | p95 | max |
|---|---|---|---|---|
| 0–300 | 315 | 0.968 | 2.16 | 4.26 |
| 300–600 | 13873 | 1.236 | 2.93 | 5.80 |
| 600–900 | 74950 | 2.126 | 5.49 | 11.97 |
| 900–1200 | 99168 | 2.789 | 5.53 | 11.99 |
| 1200–∞ | 29113 | 1.142 | 2.71 | 5.95 |

Ibar at fixed (Qbar, chi), model-free on RNS stars, by chi (robust σ / p95 / max, %):

| chi  | stars | robust σ | p95 | max |
|---|---|---|---|---|
| 0.3–0.4 | 19066 | 0.187 | 0.43 | 1.19 |
| 0.4–0.5 | 33836 | 0.254 | 0.52 | 1.12 |
| 0.5–0.6 | 39254 | 0.252 | 0.55 | 1.15 |
| 0.6–1 | 125259 | 0.235 | 0.59 | 1.20 |
