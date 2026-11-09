# I-Q tests: `decoder z=16 (M_z16_s1_ms4) [pqcd]`

- 200 test EOS, 217419 stable rotating stars with u >= 0.45; model-free degree 12; f = 143–1682 Hz (median 960)
- how much the code fixes each EOS constant (quadratic head, R² on test EOS): ln C_TOV 0.9752, ln M_TOV 0.9606; s = ln M_TOV enters as a coordinate

Scatter of the dependent member at fixed other two (relative, %); decoder floor RMS / robust:

| triple | dependent | latent | latent p90 | resolvable | model-free | model-free p95 | decoder floor |
|---|---|---|---|---|---|---|---|
| Ibar, Qbar, chi | Ibar | 2.404 | 4.074 | 1.00 | 0.239 | 0.561 | 0.157 / 0.036 |
| Ibar, Qbar, chi | Qbar | 2.901 | 4.560 | 1.00 | 0.277 | 0.671 | 0.175 / 0.046 |
| Ibar, Qbar, chi | chi | 8.062 | 19.288 | 0.92 | 0.841 | 3.059 | 0.053 / 0.008 |
| Ibar, Qbar, MOmega | Ibar | 3.339 | 5.532 | 1.00 | 0.361 | 0.784 | 0.157 / 0.036 |
| Ibar, Qbar, MOmega | Qbar | 2.902 | 4.560 | 1.00 | 0.277 | 0.670 | 0.175 / 0.046 |
| Ibar, Qbar, MOmega | MOmega | 8.231 | 20.051 | 0.94 | 0.841 | 3.059 | 0.169 / 0.036 |
| Ibar, Qbar, f | Ibar | 4.783 | 9.218 | 1.00 | 2.197 | 5.207 | 0.157 / 0.036 |
| Ibar, Qbar, f | Qbar | 4.332 | 6.619 | 1.00 | 2.352 | 5.272 | 0.175 / 0.046 |
| Ibar, Qbar, f | f | 7.833 | 15.163 | 0.96 | 6.084 | 13.937 | 0.222 / 0.031 |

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
