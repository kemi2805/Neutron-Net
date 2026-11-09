## 1. chi(Ibar, T/W), model-free control (robust sigma of ln chi, %)

| train -> test | stars | deg 6 | deg 9 | deg 12 | deg 15 |
|---|---|---|---|---|---|
| EOS/106 train -> test | ≤ 400k (385433) | 0.1141 | 0.1023 | 0.1013 | 0.0999 |
| pQCD v1+v2 train -> test | ≤ 400k (387151) | 0.1482 | 0.1363 | 0.1352 | 0.1338 |
| pQCD v1+v2 train -> test | all (2322902) | 0.1477 | 0.1362 | 0.1353 | 0.1339 |
| pqcd_v1 train -> pqcd_v1 test | ≤ 400k (387306) | 0.1459 | 0.1340 | 0.1330 | 0.1314 |
| pqcd_v1 train -> pqcd_v2 test | ≤ 400k (387306) | 0.1543 | 0.1451 | 0.1443 | 0.1427 |
| pqcd_v2 train -> pqcd_v1 test | ≤ 400k (386995) | 0.1442 | 0.1306 | 0.1299 | 0.1279 |
| pqcd_v2 train -> pqcd_v2 test | ≤ 400k (386995) | 0.1477 | 0.1366 | 0.1360 | 0.1350 |
| old pqcd_v1 frames, same split | ≤ 400k (387305) | 0.1459 | 0.1340 | 0.1330 | 0.1314 |

## 2. ln W/M = poly(ln Ibar, chi^2): closed_forms' monomials vs Chebyshev (robust sigma / bias of W/M, %)

| fit -> scored on | degree | monomials (closed_forms) | Chebyshev | cond(scaled monomials) |
|---|---|---|---|---|
| EOS/106 train -> EOS/106 test | 6 | 0.2068 / -0.0110 | 0.2068 / -0.0110 | 7.9e+02 |
| EOS/106 train -> EOS/106 test | 8 | 0.1963 / -0.0107 | 0.1963 / -0.0107 | 1.5e+04 |
| pQCD train -> pQCD test | 6 | 0.2649 / +0.0246 | 0.2649 / +0.0246 | 1.1e+03 |
| pQCD train -> pQCD test | 8 | 0.2593 / +0.0192 | 0.2593 / +0.0192 | 2.3e+04 |
| EOS/106 train -> pQCD test | 6 | 0.3529 / -0.1341 | 0.3529 / -0.1341 | 7.9e+02 |
| EOS/106 train -> pQCD test | 8 | 0.3309 / -0.1110 | 0.3309 / -0.1110 | 1.5e+04 |
| pQCD train -> all EOS/106 | 6 | 0.3466 / +0.1595 | 0.3466 / +0.1595 | 1.1e+03 |
| pQCD train -> all EOS/106 | 8 | 0.3422 / +0.1615 | 0.3422 / +0.1615 | 2.3e+04 |
