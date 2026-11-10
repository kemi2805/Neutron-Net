# Four-observable relations: `frames_pqcd_v1v2_64x32.h5`, u ≥ 0.45

Relative error of the dependent member, %.

| relation | fit → scored | deg | train robust | robust | bias | MAPE | RMS | p99 | max | u < 0.7 | u ≥ 0.7 | per-EOS max (median) | worst EOS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chi(TW, Qbar) | all → all | 12 | 0.114 | **0.120** | -0.008 | 0.118 | 0.167 | 0.536 | 0.85 | 0.114 | 0.122 | 0.341 | pqcd_v1_SMP00863 0.85 |
| TW(chi, Qbar) | all → all | 12 | 0.214 | **0.226** | +0.017 | 0.230 | 0.329 | 1.071 | 1.70 | 0.216 | 0.230 | 0.700 | pqcd_v1_SMP00863 1.70 |

Published closed forms with their own coefficients, relative error (pred/true − 1), %:

| published form (Papigkiotis & Pappas 2023) | family | stars | n | robust | bias | MAPE | p99 | max |
|---|---|---|---|---|---|---|---|---|
| T/|W| = E(chi, ln Qbar), Eq. 14 | all | all | 217419 | 1.60 | +0.37 | 2.60 | 9.60 | 1523.40 |
| T/|W| = E(chi, ln Qbar), Eq. 14 | all | their range | 210764 | 1.62 | +0.36 | 2.30 | 9.01 | 12.54 |
| T/|W| = E(chi, ln Qbar), Eq. 14 | all | their range, T/|W| in theirs | 103068 | 0.80 | -0.49 | 0.62 | 1.92 | 3.59 |
| Ibar(chi, Qbar), Eq. 16 | all | all | 217419 | 1.45 | -0.97 | 3.44 | 26.57 | 2534.48 |
| Ibar(chi, Qbar), Eq. 16 | all | their range | 210764 | 1.43 | -0.97 | 0.99 | 1.98 | 2.57 |
| Ibar = 1/(2 pi D(chi, ln Qbar)), Eq. 15 | all | all | 217419 | 1.11 | -0.64 | 1.31 | 14.00 | 97.05 |
| Ibar = 1/(2 pi D(chi, ln Qbar)), Eq. 15 | all | their range | 210764 | 1.09 | -0.62 | 0.79 | 2.74 | 4.60 |
| T/|W| = E(chi, ln Qbar), Eq. 14 | pqcd_v1 | all | 108853 | 1.57 | +0.37 | 2.61 | 9.55 | 1523.40 |
| T/|W| = E(chi, ln Qbar), Eq. 14 | pqcd_v1 | their range | 105288 | 1.59 | +0.35 | 2.26 | 8.89 | 11.29 |
| T/|W| = E(chi, ln Qbar), Eq. 14 | pqcd_v1 | their range, T/|W| in theirs | 51763 | 0.77 | -0.47 | 0.60 | 1.95 | 3.59 |
| Ibar(chi, Qbar), Eq. 16 | pqcd_v1 | all | 108853 | 1.43 | -0.96 | 3.71 | 35.49 | 2534.48 |
| Ibar(chi, Qbar), Eq. 16 | pqcd_v1 | their range | 105288 | 1.41 | -0.95 | 0.97 | 1.98 | 2.35 |
| Ibar = 1/(2 pi D(chi, ln Qbar)), Eq. 15 | pqcd_v1 | all | 108853 | 1.09 | -0.62 | 1.35 | 18.14 | 97.05 |
| Ibar = 1/(2 pi D(chi, ln Qbar)), Eq. 15 | pqcd_v1 | their range | 105288 | 1.07 | -0.60 | 0.78 | 2.70 | 4.34 |
| T/|W| = E(chi, ln Qbar), Eq. 14 | pqcd_v2 | all | 108566 | 1.63 | +0.37 | 2.59 | 9.65 | 799.13 |
| T/|W| = E(chi, ln Qbar), Eq. 14 | pqcd_v2 | their range | 105476 | 1.64 | +0.36 | 2.35 | 9.11 | 12.54 |
| T/|W| = E(chi, ln Qbar), Eq. 14 | pqcd_v2 | their range, T/|W| in theirs | 51305 | 0.83 | -0.52 | 0.63 | 1.87 | 3.46 |
| Ibar(chi, Qbar), Eq. 16 | pqcd_v2 | all | 108566 | 1.47 | -0.99 | 3.16 | 19.30 | 1653.37 |
| Ibar(chi, Qbar), Eq. 16 | pqcd_v2 | their range | 105476 | 1.46 | -0.98 | 1.00 | 1.98 | 2.57 |
| Ibar = 1/(2 pi D(chi, ln Qbar)), Eq. 15 | pqcd_v2 | all | 108566 | 1.13 | -0.65 | 1.27 | 10.84 | 95.25 |
| Ibar = 1/(2 pi D(chi, ln Qbar)), Eq. 15 | pqcd_v2 | their range | 105476 | 1.12 | -0.64 | 0.80 | 2.78 | 4.60 |
