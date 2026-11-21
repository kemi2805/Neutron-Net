# Shape relations between families: `frames_eos106rp_pqcd_v1v2_64x32.h5`, u ≥ 0.2

Each pair: the fit of the first family scored on the second, then the second family's own fit. Relative error of the dependent member, %.

| relation | fit → scored | deg | all test stars: robust | bias | inside the fitted range: share of stars (EOSs) | robust about the bias | bias | p99 | max |
|---|---|---|---|---|---|---|---|---|---|
| M0_M(C, chi, Ibar, TW) | all → eos106 | 6 | 0.023 | +0.015 | 1.00 (100) | **0.013** | +0.015 | 0.066 | 0.09 |
| M0_M(C, chi, Ibar, TW) | eos106 → eos106 | 6 | 0.007 | +0.000 | 1.00 (100) | **0.007** | +0.000 | 0.039 | 0.06 |
| M0_M(C, chi, Ibar, TW) | all → pqcd_v1 | 6 | 0.010 | -0.006 | 1.00 (100) | **0.010** | -0.006 | 0.038 | 0.09 |
| M0_M(C, chi, Ibar, TW) | pqcd_v1 → pqcd_v1 | 6 | 0.001 | -0.000 | 1.00 (100) | **0.001** | -0.000 | 0.006 | 0.14 |
| M0_M(C, chi, Ibar, TW) | all → pqcd_v2 | 6 | 0.012 | -0.007 | 1.00 (100) | **0.010** | -0.007 | 0.037 | 0.09 |
| M0_M(C, chi, Ibar, TW) | pqcd_v2 → pqcd_v2 | 6 | 0.001 | -0.000 | 1.00 (100) | **0.001** | -0.000 | 0.006 | 0.02 |
| M0_M(C, chi, Ibar, TW) | eos106 → pqcd | 6 | 0.070 | -0.047 | 0.99 (200) | **0.006** | -0.047 | 0.093 | 0.31 |
| M0_M(C, chi, Ibar, TW) | pqcd → pqcd | 6 | 0.001 | -0.000 | 1.00 (200) | **0.001** | -0.000 | 0.006 | 0.12 |
| M0_M(C, chi, Ibar, TW) | pqcd → eos106 | 6 | 0.070 | +0.047 | 1.00 (100) | **0.011** | +0.047 | 0.086 | 0.11 |
| M0_M(C, chi, Ibar, TW) | eos106 → eos106 | 6 | 0.007 | +0.000 | 1.00 (100) | **0.007** | +0.000 | 0.039 | 0.06 |

| relation | fit → scored | deg | train robust | robust | bias | MAPE | RMS | p99 | max | u < 0.7 | u ≥ 0.7 | per-EOS max (median) | worst EOS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0_M(C, chi, Ibar, TW) | all → eos106 | 6 | 0.015 | **0.023** | +0.015 | 0.019 | 0.023 | 0.066 | 0.09 | 0.023 | 0.023 | 0.036 | eos106_EOS65377 0.09 |
| M0_M(C, chi, Ibar, TW) | eos106 → eos106 | 6 | 0.008 | **0.007** | +0.000 | 0.007 | 0.011 | 0.039 | 0.06 | 0.007 | 0.007 | 0.014 | eos106_EOS23438 0.06 |
| M0_M(C, chi, Ibar, TW) | all → pqcd_v1 | 6 | 0.015 | **0.010** | -0.006 | 0.010 | 0.014 | 0.038 | 0.15 | 0.011 | 0.010 | 0.024 | pqcd_v1_SMP00877 0.15 |
| M0_M(C, chi, Ibar, TW) | pqcd_v1 → pqcd_v1 | 6 | 0.001 | **0.001** | -0.000 | 0.001 | 0.003 | 0.006 | 0.29 | 0.001 | 0.001 | 0.006 | pqcd_v1_SMP00877 0.29 |
| M0_M(C, chi, Ibar, TW) | all → pqcd_v2 | 6 | 0.015 | **0.012** | -0.007 | 0.010 | 0.013 | 0.037 | 0.09 | 0.012 | 0.011 | 0.024 | pqcd_v2_SMP00992 0.09 |
| M0_M(C, chi, Ibar, TW) | pqcd_v2 → pqcd_v2 | 6 | 0.001 | **0.001** | -0.000 | 0.001 | 0.002 | 0.006 | 0.02 | 0.001 | 0.001 | 0.006 | pqcd_v2_SMP00969 0.02 |
| M0_M(C, chi, Ibar, TW) | eos106 → pqcd | 6 | 0.008 | **0.070** | -0.047 | 0.049 | 0.069 | 0.097 | 10.31 | 0.073 | 0.068 | 0.065 | pqcd_v1_SMP00877 10.31 |
| M0_M(C, chi, Ibar, TW) | pqcd → pqcd | 6 | 0.001 | **0.001** | -0.000 | 0.001 | 0.002 | 0.006 | 0.12 | 0.001 | 0.001 | 0.006 | pqcd_v1_SMP00877 0.12 |
| M0_M(C, chi, Ibar, TW) | pqcd → eos106 | 6 | 0.001 | **0.070** | +0.047 | 0.048 | 0.049 | 0.086 | 0.11 | 0.069 | 0.071 | 0.060 | eos106_EOS80484 0.11 |
| M0_M(C, chi, Ibar, TW) | eos106 → eos106 | 6 | 0.008 | **0.007** | +0.000 | 0.007 | 0.011 | 0.039 | 0.06 | 0.007 | 0.007 | 0.014 | eos106_EOS23438 0.06 |
