# Is chi(T/W, Qbar) more than W/M(Ibar, chi) composed with Ibar(Qbar, chi)?

Robust sigma in %, test EOSs, stable stars with u >= 0.45. `independent`: the EOS deviations of the
two parent relations made independent (residual of Ibar(Qbar, chi) permuted among the EOSs at each
grid node). kappa < 1: the parents' EOS deviations cancel in the composition.

| family | stars | R1 chi(Ibar,T/W) | R2 Ibar(Qbar,chi) | R3 direct | R3 composed | R3 independent | R4 direct | R4 composed | R4 independent | kappa | corr per EOS | R5 chi(Ibar,T/W,Qbar) | R6 Ibar(chi,T/W,Qbar) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 217419 | 0.140 | 0.239 | 0.120 | 0.120 | 0.144 | 0.202 | 0.202 | 0.241 | 0.82 | -0.79 | 0.019 / 0.018 | 0.031 / 0.030 |
| pqcd_v1 | 108853 | 0.137 | 0.235 | 0.116 | 0.117 | 0.141 | 0.199 | 0.198 | 0.238 | 0.83 | -0.79 | 0.019 / 0.018 | 0.031 / 0.030 |
| pqcd_v2 | 108566 | 0.141 | 0.241 | 0.122 | 0.122 | 0.145 | 0.204 | 0.204 | 0.242 | 0.82 | -0.79 | 0.019 / 0.019 | 0.031 / 0.030 |

(R5, R6 at the degrees 10, 8.)

Latent (median over stars; first-order identity error of R3 / R4 in brackets):

| run | family | R1 | R2 | R3 | R3 independent | R4 | R4 independent | cos(r1, a r2) | kappa | identity | R5 best chi | R6 best Ibar | sqrt(l2/l1) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M_z16_ms4 | all | 0.235 | 0.384 | 0.217 | 0.245 | 0.336 | 0.404 | -0.93 | 0.91 | 1.9e-15 / 4.7e-15 | 0.066 | 0.109 | 0.14 |
| M_z16_ms4 | pqcd_v1 | 0.224 | 0.369 | 0.206 | 0.234 | 0.323 | 0.390 | -0.94 | 0.91 | 2.0e-15 / 4.8e-15 | 0.062 | 0.101 | 0.14 |
| M_z16_ms4 | pqcd_v2 | 0.242 | 0.391 | 0.225 | 0.252 | 0.343 | 0.412 | -0.92 | 0.91 | 1.9e-15 / 4.8e-15 | 0.071 | 0.115 | 0.15 |
| M_z16_s1_ms4 | all | 0.231 | 0.383 | 0.213 | 0.242 | 0.334 | 0.403 | -0.93 | 0.91 | 2.0e-15 / 5.0e-15 | 0.070 | 0.111 | 0.15 |
| M_z16_s1_ms4 | pqcd_v1 | 0.220 | 0.370 | 0.202 | 0.230 | 0.322 | 0.388 | -0.94 | 0.90 | 1.9e-15 / 4.9e-15 | 0.064 | 0.103 | 0.14 |
| M_z16_s1_ms4 | pqcd_v2 | 0.240 | 0.392 | 0.222 | 0.251 | 0.342 | 0.412 | -0.93 | 0.91 | 2.0e-15 / 5.1e-15 | 0.076 | 0.117 | 0.15 |
| M_z16_s2_ms4 | all | 0.241 | 0.401 | 0.223 | 0.253 | 0.352 | 0.423 | -0.91 | 0.91 | 2.0e-15 / 4.7e-15 | 0.080 | 0.125 | 0.16 |
| M_z16_s2_ms4 | pqcd_v1 | 0.229 | 0.381 | 0.212 | 0.240 | 0.335 | 0.402 | -0.92 | 0.91 | 2.0e-15 / 4.8e-15 | 0.074 | 0.116 | 0.16 |
| M_z16_s2_ms4 | pqcd_v2 | 0.250 | 0.413 | 0.232 | 0.262 | 0.364 | 0.436 | -0.91 | 0.91 | 1.9e-15 / 4.7e-15 | 0.085 | 0.133 | 0.17 |
