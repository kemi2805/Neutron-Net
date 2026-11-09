# Phase 7 extra controls (twins): `/work/astro/miler/neutron_net/phase6/M_z16`

- EOS with a critical-line branch switch: 33 (29 with a code); ordinary test EOS: 95

| relation | group | stars | model-free robust % | p95 % | per-EOS p95, median % | latent % | decoder floor % |
|---|---|---|---|---|---|---|---|
| chi(Ibar, TW) | switch | 40918 | 0.125 | 0.317 | 0.254 | 0.189 | 0.010 |
| chi(Ibar, TW) | ordinary_test | 137504 | 0.101 | 0.267 | 0.205 | 0.176 | 0.010 |
| M0_M(Ibar, C) | switch | 40918 | 0.184 | 0.669 | 0.489 | 0.276 | 0.003 |
| M0_M(Ibar, C) | ordinary_test | 137504 | 0.172 | 0.554 | 0.442 | 0.255 | 0.003 |
| Rp_Re(TW, M0_M) | switch | 40918 | 0.327 | 2.512 | 2.325 | 0.293 | 0.004 |
| Rp_Re(TW, M0_M) | ordinary_test | 137504 | 0.252 | 2.542 | 2.491 | 0.220 | 0.004 |
| Ibar(C, chi) | switch | 40918 | 2.291 | 5.550 | 4.961 | 2.372 | 0.046 |
| Ibar(C, chi) | ordinary_test | 137504 | 2.350 | 5.560 | 5.077 | 2.602 | 0.043 |

By x / x_crit(u) (model-free robust % / latent %):

| relation | group | 0.0–0.6 | 0.6–0.8 | 0.8–0.9 | 0.9–1.0 | 1.0–1.5 |
|---|---|---|---|---|---|---|
| chi(Ibar, TW) | switch | 0.097 / 0.124 | 0.139 / 0.213 | 0.153 / 0.316 | 0.166 / 0.443 | — |
| chi(Ibar, TW) | ordinary_test | 0.074 / 0.114 | 0.140 / 0.216 | 0.160 / 0.339 | 0.169 / 0.490 | — |
| M0_M(Ibar, C) | switch | 0.162 / 0.212 | 0.185 / 0.370 | 0.246 / 0.546 | 0.277 / 0.751 | — |
| M0_M(Ibar, C) | ordinary_test | 0.144 / 0.198 | 0.196 / 0.336 | 0.238 / 0.504 | 0.273 / 0.717 | — |
| Rp_Re(TW, M0_M) | switch | 0.295 / 0.136 | 0.295 / 0.332 | 0.349 / 1.159 | 0.404 / 3.381 | — |
| Rp_Re(TW, M0_M) | ordinary_test | 0.308 / 0.147 | 0.189 / 0.179 | 0.197 / 0.559 | 0.212 / 1.930 | — |
| Ibar(C, chi) | switch | 2.654 / 2.393 | 1.878 / 2.221 | 1.763 / 2.260 | 1.888 / 2.643 | — |
| Ibar(C, chi) | ordinary_test | 2.386 / 2.400 | 2.331 / 2.556 | 2.250 / 2.785 | 2.336 / 3.482 | — |
