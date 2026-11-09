# Phase 7 extra controls (twins): `/work/astro/miler/neutron_net/phase6_pqcd/M_z16`

- EOS with a critical-line branch switch: 16 (14 with a code); ordinary test EOS: 198

| relation | group | stars | model-free robust % | p95 % | per-EOS p95, median % | latent % | decoder floor % |
|---|---|---|---|---|---|---|---|
| chi(Ibar, TW) | switch | 19759 | 0.157 | 0.429 | 0.279 | 0.293 | 0.016 |
| chi(Ibar, TW) | ordinary_test | 287180 | 0.133 | 0.363 | 0.263 | 0.247 | 0.010 |
| M0_M(Ibar, C) | switch | 19759 | 0.252 | 0.759 | 0.660 | 0.536 | 0.003 |
| M0_M(Ibar, C) | ordinary_test | 287180 | 0.178 | 0.654 | 0.467 | 0.382 | 0.002 |
| Rp_Re(TW, M0_M) | switch | 19759 | 0.361 | 3.242 | 3.122 | 0.358 | 0.006 |
| Rp_Re(TW, M0_M) | ordinary_test | 287180 | 0.255 | 2.872 | 2.774 | 0.258 | 0.004 |
| Ibar(C, chi) | switch | 19759 | 3.534 | 7.481 | 7.291 | 4.385 | 0.053 |
| Ibar(C, chi) | ordinary_test | 287180 | 2.865 | 6.636 | 5.841 | 4.007 | 0.036 |

By x / x_crit(u) (model-free robust % / latent %):

| relation | group | 0.0–0.6 | 0.6–0.8 | 0.8–0.9 | 0.9–1.0 | 1.0–1.5 |
|---|---|---|---|---|---|---|
| chi(Ibar, TW) | switch | 0.128 / 0.198 | 0.159 / 0.314 | 0.170 / 0.438 | 0.214 / 0.607 | — |
| chi(Ibar, TW) | ordinary_test | 0.098 / 0.159 | 0.181 / 0.290 | 0.207 / 0.432 | 0.233 / 0.617 | — |
| M0_M(Ibar, C) | switch | 0.195 / 0.368 | 0.251 / 0.654 | 0.382 / 0.755 | 0.445 / 0.965 | — |
| M0_M(Ibar, C) | ordinary_test | 0.151 / 0.279 | 0.197 / 0.482 | 0.249 / 0.664 | 0.291 / 0.897 | — |
| Rp_Re(TW, M0_M) | switch | 0.330 / 0.199 | 0.342 / 0.370 | 0.420 / 1.129 | 0.452 / 3.779 | — |
| Rp_Re(TW, M0_M) | ordinary_test | 0.317 / 0.210 | 0.177 / 0.188 | 0.188 / 0.447 | 0.199 / 1.834 | — |
| Ibar(C, chi) | switch | 4.146 / 4.320 | 2.731 / 4.423 | 2.285 / 4.243 | 2.195 / 4.696 | — |
| Ibar(C, chi) | ordinary_test | 2.913 / 3.687 | 2.671 / 4.028 | 2.581 / 4.159 | 2.638 / 4.915 | — |
