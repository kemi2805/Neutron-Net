# RNS resolution check: `frames_eos106_64x32.h5`, u ≥ 0.45

Residuals in % of the dependent member. Each relation is fitted once on the production train EOSs. Δ = r(variant) − r(production) at the same star. Δ_EOS is Δ minus its median over the EOSs at the same node: the part that could change the scatter between EOSs.

## r201

| relation | stars / EOS | scatter, production | scatter, variant (about its median) | offset (median Δ) | Δ robust | **Δ_EOS robust** | Δ_EOS p99 | Δ_EOS max | Δ_EOS / scatter | corr | node shift p99 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Rp_Re(C, Ibar, TW), degree 8 | 21766 / 20 | 0.0119 | 0.0165 (0.0153) | +0.0129 | 0.0191 | **0.0017** | 0.0087 | 0.0121 | 0.143 | 0.9549 | 0.0002 |
| M0_M(C, Ibar, Rp_Re), degree 8 | 21766 / 20 | 0.0218 | 0.0220 (0.0208) | +0.0004 | 0.0008 | **0.0002** | 0.0016 | 0.0033 | 0.007 | 0.9995 | 0.0003 |
| M0_M(Rp_Re, Ibar, TW), degree 8 | 21766 / 20 | 0.0265 | 0.0241 (0.0243) | -0.0041 | 0.0061 | **0.0010** | 0.0276 | 0.0503 | 0.039 | 0.8996 | 0.0003 |
| Rp_Re(C, TW), degree 12 | 21766 / 20 | 0.6116 | 0.6127 (0.6093) | +0.0135 | 0.0200 | **0.0021** | 0.0097 | 0.0169 | 0.003 | 1.0000 | 0.0044 |

## r201, each run refitted on these EOSs

The relation fitted anew in each run on the 20 EOSs of this check (a refit absorbs a numerical change that is a smooth function of the inputs, which the production fit above counts as EOS-dependent). In sample: robust σ in %, difference variant − production ± bootstrap over EOSs (paired). Out of fold (4 folds by EOS, each EOS scored by the fit to the others inside their input range; robust σ / p99 / max): a check of the level only, since a fit to 15 EOSs moves with small data changes.

| relation | in sample: production | variant | difference | out of fold: production | variant | stars scored |
|---|---|---|---|---|---|---|
| Rp_Re(C, Ibar, TW), degree 8 | 0.0105 | 0.0105 | +0.0000 ± 0.0001 | 0.0123 / 0.090 / 0.239 | 0.0123 / 0.090 / 0.243 | 21480 of 21766 |
| M0_M(C, Ibar, Rp_Re), degree 8 | 0.0152 | 0.0152 | +0.0000 ± 0.0000 | 0.0203 / 0.128 / 0.282 | 0.0203 / 0.128 / 0.282 | 21555 of 21766 |
| M0_M(Rp_Re, Ibar, TW), degree 8 | 0.0213 | 0.0213 | +0.0000 ± 0.0001 | 0.0266 / 0.147 / 0.263 | 0.0267 / 0.147 / 0.255 | 21547 of 21766 |
| Rp_Re(C, TW), degree 12 | 0.6376 | 0.6372 | -0.0004 ± 0.0006 | 0.6903 / 4.357 / 8.652 | 0.6894 / 4.354 / 9.020 | 21570 of 21766 |

By spin (same fit, in sample): production, difference ± bootstrap; robust σ in %.

| relation | u 0.0-0.7: production | difference | u 0.7-1.0: production | difference |
|---|---|---|---|---|
| Rp_Re(C, Ibar, TW), degree 8 | 0.0054 | -0.0001 ± 0.0001 | 0.0152 | -0.0000 ± 0.0001 |
| M0_M(C, Ibar, Rp_Re), degree 8 | 0.0159 | +0.0000 ± 0.0001 | 0.0150 | +0.0000 ± 0.0000 |
| M0_M(Rp_Re, Ibar, TW), degree 8 | 0.0230 | +0.0001 ± 0.0005 | 0.0206 | +0.0001 ± 0.0001 |
| Rp_Re(C, TW), degree 12 | 0.1722 | -0.0006 ± 0.0006 | 1.1276 | -0.0004 ± 0.0008 |

## r201, production fit, smooth part of Δ removed

The population fit kept (its residuals are the scatter above); from Δ only a polynomial of degree d in the production inputs removed, fitted to Δ on these EOSs (d = 0: the common offset). Δ' robust, and the scatter with r_prod + Δ': production, difference ± bootstrap; robust σ in %. Where Δ' stops falling with d, the relation's own smooth shift is removed.

| relation | d | Δ' robust | Δ' p99 | production | difference |
|---|---|---|---|---|---|
| Rp_Re(C, Ibar, TW), degree 8 | 0 | 0.0087 | 0.0154 | 0.0119 | +0.0050 ± 0.0006 |
| Rp_Re(C, Ibar, TW), degree 8 | 1 | 0.0040 | 0.0098 | 0.0119 | +0.0014 ± 0.0005 |
| Rp_Re(C, Ibar, TW), degree 8 | 2 | 0.0020 | 0.0061 | 0.0119 | +0.0007 ± 0.0003 |
| Rp_Re(C, Ibar, TW), degree 8 | 4 | 0.0008 | 0.0030 | 0.0119 | +0.0002 ± 0.0001 |
| Rp_Re(C, Ibar, TW), degree 8 | 6 | 0.0007 | 0.0023 | 0.0119 | +0.0001 ± 0.0001 |
| Rp_Re(C, Ibar, TW), degree 8 | 8 | 0.0006 | 0.0022 | 0.0119 | +0.0000 ± 0.0001 |
| M0_M(C, Ibar, Rp_Re), degree 8 | 0 | 0.0006 | 0.0034 | 0.0218 | +0.0000 ± 0.0001 |
| M0_M(C, Ibar, Rp_Re), degree 8 | 1 | 0.0007 | 0.0025 | 0.0218 | +0.0000 ± 0.0001 |
| M0_M(C, Ibar, Rp_Re), degree 8 | 2 | 0.0004 | 0.0018 | 0.0218 | +0.0001 ± 0.0001 |
| M0_M(C, Ibar, Rp_Re), degree 8 | 4 | 0.0002 | 0.0007 | 0.0218 | +0.0000 ± 0.0000 |
| M0_M(C, Ibar, Rp_Re), degree 8 | 6 | 0.0001 | 0.0004 | 0.0218 | +0.0000 ± 0.0000 |
| M0_M(C, Ibar, Rp_Re), degree 8 | 8 | 0.0001 | 0.0003 | 0.0218 | +0.0000 ± 0.0000 |
| M0_M(Rp_Re, Ibar, TW), degree 8 | 0 | 0.0161 | 0.0740 | 0.0265 | +0.0058 ± 0.0016 |
| M0_M(Rp_Re, Ibar, TW), degree 8 | 1 | 0.0067 | 0.0409 | 0.0265 | +0.0061 ± 0.0010 |
| M0_M(Rp_Re, Ibar, TW), degree 8 | 2 | 0.0033 | 0.0249 | 0.0265 | +0.0017 ± 0.0006 |
| M0_M(Rp_Re, Ibar, TW), degree 8 | 4 | 0.0010 | 0.0097 | 0.0265 | +0.0003 ± 0.0002 |
| M0_M(Rp_Re, Ibar, TW), degree 8 | 6 | 0.0004 | 0.0072 | 0.0265 | -0.0001 ± 0.0001 |
| M0_M(Rp_Re, Ibar, TW), degree 8 | 8 | 0.0004 | 0.0064 | 0.0265 | -0.0001 ± 0.0001 |
| Rp_Re(C, TW), degree 12 | 0 | 0.0098 | 0.0184 | 0.6116 | +0.0000 ± 0.0019 |
| Rp_Re(C, TW), degree 12 | 1 | 0.0043 | 0.0121 | 0.6116 | +0.0003 ± 0.0013 |
| Rp_Re(C, TW), degree 12 | 2 | 0.0025 | 0.0091 | 0.6116 | +0.0007 ± 0.0008 |
| Rp_Re(C, TW), degree 12 | 4 | 0.0015 | 0.0063 | 0.6116 | -0.0003 ± 0.0006 |
| Rp_Re(C, TW), degree 12 | 6 | 0.0013 | 0.0061 | 0.6116 | +0.0003 ± 0.0006 |
| Rp_Re(C, TW), degree 12 | 12 | 0.0011 | 0.0058 | 0.6116 | +0.0001 ± 0.0005 |

## Observables, r201: |Δ ln y| at the same node

| observable | u band | median | p99 | max | EOS part, robust |
|---|---|---|---|---|---|
| M | 0.45-0.6 | 1.1e-04 | 3.3e-03 | 3.8e-03 | 1.0e-04 |
| M | 0.6-0.8 | 1.1e-04 | 3.5e-03 | 4.0e-03 | 1.1e-04 |
| M | 0.8-0.95 | 1.2e-04 | 3.6e-03 | 4.2e-03 | 1.1e-04 |
| M | 0.95-1.0 | 1.2e-04 | 3.8e-03 | 4.2e-03 | 1.2e-04 |
| R | 0.45-0.6 | 2.5e-05 | 2.2e-04 | 3.7e-04 | 1.3e-05 |
| R | 0.6-0.8 | 2.6e-05 | 2.1e-04 | 3.6e-04 | 1.4e-05 |
| R | 0.8-0.95 | 3.2e-05 | 2.3e-04 | 3.3e-04 | 1.8e-05 |
| R | 0.95-1.0 | 3.8e-05 | 2.6e-04 | 3.0e-04 | 2.2e-05 |
| chi | 0.45-0.6 | 2.9e-04 | 5.9e-04 | 6.8e-04 | 5.1e-05 |
| chi | 0.6-0.8 | 1.2e-04 | 3.3e-04 | 4.5e-04 | 3.1e-05 |
| chi | 0.8-0.95 | 4.6e-05 | 2.5e-04 | 6.1e-04 | 2.3e-05 |
| chi | 0.95-1.0 | 3.0e-05 | 3.1e-04 | 6.4e-04 | 1.7e-05 |
| Ibar | 0.45-0.6 | 1.9e-04 | 4.9e-03 | 5.4e-03 | 1.3e-04 |
| Ibar | 0.6-0.8 | 2.0e-04 | 4.9e-03 | 5.5e-03 | 1.4e-04 |
| Ibar | 0.8-0.95 | 2.0e-04 | 5.1e-03 | 5.6e-03 | 1.4e-04 |
| Ibar | 0.95-1.0 | 2.0e-04 | 5.2e-03 | 5.6e-03 | 1.4e-04 |
| TW | 0.45-0.6 | 5.6e-04 | 1.7e-03 | 2.6e-03 | 1.5e-04 |
| TW | 0.6-0.8 | 2.4e-04 | 1.7e-03 | 2.9e-03 | 9.0e-05 |
| TW | 0.8-0.95 | 7.1e-05 | 1.9e-03 | 3.3e-03 | 6.7e-05 |
| TW | 0.95-1.0 | 3.0e-05 | 2.2e-03 | 3.3e-03 | 4.5e-05 |
| WM | 0.45-0.6 | 1.3e-04 | 3.0e-03 | 3.5e-03 | 1.4e-04 |
| WM | 0.6-0.8 | 1.2e-04 | 3.1e-03 | 3.6e-03 | 1.3e-04 |
| WM | 0.8-0.95 | 1.3e-04 | 3.2e-03 | 3.7e-03 | 1.3e-04 |
| WM | 0.95-1.0 | 1.4e-04 | 3.2e-03 | 3.7e-03 | 1.3e-04 |
| C | 0.45-0.6 | 1.1e-04 | 3.2e-03 | 3.6e-03 | 8.4e-05 |
| C | 0.6-0.8 | 1.1e-04 | 3.3e-03 | 3.8e-03 | 8.7e-05 |
| C | 0.8-0.95 | 1.2e-04 | 3.6e-03 | 4.0e-03 | 9.6e-05 |
| C | 0.95-1.0 | 1.3e-04 | 3.8e-03 | 4.0e-03 | 1.1e-04 |
| Rp_Re | 0.45-0.6 | 7.2e-05 | 1.7e-04 | 2.1e-04 | 1.5e-05 |
| Rp_Re | 0.6-0.8 | 8.9e-05 | 2.0e-04 | 2.4e-04 | 2.0e-05 |
| Rp_Re | 0.8-0.95 | 1.2e-04 | 2.5e-04 | 2.9e-04 | 2.9e-05 |
| Rp_Re | 0.95-1.0 | 1.4e-04 | 2.9e-04 | 3.3e-04 | 3.4e-05 |
| sigma | 0.45-0.6 | 5.1e-04 | 1.1e-03 | 1.2e-03 | 1.1e-04 |
| sigma | 0.6-0.8 | 2.1e-04 | 5.6e-04 | 7.0e-04 | 5.8e-05 |
| sigma | 0.8-0.95 | 7.5e-05 | 2.1e-04 | 3.4e-04 | 4.4e-05 |
| sigma | 0.95-1.0 | 5.4e-05 | 1.8e-04 | 2.6e-04 | 4.5e-05 |

## Per EOS, Rp_Re(C, Ibar, TW): max |r| (%)

| EOS | production | r201 | max Δ_EOS r201 |
|---|---|---|---|
| EOS10202 | 0.069 | 0.093 | 0.0044 |
| EOS4597 | 0.035 | 0.050 | 0.0121 |
| EOS78743 | 0.083 | 0.102 | 0.0063 |
| EOS79202 | 0.043 | 0.063 | 0.0073 |
| EOS79622 | 0.055 | 0.075 | 0.0034 |
| EOS80130 | 0.051 | 0.051 | 0.0084 |
| EOS80542 | 0.081 | 0.064 | 0.0092 |
| EOS81000 | 0.053 | 0.069 | 0.0092 |
| EOS81405 | 0.067 | 0.060 | 0.0032 |
| EOS81793 | 0.064 | 0.051 | 0.0027 |
| EOS82237 | 0.076 | 0.062 | 0.0061 |
| EOS82648 | 0.041 | 0.038 | 0.0051 |
| EOS83048 | 0.049 | 0.070 | 0.0033 |
| EOS83518 | 0.093 | 0.107 | 0.0102 |
| EOS84047 | 0.031 | 0.039 | 0.0042 |
| EOS84477 | 0.033 | 0.053 | 0.0056 |
| EOS84864 | 0.092 | 0.106 | 0.0081 |
| EOS85339 | 0.065 | 0.050 | 0.0029 |
| EOS85753 | 0.051 | 0.072 | 0.0032 |
| EOS86175 | 0.070 | 0.053 | 0.0052 |

