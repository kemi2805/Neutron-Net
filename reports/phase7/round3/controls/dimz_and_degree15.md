## dim(z): rankings against z = 16 (seed 0), fixed control degree 12

| run | z | 2-D: rho vs z16 | 2-D: latent vs model-free | median latent/mf | Kepler: rho vs z16 | Kepler: latent vs mf | static: latent vs mf | top 3 (2-D) | rank of chi(Ibar,T/W) | floor of chi |
|---|---|---|---|---|---|---|---|---|---|---|
| M_z2 | 2 | 0.652 | 0.666 | 8.35 | 0.169 | 0.099 | 0.486 | Rp_Re–M0_M–MOmega; Rp_Re–Ibar–M0_M; Ibar–M0_M–sigma | 37 | 1.649 % |
| M_z4 | 4 | 0.991 | 0.962 | 1.51 | 0.878 | 0.719 | 0.943 | Rp_Re–M0_M–C; Rp_Re–TW–M0_M; M0_M–C–sigma | 7 | 0.405 % |
| M_z6 | 6 | 0.999 | 0.956 | 1.42 | 0.982 | 0.771 | 0.600 | Ibar–TW–MOmega; chi–Ibar–TW; chi–TW–MOmega | 2 | 0.257 % |
| M_z8 | 8 | 1.000 | 0.956 | 1.38 | 0.997 | 0.788 | 0.600 | chi–Ibar–TW; Ibar–TW–MOmega; chi–TW–MOmega | 1 | 0.119 % |
| M_z8_s1 | 8 | 0.999 | 0.955 | 1.38 | 0.997 | 0.782 | 0.600 | chi–Ibar–TW; Ibar–TW–MOmega; chi–TW–MOmega | 1 | 0.174 % |
| M_z8_s2 | 8 | 0.999 | 0.956 | 1.41 | 0.996 | 0.787 | 0.600 | chi–Ibar–TW; Ibar–TW–MOmega; chi–TW–MOmega | 1 | 0.282 % |
| M_z12 | 12 | 1.000 | 0.957 | 1.33 | 0.997 | 0.798 | 0.600 | chi–Ibar–TW; Ibar–TW–MOmega; chi–TW–MOmega | 1 | 0.032 % |
| M_z16 | 16 | 1.000 | 0.958 | 1.35 | 1.000 | 0.785 | 0.600 | Ibar–TW–MOmega; chi–Ibar–TW; chi–TW–MOmega | 2 | 0.026 % |
| M_z16_s1 | 16 | 0.999 | 0.957 | 1.33 | 0.993 | 0.798 | 0.600 | chi–Ibar–TW; Ibar–TW–MOmega; chi–TW–MOmega | 1 | 0.027 % |
| M_z16_s2 | 16 | 1.000 | 0.957 | 1.35 | 0.998 | 0.794 | 0.600 | chi–Ibar–TW; Ibar–TW–MOmega; chi–TW–MOmega | 1 | 0.025 % |
| M_z24 | 24 | 1.000 | 0.952 | 1.34 | 0.997 | 0.775 | 0.600 | chi–Ibar–TW; Ibar–TW–MOmega; chi–TW–MOmega | 1 | 0.024 % |

## degree 15 against degree 12 (model-free control)

### phase6/M_z16

- 2d: 118 candidates; median change -0.3 %, 2 change by > 5 %, 1 by > 10 %; Spearman latent vs model-free 0.958
    Rp_Re–TW–M0_M                  deg12 0.2534 -> deg15 0.1887 % (-26 %), latent 0.2240 %
    chi–TW–sigma                   deg12 0.8504 -> deg15 0.7926 % (-7 %), latent 1.4762 %
- kepler: 45 candidates; median change -0.1 %, 1 change by > 5 %, 0 by > 10 %; Spearman latent vs model-free 0.788
    chi–TW                         deg12 1.1197 -> deg15 1.0634 % (-5 %), latent 1.5044 %
- static: 6 candidates; median change +0.2 %, 0 change by > 5 %, 0 by > 10 %; Spearman latent vs model-free 0.600

### phase6_pqcd/M_z16

- 2d: 163 candidates; median change -0.4 %, 2 change by > 5 %, 1 by > 10 %; Spearman latent vs model-free 0.959
    Rp_Re–TW–M0_M                  deg12 0.2572 -> deg15 0.2265 % (-12 %), latent 0.2593 %
    Rp_Re–chi–M0_M                 deg12 0.3480 -> deg15 0.3295 % (-5 %), latent 0.4804 %
- kepler: 55 candidates; median change +0.0 %, 0 change by > 5 %, 0 by > 10 %; Spearman latent vs model-free 0.779
- static: 6 candidates; median change -0.2 %, 0 change by > 5 %, 0 by > 10 %; Spearman latent vs model-free 0.943

