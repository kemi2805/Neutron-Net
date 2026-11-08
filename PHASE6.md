# Phase 6 — the latent model on the real RNS frames

**Data.** `frames_eos106_64x32.h5` from `Something_with_rns` (`phase5-complete`, built at e76f4ff; md5 a4aa5e04…):
- 1000 EOS/106 EOSs, split by EOS into 800 train, 100 val and 100 test;
- 9 channels on the 64×32 (x = ε_c/ε_TOV, u) grid, with 3 invalid nodes in total.

**Model.** Auto-decoder (`src/models/neural_field.py`): one learned code per training EOS and a neural-field decoder f(z, x, u):
- 256 × 6 SiLU layers, 8 Fourier frequencies, FiLM from z through 128 hidden units, about 738k parameters (the capacity sweep's choice, README);
- 400 epochs, batches of 8192 stars, AdamW at lr 2e-3 (1e-2 for the codes), cosine schedule, latent and weight regularisation 1e-5;
- one AMD GPU per run on Goethe `gpu_test`, about 17 min of training per run.

**Scoring** (`src/eval/capacity_sweep.py`). Each test EOS gets a code fitted on half of its stars, with the decoder frozen; the other half is scored ("held-out"). PCA-k with k = dim z is fitted on the same training frames and scored on exactly the same stars. Errors are:
- the normalised MSE;
- the median over channels of each channel's median relative error;
- the worst channel's 99th percentile on rotating stars;
- the largest absolute error on the static row.

Numbers come from `reports/phase6/` (summary.json, points/, cka_*.json, atlas_*). Reproduce with:

```bash
sbatch slurm/goethe_phase6.sh 0 1 2 3 4 5 6           # dim(z) sweep (Goethe)
sbatch slurm/goethe_phase6.sh 7 8 9 10 11 12          # seeds, physics latents
python -m src.eval.capacity_sweep --summarize OUT
python -m src.eval.critical_decoder OUT/M_z16 --phase5 phase5_eos.csv
python -m src.eval.cka OUT/M_z16 OUT/M_z16_s1 OUT/M_z16_s2
python -m src.eval.latent_atlas OUT/M_z16
```

## 1. dim(z): the network against PCA (seed 0)

| dim z | held-out nMSE | PCA-k | ratio | median rel. error (net / PCA) | p99 rel., rotating (net / PCA) | static row, max abs | train codes re-fitted from z = 0 |
|---|---|---|---|---|---|---|---|
| 2 | 2.6e-2 | 6.0e-3 | 0.23 | 6.8e-3 / 4.8e-3 | 0.38 / 0.18 | 0.18 | 2.1e-2 |
| 4 | 6.0e-4 | 1.1e-3 | 1.9 | 1.3e-3 / 2.4e-3 | 0.059 / 0.11 | 0.059 | 3.9e-4 |
| 6 | 9.6e-5 | 4.4e-4 | 4.6 | 4.3e-4 / 1.4e-3 | 0.035 / 0.077 | 0.039 | 3.3e-5 |
| **8** | 1.5e-5 | 1.6e-4 | **10** | 2.3e-4 / 9.5e-4 | 0.011 / 0.035 | 8.2e-3 | 4.8e-6 |
| 12 | 1.4e-6 | 5.7e-5 | 42 | 8.5e-5 / 4.6e-4 | 0.0043 / 0.029 | 3.6e-3 | 7.1e-7 |
| **16** | 5.4e-7 | 2.4e-5 | **45** | 6.1e-5 / 3.3e-4 | 0.0038 / 0.018 | 3.0e-3 | 3.1e-7 |
| 24 | 2.4e-7 | 7.0e-6 | 29 | 5.4e-5 / 1.9e-4 | 0.0033 / 0.0085 | 2.9e-3 | 2.3e-7 |

- **From z = 4 on, the network beats PCA at equal dimension**, by 10× at z = 8 and 45× at z = 16. PCA needs between 16 and 24 components to match the network at z = 8: the EOS family is curved, and the latent traversals (§5) bend the star curves nonlinearly.
- **z = 2 is worse than PCA.** Codes fitted for new EOSs miss: the error with re-fitted train codes is 4 orders of magnitude above the error with the learned codes.
- **Above z = 16 the gains flatten.** The median relative error is then 5–6e-5 per channel, and the worst channel's p99 on rotating stars is 3–4e-3 (T/W, as in the capacity sweep).

## 2. Seed stability

| | seed 0 | seed 1 | seed 2 | CKA of the train codes, pairwise |
|---|---|---|---|---|
| z = 16, held-out nMSE | 5.4e-7 | 5.7e-7 | 4.9e-7 | **0.996 – 0.997** |
| z = 16, median rel. / p99 rotating | 6.1e-5 / 3.8e-3 | 6.7e-5 / 3.7e-3 | 6.4e-5 / 3.2e-3 | |
| z = 8, held-out nMSE | 1.5e-5 | 2.6e-5 | 6.2e-5 | 0.991 – 0.994 |
| z = 8, re-fitted train codes | 4.8e-6 | 8.7e-6 | 3.8e-5 | |

- **z = 16 is reproducible:**
  - the error agrees within ±10 % across seeds;
  - the latent geometry agrees up to a rotation and scale (linear CKA ≥ 0.996);
  - the EOS information in z is the same: R² of a linear map from z is 0.98–1.00 for C_TOV, 0.94–0.95 for M_TOV, 0.94–0.96 for ε_TOV, 0.88–0.89 for log p at 4 n_sat, and 0.67–0.69 for c_s² at 3 and 6 n_sat, in every seed.
- **z = 8 is compact but seed-sensitive.** The geometry agrees (CKA ≥ 0.99), but how well codes are found for new EOSs varies by 4–8× between seeds.

## 3. Learned latent against named physics (`src/baselines/physics_latent.py`)

Here the decoder is the same, but each EOS's code is **fixed** to its standardised features. Test EOSs are decoded from their features alone, with nothing fitted.

| latent | dim | held-out nMSE | median rel. | p99 rotating |
|---|---|---|---|---|
| (C_TOV, M_TOV, R_1.4, log Λ_1.4) | 4 | 8.4e-3 | 1.8e-3 | 0.40 |
| learned | 4 | 6.0e-4 | 1.3e-3 | 0.059 |
| all 39 EOS features (TOV, R, Λ, c_s² and log p at 1–8 n_sat) | 39 | 2.5e-5 | 1.4e-4 | 0.017 |
| learned | 16 | **5.4e-7** | 6.1e-5 | 0.0038 |

- **Four named quantities do not determine the rotating-star family.** The decoder fits the training EOSs with them (capacity 1e-6) but fails on new EOSs, doing worse than PCA-4.
- **Every feature we have (39 numbers) reaches only the level of a learned z = 8**, and the learned z = 16 is 46× better. The latent carries information about the EOS beyond the named physics.

## 4. Phase 5 reproduced from the decoder (`src/eval/critical_decoder.py`)

For each test EOS, with its held-out code, the turning-point line of the decoder's own M/M_TOV and χ fields is computed by autograd. This is exactly what `Something_with_rns` does on the RNS grid with splines. The resulting ℛ, a₂, j_Kep and the line's end point are compared with the Phase 5 results of the RNS grid.

| dim z (seeds) | ℛ: median / max abs | a₂ | j_Kep | x where the line meets mass shedding | complete lines |
|---|---|---|---|---|---|
| 4 | 1.5e-3 / — | 1.4e-3 | 6.7e-4 | 1.0e-2 | 100 / 100 |
| 8 (0, 1, 2) | 2.0, 1.5, 1.1e-4 / ≤ 6.8e-3 | 2.2–3.0e-4 | 1.3–1.8e-4 | 5–8e-3 | 98–100 / 100 |
| 16 (0, 1, 2) | **6.0, 7.6, 11e-5** / ≤ 9.0e-3 | 1.2–1.6e-4 | 6.6–11e-5 | 3.5–5.9e-3 | 100 / 100 |
| 24 | 6.1e-5 / 4.5e-3 | 1.2e-4 | 6.7e-5 | 4.3e-3 | 100 / 100 |
| spread over the EOSs (std) | 0.022 | 0.015 | 0.016 | 0.023 | |

- **From z = 8 on, the latent model reproduces the critical-line physics** about 100× (median) more precisely than the EOSs differ. The quantities rest on derivatives of the decoder, not on its values.
- The worst cases, up to about 1e-2 in ℛ and 0.1–0.2 in x, are single EOSs with twin maxima at fixed J. There the line's location is soft even on the RNS grid (PHASE5.md §5).
- a₂ is fitted on the static star and the line from u ≥ 0.2, where the grid has data. The decoder's χ is about 3e-3 off zero on the static row (the "static row" column of §1), so y = χ/j_Kep need not be monotone in between.

## 5. What the latent encodes (`src/eval/latent_atlas.py`; figures `reports/phase6/atlas_M_z16_*.png`)

The principal axes of the train codes are the same in all three z = 16 seeds, with shares of 63–65 %, 11 %, 8–9 % and 4–5 %, and at z = 8 (signs are arbitrary):

| direction | share | correlates with | acts on (sensitivity maps, traversals) |
|---|---|---|---|
| 1 | 64 % | ε_TOV (−0.76), n_c,TOV, R_TOV, c_s² at 3.5 n_sat | light stars only (x ≲ 0.5): M/M_TOV, R_e, Ī, M₀/M. Over ±2σ, M/M_TOV at x = 0.3 goes from 0.15 to 0.65. |
| 2 | 11 % | c_s² and p at 2–2.5 n_sat, R_2.0 | the mass curve near x ≈ 0.35–0.45; T/W and χ of light stars near mass shedding |
| 3 | 9 % | C_TOV (+0.80), p at 3.5–4 n_sat | M₀/M (binding energy) of heavy stars (x ≳ 0.5); χ at mass shedding for x > 0.7 |
| 4 | 4 % | c_s² at 5 n_sat, p at 6–7 n_sat | R_e/R_TOV at both ends of the x range; χ at mass shedding above ε_TOV |
| 5 | 3 % | p at 7–8 n_sat | fine structure of the mass curve near x ≈ 0.4; R_e at the edges |

- The latent orders the EOS by density: light stars probe the low-density EOS, binding energy probes compactness, and the supra-TOV and mass-shedding edges probe high density.
- The rotation-scaled channels (Ω/Ω_K, η, R_p/R_e) hardly respond to any direction, so on the (x, u) grid they are close to EOS-independent. Part of this is built into the coordinates, since u is anchored to the Kepler model. Testing it properly is the job of the Phase 7 score.
- The plan expected z₁ ≈ C_TOV. Instead the dominant direction is the core density of the maximum-mass star, and compactness comes third.

## 6. Decisions and caveats

- **Default for Phase 7: z = 16** (`configs/default.yaml` already uses it), with three seeds.
  - It is reproducible (CKA ≥ 0.996), and 45× better than PCA-16 and 46× better than all 39 features.
  - It reproduces the Phase 5 critical line to 6e-5–1.1e-4 in ℛ.
  - z = 8 is the compact alternative for interpretation, but its code fitting for new EOSs is seed-sensitive.
- **Phase 7 baselines:** PCA-16 and PCA-24 (the same score with a linear decoder) and the model-free normal distance between EOS surfaces.
- **The static row is not exactly zero.** χ, Ω/Ω_K, T/W and η should vanish at u = 0, and the decoder is off by up to about 3e-3 there. Between u = 0 and the first rotating row (u = 0.2) it interpolates without data. Slow-rotation derivatives need care, or a hard constraint (output × u or u²).
- **Q̄ is not in the frames yet.** It is verified in RNS (Something_with_rns `quadrupole-verified`), but needs a grid rerun ("not now").
- **One EOS family.** The pQCD families (`pqcd_v1` and `pqcd_v2`, 1000 EOSs each) are on the way through the RNS pipeline.
