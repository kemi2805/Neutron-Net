# Neutron-Net v2: a latent space of rotating neutron-star families

Neutron-Net learns **one latent vector z per equation of state (EOS)** that describes that EOS's
whole family of uniformly rotating neutron stars, from static stars up to the mass-shedding limit.
The goal is to *discover* quasi-universal relations (QURs) from that latent space: combinations of
observables that are insensitive to the EOS, and the places where they break. This builds on
Musolino, Ecker & Rezzolla 2023 (arXiv:2307.03225).

The data come from RNS runs (generated in the companion repository `Something_with_rns`),
resampled for every EOS onto one common, normalised grid:

| coordinate | meaning |
|---|---|
| `x = eps_c / eps_TOV` | central energy density in units of the TOV maximum-mass value (log-spaced, about 0.3 to 1.3) |
| `u = sqrt(y)`, `y = (1 - r_ratio) / (1 - r_ratio_Kep)` | rotation: `y = 0` static, `y = 1` mass shedding |

Each EOS is one "frame" `[C, N_x, N_u]` of channels such as M/M_TOV, R_e/R_TOV, R_p/R_e,
chi = J/M², I-bar, Q-bar, Omega/Omega_K, T/W and M_0/M, with a mask for failed or flagged stars.

## Model

* **Auto-decoder** (DeepSDF style): there is no encoder; each training EOS owns a learnable code
  `z` (`nn.Embedding`, dim 16 by default). Codes for new EOSs are fitted with the decoder frozen.
* **Neural-field decoder** `f(z, x, u) -> C channels`: a coordinate MLP on low-frequency Fourier
  features of (x, u), with every layer FiLM-modulated by z and smooth (SiLU) activations. It is
  differentiable in x, u and z, so derivatives such as dM/dx, dJ/du or df/dz come from autograd.
* **Baselines**: PCA-k on the masked frames (EM imputation), and an MLP from a given latent
  (e.g. physics features such as C_TOV) to PCA coefficients.
* **Choosing dim(z)**: for each held-out EOS, fit z on half of its stars and score the other half,
  for each latent dimension, against PCA-k at the same k.

## Layout

```
configs/default.yaml        training config (YAML)
src/data/frames.py          frames.h5 loader + validation, train-only normalisation, pixel sets
src/data/synthetic.py       synthetic frames.h5 with the same schema (for tests / development)
src/models/neural_field.py  auto-decoder, neural-field decoder, latent inference
src/baselines/pca.py        masked PCA-k, MLP z -> PCA coefficients
src/train.py                training loop (AdamW, cosine LR, checkpoints, resume, TensorBoard)
src/eval/latent_dim.py      held-out-pixel error vs dim(z), compared with PCA
tests/                      pytest suite
scripts/                    GPU diagnostics (gpu_diag.py, fix_miopen.sh)
legacy/                     the old diffusion model and Hydra configs (superseded, kept for reference)
```

### `frames.h5` schema

| name | type / shape | notes |
|---|---|---|
| `frames` | float32 `[N_eos, C, N_x, N_u]` | NaN allowed |
| `valid_mask` | bool `[N_eos, N_x, N_u]` | star converged and passed the flags |
| `x`, `u` | float `[N_x]`, `[N_u]` | strictly increasing |
| `eos_ids` | str `[N_eos]` | unique |
| `split` | str `[N_eos]` | `train` / `val` / `test`, assigned per EOS |
| `eos_features` | float `[N_eos, F]` | optional; attribute `feature_names` |
| attribute `channel_names` | list of C strings | on the root group (or on `frames`) |

A value is used only where `valid_mask` is set **and** it is finite (so I-bar and Q-bar can be NaN on
the static row). Normalisation statistics come from the train EOSs only.

## Setup

Python 3.11 (the system `python3` may be too new to have wheels for torch and friends):

```bash
python3.11 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

On a CUDA or ROCm cluster, install the matching torch wheel first (see the comment in `requirements.txt`).

## Tests

```bash
.venv/bin/pytest
```

The suite covers the schema and mask handling, train-only normalisation, splits disjoint by EOS,
model shapes and autograd in x/u/z (with a gradcheck), overfitting one EOS, the PCA baselines,
checkpoint loading with `weights_only=True`, and an exact checkpoint/resume round trip. It runs on
CPU in a few seconds.

## Training on synthetic data

Until real `frames.h5` files exist, the default config writes a synthetic file to
`data/synthetic/frames.h5` on first use. That file has 64 EOSs with 2 hidden parameters, some
universal channels (R_p/R_e, Omega/Omega_K) and a built-in universal I-Q relation.

```bash
.venv/bin/python -m src.train --config configs/default.yaml
```

```bash
.venv/bin/python -m src.train --config configs/default.yaml --epochs 5 --device cpu --out-dir runs/smoke
```

The device is picked automatically (cuda, then mps, then cpu) and printed together with
`torch.version.cuda` / `torch.version.hip`. Each run directory gets `last.pt`, `best.pt` (lowest
validation loss) and TensorBoard logs in `tb/`:

```bash
.venv/bin/tensorboard --logdir runs
```

Validation fits fresh codes for the validation EOSs with the decoder frozen, so it measures how well
the decoder generalises to unseen EOSs. The final epoch is always validated and checkpointed.

**Resume and walltime chunks.** Checkpoints hold the config, model, optimiser, scheduler, RNG
states, epoch and step. Only tensors and plain Python objects are stored, so they load with
`torch.load(..., weights_only=True)`. To continue a run:

```bash
.venv/bin/python -m src.train --config configs/default.yaml --resume auto
```

With `train.stop_after: N` a job trains at most N epochs, checkpoints and exits, and the next job
continues with `--resume auto`. Resuming reproduces an uninterrupted run exactly on CPU.

**Real data.** Set `data.path` to the generated file and `data.synthetic_if_missing: false`, so that
a wrong path fails instead of silently producing synthetic data.

## Choosing dim(z)

```bash
.venv/bin/python -m src.eval.latent_dim --config configs/default.yaml --dims 1 2 3 4 6 8 --epochs 200 --out runs/latent_dim
```

This trains (or resumes) one model per dimension under `runs/latent_dim/dim_<d>/` and writes
`results.json`, `results.csv` and `latent_dim.png`: held-out-pixel MSE (normalised units) for the
auto-decoder, PCA-k and the train-mean frame.

## Network capacity on real RNS frames

`src/eval/capacity_sweep.py` trains one size and scores it against PCA-k (k = dim z) on the test
EOSs. **heldout** fits each test EOS's code on half of its stars and scores the other half.
`slurm/goethe_capacity.sh` runs the sweep points on Goethe GPUs.

Run of 2026-11-07/08 on `frames_dense.h5` (772 EOSs: 618 train, 77 test; 8 channels on 64 x 32),
`configs/capacity.yaml` (400 epochs, batch 8192, lr 2e-3), one seed:

| point | hidden x layers, freqs | params | z | nMSE train | nMSE train re-fit | **nMSE held-out** | PCA-z | median rel | p99 rel, u > 0 |
|---|---|---|---|---|---|---|---|---|---|
| S_f4_z4   | 128 x 4, 4   | 186k | 4  | 1.1e-5 | 4.4e-4 | 7.3e-4 | 6.2e-4 | 1.1e-3 | 6.7e-2 |
| M_f8_z4   | 256 x 6, 8   | 737k | 4  | 1.6e-6 | 5.6e-4 | 5.3e-4 | 6.2e-4 | 9.6e-4 | 6.1e-2 |
| S_f4_z6   | 128 x 4, 4   | 186k | 6  | 8.8e-6 | 2.1e-5 | 6.4e-5 | 1.9e-4 | 3.4e-4 | 2.4e-2 |
| M_f8_z6   | 256 x 6, 8   | 737k | 6  | 2.4e-6 | 2.3e-5 | 1.8e-4 | 1.9e-4 | 3.6e-4 | 3.0e-2 |
| S_f4_z8   | 128 x 4, 4   | 186k | 8  | 3.0e-6 | 8.9e-6 | 3.1e-5 | 1.2e-4 | 1.8e-4 | 1.3e-2 |
| M_f4_z8   | 256 x 6, 4   | 733k | 8  | 8.2e-7 | 1.9e-6 | 1.5e-5 | 1.2e-4 | 1.7e-4 | 1.2e-2 |
| M_f8_z8   | 256 x 6, 8   | 737k | 8  | 1.5e-6 | 4.2e-6 | 1.4e-5 | 1.2e-4 | 1.7e-4 | 1.1e-2 |
| L_f8_z8   | 512 x 6, 8   | 2.1M | 8  | 3.2e-6 | 3.3e-5 | 4.0e-5 | 1.2e-4 | 2.5e-4 | 1.5e-2 |
| L_f16_z8  | 512 x 6, 16  | 2.1M | 8  | 1.0e-6 | 4.2e-6 | 1.4e-5 | 1.2e-4 | 1.7e-4 | 1.3e-2 |
| S_f4_z12  | 128 x 4, 4   | 187k | 12 | 9.3e-7 | 8.7e-7 | 1.8e-6 | 3.9e-5 | 9.1e-5 | 5.6e-3 |
| S_f4_z16  | 128 x 4, 4   | 187k | 16 | 4.5e-7 | 4.1e-7 | 6.5e-7 | 1.8e-5 | 7.3e-5 | 4.2e-3 |
| **M_f8_z16** | 256 x 6, 8 | 738k | 16 | 3.0e-7 | 2.9e-7 | **5.0e-7** | 1.8e-5 | 5.2e-5 | 3.2e-3 |
| L_f8_z16  | 512 x 6, 8   | 2.1M | 16 | 3.0e-7 | 2.9e-7 | 4.7e-7 | 1.8e-5 | 5.5e-5 | 3.4e-3 |
| XL_f8_z16 | 1024 x 8, 8  | 9.5M | 16 | 7.7e-7 | 1.1e-6 | 1.8e-6 | 1.8e-5 | 1.3e-4 | 6.9e-3 |

The table's columns:

* **nMSE:** normalised units.
* **Train re-fit:** train EOSs with codes re-fitted from z = 0, the same way as for test EOSs.
* **Median rel:** median over channels of each channel's median relative error, on held-out stars.
* **p99 rel:** the worst channel's 99th percentile on rotating held-out stars.
* **PCA-z:** at the same k, its median and p99 are 1.1e-3 / 7.1e-2 (k = 4), 5.0e-4 / 3.2e-2 (k = 8)
  and 2.1e-4 / 9.3e-3 (k = 16).

Findings:

* **The decoder is large enough; dim z is the limit.**
  * At z = 16 the smallest decoder (S, 186k parameters) is within 1.4x of the best result.
  * Going from M (737k) to L (2.1M) gains nothing.
  * XL (9.5M) does worse: at lr 2e-3 its loss spikes repeatedly, so this is an optimisation effect,
    not a capacity one.
* **z = 4 is no better than PCA.**
  * The training EOSs are fitted to 1e-5, but codes re-fitted from z = 0 reach only 4e-4. They land
    far from the learned codes (RMS distance 0.29 against a code RMS of 0.58), so inference finds
    a wrong minimum.
  * Held-out validation error rises during training.
* **z = 6 and 8 work, with a gap.**
  * At z = 6 the S decoder beats PCA by 3x, while M only matches it.
  * At z = 8 every decoder beats PCA, by 3x to 9x.
  * Held-out error is still 7x to 70x above the training-EOS error.
* **z >= 12 works.**
  * Re-fitted codes match the learned ones.
  * Held-out error is within 2x of the training-EOS error.
  * At z = 16 the held-out error is 35x below PCA-16. Per channel, the median relative error is
    2e-5 to 1.5e-4 and the p99 on rotating stars is 2e-4 to 3.2e-3 (worst channel: T/W).
* **Default:** `configs/default.yaml` now uses M_f8_z16. S_f4_z16 is the cheap alternative
  (6 min instead of 13 min per 400 epochs on one GPU).
* **Static stars are not exactly zero.**
  * chi, Omega/Omega_K, T/W and eta are exactly 0 at u = 0. The network misses this by up to ~1e-3
    in absolute error, while PCA reproduces it exactly.
  * A hard constraint would fix it.

```bash
sbatch slurm/goethe_capacity.sh 0 1 2 3 4        # points by index, one GPU each
python -m src.eval.capacity_sweep --summarize /work/astro/miler/neutron_net/capacity
```

## Phase 6 results on the final RNS frames

`PHASE6.md` reports the latent model on the final 1000-EOS frames (EOS/106, 9 channels, 64 × 32 grid):
- **dim(z) against PCA:** 10× better at z = 8, 45× at z = 16.
- **Seeds:** z = 16 is reproducible across seeds (CKA ≥ 0.996).
- **Physics latent:** the learned z = 16 beats a decoder driven by all 39 EOS features by 46×.
- **Phase 5 from the decoder:** the turning-point line of the decoder's own fields reproduces the RNS grid's ℛ to 6e-5.
- **Latent atlas:** what each latent direction encodes and where in (x, u) it acts.

Tools:
- `src/baselines/physics_latent.py`
- `src/eval/critical_decoder.py`
- `src/eval/cka.py`
- `src/eval/latent_atlas.py`
- `slurm/goethe_phase6.sh`

## Related work

* C. Musolino, C. Ecker, L. Rezzolla (2023), *On the maximum mass and oblateness of rotating neutron
  stars with generic equations of state*, arXiv:2307.03225.
