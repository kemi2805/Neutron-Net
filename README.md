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
  `z` (`nn.Embedding`, dim 1 to 8). Codes for new EOSs are fitted with the decoder frozen.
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

## Related work

* C. Musolino, C. Ecker, L. Rezzolla (2023), *On the maximum mass and oblateness of rotating neutron
  stars with generic equations of state*, arXiv:2307.03225.
