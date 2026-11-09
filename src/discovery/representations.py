"""Representations the QUR score can be computed with: the auto-decoder and PCA-k (a linear decoder).

Both expose the same interface for src/discovery/search.py:
  Z (train codes), Zte (test codes), train_ids, test_ids, channel_names, and
  log_jacobians(k_te, ix, iu) -> (vals (P, C) physical, J (P, C, 2 + d) of ln channel w.r.t.
  (s = ln x, u, z)) at grid stars (test EOS k_te, x node ix, u node iu).

PCA-k (plan, Phase 7 baselines): the frames, normalised like the network's, are mean + z W. Its
EOS response dF/dz = W is the same for every EOS (a global linear model of the EOS family); the
(s, u) derivatives come from cubic splines of the mean and of each component along the grid lines:
along s at fixed u, and along u over the rotating rows only (u >= 0.2; masked entries such as I_bar
on the static row are filled arbitrarily by the EM imputation and must not leak into derivatives).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from src.baselines.pca import MaskedPCA
from src.data.frames import ChannelNormalizer, load_frames
from src.discovery.score import decoder_log_jacobians
from src.train import load_model, pick_device


class DecoderRep:
    kind = "decoder"

    def __init__(self, run_dir: Path, data=None, device: str = "auto"):
        model, ck = load_model(Path(run_dir) / "last.pt")
        self.model, self.ck = model, ck
        self.data = data or load_frames(ck["config"]["data"]["path"])
        self.channel_names = list(ck["channel_names"])
        self.mean, self.std = np.asarray(ck["normalizer"]["mean"]), np.asarray(ck["normalizer"]["std"])
        self.Z = model.codes.weight.detach().numpy().astype(float)
        self.train_ids = list(ck["train_eos_ids"])
        pred = np.load(Path(run_dir) / "test_predictions.npz")
        self.test_ids = [str(e) for e in pred["test_eos_ids"]]
        self.Zte = pred["z_unseen"].astype(float)
        self.device = pick_device(device)
        self.label = f"decoder z={self.Z.shape[1]} ({Path(run_dir).name})"

    def log_jacobians(self, k_te, ix, iu):
        return decoder_log_jacobians(self.model.decoder, self.mean, self.std, self.Zte[k_te],
                                     self.data.x[ix], self.data.u[iu], device=self.device)


class PCARep:
    kind = "pca"

    def __init__(self, ref: DecoderRep, k: int):
        """PCA-k on the same training EOS, normalisation and test EOS as the decoder run `ref`."""
        d = ref.data
        self.data, self.channel_names = d, ref.channel_names
        self.mean, self.std = ref.mean, ref.std
        norm = ChannelNormalizer(ref.mean, ref.std)
        pos = {e: i for i, e in enumerate(d.eos_ids)}
        tr = np.array([pos[e] for e in ref.train_ids])
        te = np.array([pos[e] for e in ref.test_ids])
        self.train_ids, self.test_ids = ref.train_ids, ref.test_ids
        shape = d.frames.shape[1:]
        Xtr = np.nan_to_num(norm.transform(d.frames[tr])).reshape(len(tr), -1)
        Xte = np.nan_to_num(norm.transform(d.frames[te])).reshape(len(te), -1)
        pca = MaskedPCA(k).fit(Xtr, d.mask[tr].reshape(len(tr), -1))
        self.Z = pca.encode(Xtr, d.mask[tr].reshape(len(tr), -1))
        self.Zte = pca.encode(Xte, d.mask[te].reshape(len(te), -1))
        self.Fm = pca.mean_.reshape(shape)                         # (C, Nx, Nu), normalised units
        self.W = pca.components_.reshape((k,) + shape)              # (k, C, Nx, Nu)
        s = np.log(d.x)
        self.dFm_ds = CubicSpline(s, self.Fm, axis=1)(s, 1)
        self.dW_ds = CubicSpline(s, self.W, axis=2)(s, 1)
        rot = d.u > 0
        self.dFm_du = np.full_like(self.Fm, np.nan)
        self.dW_du = np.full_like(self.W, np.nan)
        self.dFm_du[:, :, rot] = CubicSpline(d.u[rot], self.Fm[:, :, rot], axis=2)(d.u[rot], 1)
        self.dW_du[:, :, :, rot] = CubicSpline(d.u[rot], self.W[:, :, :, rot], axis=3)(d.u[rot], 1)
        self.label = f"PCA-{k}"

    def log_jacobians(self, k_te, ix, iu):
        z = self.Zte[k_te]                                          # (P, k)
        sd, mu = self.std[None, :], self.mean[None, :]
        Wp = self.W[:, :, ix, iu]                                   # (k, C, P)
        vals = (self.Fm[:, ix, iu].T + np.einsum("pk,kcp->pc", z, Wp)) * sd + mu
        Js = (self.dFm_ds[:, ix, iu].T + np.einsum("pk,kcp->pc", z, self.dW_ds[:, :, ix, iu])) * sd
        Ju = (self.dFm_du[:, ix, iu].T + np.einsum("pk,kcp->pc", z, self.dW_du[:, :, ix, iu])) * sd
        Jz = np.transpose(Wp, (2, 1, 0)) * sd[:, :, None]           # (P, C, k)
        J = np.concatenate([Js[:, :, None], Ju[:, :, None], Jz], 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            J = J / vals[:, :, None]
        J[vals <= 0] = np.nan
        return vals, J


class PhysRep:
    """The physics-latent baseline (src/baselines/physics_latent.py): the same decoder with each EOS's
    code fixed to its standardised EOS features. No inference: test EOS are decoded from their features."""
    kind = "physics"

    @staticmethod
    def default_frames(config: str = "configs/phase6.yaml") -> str:
        import yaml
        return yaml.safe_load(Path(config).read_text())["data"]["path"]

    def __init__(self, run_dir: Path, data, device: str = "auto", config: str = "configs/phase6.yaml"):
        import torch
        import yaml
        from src.models.neural_field import NeuralField
        ck = torch.load(Path(run_dir) / "decoder.pt", map_location="cpu", weights_only=True)
        mc = yaml.safe_load(Path(config).read_text())["model"]
        names, st = ck["features"], ck["feature_stats"]
        self.data, self.channel_names = data, list(data.channel_names)
        idx = [data.feature_names.index(n) for n in names]
        F = (data.eos_features[:, idx].astype(float) - np.asarray(st["mean"])) / np.asarray(st["std"])
        dec = NeuralField(len(names), data.n_channels, hidden=int(mc["hidden"]), n_layers=int(mc["n_layers"]),
                          n_freqs=int(mc["n_freqs"]), film_hidden=int(mc["film_hidden"]),
                          x_range=[float(data.x[0]), float(data.x[-1])], u_range=[float(data.u[0]), float(data.u[-1])],
                          log_x=bool(mc.get("log_x", True)))
        dec.load_state_dict(ck["decoder"])
        self.decoder = dec.eval()
        self.mean, self.std = np.asarray(ck["normalizer"]["mean"]), np.asarray(ck["normalizer"]["std"])
        tr, te = data.indices("train"), data.indices("test")
        self.train_ids = [data.eos_ids[i] for i in tr]
        self.test_ids = [data.eos_ids[i] for i in te]
        self.Z, self.Zte = F[tr], F[te]
        self.device = pick_device(device)
        self.label = f"physics latent ({len(names)} features: {Path(run_dir).name})"

    def log_jacobians(self, k_te, ix, iu):
        return decoder_log_jacobians(self.decoder, self.mean, self.std, self.Zte[k_te],
                                     self.data.x[ix], self.data.u[iu], device=self.device)


class InferredRep:
    """A trained decoder on another EOS family, with the codes src.eval.out_of_family fitted for it.

    The family is split at random into two halves (seed 0: the same halves as closed_forms'
    out-of-family split). The 'train' half supplies the code covariance, the C_TOV head and the fit of
    the model-free control; the other half is scored. Score and control then both measure that
    family's own scatter, with a decoder that never saw any of its EOS."""
    kind = "decoder"

    def __init__(self, run_dir: Path, frames_path, codes_npz, device: str = "auto", seed: int = 0):
        model, ck = load_model(Path(run_dir) / "last.pt")
        self.model, self.ck = model, ck
        data = load_frames(frames_path, require_train=False)
        c = np.load(codes_npz)
        ids = [str(e) for e in c["eos_ids"]]
        if ids != [str(e) for e in data.eos_ids]:
            raise ValueError(f"{codes_npz} does not belong to {frames_path}")
        n = len(ids)
        perm = np.random.default_rng(seed).permutation(n)
        A, B = np.sort(perm[: n // 2]), np.sort(perm[n // 2:])
        split = np.array(["test"] * n, dtype=object)
        split[A] = "train"
        data.split = split.astype(str)
        self.data = data
        self.channel_names = list(ck["channel_names"])
        if self.channel_names != list(data.channel_names):
            raise ValueError("channels of the run and of the other family differ")
        self.mean, self.std = np.asarray(ck["normalizer"]["mean"]), np.asarray(ck["normalizer"]["std"])
        z = c["z_unseen"].astype(float)
        self.Z, self.Zte = z[A], z[B]
        self.train_ids, self.test_ids = [ids[i] for i in A], [ids[i] for i in B]
        self.device = pick_device(device)
        self.label = f"decoder z={z.shape[1]} ({Path(run_dir).name}) on {Path(frames_path).name}, inferred codes"

    def log_jacobians(self, k_te, ix, iu):
        return decoder_log_jacobians(self.model.decoder, self.mean, self.std, self.Zte[k_te],
                                     self.data.x[ix], self.data.u[iu], device=self.device)
