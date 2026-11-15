"""Loader for ``frames.h5``: one normalised (x, u) frame of rotating-star observables per EOS.

HDF5 schema (written by the RNS generator, or by :mod:`src.data.synthetic`):

    frames        float32 [N_eos, C, N_x, N_u]   NaN allowed
    valid_mask    bool    [N_eos, N_x, N_u]      star converged / passed the flags
    x             float   [N_x]                  eps_c / eps_TOV (increasing)
    u             float   [N_u]                  sqrt(y), y = (1-r_ratio)/(1-r_ratio_Kep) in [0, 1]
    eos_ids       str|int [N_eos]                unique
    split         str     [N_eos]                "train" | "val" | "test"
    eos_features  float   [N_eos, F]             optional (attr ``feature_names`` optional)
    attr channel_names    list[str] of length C  (root attribute, or on ``frames``)

A value is usable iff ``valid_mask`` is set for its star AND it is finite, so channels that are
undefined somewhere (e.g. I_bar, Q_bar at y = 0) simply carry NaN there.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

try:                      # the network-free analyses (src/discovery: fits on the RNS frames) run without PyTorch
    import torch
except ImportError:       # e.g. the rns-qur environment on iota / iboga
    torch = None

SPLITS = ("train", "val", "test")


def _str_list(values) -> list[str]:
    out = []
    for v in np.asarray(values).ravel().tolist():
        out.append(v.decode() if isinstance(v, bytes) else str(v))
    return out


@dataclass
class FramesData:
    frames: np.ndarray  # (N, C, Nx, Nu) float32, NaN wherever ``mask`` is False
    mask: np.ndarray  # (N, C, Nx, Nu) bool: valid_mask & finite
    valid_mask: np.ndarray  # (N, Nx, Nu) bool, as stored
    x: np.ndarray
    u: np.ndarray
    channel_names: list[str]
    eos_ids: list[str]
    split: np.ndarray  # (N,) str
    eos_features: np.ndarray | None = None
    feature_names: list[str] | None = None

    @property
    def n_eos(self) -> int:
        return self.frames.shape[0]

    @property
    def n_channels(self) -> int:
        return self.frames.shape[1]

    def indices(self, split: str) -> np.ndarray:
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}, expected one of {SPLITS}")
        return np.flatnonzero(self.split == split)


def load_frames(path: str | Path, require_train: bool = True) -> FramesData:
    """Read and validate ``frames.h5``. Raises ``ValueError`` on any schema violation.

    ``require_train=False`` accepts a file without train EOS: an out-of-family set built with
    ``--all-test``, which is only ever scored with a model trained on another file."""
    path = Path(path)
    with h5py.File(path, "r") as f:
        missing = [k for k in ("frames", "valid_mask", "x", "u", "eos_ids", "split") if k not in f]
        if missing:
            raise ValueError(f"{path}: missing dataset(s) {missing}")
        names = f.attrs.get("channel_names", f["frames"].attrs.get("channel_names"))
        if names is None:
            raise ValueError(f"{path}: missing attribute 'channel_names'")
        frames = np.asarray(f["frames"][()], dtype=np.float32)
        valid = np.asarray(f["valid_mask"][()]).astype(bool)
        x = np.asarray(f["x"][()], dtype=np.float64)
        u = np.asarray(f["u"][()], dtype=np.float64)
        eos_ids = _str_list(f["eos_ids"][()])
        split = np.array(_str_list(f["split"][()]))
        feats, feat_names = None, None
        if "eos_features" in f:
            feats = np.asarray(f["eos_features"][()], dtype=np.float32)
            if "feature_names" in f["eos_features"].attrs:
                feat_names = _str_list(f["eos_features"].attrs["feature_names"])
    channel_names = _str_list(names)

    if frames.ndim != 4:
        raise ValueError(f"frames must be 4-D [N_eos, C, N_x, N_u], got shape {frames.shape}")
    n, c, nx, nu = frames.shape
    checks = [
        (valid.shape == (n, nx, nu), f"valid_mask shape {valid.shape} != {(n, nx, nu)}"),
        (x.shape == (nx,), f"x shape {x.shape} != {(nx,)}"),
        (u.shape == (nu,), f"u shape {u.shape} != {(nu,)}"),
        (len(channel_names) == c, f"{len(channel_names)} channel_names for {c} channels"),
        (len(eos_ids) == n, f"{len(eos_ids)} eos_ids for {n} EOS"),
        (len(set(eos_ids)) == n, "eos_ids are not unique"),
        (split.shape == (n,), f"split shape {split.shape} != {(n,)}"),
        (set(split.tolist()) <= set(SPLITS), f"split labels {sorted(set(split.tolist()))} not in {SPLITS}"),
        ((split == "train").any() or not require_train, "no EOS in the train split"),
        (np.all(np.isfinite(x)) and np.all(np.diff(x) > 0), "x must be finite and strictly increasing"),
        (np.all(np.isfinite(u)) and np.all(np.diff(u) > 0), "u must be finite and strictly increasing"),
        (feats is None or feats.shape[0] == n, "eos_features first dim != N_eos"),
    ]
    for ok, msg in checks:
        if not ok:
            raise ValueError(f"{path}: {msg}")

    mask = valid[:, None, :, :] & np.isfinite(frames)
    frames = np.where(mask, frames, np.nan).astype(np.float32)
    return FramesData(frames, mask, valid, x, u, channel_names, eos_ids, split, feats, feat_names)


def nested_subset(idx: np.ndarray, n: int | None, seed: int) -> np.ndarray:
    """The first ``n`` entries of a seeded permutation of ``idx``, sorted. For one seed the subsets are
    nested (n1 < n2 -> subset(n1) is contained in subset(n2)); ``n = None`` or ``len(idx)`` returns all."""
    idx = np.asarray(idx)
    if n is None or int(n) == len(idx):
        return idx
    if not 0 < int(n) < len(idx):
        raise ValueError(f"subset size {n} not in 1..{len(idx)}")
    perm = np.random.default_rng(int(seed)).permutation(len(idx))
    return np.sort(idx[perm[: int(n)]])


@dataclass
class ChannelNormalizer:
    """Per-channel standardisation; statistics come from the masked values of the train EOS only."""

    mean: np.ndarray  # (C,)
    std: np.ndarray  # (C,)

    @classmethod
    def fit(cls, data: FramesData, split: str = "train", eps: float = 1e-8) -> "ChannelNormalizer":
        idx = data.indices(split)
        vals = np.moveaxis(data.frames[idx], 1, 0).reshape(data.n_channels, -1)  # (C, *)
        msk = np.moveaxis(data.mask[idx], 1, 0).reshape(data.n_channels, -1)
        mean, std = np.zeros(data.n_channels), np.ones(data.n_channels)
        for c in range(data.n_channels):
            v = vals[c][msk[c]].astype(np.float64)
            if v.size == 0:
                raise ValueError(f"channel {data.channel_names[c]!r} has no valid {split} values")
            mean[c] = v.mean()
            std[c] = v.std() if v.std() > eps else 1.0
        return cls(mean, std)

    def _shape(self, arr: np.ndarray, axis: int) -> tuple[int, ...]:
        shape = [1] * arr.ndim
        shape[axis] = -1
        return tuple(shape)

    def transform(self, arr: np.ndarray, axis: int = 1) -> np.ndarray:
        s = self._shape(arr, axis)
        return ((arr - self.mean.reshape(s)) / self.std.reshape(s)).astype(np.float32)

    def inverse(self, arr: np.ndarray, axis: int = 1) -> np.ndarray:
        s = self._shape(arr, axis)
        return (arr * self.std.reshape(s) + self.mean.reshape(s)).astype(np.float32)

    def state_dict(self) -> dict:
        return {"mean": [float(v) for v in self.mean], "std": [float(v) for v in self.std]}

    @classmethod
    def from_state_dict(cls, state: dict) -> "ChannelNormalizer":
        return cls(np.asarray(state["mean"], dtype=np.float64), np.asarray(state["std"], dtype=np.float64))


@dataclass
class PixelSet:
    """Flattened (EOS, x, u) samples. ``eos`` indexes codes 0..K-1, code k <-> dataset EOS ``eos_index[k]``."""

    eos: torch.Tensor  # (P,) long
    x: torch.Tensor  # (P,)
    u: torch.Tensor  # (P,)
    target: torch.Tensor  # (P, C) normalised, 0 where masked
    mask: torch.Tensor  # (P, C) bool
    eos_index: np.ndarray  # (K,)

    def __len__(self) -> int:
        return self.eos.shape[0]

    @property
    def n_codes(self) -> int:
        return len(self.eos_index)

    def to(self, device) -> "PixelSet":
        t = [v.to(device) for v in (self.eos, self.x, self.u, self.target, self.mask)]
        return PixelSet(*t, self.eos_index)

    def batches(self, batch_size: int, generator: torch.Generator | None = None):
        """Yield index tensors. Shuffled with ``generator`` (on CPU, so it is device-independent)."""
        n = len(self)
        order = torch.randperm(n, generator=generator) if generator is not None else torch.arange(n)
        order = order.to(self.eos.device)
        for s in range(0, n, batch_size):
            yield order[s : s + batch_size]


def make_pixel_set(
    data: FramesData,
    norm: ChannelNormalizer,
    eos_index: np.ndarray,
    pixel_select: np.ndarray | None = None,
) -> PixelSet:
    """All stars of the given EOS with at least one usable channel (optionally restricted by a
    boolean ``pixel_select[K, N_x, N_u]``)."""
    eos_index = np.asarray(eos_index, dtype=np.int64)
    fn = norm.transform(data.frames[eos_index])  # (K, C, Nx, Nu)
    m = data.mask[eos_index]
    keep = m.any(axis=1)
    if pixel_select is not None:
        keep &= pixel_select
    k, ix, iu = np.nonzero(keep)
    target = fn[k, :, ix, iu]  # (P, C)
    msk = m[k, :, ix, iu]
    target = np.where(msk, target, 0.0).astype(np.float32)
    return PixelSet(
        eos=torch.from_numpy(k.astype(np.int64)),
        x=torch.from_numpy(data.x[ix].astype(np.float32)),
        u=torch.from_numpy(data.u[iu].astype(np.float32)),
        target=torch.from_numpy(target),
        mask=torch.from_numpy(msk),
        eos_index=eos_index,
    )
