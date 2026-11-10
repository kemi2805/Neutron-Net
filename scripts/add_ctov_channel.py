"""Add C_TOV as a frame channel: the same value at every node of an EOS (from eos_features).

    python scripts/add_ctov_channel.py IN.h5 OUT.h5

The normalised frames (M/M_TOV, R_e/R_TOV, ...) do not carry the mass-radius scale of an EOS. A decoder trained
on them cannot output the compactness C = M/R_e = (M~/R~) C_TOV; the search then takes ln C_TOV(z) from a head
fitted on the codes, which is good to 0.1-0.8 % only (PHASE7 §20.4). With C_TOV as a channel the decoder
outputs it, the codes have to carry it, and its Jacobian comes from the same network as every other channel.
Everything else in the file is copied unchanged.
"""
from __future__ import annotations

import sys

import h5py
import numpy as np

NAME = "C_TOV"
DESC = "compactness G M_TOV / (R_TOV c^2) of the EOS's static maximum-mass star: the same value at every node"


def _names(v):
    return [n.decode() if isinstance(n, bytes) else str(n) for n in v]


def add_ctov_channel(src: str, dst: str) -> None:
    with h5py.File(src, "r") as f, h5py.File(dst, "w") as g:
        where = f if "channel_names" in f.attrs else f["frames"]
        names = _names(where.attrs["channel_names"])
        if NAME in names:
            raise ValueError(f"{src} already has a {NAME} channel")
        feat = _names(f["eos_features"].attrs["feature_names"])
        ctov = f["eos_features"][:, feat.index("C_TOV")].astype(np.float32)
        if not (np.isfinite(ctov).all() and (ctov > 0).all()):
            raise ValueError("C_TOV must be finite and positive for every EOS")
        fr = f["frames"][()]
        extra = np.broadcast_to(ctov[:, None, None, None], (fr.shape[0], 1) + fr.shape[2:])
        for k in f:
            if k != "frames":
                f.copy(k, g)
        d = g.create_dataset("frames", data=np.concatenate([fr, extra], 1).astype(fr.dtype))
        for k, v in f["frames"].attrs.items():
            d.attrs[k] = v
        for k, v in f.attrs.items():
            g.attrs[k] = v
        tgt = g if "channel_names" in f.attrs else d
        tgt.attrs["channel_names"] = names + [NAME]
        if "channel_descriptions" in tgt.attrs:
            tgt.attrs["channel_descriptions"] = _names(tgt.attrs["channel_descriptions"]) + [DESC]
        g.attrs["added_channels"] = f"{NAME} from eos_features, by scripts/add_ctov_channel.py; source file: {src}"


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    add_ctov_channel(sys.argv[1], sys.argv[2])
    print(f"wrote {sys.argv[2]}")
