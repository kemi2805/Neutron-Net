"""Per-node spread of ln M0/M over the pQCD test EOSs on the static and Kepler rows, from the RNS frames
alone: the number a decoder's naive spread (dy/dz Sigma^1/2) must reproduce (PHASE7 §21.7).

    python scripts/node_spread.py FRAMES.h5
"""
import sys, h5py, numpy as np
path = sys.argv[1]
with h5py.File(path, "r") as f:
    names = [n.decode() if isinstance(n, bytes) else n for n in (f.attrs["channel_names"] if "channel_names" in f.attrs else f["frames"].attrs["channel_names"])]
    fr = f["frames"][()]; valid = f["valid_mask"][()].astype(bool); stable = f["stable_mask"][()].astype(bool)
    split = np.array([s.decode() if isinstance(s, bytes) else s for s in f["split"][()]])
    ids = np.array([s.decode() if isinstance(s, bytes) else s for s in f["eos_ids"][()]])
te = (split == "test") & np.char.startswith(ids.astype(str), "pqcd")
rs = lambda a, ax: 1.4826 * np.nanmedian(np.abs(a - np.nanmedian(a, ax, keepdims=True)), ax)
m0 = np.log(fr[te, names.index("M0_over_M")]); m = valid[te] & stable[te]
m0 = np.where(m, m0, np.nan)
for lab, iu in (("static u=0", 0), ("Kepler u=1", -1)):
    col = m0[:, :, iu]
    ok = np.sum(np.isfinite(col), 0) >= 20
    print(f"{lab}: per-node spread of ln M0/M over {te.sum()} pQCD test EOS, median over nodes: {np.nanmedian(rs(col, 0)[ok])*100:.2f} % (std {np.nanmedian(np.nanstd(col,0)[ok])*100:.2f} %)")
