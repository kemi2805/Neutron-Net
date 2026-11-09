"""Most et al. (2020) chi_Kep(C_TOV), model-free on frames files: the maximum chi on the Kepler row (u = 1)
against ln C_TOV, and the residual of 0.045/sqrt(C) + 1.112 sqrt(C) (PHASE7 §22.3).

    python scripts/chi_kep_vs_ctov.py FRAMES.h5 [FRAMES2.h5 ...]
"""

import sys, h5py, numpy as np
rs = lambda a: 1.4826 * np.median(np.abs(a - np.median(a)))
for path in sys.argv[1:]:
    with h5py.File(path, "r") as f:
        names = [n.decode() if isinstance(n, bytes) else n for n in (f.attrs.get("channel_names") if "channel_names" in f.attrs else f["frames"].attrs["channel_names"])]
        fr = f["frames"][()]; valid = f["valid_mask"][()].astype(bool); stable = f["stable_mask"][()].astype(bool); u = f["u"][()]
        fn = [n.decode() if isinstance(n, bytes) else n for n in f["eos_features"].attrs["feature_names"]]
        C = f["eos_features"][:, fn.index("C_TOV")].astype(float)
    chi = fr[:, names.index("chi"), :, -1]                    # Kepler row u = 1
    assert abs(u[-1] - 1) < 1e-9
    for lab, m in (("all Kepler models", valid[:, :, -1]), ("stable Kepler models", valid[:, :, -1] & stable[:, :, -1])):
        c = np.where(m & np.isfinite(chi), chi, -np.inf).max(1)
        ok = np.isfinite(c) & (c > 0) & np.isfinite(C)
        lj, lc = np.log(c[ok]), np.log(C[ok])
        most = 0.045 / np.sqrt(C[ok]) + 1.112 * np.sqrt(C[ok])
        res = lj - np.log(most)
        print(f"{path.split('/')[-1]} [{lab}] n={ok.sum()}: max chi on the Kepler row median {np.median(c[ok]):.3f}, spread {rs(lj)*100:.2f} %, "
              f"corr(ln chi, ln C_TOV) {np.corrcoef(lj, lc)[0,1]:.2f}, slope {np.polyfit(lc, lj, 1)[0]:.2f}; "
              f"Most et al. offset {np.median(res)*100:+.1f} %, scatter {rs(res)*100:.2f} %")
